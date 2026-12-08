"""The deterministic tool-result prune: request-only, lossless by store ref, fail-open.

Covers the contract the host depends on (``agent/context_engine.py``):
``prune_tool_results_only(messages, current_tokens=None, *, cold_cache=False, turn_start=None)``
returns ``(messages, n_pruned)``, the input object when nothing is committed, and every
digest resolves back to the exact bytes it replaced through ``lcm_expand(store_id=...)``.
"""

import json
import re

import pytest

from .engine_helpers import engine  # noqa: F401 -- the shared LCMEngine fixture

from hermes_lcm.prune import (
    PRUNE_MARKER,
    PruneSettings,
    Ref,
    plan_prune,
    tool_digest,
)

THRESHOLD = 200_000


def _tool(call_id, content, name="terminal"):
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


def _call(call_id, name, args):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _assistant(calls, text=""):
    return {"role": "assistant", "content": text, "tool_calls": calls}


def _envelope(text, exit_code=0):
    return json.dumps({"output": text, "exit_code": exit_code})


def _resolver(mapping):
    """A resolver that maps by object identity, like the engine's verified store lookup."""
    def resolve(message):
        return mapping.get(id(message))
    return resolve


def _settings(**overrides):
    base = dict(cold_min_reclaim_tokens=1, warm_min_reclaim_tokens=1, min_chars=500,
                digest_max_chars=260, protect_last=2, protect_first=1)
    base.update(overrides)
    return PruneSettings(**base)


def _conversation(body_chars=4000, error=True, tool="terminal"):
    tail = "error: cannot open src/app.kt\n" if error else "ok\n"
    payload = _envelope("$ ./gradlew test\n" + ("Compiling Kotlin sources...\n" * (body_chars // 30)) + tail, exit_code=1)
    return [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "run the tests"},
        _assistant([_call("call_1", tool, {"command": "./gradlew test"})]),
        _tool("call_1", payload, tool),
        {"role": "user", "content": "what failed?"},
        _assistant([], "It failed in app.kt."),
    ]


# -- digest ------------------------------------------------------------------

def test_digest_is_actionable_and_points_at_the_store_row():
    content = _envelope(
        "$ pytest -q\n" + "collected 120 items\n" * 40 + "E   AssertionError: 3 != 4\nE   FAILED tests/test_x.py::t\n",
        exit_code=1,
    )
    digest = tool_digest(ref=Ref("store", "4242"), tool_name="terminal", content=content,
                         args={"command": "pytest -q"}, settings=_settings())
    assert digest.startswith(f"{PRUNE_MARKER} #4242]")
    assert "terminal" in digest
    assert "exit=1" in digest
    assert "err=2" in digest and "AssertionError" in digest
    assert "call:pytest -q" in digest
    assert "recover: lcm_expand(store_id=4242)" in digest
    # Counts and the pointer survive the size cap.
    assert len(digest) <= 260
    assert "recover: lcm_expand(store_id=4242)" in digest


def test_digest_reports_changed_files_from_the_call_and_the_diff():
    content = "diff --git a/core/App.kt b/core/App.kt\n+++ b/core/App.kt\n@@ -1 +1 @@\n"
    digest = tool_digest(ref=Ref("store", "7"), tool_name="patch", content=content,
                         args={"path": "core/App.kt", "old_string": "a", "new_string": "b"},
                         settings=_settings())
    assert "files=core/App.kt" in digest


def test_line_count_reads_the_envelope_not_the_escaped_json():
    content = _envelope("one\ntwo\nthree\n")
    digest = tool_digest(ref=Ref("store", "1"), tool_name="terminal", content=content, args={}, settings=_settings())
    assert "3 lines" in digest


# -- plan: eligibility -------------------------------------------------------

def test_old_results_are_digested_and_the_tail_is_kept():
    messages = _conversation()
    mapping = {id(m): 100 + i for i, m in enumerate(messages)}
    plan = plan_prune(messages, settings=_settings(protect_last=2), resolve_ref=_resolver(mapping),
                      protect_first=1, protect_last=2, turn_start=None)
    assert plan is not None and plan.count == 1
    assert plan.kinds == {"digest": 1}
    # The rewritten row is the old tool result; the tail (last two rows) is untouched.
    assert plan.messages[3]["content"].startswith(f"{PRUNE_MARKER} #103]")
    assert plan.messages[-1] is messages[-1] and plan.messages[-2] is messages[-2]
    # Request-only: the caller's list and rows are untouched.
    assert messages[3]["content"].startswith("{\"output\":")


def test_unverified_or_unmappable_rows_stay_whole():
    messages = _conversation()
    plan = plan_prune(messages, settings=_settings(), resolve_ref=lambda _m: None,
                      protect_first=1, protect_last=2)
    assert plan is None


def test_a_digest_that_barely_shrinks_is_not_emitted():
    messages = _conversation(body_chars=520)
    mapping = {id(m): 100 + i for i, m in enumerate(messages)}
    plan = plan_prune(messages, settings=_settings(min_chars=500, digest_max_chars=5_000),
                      resolve_ref=_resolver(mapping), protect_first=1, protect_last=2)
    # The digest is a few hundred chars against a ~560-char body: 40-char floor still applies,
    # so either it fits the profitability floor or it is declined outright -- never grows.
    if plan is not None:
        assert len(plan.messages[3]["content"]) + 40 < len(messages[3]["content"])


def test_running_turn_is_never_touched():
    messages = _conversation()
    mapping = {id(m): 100 + i for i, m in enumerate(messages)}
    # The turn in progress starts at the user row index 4: the older result (index 3) is
    # history and stays eligible; anything at or after 4 is off limits.
    plan = plan_prune(messages, settings=_settings(protect_last=1), resolve_ref=_resolver(mapping),
                      protect_first=1, protect_last=1, turn_start=4)
    assert plan is not None and plan.count == 1
    assert plan.messages[4] is messages[4]


def test_unknown_turn_boundary_fails_closed():
    messages = _conversation()
    mapping = {id(m): 100 + i for i, m in enumerate(messages)}
    for turn_start in (2, 3, 99):
        plan = plan_prune(messages, settings=_settings(), resolve_ref=_resolver(mapping),
                          protect_first=1, protect_last=1, turn_start=turn_start)
        assert plan is None


def test_duplicates_back_reference_the_newest_copy_anywhere():
    payload = _envelope("same output\n" * 40)
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "go"},
        _assistant([_call("call_1", "terminal", {"command": "git status"})]),
        _tool("call_1", payload),
        _assistant([_call("call_2", "terminal", {"command": "git status"})]),
        _tool("call_2", payload),
        {"role": "user", "content": "again"},
    ]
    mapping = {id(m): 10 * i + 1 for i, m in enumerate(messages)}
    plan = plan_prune(messages, settings=_settings(protect_last=1, min_chars=10_000),
                      resolve_ref=_resolver(mapping), protect_first=1, protect_last=1)
    assert plan is not None
    assert plan.kinds == {"dup": 1}
    older = plan.messages[3]["content"]
    # The older copy points at the newest copy's row; its own ref returns its own bytes.
    assert older.startswith("[lcm prune dup #31] identical to #51")
    assert "recover:lcm_expand(store_id=31)" in older


def test_small_same_tool_runs_fold_into_a_head():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]
    mapping = {}
    for i in range(4):
        messages.append(_assistant([_call(f"call_{i}", "read_file", {"path": f"f{i}"})]))
        row = _tool(f"call_{i}", _envelope(f"file {i}\n" + "x" * 200), "read_file")
        mapping[id(row)] = 500 + i
        messages.append(row)
    messages += [{"role": "user", "content": "done"}, _assistant([], "ok")]
    plan = plan_prune(messages, settings=_settings(batch_min=3), resolve_ref=_resolver(mapping),
                      protect_first=1, protect_last=2)
    assert plan is not None
    assert plan.kinds.get("batch") == 1 and plan.kinds.get("fold") == 3
    head = plan.messages[3]["content"]
    assert "4x read_file results folded" in head
    assert plan.messages[5]["content"].startswith("[lcm prune] folded into #500")


def test_write_payload_is_removed_and_points_at_the_row():
    body = "x" * 400
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "write it"},
        _assistant([_call("call_1", "write_file", {"path": "a.txt", "content": body})], "Writing a.txt"),
        _tool("call_1", "Wrote 400 characters to a.txt", "write_file"),
        {"role": "user", "content": "thanks"},
        _assistant([], "done"),
    ]
    mapping = {id(m): 900 + i for i, m in enumerate(messages)}
    plan = plan_prune(messages, settings=_settings(min_chars=10_000), resolve_ref=_resolver(mapping),
                      protect_first=1, protect_last=2)
    assert plan is not None and plan.kinds == {"args": 1}
    args = json.loads(plan.messages[2]["tool_calls"][0]["function"]["arguments"])
    assert "content" not in args
    assert args["_lcm_pruned"]["path"] == "a.txt"
    assert "store_id=902" in args["_lcm_pruned"]["original"]
    # Identity survives: same call id, same tool name, same row count.
    assert plan.messages[2]["tool_calls"][0]["id"] == "call_1"
    assert plan.messages[2]["tool_calls"][0]["function"]["name"] == "write_file"
    assert [m.get("tool_call_id") for m in plan.messages] == [m.get("tool_call_id") for m in messages]


def test_second_pass_is_a_no_op():
    messages = _conversation()
    mapping = {id(m): 100 + i for i, m in enumerate(messages)}
    first = plan_prune(messages, settings=_settings(), resolve_ref=_resolver(mapping),
                       protect_first=1, protect_last=2)
    assert first is not None
    again = plan_prune(first.messages, settings=_settings(), resolve_ref=_resolver(mapping),
                       protect_first=1, protect_last=2)
    assert again is None


# -- engine hook -------------------------------------------------------------

def _engine_prunable(size=20_000):
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "run the suite"},
        _assistant([_call("call_1", "terminal", {"command": "./gradlew test"})]),
        _tool("call_1", _envelope("$ ./gradlew test\n" + "compiling\n" * (size // 10) + "error: nope\n", exit_code=1)),
        {"role": "user", "content": "and now?"},
        _assistant([], "Ask again"),
        {"role": "user", "content": "again"},
        _assistant([], "Sure"),
    ]
    return messages


def test_engine_prune_is_request_only_and_expands_byte_identical(engine, monkeypatch):
    monkeypatch.setenv("LCM_PRUNE_MIN_CHARS", "200")
    monkeypatch.setenv("LCM_PRUNE_COLD_MIN_RECLAIM_TOKENS", "1")
    messages = _engine_prunable()
    engine.ingest(messages)
    before = json.dumps(messages, sort_keys=True)

    pruned, count = engine.prune_tool_results_only(messages, current_tokens=10_000, cold_cache=True)

    assert count == 1
    assert pruned is not messages
    assert json.dumps(messages, sort_keys=True) == before  # transcript untouched
    digest = pruned[3]["content"]
    assert digest.startswith(PRUNE_MARKER)
    # Either pointer resolves to the exact bytes the digest replaced: a raw row, or the
    # externalized payload that row names (the body here is over the ingest threshold).
    stored = {row["store_id"]: row for row in engine._store.get_session_messages("test-session")}
    if match := re.search(r"store_id=(\d+)", digest):
        assert stored[int(match.group(1))]["content"] == messages[3]["content"]
    else:
        ref = re.search(r'externalized_ref="([^"]+)"', digest)
        assert ref, digest
        payload = engine._prune_payload(ref.group(1))
        assert payload is not None and payload["content"] == messages[3]["content"]


def test_engine_declines_on_a_warm_cache_without_trigger(engine, monkeypatch):
    monkeypatch.setenv("LCM_PRUNE_MIN_CHARS", "200")
    monkeypatch.setenv("LCM_PRUNE_COLD_MIN_RECLAIM_TOKENS", "1")
    messages = _engine_prunable()
    engine.ingest(messages)
    pruned, count = engine.prune_tool_results_only(messages, current_tokens=1_000, cold_cache=False)
    assert count == 0 and pruned is messages


def test_engine_dry_run_logs_and_changes_nothing(engine, monkeypatch, caplog):
    monkeypatch.setenv("LCM_PRUNE_MIN_CHARS", "200")
    monkeypatch.setenv("LCM_PRUNE_COLD_MIN_RECLAIM_TOKENS", "1")
    monkeypatch.setenv("LCM_PRUNE_DRY_RUN", "1")
    messages = _engine_prunable()
    engine.ingest(messages)
    with caplog.at_level("INFO", logger="hermes_lcm.prune"):
        pruned, count = engine.prune_tool_results_only(messages, current_tokens=10_000, cold_cache=True)
    assert count == 0 and pruned is messages
    assert any("dry-run: pruned=1 freed" in record.getMessage() for record in caplog.records)


def test_engine_fail_open_when_the_store_raises(engine, monkeypatch):
    monkeypatch.setenv("LCM_PRUNE_MIN_CHARS", "200")
    monkeypatch.setenv("LCM_PRUNE_COLD_MIN_RECLAIM_TOKENS", "1")
    messages = _engine_prunable()

    class Exploding:
        def __getattr__(self, name):
            raise RuntimeError("store down")

    engine.__dict__["_store"] = Exploding()
    pruned, count = engine.prune_tool_results_only(messages, current_tokens=10_000, cold_cache=True)
    assert count == 0 and pruned is messages