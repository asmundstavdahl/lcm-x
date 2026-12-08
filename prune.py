"""Deterministic, request-only tool-result prune for LCM-X (no LLM, one store).

The host calls ``prune_tool_results_only()`` between full compactions (turn preflight
and the checkpoint gate, ``agent/turn_preflight.py`` / ``agent/conversation_compression_checkpoint.py``).
The contract is ``(messages, n_pruned)`` and the returned list is REQUEST-ONLY: the
persisted transcript is never touched, so a prune can be declined at any point and the
next request is byte-identical to what the host would have sent.

Why LCM can shrink a result at all: every raw message is already in the LCM store
(``messages.content``, verbatim). A digest therefore needs no second store and no side
file -- it names the existing row and ``lcm_expand(store_id=<id>)`` returns the original
bytes, cross-session included. A row whose store id cannot be resolved *and verified*
(``stored content == live content``) is left whole: the reference is the whole point, and
an unverifiable one would be a loss.

Selection is deterministic (no clock, no randomness, no sampling): duplicate results,
old results, small same-tool runs, and stale content-bearing ``write_file``/``patch``
argument payloads. The digest is actionable: tool, exit code, line count, size, first
error line, changed files, head line, and the recovery pointer.

Cache policy: an expired provider cache (``cold_cache``) has nothing left to break, so
it is pruned whenever the reclaim clears ``cold_min_reclaim_tokens``. A warm commit
rewrites the cached prefix, so it must clear the larger ``warm_min_reclaim_tokens`` and
a rearm gate (the next warm prune waits for the context to regrow by what this one
freed); ``LCM_PRUNE_WARM=off`` restricts the prune to cold caches only.

Fail-open everywhere: any error returns the input list and 0.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# Written as the first token of every digest this module produces; also the idempotency
# marker (a second pass never re-digests its own output).
PRUNE_MARKER = "[lcm prune"
_DUP_HEAD = "[lcm prune dup"
_FOLDED_HEAD = "[lcm prune] folded into"
# Rows the engine already externalized are tiny on purpose; never treat them as payloads.
_EXTERNALIZED_HEADS = ("[Externalized tool output", "[Externalized payload", "[GC'd externalized",
                       "[image evicted")

_CONTENT_ARG_KEYS = ("content", "new_string", "file_content", "text")
_MORE_ARG_KEYS = ("old_string", "file_text", "new_str", "old_str", "new_source", "diff", "patch", "edits")
_PATH_ARG_KEYS = ("path", "file_path", "file", "filename", "target_file")
_TOOL_NAME_ARG_KEYS = ("command", "goal", "query", "pattern", "url", "path", "file_path")

# An error LINE, not prose that happens to contain "fail". Three shapes count: pytest's
# "E   AssertionError: ..." block, a marker word that OPENS the line (after a log-style
# prefix of digits/punctuation only -- never letters, so a sentence cannot qualify), and a
# compiler's "src/a.kt:12:5: error: ...". A GitHub issue body that mentions failure is prose,
# and prose in a digest is worse than nothing: it costs tokens and points at the wrong thing.
_ERROR_LINE_START = re.compile(
    r"(?i)^\s*(?:[\d:./\-TZ\[\]]{0,24}\s*)?(?:E\s{2,}|error\b|failed\b|failure\b|fatal\b|panic\b|"
    r"traceback\b|exception\b|assertionerror\b|denied\b|refused\b)")
_ERROR_WITH_LOCATION = re.compile(
    r"(?i)^\s*[\w./\\-]{1,120}:\d+(?::\d+)?:?\s+(?:error|fatal|warning)\b")


def _is_error_line(line: str) -> bool:
    return bool(_ERROR_LINE_START.match(line) or _ERROR_WITH_LOCATION.match(line))
_NUMBER_TEMPLATE = re.compile(r"0x[0-9a-f]+|[0-9a-f]{8,}|\d+")
_DIFF_HEADERS = (
    re.compile(r"^diff --git a/(\S+) "),
    re.compile(r"^\+\+\+ b/(\S+)"),
    re.compile(r"^--- a/(\S+)"),
    re.compile(r"^\s*(?:\?\?|M|A|D|MM|AM|RM)\s+(\S+)$"),
)

TOKENS_PER_CHAR = 0.25  # chars/4, the contract's own estimate


def _tokens(chars: int) -> int:
    return int(chars * TOKENS_PER_CHAR)


@dataclass(frozen=True)
class PruneSettings:
    """Knobs, all overridable through ``LCM_PRUNE_*`` environment variables."""

    enabled: bool = True
    min_chars: int = 500            # a tool result below this is never digested alone
    dup_min_chars: int = 80         # a duplicate below this is not worth a back-reference
    batch_min: int = 3              # same-tool small results needed to fold a run
    batch_member_min_chars: int = 150
    digest_max_chars: int = 260
    protect_last: int = 0           # 0 -> the engine's protect_last_n
    protect_first: int = 0          # 0 -> the engine's protect_first_n
    cold_min_reclaim_tokens: int = 4_096
    warm_enabled: bool = True
    warm_min_reclaim_tokens: int = 12_000
    warm_trigger_ratio: float = 0.40   # of threshold_tokens; below this, no warm prune
    args_enabled: bool = True
    args_min_chars: int = 300
    dry_run: bool = False

    @classmethod
    def from_env(cls, env: Optional[dict[str, str]] = None) -> "PruneSettings":
        e = os.environ if env is None else env

        def _int(name: str, default: int) -> int:
            raw = e.get(name)
            if raw is None or not str(raw).strip():
                return default
            try:
                return int(str(raw).strip())
            except ValueError:
                return default

        def _bool(name: str, default: bool) -> bool:
            raw = e.get(name)
            if raw is None or not str(raw).strip():
                return default
            return str(raw).strip().lower() not in ("0", "off", "false", "no")

        def _float(name: str, default: float) -> float:
            raw = e.get(name)
            if raw is None or not str(raw).strip():
                return default
            try:
                return float(str(raw).strip())
            except ValueError:
                return default

        return cls(
            enabled=_bool("LCM_PRUNE_ENABLED", True),
            min_chars=_int("LCM_PRUNE_MIN_CHARS", cls.min_chars),
            dup_min_chars=_int("LCM_PRUNE_DUP_MIN_CHARS", cls.dup_min_chars),
            batch_min=_int("LCM_PRUNE_BATCH_MIN", cls.batch_min),
            digest_max_chars=_int("LCM_PRUNE_DIGEST_MAX_CHARS", cls.digest_max_chars),
            protect_last=_int("LCM_PRUNE_PROTECT_LAST", cls.protect_last),
            protect_first=_int("LCM_PRUNE_PROTECT_FIRST", cls.protect_first),
            cold_min_reclaim_tokens=_int("LCM_PRUNE_COLD_MIN_RECLAIM_TOKENS", cls.cold_min_reclaim_tokens),
            warm_enabled=_bool("LCM_PRUNE_WARM", cls.warm_enabled),
            warm_min_reclaim_tokens=_int("LCM_PRUNE_WARM_MIN_RECLAIM_TOKENS", cls.warm_min_reclaim_tokens),
            warm_trigger_ratio=_float("LCM_PRUNE_WARM_TRIGGER_RATIO", cls.warm_trigger_ratio),
            args_enabled=_bool("LCM_PRUNE_ARGS", cls.args_enabled),
            args_min_chars=_int("LCM_PRUNE_ARGS_MIN_CHARS", cls.args_min_chars),
            dry_run=_bool("LCM_PRUNE_DRY_RUN", False),
        )


# -- references --------------------------------------------------------------

@dataclass(frozen=True)
class Ref:
    """A pointer into the one LCM store: a raw row, or an externalized payload of one."""

    kind: str           # "store" | "externalized"
    value: str

    def __post_init__(self) -> None:
        if self.kind not in ("store", "externalized"):
            raise ValueError(f"unknown ref kind: {self.kind}")

    @property
    def label(self) -> str:
        if self.kind == "store":
            return f"#{self.value}"
        return f"ext:{self.value}"

    @property
    def pointer(self) -> str:
        if self.kind == "store":
            return f"lcm_expand(store_id={self.value})"
        return f'lcm_expand(externalized_ref="{self.value}")'


def _as_ref(value: Any) -> Optional["Ref"]:
    """Coerce a resolver answer (a Ref, or a bare store id) to a Ref."""
    if isinstance(value, Ref):
        return value
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return Ref("store", str(value))
    return None


# -- content inspection ------------------------------------------------------

def _compact(value: Any, limit: int) -> str:
    """One line, whitespace folded, cut to *limit* characters."""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _envelope(content: str) -> tuple[str, Optional[int]]:
    """The visible text of a tool result and its exit code, unwrapping a JSON envelope.

    ``terminal`` results arrive as ``{"output": "...", "exit_code": N}``: counting lines on
    the envelope would report one line for a 2,000-line output (#137105 in the host's own
    prune makes the same point).
    """
    if content[:1] != "{":
        return content, None
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError):
        return content, None
    if not isinstance(parsed, dict):
        return content, None
    parts = [parsed[key] for key in ("output", "stdout", "result", "text", "content") if isinstance(parsed.get(key), str)]
    text = "\n".join(parts) if parts else content
    exit_code = parsed.get("exit_code")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        exit_code = None
    return text, exit_code


def _line_count(text: str) -> int:
    if not text:
        return 0
    # A trailing newline ends the last line, it does not start another one.
    return min(text.count("\n") + (0 if text.endswith("\n") else 1), 1_000_000)


def _error_bits(text: str) -> tuple[int, str]:
    """Distinct error-looking lines (first occurrence, with a repeat count) and the first one.

    Template-folded, so a log repeating one error 300 times still shows every other failure.
    """
    seen: dict[str, list[Any]] = {}
    for line in text[:200_000].splitlines():
        if not _is_error_line(line):
            continue
        template = " ".join(_NUMBER_TEMPLATE.sub("#", line.lower()).split())
        slot = seen.get(template)
        if slot is None:
            seen[template] = [line.strip(), 1]
        else:
            slot[1] += 1
    if not seen:
        return 0, ""
    first = next(iter(seen.values()))
    label = first[0] if first[1] == 1 else f"{first[0]} (x{first[1]})"
    return len(seen), label


def _changed_files(text: str, args: Optional[dict]) -> list[str]:
    """Paths this call touched: the argument path, plus git/diff headers found in the output."""
    found: list[str] = []
    if isinstance(args, dict):
        for key in _PATH_ARG_KEYS:
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                found.append(value.strip())
                break
    for line in text[:40_000].splitlines()[:400]:
        for pattern in _DIFF_HEADERS:
            match = pattern.match(line)
            if match:
                found.append(match.group(1).strip())
                break
    unique: list[str] = []
    for path in found:
        if path and path not in unique:
            unique.append(path)
    return unique


def _call_summary(args: Optional[dict]) -> str:
    """The call itself, so the digest says what produced the (now missing) output."""
    if not isinstance(args, dict):
        return ""
    for key in _TOOL_NAME_ARG_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return _compact(value, 90)
    return ""


def _head_line(text: str) -> str:
    for line in text.splitlines()[:20]:
        if line.strip():
            return _compact(line, 90)
    return ""


def _payload_chars(args: Any) -> int:
    if not isinstance(args, dict):
        return 0
    total = 0
    for key in _CONTENT_ARG_KEYS + _MORE_ARG_KEYS:
        value = args.get(key)
        if isinstance(value, str):
            total += len(value)
        elif key == "edits" and isinstance(value, list):
            total += len(json.dumps(value, ensure_ascii=False, default=str))
    return total


def _tool_call_args(tool_calls: Any) -> list[dict]:
    return [call for call in (tool_calls or []) if isinstance(call, dict)]


def _arguments_dict(call: dict) -> Optional[dict]:
    fn = call.get("function") if isinstance(call, dict) else None
    raw = fn.get("arguments") if isinstance(fn, dict) else None
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


# -- digests -----------------------------------------------------------------

def tool_digest(
    *, ref: "Ref", tool_name: str, content: str, args: Optional[dict], settings: PruneSettings,
) -> str:
    """Actionable one-line digest of a tool result, with the recovery pointer last.

    The size cap drops whole optional fields in reverse priority (the call first, then the
    changed files, then the first error line) instead of cutting mid-field, so a capped
    digest still answers "what ran, did it fail, how much is missing, how do I get it".
    """
    text, exit_code = _envelope(content)
    required = [f"{PRUNE_MARKER} {ref.label}]", tool_name or "tool"]
    if exit_code is not None:
        required.append(f"exit={exit_code}")
    lines = _line_count(text)
    if lines:
        required.append(f"{lines} lines")
    required.append(f"{len(content)} chars")
    optional: list[str] = []
    errors, first_error = _error_bits(text)
    if errors:
        optional.append(f'err={errors}:"{_compact(first_error, 70)}"')
    files = _changed_files(text, args)
    if files:
        shown = ",".join(files[:3])
        optional.append(f"files={shown}" + (f" (+{len(files) - 3})" if len(files) > 3 else ""))
    call = _call_summary(args)
    if call:
        optional.append(f"call:{call}")
    elif (head := _head_line(text)):
        optional.append(f"head:{head}")
    # Priority: error line, changed files, then the call/head context.
    while True:
        digest = " | ".join(required + optional) + f" | recover: {ref.pointer}"
        if len(digest) <= settings.digest_max_chars or not optional:
            return digest
        optional.pop()
    return digest  # pragma: no cover -- the loop always returns


def dup_digest(*, ref: "Ref", kept_ref: "Ref", chars: int) -> str:
    """A byte-identical repeat: the newest copy still carries the content, older ones point at it."""
    return f"{_DUP_HEAD} {ref.label}] identical to {kept_ref.label} ({chars}c) | recover:{ref.pointer}"


def batch_digest(*, ref: "Ref", tool_name: str, count: int, chars: int) -> str:
    return (f"{PRUNE_MARKER} {ref.label}] {count}x {tool_name or 'tool'} results folded ({chars}c) "
            f"| recover:{ref.pointer}")


def folded_stub(*, ref: "Ref", head_ref: "Ref") -> str:
    return f"{_FOLDED_HEAD} {head_ref.label} | recover:{ref.pointer}"


# -- the planner -------------------------------------------------------------

@dataclass
class PrunePlan:
    messages: list[dict[str, Any]]
    count: int
    freed_chars: int
    kinds: dict[str, int]

    @property
    def freed_tokens(self) -> int:
        return _tokens(self.freed_chars)


def _is_tool(message: Any) -> bool:
    return isinstance(message, dict) and message.get("role") == "tool"


def _content_of(message: dict) -> str:
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _already_digested(content: str) -> bool:
    head = content.lstrip()
    return head.startswith(PRUNE_MARKER) or head.startswith(_EXTERNALIZED_HEADS)


def plan_prune(
    messages: list[dict[str, Any]],
    *,
    settings: PruneSettings,
    resolve_ref: Callable[[dict[str, Any]], Any],
    protect_first: int,
    protect_last: int,
    turn_start: Optional[int] = None,
) -> Optional[PrunePlan]:
    """Build the pruned list; ``None`` means "decline" (not a failure: the caller returns the input).

    ``resolve_ref`` maps a live message to a verified :class:`Ref` (a bare store id is accepted)
    or ``None`` when the row cannot be mapped or the stored body does not match -- either way
    that row stays whole.
    """
    n = len(messages)
    if n == 0:
        return None

    stop = n
    if turn_start is not None:
        if not (isinstance(turn_start, int) and 0 <= turn_start < n):
            return None
        row = messages[turn_start]
        if not isinstance(row, dict) or row.get("role") != "user":
            return None  # the running turn cannot be located: fail closed, never guess a boundary
        stop = turn_start

    protect_last = max(1, int(protect_last))
    boundary = min(stop, n - protect_last)
    # Never let the protected tail start inside one step's parallel results.
    while boundary > protect_first and _is_tool(messages[boundary]):
        boundary -= 1
    if boundary <= protect_first:
        return None

    # The call behind each result, for digests (read from the whole list, incl. the tail).
    calls: dict[str, tuple[str, Optional[dict]]] = {}
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in _tool_call_args(message.get("tool_calls")):
            call_id = call.get("id")
            fn = call.get("function") if isinstance(call, dict) else None
            name = (fn or {}).get("name") if isinstance(fn, dict) else ""
            if isinstance(call_id, str) and call_id:
                calls[call_id] = (str(name or ""), _arguments_dict(call))

    # index -> (replacement row, freed chars). A change that frees nothing is never recorded.
    changes: dict[int, tuple[dict[str, Any], int]] = {}
    kinds: dict[str, int] = {}
    refs: dict[int, Optional[Ref]] = {}

    def ref_of(message: dict[str, Any]) -> Optional[Ref]:
        key = id(message)
        if key not in refs:
            refs[key] = _as_ref(resolve_ref(message))
        return refs[key]

    def name_of(message: dict[str, Any]) -> str:
        return calls.get(str(message.get("tool_call_id") or ""), ("", None))[0]

    def note(kind: str, index: int, replacement: str) -> None:
        original = messages[index]
        content = _content_of(original)
        freed = len(content) - len(replacement)
        if isinstance(original.get("api_content"), str):
            freed += len(original["api_content"]) - len(replacement)
        if freed <= 0:
            return
        new_row = {**original, "content": replacement}
        if isinstance(new_row.get("api_content"), str):
            new_row["api_content"] = replacement
        changes[index] = (new_row, freed)
        kinds[kind] = kinds.get(kind, 0) + 1

    # Pass 1 - duplicates (lossless, tail-agnostic): the newest copy stays whole.
    newest: dict[str, int] = {}
    dup_of: dict[int, int] = {}
    for index in range(n - 1, -1, -1):
        message = messages[index]
        if not _is_tool(message):
            continue
        content = _content_of(message)
        if len(content) < settings.dup_min_chars or _already_digested(content):
            continue
        if content in newest:
            dup_of[index] = newest[content]
        else:
            newest[content] = index

    # Pass 2 - old results, a dense digest each.
    for index in range(protect_first, boundary):
        message = messages[index]
        if not _is_tool(message) or index in dup_of:
            continue
        content = _content_of(message)
        if len(content) < settings.min_chars or _already_digested(content):
            continue
        ref = ref_of(message)
        if ref is None:
            continue
        _name, args = calls.get(str(message.get("tool_call_id") or ""), ("", None))
        digest = tool_digest(ref=ref, tool_name=name_of(message), content=content, args=args, settings=settings)
        if len(digest) + 40 >= len(content):
            continue  # not profitable: a digest that barely shrinks is a cache break for nothing
        note("digest", index, digest)

    # Pass 3 - duplicates become back-references to the kept copy's original.
    for index, kept_index in sorted(dup_of.items()):
        content = _content_of(messages[index])
        ref = ref_of(messages[index])
        kept_ref = ref_of(messages[kept_index])
        if ref is None or kept_ref is None:
            continue
        note("dup", index, dup_digest(ref=ref, kept_ref=kept_ref, chars=len(content)))

    # Pass 4 - runs of small same-tool results fold into the run's head. A run is consecutive
    # in the RESULT sequence (the assistant step between two rounds does not break it).
    sequence = [i for i in range(protect_first, boundary) if _is_tool(messages[i])]
    position = 0
    while position < len(sequence):
        head = sequence[position]
        if (head in changes or head in dup_of
                or len(_content_of(messages[head])) < settings.batch_member_min_chars):
            position += 1
            continue
        name = name_of(messages[head])
        run = [head]
        probe = position + 1
        while probe < len(sequence):
            member = sequence[probe]
            if (member in changes or member in dup_of or name_of(messages[member]) != name
                    or len(_content_of(messages[member])) < settings.batch_member_min_chars):
                break
            run.append(member)
            probe += 1
        total = sum(len(_content_of(messages[i])) for i in run)
        if len(run) >= settings.batch_min and total >= 600:
            head_ref = ref_of(messages[head])
            if head_ref is not None:
                note("batch", head, batch_digest(ref=head_ref, tool_name=name, count=len(run), chars=total))
                for member in run[1:]:
                    member_ref = ref_of(messages[member])
                    if member_ref is None:
                        continue
                    note("fold", member, folded_stub(ref=member_ref, head_ref=head_ref))
        position = max(probe, position + 1)

    # Pass 5 - stale content-bearing write_file/patch payloads on old assistant rows.
    if settings.args_enabled:
        for index in range(protect_first, boundary):
            message = messages[index]
            if not isinstance(message, dict) or message.get("role") != "assistant" or index in changes:
                continue
            tool_calls = _tool_call_args(message.get("tool_calls"))
            if not tool_calls:
                continue
            trimmed, freed = _trim_call_payloads(tool_calls, settings, ref=ref_of(message))
            if not trimmed or freed <= 0:
                continue
            changes[index] = ({**message, "tool_calls": trimmed}, freed)
            kinds["args"] = kinds.get("args", 0) + 1

    if not changes:
        return None
    out = list(messages)
    freed_chars = 0
    for index, (replacement, freed) in changes.items():
        out[index] = replacement
        freed_chars += freed
    return PrunePlan(messages=out, count=len(changes), freed_chars=freed_chars, kinds=kinds)


def _trim_call_payloads(
    tool_calls: list[dict], settings: PruneSettings, *, ref: Optional["Ref"],
) -> tuple[list[dict], int]:
    """Remove content-bearing argument payloads from old calls, keeping ids/names intact.

    The payload key is REMOVED rather than replaced by a stub: a model that imitates a past
    call from its context then sends a write without a payload (refused) instead of writing a
    stub over the file. The note names the path, the size and the LCM row holding the original.
    Returns the new tool_calls and the exact characters freed by re-serialization.
    """
    if ref is None:
        return [], 0
    out: list[dict] = []
    freed = 0
    for call in tool_calls:
        args = _arguments_dict(call)
        if args is None or _payload_chars(args) < settings.args_min_chars:
            out.append(call)
            continue
        slim = dict(args)
        path = next((str(args[k]) for k in _PATH_ARG_KEYS if isinstance(args.get(k), str) and args.get(k)), "")
        taken = 0
        for key in _CONTENT_ARG_KEYS + _MORE_ARG_KEYS:
            value = slim.pop(key, None)
            if isinstance(value, str) and len(value) >= 80:
                taken += len(value)
            elif key == "edits" and isinstance(value, list):
                taken += len(json.dumps(value, ensure_ascii=False, default=str))
            elif value is not None:
                slim[key] = value
        if taken <= 0:
            out.append(call)
            continue
        slim["_lcm_pruned"] = {"chars": taken, "path": path, "original": ref.pointer}
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        new_call = {**call, "function": {**fn, "arguments": json.dumps(slim, ensure_ascii=False, sort_keys=True)}}
        before = fn.get("arguments")
        before_len = len(before) if isinstance(before, str) else len(json.dumps(before, ensure_ascii=False, default=str))
        freed += before_len - len(new_call["function"]["arguments"])
        out.append(new_call)
    if freed <= 0:
        return [], 0
    return out, freed

# -- engine adapter ----------------------------------------------------------

def _canonical_calls(tool_calls: Any) -> str:
    """Stable text for comparing a live row's calls with a stored row's calls."""
    value = tool_calls
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return value
    try:
        return json.dumps(value or [], ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


class DeterministicPruneMixin:
    """LCM-X host hook: the deterministic tool-result prune, request-only.

    One engine, one store: the digest points at the row already in ``lcm.db``
    (``lcm_expand(store_id=...)``), so no side store, no second search path, and no
    transcript write. Every digest this produces is verified against the stored body
    before it is emitted -- a row whose stored content differs from the live content is
    left whole, because pointing at the wrong bytes would be a loss, not a save.
    """

    # The host's built-in gate asks whether an engine prunes against its own session row.
    # LCM never needs that: its originals live in its own store and are unrelated to it.
    prune_needs_session_store = False

    def _prune_settings(self) -> PruneSettings:
        return PruneSettings.from_env()

    def _prune_warm_trigger(self, settings: PruneSettings) -> int:
        threshold = int(getattr(self, "threshold_tokens", 0) or 0)
        if threshold <= 0:
            return 2 ** 62
        return int(threshold * settings.warm_trigger_ratio)

    def would_proactively_prune(self, current_tokens: Optional[int] = None) -> bool:
        """Whether the state-free preconditions of a warm prune hold (the host's gate insight).

        A cold cache needs no trigger, so this answers for the warm path only and never
        claims a commit: the tail, the reclaim gate and the mapping still decide.
        """
        settings = self._prune_settings()
        if not settings.enabled or not settings.warm_enabled:
            return False
        if current_tokens is None:
            return False
        return current_tokens >= max(self._prune_warm_trigger(settings),
                                     int(getattr(self, "_prune_rearm_tokens", 0) or 0))

    def prune_tool_results_only(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        *,
        cold_cache: bool = False,
        turn_start: Optional[int] = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Deterministically digest old tool results; request-only, fail-open, no LLM.

        Returns ``(messages, 0)`` with the INPUT object whenever nothing is committed --
        no setting, cold of an unknown window, above the tail, unmappable row, below the
        reclaim gate, or any error at all -- so a declined prune leaves the request
        byte-identical. Logs the contract line ``pruned=N freed=T tokens cache=warm|cold``
        on a commit, and the same line prefixed ``dry-run`` when ``LCM_PRUNE_DRY_RUN`` is on.
        """
        try:
            return self._prune_run(messages, current_tokens, bool(cold_cache), turn_start)
        except Exception:  # health: allow BLE001 -- fail-open is the contract
            logger.debug("LCM prune failed; the request is left unchanged", exc_info=True)
            return messages, 0

    def _prune_run(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int],
        cold_cache: bool,
        turn_start: Optional[int],
    ) -> tuple[list[dict[str, Any]], int]:
        settings = self._prune_settings()
        if not settings.enabled or not isinstance(messages, list) or not messages:
            return messages, 0
        if not cold_cache:
            # A warm commit rewrites the cached prefix: it must pay for itself and wait out
            # the rearm gate. ``LCM_PRUNE_WARM=off`` leaves the prune cold-only.
            if not settings.warm_enabled:
                return messages, 0
            if (current_tokens or 0) < self._prune_warm_trigger(settings):
                return messages, 0
            if (current_tokens or 0) < int(getattr(self, "_prune_rearm_tokens", 0) or 0):
                return messages, 0

        protect_last = settings.protect_last or max(4, int(getattr(self, "protect_last_n", 6) or 6))
        protect_first = settings.protect_first or max(0, int(getattr(self, "protect_first_n", 3) or 3))
        memo: dict[int, Optional[Ref]] = {}
        plan = plan_prune(
            messages,
            settings=settings,
            resolve_ref=lambda message: self._prune_ref(message, memo),
            protect_first=protect_first,
            protect_last=protect_last,
            turn_start=turn_start,
        )
        if plan is None or plan.count <= 0:
            return messages, 0
        min_reclaim = settings.cold_min_reclaim_tokens if cold_cache else settings.warm_min_reclaim_tokens
        cache_word = "cold" if cold_cache else "warm"
        if plan.freed_tokens < min_reclaim:
            logger.debug(
                "lcm prune declined: would pruned=%d freed=%d tokens < %d (%s)",
                plan.count, plan.freed_tokens, min_reclaim, cache_word,
            )
            return messages, 0
        summary = ",".join(f"{kind}={count}" for kind, count in sorted(plan.kinds.items()))
        if settings.dry_run:
            logger.info(
                "lcm prune dry-run: pruned=%d freed\u2248%d tokens cache=%s kinds=%s",
                plan.count, plan.freed_tokens, cache_word, summary,
            )
            return messages, 0
        logger.info(
            "lcm prune: pruned=%d freed\u2248%d tokens cache=%s kinds=%s",
            plan.count, plan.freed_tokens, cache_word, summary,
        )
        if cold_cache:
            # Nothing was broken: keep the warm runway as it is and let the reclaim count
            # toward the next warm gate (the host's own cold-credit shape).
            self._prune_cold_credit = int(getattr(self, "_prune_cold_credit", 0) or 0) + plan.freed_tokens
        else:
            before = int(current_tokens or 0)
            after = max(0, before - plan.freed_tokens)
            self._prune_rearm_tokens = after + max(plan.freed_tokens, settings.warm_min_reclaim_tokens)
            self._prune_cold_credit = 0
        return plan.messages, plan.count

    # -- store reference -----------------------------------------------------

    def _prune_ref(self, message: Any, memo: dict[int, Optional[Ref]]) -> Optional[Ref]:
        """The verified reference of a live row, or ``None`` (then the row is never rewritten).

        Verification is the losslessness proof: the returned reference must resolve to the
        live body byte for byte, so ``lcm_expand`` returns exactly the bytes the digest
        replaced. A row stored verbatim points at its ``store_id``; a row whose body was
        externalized at ingest points at that payload, and the payload body is compared with
        the live one before the pointer is emitted. Duplicate tool_call ids (a replay after a
        restart) and rewound rows are disambiguated by that equality, newest row first.
        """
        if not isinstance(message, dict):
            return None
        cache_key = id(message)
        if cache_key in memo:
            return memo[cache_key]
        memo[cache_key] = None  # cycle guard
        role = message.get("role")
        content = message.get("content")
        stamped = message.get("store_id")
        if isinstance(stamped, int) and stamped > 0:
            ref = Ref("store", str(stamped))
            memo[cache_key] = ref
            return ref
        if not isinstance(content, str) or not content:
            return None
        store = getattr(self, "_store", None)
        session_id = str(getattr(self, "_session_id", "") or "")
        if store is None or not session_id:
            return None
        conversation_id = str(getattr(self, "_conversation_id", "") or session_id)
        resolved: Optional[Ref] = None
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            name = str(message.get("tool_name") or message.get("name") or "")
            finder = getattr(store, "find_session_tool_rows", None)
            rows = []
            if callable(finder) and call_id:
                rows = finder(session_id, call_id, conversation_id=conversation_id, tool_name=name) or []
            if not rows:
                by_content = getattr(store, "find_session_rows_by_content", None)
                if callable(by_content):
                    rows = by_content(session_id, "tool", content, 2 ** 62, 8) or []
            for row in reversed(rows):
                if call_id and str(row.get("tool_call_id") or "") not in ("", call_id):
                    continue
                resolved = self._verified_ref(row, content)
                if resolved is not None:
                    break
        elif role == "assistant":
            by_content = getattr(store, "find_session_rows_by_content", None)
            if callable(by_content):
                wants = _canonical_calls(message.get("tool_calls"))
                for row in by_content(session_id, "assistant", content, 2 ** 62, 8) or []:
                    if _canonical_calls(row.get("tool_calls")) == wants:
                        resolved = self._verified_ref(row, content)
                        break
        memo[cache_key] = resolved
        return resolved

    def _verified_ref(self, row: dict[str, Any], live_content: str) -> Optional[Ref]:
        """The row's own reference when it resolves to ``live_content``, else ``None``.

        A row stored verbatim needs nothing beyond equality. An externalized row stores a
        placeholder instead, so the payload itself is read and compared -- the pointer is only
        emitted when the payload carries exactly the bytes being replaced.
        """
        stored = row.get("content")
        store_id = int(row.get("store_id") or 0)
        if not store_id:
            return None
        if isinstance(stored, str) and stored == live_content:
            return Ref("store", str(store_id))
        if not isinstance(stored, str) or not stored.lstrip().startswith(_EXTERNALIZED_HEADS):
            return None
        ref_name = self._prune_externalized_ref_of(stored)
        payload = self._prune_payload(ref_name) if ref_name else None
        if not isinstance(payload, dict) or payload.get("content") != live_content:
            return None
        return Ref("externalized", ref_name)

    def _prune_externalized_ref_of(self, stored: str) -> str:
        from .externalize import extract_externalized_ref

        return extract_externalized_ref(stored) or ""

    def _prune_payload(self, ref_name: str) -> Optional[dict[str, Any]]:
        from .externalize import load_externalized_payload

        cache = self.__dict__.setdefault("_prune_payload_cache", {})
        if ref_name not in cache:
            try:
                cache[ref_name] = load_externalized_payload(
                    ref_name, config=self._config, hermes_home=getattr(self, "_hermes_home", "") or "",
                )
            except Exception:  # health: allow BLE001 -- an unreadable payload is simply unmappable
                cache[ref_name] = None
        return cache[ref_name]
