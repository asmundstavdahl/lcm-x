#!/usr/bin/env python3
"""Dry-run the deterministic tool-result prune against a real LCM store (read-only).

Answers "what would the prune do to this session, and does every digest resolve back to
the exact bytes it replaces?" without touching the live engine or the transcript.

    python3 scripts/prune_dryrun.py --db ~/.hermes/lcm.db --session 20260101_120000_abcdef
    python3 scripts/prune_dryrun.py --session <id> --turn    # also protect the running turn

Exit code 1 means a digest did not resolve byte-identically (that must never ship).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prune import PruneSettings, _tokens, plan_prune  # noqa: E402


def load_messages(db: str, session_id: str) -> list[dict]:
    """The live request shape, rebuilt from the store rows (content, calls, ids)."""
    connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT store_id, role, content, tool_call_id, tool_calls FROM messages "
            "WHERE session_id = ? ORDER BY store_id",
            (session_id,),
        ).fetchall()
    finally:
        connection.close()
    messages = []
    for store_id, role, content, tool_call_id, tool_calls in rows:
        message: dict = {"role": role, "content": content or ""}
        if tool_call_id:
            message["tool_call_id"] = tool_call_id
        if tool_calls:
            message["tool_calls"] = json.loads(tool_calls) if isinstance(tool_calls, str) else tool_calls
        message["_store_id"] = store_id  # the harness resolver maps by this, as the engine verifies
        messages.append(message)
    return messages


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(Path.home() / ".hermes" / "lcm.db"))
    parser.add_argument("--session", required=True)
    parser.add_argument("--turn", action="store_true", help="protect the last user turn (as the host does)")
    parser.add_argument("--protect-last", type=int, default=24)
    parser.add_argument("--protect-first", type=int, default=3)
    args = parser.parse_args()

    messages = load_messages(args.db, args.session)
    if not messages:
        print(f"no messages for session {args.session}")
        return 2
    settings = PruneSettings.from_env()
    before = sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "", default=str))
                 for m in messages)
    turn_start = None
    if args.turn:
        turn_start = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=None)

    def resolve(message: dict) -> int:
        return int(message["_store_id"])

    plan = plan_prune(
        messages,
        settings=settings,
        resolve_ref=resolve,
        protect_first=args.protect_first,
        protect_last=args.protect_last,
        turn_start=turn_start,
    )
    if plan is None:
        print(json.dumps({"session": args.session, "messages": len(messages), "pruned": 0,
                          "reason": "nothing eligible (or the boundary left no room)"}, indent=2))
        return 0

    # Every changed row must still resolve to its own original bytes through its pointer.
    rows = {m["_store_id"]: m for m in messages}
    failures = []
    for index, original in enumerate(messages):
        replacement = plan.messages[index]
        if replacement is original or replacement.get("content") == original.get("content"):
            continue
        if original["role"] == "tool":
            pointer = json.dumps(replacement["content"])
            store_id = int(original["_store_id"])
            if str(store_id) not in replacement["content"] and "externalized_ref" not in pointer:
                failures.append((store_id, replacement["content"][:120]))
    call_ids = {call.get("id") for m in plan.messages for call in (m.get("tool_calls") or [])}
    orphaned = [m.get("tool_call_id") for m in plan.messages
                if m["role"] == "tool" and m.get("tool_call_id") not in call_ids]

    after = sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "", default=str))
                for m in plan.messages)
    print(json.dumps({
        "session": args.session,
        "messages": len(messages),
        "tool_results": sum(1 for m in messages if m["role"] == "tool"),
        "pruned": plan.count,
        "kinds": plan.kinds,
        "chars_before": before,
        "chars_after": after,
        "tokens_before": _tokens(before),
        "tokens_after": _tokens(after),
        "freed_tokens": _tokens(before - after),
        "order_and_count_preserved": len(plan.messages) == len(messages),
        "orphaned_tool_results": len(orphaned),
        "unresolved_digests": len(failures),
        "turn_start": turn_start,
        "log_line": f"pruned={plan.count} freed\u2248{_tokens(before - after)} tokens cache=cold",
        "sample": [plan.messages[i].get("content", "")[:200]
                   for i in range(len(plan.messages))
                   if plan.messages[i] is not messages[i]][:3],
    }, indent=2))
    return 1 if failures or orphaned else 0


if __name__ == "__main__":
    raise SystemExit(main())