# Deterministic tool-result prune (`prune_tool_results_only`)

The host calls `ContextEngine.prune_tool_results_only()` between full compactions
(`agent/turn_preflight.py`, `agent/conversation_compression_checkpoint.py`). LCM-X now
overrides it: no LLM, no summarizer, no new store — a deterministic rewrite of the
**request** that replaces old tool-result bodies with actionable digests.

## Why LCM can do this losslessly

Every raw message is already durable in `lcm.db` (`messages.content`, verbatim) or in the
externalized payload that row names. A digest therefore points at existing bytes:

```
[lcm prune #8183] terminal | exit=0 | 65 lines | 1898 chars | call:git log --oneline -12 |
files=core/Road.kt | recover: lcm_expand(store_id=8183)
```

`lcm_expand(store_id=8183)` returns the original content unchanged (paged only when it does
not fit `max_tokens`); an externally stored body uses
`lcm_expand(externalized_ref="...")` instead. Two guarantees make this safe:

1. **Verified pointer.** The store row is resolved, and its body is compared with the live
   body before a digest is emitted. A row whose stored body differs (an externalization at
   ingest, a rewind, an unmappable replay) is left whole.
2. **Request-only.** The persisted transcript is never written. A declined prune returns the
   input list object, so the request the host sends is byte-identical to what it would have
   sent anyway.

## What it prunes (deterministic, in this order)

| Pass | Target | Note |
| --- | --- | --- |
| 1 | byte-identical duplicates | newest copy stays whole; older ones back-reference it (tail-agnostic, lossless) |
| 2 | old tool results over `min_chars` | the dense digest above |
| 3 | runs of small same-tool results (≥3) | one folded head + per-row stubs, each with its own pointer |
| 4 | old `write_file`/`patch` argument payloads | payload keys removed, `_lcm_pruned` note names path, size and pointer |

Nothing at or after the protected tail, nothing in the running turn (`turn_start`), and no
tool_call/tool_result pair is separated: rows keep their ids, their order and their count.

## Cache gates

- `cold_cache=True` (the provider cache certainly expired): prune when the reclaim clears
  `cold_min_reclaim_tokens`.
- warm: prune only when the request is above `warm_trigger_ratio × threshold_tokens`, the
  reclaim clears `warm_min_reclaim_tokens`, and the regrowth (rearm) gate has passed.
  `LCM_PRUNE_WARM=off` makes the prune cold-only.

A commit logs the contract line:

```
lcm prune: pruned=278 freed≈107848 tokens cache=cold kinds=args=56,batch=4,digest=203,dup=4,fold=11
```

## Settings (`LCM_PRUNE_*`, read by the prune itself)

| Key | Default | Meaning |
| --- | --- | --- |
| `LCM_PRUNE_ENABLED` | `true` | master switch |
| `LCM_PRUNE_MIN_CHARS` | `500` | below this a single result is never digested |
| `LCM_PRUNE_PROTECT_LAST` / `_FIRST` | engine tail / head | rows kept raw at each end |
| `LCM_PRUNE_COLD_MIN_RECLAIM_TOKENS` | `4096` | minimum reclaim on a cold cache |
| `LCM_PRUNE_WARM` | `true` | allow warm commits (`off` = cold only) |
| `LCM_PRUNE_WARM_MIN_RECLAIM_TOKENS` | `12000` | minimum reclaim on a warm cache |
| `LCM_PRUNE_WARM_TRIGGER_RATIO` | `0.40` | of `threshold_tokens` |
| `LCM_PRUNE_ARGS` / `_ARGS_MIN_CHARS` | `true` / `300` | argument-payload pass |
| `LCM_PRUNE_DRY_RUN` | `false` | compute and log the plan, change nothing |

## Measuring a real session

```sh
python3 scripts/prune_dryrun.py --session <session_id>            # read-only, real store
python3 scripts/prune_dryrun.py --session <session_id> --turn     # protect the running turn
```

The tool prints headers, kinds, chars/tokens before and after, and fails (exit 1) if any
digest does not resolve to its own original bytes or a tool result loses its call.