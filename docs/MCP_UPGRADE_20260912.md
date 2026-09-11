# ScholarTrace MCP upgrade — 2026-09-12

## Scope and defaults

Default model path is `deepseek_flash`, actual API model `deepseek-flash` (DeepSeek V4.1 Flash). The explicit `deepseek_pro` path uses `deepseek-v4-pro`; GLM/Qwen require explicit configuration and are never automatic fallback routes. Flash output ceiling remains 384000 tokens and context 1000000 tokens. Default local Flash concurrency is 16; this is not the account-wide ceiling. Deployment must replace old `.env` model values; source defaults alone do not override deployment settings.

Set `SCHOLARTRACE_MODEL_PATH=deepseek_flash` and `SCHOLARTRACE_DEEPSEEK_MODEL`, `SCHOLARTRACE_DEEPSEEK_FLASH_MODEL`, `SCHOLARTRACE_LLM_COMPRESSION_MODEL`, `SCHOLARTRACE_STAGE2_MODEL` to `deepseek-flash`. Set both DeepSeek concurrency values to 16. Retain existing credentials privately.

## Public query contract

`query(theme_document, final_limit=20, agent_candidate_limit=150, coarse_pool_limit=None, include_rationale=True, request_id=None)` returns:

- Stable `paper_id` for reads plus DOI/arXiv/OpenAlex/S2/DBLP/OpenReview IDs, canonical URL, and a public PDF URL when known. Missing identifiers remain null; signed or credential-bearing PDF links are not exposed.
- `parsed_queries` and `brief_preserved_for_selection=true`. Search compression receives the complete brief; the selector sees the original authoritative brief and an explicitly subordinate summary. Compression does not replace user constraints.
- Strict boolean selection, valid unique indices/ranks, no refilling rejected papers to meet a quota. Across multiple batches, candidates are merged on the common relevance scale and assigned global ranks. This is a deterministic cross-batch ordering, not proof of globally optimal scientific ranking.
- Compact per-source/per-query and per-batch diagnostics. Partial source/batch failure retains usable results but marks coverage incomplete. `selection_origin=deterministic_fallback` distinguishes local ordering from successful model review.
- Fuzzy title matching cannot merge records whose nonempty DOI or arXiv identifier sets conflict.

`request_id` is an optional nonempty string of at most 200 characters. Reuse the same ID and exactly the same arguments to wait for the same in-flight task or retrieve its completed result. Concurrent calls and client cancellation do not launch duplicate generation. Changed arguments under an existing ID return `invalid_request`. After a process interruption, an unresolved sent request is not implicitly purchased again: response is `interrupted` with retained attempt cost and any checkpointed candidate material, explicitly `selection_completed=false`. Completed results and partial material persist in SQLite `query_requests`. Recovery preserves audit/material; it does not pretend an interrupted selection completed or silently regenerate it. Multi-process callers may receive this unresolved state while another process owns the request; the production MCP is a single process.

## Cost contract

Every MCP tool result, including error results, carries `cost.schema_version=mcp.cost.v1`, `currency=CNY`, `scope=provider_api_only`. Costs are estimates derived from returned token usage and request time, not invoices or wallet deltas. The report includes every observed model attempt, including compression, explicit retries, failed requests, cancellation, and unknown outcomes. No returned usage means unknown cost, not zero. An HTTP/network timeout after sending a model request does not trigger an automatic paid retry or provider switch.

Costs are decimal-string bounds. Cache split missing or a tariff boundary yields an interval. Unknown usage leaves the upper bound null and `complete=false`. Cached query replay costs zero incrementally with `reused_result=true`; `original_cost` holds the original task's accounting and is not charged again. The scope excludes unpriced third-party services; it only claims provider API estimates observed by this process.

Price source: https://api-docs.deepseek.com/zh-cn/quick_start/pricing/ (contract fixed 2026-09-12). CNY per million tokens: Flash off-peak cache-hit/cache-miss/output 0.02/1/4, peak 0.04/2/8; Pro off-peak 0.15/4.5/13.5, peak 0.30/9/27. Peak is Asia/Shanghai weekdays 09:00–12:00 and 14:00–18:00. Per-attempt rounding outward preserves the estimate interval.

## Read contract

`read(paper_id, depth="summary", allow_acquire=False, offset=0, limit_chars=24000)` supports full-text character paging (`1 <= limit_chars <= 64000`). A full-text response contains `fulltext`, `offset`, `returned_chars`, `total_chars`, `next_offset`, `eof`, and `partial`; follow `next_offset` until `eof=true`. It does not duplicate the body inside `fulltext_status`. Character offsets are Unicode Python string offsets, not bytes or PDF page numbers.

Summary/query/status paths read metadata only and do not load parsed text or all sections. `depth=sections` deliberately loads sections. Full-text paging bounds the response size; the current local text loader still reads the cached file to compute character offsets/total length. Acquiring unavailable full text still requires explicit `allow_acquire=true`; access failure is not evidence that a paper lacks a claim.

## Verification and deployment

Offline regression has a network guard: unmocked HTTP transports fail before external requests. Run `.venv/bin/python -m pytest -q --disable-warnings`. The skipped tests retain their existing skip conditions.

Reusable stress CLI:

```sh
.venv/bin/python scripts/stress_scholartrace.py --run-id offline-check --output /tmp/st-offline.json
.venv/bin/python scripts/stress_scholartrace.py --live --allow-paid --url http://127.0.0.1:8001/sse --run-id explicit-acceptance --unique 1 --repeats 4 --concurrency 4 --final-limit 3 --candidates 5 --theme-file /path/to/brief.txt --output /private/path/st-live.json
```

Offline mode uses synthetic provider usage and does not test research quality. Live mode requires explicit `--allow-paid`, reads the access token from process settings without printing it, and reuses each ID for the specified repeats. Report includes p50/p95, success/degraded/failure status counts, cost bounds, duplicate charged-result detection, public identity/rank/limit invariants, candidate titles and rationale. Automated invariants do not establish scientific relevance; the returned candidates must be read.

Deployment is performed by the parent task: install this master checkout into `/home/g203/miniconda3/envs/ScholarTrace`, update authorized model/concurrency environment fields, then restart only `scholartrace-mcp.service`. This task does not restart production or push commits. Private validation data under `data/validation-20260912` remains untracked.
