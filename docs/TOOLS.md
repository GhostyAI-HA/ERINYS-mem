# MCP Tool Surface

The `erinys-memory` MCP server (`erinys_memory.server`) exposes 32 tools, all
prefixed `erinys_`. They fall into three tiers by stability and by what they
depend on:

- **Basic** — the stable core you reach for every session: writing memories,
  retrieving them, and managing sessions. All local, zero LLM calls.
- **Governance** — the trust layer that makes memory *verifiable*: provenance,
  lineage, contradiction detection, time-travel queries, and deletion you can
  prove. Also local and LLM-free.
- **Experimental** — research / higher-abstraction features. **`distill`,
  `dream`, and `collide` call an LLM** (a local Ollama endpoint by default) and
  are **not part of the zero-LLM retrieval path** described in the README. Treat
  their output as generated, not retrieved. `eval` is LLM-free but reports
  heuristic quality metrics and is subject to change.

Tier assignment does not change how you call a tool — it tells you how much to
lean on it. Every tool returns the same `{ok, data, error}` envelope.

For where these guarantees end (verified forgetting scope, CJK, temporal
inference, the LLM-dependent features above), see
[LIMITATIONS.md](./LIMITATIONS.md).

---

## Basic — stable core (17 tools)

Local, zero LLM calls. Retrieval (`search` / `recall` / `context`) runs the
FTS5 + sqlite-vec + RRF pipeline in ~7–10 ms with no model inference.

| Tool | Purpose |
|:--|:--|
| `erinys_save` | Save one structured observation (title, content, type, scope, provenance). |
| `erinys_batch_save` | Bulk-insert observations and auto-link similar ones into edges. |
| `erinys_get` | Fetch a single observation by ID with full, untruncated content. |
| `erinys_search` | RRF hybrid search (FTS5 keyword + vector similarity) — the core retrieval path. |
| `erinys_recall` | Return the most recent active observations for quick context. |
| `erinys_context` | Recent sessions plus recent observations for a given project. |
| `erinys_stats` | Database statistics: counts, per-project breakdown, vector health. |
| `erinys_update` | Update selected fields of an existing observation (provenance preserved). |
| `erinys_link` | Create a typed, weighted edge between two observations. |
| `erinys_traverse` | Walk the graph from a starting observation, optionally filtered by relation. |
| `erinys_reinforce` | Bump access count / last-accessed to slow decay and boost effective strength. |
| `erinys_export` | Export observations as Obsidian-compatible markdown with `[[wikilinks]]`. |
| `erinys_backup` | Create a consistent SQLite backup and return its metadata. |
| `erinys_save_prompt` | Record a user prompt to track intent and goals. |
| `erinys_session_start` | Open a session for a project (optional working directory). |
| `erinys_session_end` | Close a session, optionally attaching a summary. |
| `erinys_session_summary` | Save a comprehensive end-of-session summary as an observation. |

## Governance — the trust layer (11 tools)

Local, zero LLM calls. These make memory auditable and correctable over time:
where a fact came from, what it superseded, what contradicts it, what was true
at a given moment, and proof that a deletion actually happened.

| Tool | Purpose |
|:--|:--|
| `erinys_lineage` | Trace an observation's provenance ancestry (parents / `distilled_from`) into a derivation chain. |
| `erinys_supersede` | Replace an old fact with an updated one, closing the old fact's validity and recording the reason. |
| `erinys_conflict_check` | Detect observations that contradict a given one. |
| `erinys_timeline` | Time-travel query: which facts were valid as of a specific point in time. |
| `erinys_delete` | Delete a single observation, cascading dependent rows via FK rules. |
| `erinys_forget` | Verified forgetting: delete an observation and its derived closure in one transaction, then prove zero residue with a membership test across every in-database substrate. Defaults to `dry_run`. See LIMITATIONS.md for external-substrate caveats. |
| `erinys_backfill` | Plan or apply a bounded, timestamp-aware historical import. Apply requires a server feature flag and an exact reviewed plan digest. |
| `erinys_prune` | Remove decayed observations below a strength threshold. Defaults to `dry_run`. Memories with a credited win are protected. |
| `erinys_use` | Declare which memories a task's decision relied on, before the outcome is known. Being returned by a search is not use. |
| `erinys_outcome` | Record a task's verified outcome (POSITIVE / NEGATIVE / MIXED / UNKNOWN) against its declared uses. One outcome per task; uses close afterwards. |
| `erinys_experience` | Report what each memory has earned: uses, credited wins and losses, a Wilson lower-bound score, and a derived tier (`proven` / `tested` / `disputed` / `untested`). |

### Experience ledger contract

The ledger answers one question: *which memories, once used, led to verified
results?* Retrieval counts say nothing about that, so they are not used.

1. `erinys_use(observation_ids, task_key, usage)` while deciding.
2. `erinys_outcome(task_key, status, verified_by, attributions)` once the result
   has been checked. `attributions` maps observation id to a confidence in 0..1.
3. `erinys_experience(tier="proven")` to read back what has earned trust.

Credit is fail-closed. A memory earns a win or a loss only when it was declared
before the outcome, is explicitly listed in `attributions` with confidence
>= 0.7, and `verified_by` names at least one checker. Anything else is recorded
but earns nothing. Tiers are derived from the ledger on every call and never
stored: `proven` = 3+ credited wins and no losses, `disputed` = 2+ credited
losses outnumbering wins.

Set `ERINYS_EXPERIENCE_BOOST=1` to let credited outcomes move search ranking
(up to +25% for a strong record, down for a losing one) and to attach an
`experience` field to those results. It is off by default, so ranking and
response shape are unchanged unless you opt in. See
[LIMITATIONS.md](./LIMITATIONS.md) for what the ledger does not prove.

### Backfill contract

`erinys_backfill(run_key, items, mode="plan", expected_plan_digest=None,
repair_temporal_projection=False)` accepts 1–100 items through MCP. Every item
must include a timezone-aware source timestamp and stable event key. A run is
limited to one project, source kind, and namespace. `mode="apply"` is rejected
unless `ERINYS_BACKFILL_ENABLED=1` and `expected_plan_digest` matches a fresh
plan. Rollback is intentionally local CLI-only. See
[BACKFILL.md](./BACKFILL.md).

### Activation screening

`erinys_get`, `erinys_search`, `erinys_recall`, and `erinys_context` accept
`intended_use` (`context`, `evidence`, `preference`, or `directive`). Each
returned observation includes an activation verdict. Unsafe untrusted content
may be replaced by `[BLOCKED_BY_ERINYS_SENTRY]`. See
[MEMORY_SAFETY.md](./MEMORY_SAFETY.md).

## Experimental — research / LLM-dependent (4 tools)

| Tool | Purpose |
|:--|:--|
| `erinys_distill` | **LLM-dependent.** Generate a higher-abstraction layer (abstract / meta) from a concrete observation. |
| `erinys_dream` | **LLM-dependent.** Dream Cycle: batch-collide candidate memory pairs to propose new connections. |
| `erinys_collide` | **LLM-dependent.** Manually collide two observations to synthesize an insight. |
| `erinys_eval` | Self-evaluate memory quality with LoCoMo-inspired heuristic metrics (LLM-free, but the scoring is experimental and may change). |

> **`distill` / `dream` / `collide` call an LLM** — a local Ollama endpoint by
> default. They are **not** part of the zero-LLM retrieval pipeline. If you point
> their endpoint off-machine, memory content leaves your machine; ERINYS warns
> when you configure that. See
> [LIMITATIONS.md § LLM-dependent features](./LIMITATIONS.md).

---

**Tier counts:** Basic 17 · Governance 11 · Experimental 4 · **Total 32.**
