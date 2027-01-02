# ERINYS Memory — Changelog

## [Unreleased]

## [0.9.0] — 2027-01-02

- Enforce server-side operation capabilities across MCP tools. Set `ERINYS_CAPABILITIES` to a comma-separated subset of `read,write,delete,export,traverse,backfill,global_read,global_write`. Unset allows all operations and an empty value grants none. Global records additionally require the corresponding global permission.
- Tool arguments can narrow the projects and scopes allowed by the server. Operations that require the entire database (including backup and traversal) are denied under restricted projects or scopes.
- Keep same-session name corrections distinct from similar names and ignore ambiguous replacements. Use one SQLite driver for receipt queries and vector loading.

## [0.8.0] — 2026-12-29

- Extract user-authored text from Codex and Claude conversation records with `erinys_memory.conversation.extract_turn`. The caller supplies each event. No transcript scanning or automatic writes.
- Distinguish one-off Japanese replies from standing instructions and validate named time zones.
- Limit conflict checks to current, accepted observations in the same project and scope. Preserve receipt metadata during conflict tagging.
- In evidence searches, prefer supported same-session corrections for Japanese names and draft length in `ha-memory-receipt-v1` records. Label legacy mixed-source decisions without rewriting history.

Install with `python -m pip install --upgrade erinys-memory==0.8.0`. No schema migration is required for this update from 0.7.1.

### Docs

- README (English and Japanese) now describes the 0.7 features: the "New in"
  section covers the experience ledger and Japanese substring matching, the
  search and CLI sections mention them, and v0.6 moved to the release
  highlights. `docs/COMPARISON.md` notes the substring match in its CJK caveat.

## [0.7.1] — 2026-12-04

### Fixed — source distribution size and local paths

- The sdist no longer carries benchmark result data (`benchmarks/results`,
  `benchmarks/comparison/results`). The 0.6.1–0.7.0 sdists were about 83 MB;
  the same tree now builds to about 1.2 MB. The results stay in the repository,
  and the benchmark scripts stay in the sdist because some tests import them.
  Wheels were never affected.
- Benchmark logs, summaries and reports recorded absolute paths from the machine
  that ran them. They are now repository-relative. No number changes.
- CI fails if a tracked file contains a local home path, or if the sdist grows
  past 5 MB.

## [0.7.0] — 2026-12-04

### Added — experience ledger (use → outcome → earned tier)

Memory was reinforced by being accessed, which says nothing about whether it
helped. This release adds a ledger that ties declared uses to verified outcomes.

- `erinys_use`: declare which memories a task's decision relied on.
- `erinys_outcome`: record the task's verified outcome against those uses.
- `erinys_experience`: report uses, credited wins / losses, a Wilson lower-bound
  score and a derived tier (`proven` / `tested` / `disputed` / `untested`).
- CLI: `erinys use`, `erinys outcome`, `erinys experience`.
- Credit is fail-closed: use must be declared before the outcome, a task has one
  outcome, and a memory is credited only with an explicit attribution >= 0.7 and
  a named verifier. Tiers are derived on read and never stored.
- `ERINYS_EXPERIENCE_BOOST=1` (default off) lets that record move search ranking
  and adds an `experience` field to affected results.
- New table `memory_uses`, created if missing on startup. No existing table is
  altered and `schema_version` is not bumped, so databases whose version numbers
  mean something else still get the table.
- `erinys_experience` also reports `seen_positive` / `seen_negative`: raw outcome
  counts regardless of credit. They never feed tier or score.

### Added — Japanese words inside sentences match lexically

The FTS5 `unicode61` tokenizer keeps a whole kanji/katakana run as one token, so
a Japanese word inside a sentence never matched by keyword.

- Kanji/katakana runs of two or more characters in the query (at most six) are
  now matched as substrings: a title hit scores 2, a content hit 1. These
  candidates are merged ahead of the FTS candidates and filtered by project the
  same way.
- New module `erinys_memory.cjk_index`: an FTS5 table of character bigrams, kept
  in step by SQL-only triggers that mark changed ids. Search never writes; marked
  ids are scored with `instr`, so results equal a full scan either way.
- A new, empty database gets the index on startup. An existing database does
  not: build it with `python -m erinys_memory.cjk_index build` (`rollback`
  removes it, `status` reports it). Without the index the same candidates come
  from a full `instr` scan, which is slower on large databases.
- Queries with no kanji or katakana are unchanged: LoCoMo returns identical ids
  for all 1,982 searches before and after.

### Changed

- `erinys_prune` no longer removes a memory that has at least one credited win.
- `erinys_forget` adds `memory_uses` to its residue check.

### Fixed — LoCoMo category labels

- `benchmarks/locomo_bench.py` labelled LoCoMo category 1 "single-hop", 3
  "temporal-inference" and 4 "open-domain". LoCoMo's own evaluation code
  defines 1 = multi-hop, 3 = open-domain, 4 = single-hop. Labels are corrected;
  no number changes. Result files written before 2026-11-25 keep the old labels.
- Docs no longer claim temporal inference is the weakest category. The ~76% R@5
  row is open-domain inference; LoCoMo's temporal category is ~95% R@5.

### Not claimed

- No measured effect on task success yet, and the caller's declarations are not
  independently verified. See docs/LIMITATIONS.md.
- No Japanese retrieval benchmark yet. Hiragana-only words are not covered by
  the substring match, and there is still no morphological analyzer.

## [0.6.2] — 2026-11-02

### Fixed — vector health in local CLI commands

- `erinys stats` reported `vector_health.status: "unavailable"` even when
  sqlite-vec was installed and vector search worked. The local read-only DB
  connection never loaded the extension, so reading the `vec0` table failed
  with `no such module: vec0`. The connection now loads sqlite-vec when it can,
  and `vector_health` reports real orphan / missing vector counts.
- The same false result made `erinys health` report `degraded` and the
  `erinys doctor` DB check report `vectors: unavailable`. Both are fixed by the
  same change.
- Where sqlite-vec really cannot load (not installed, or the interpreter cannot
  load SQLite extensions), `vector_health` still reports `unavailable` as
  before, and read-only `search` / `recall` / `context` keep working.

## [0.6.1] — 2026-10-30

### Added — receipt source class

- `--source-class receipt` (CLI `save`) and `source_class="receipt"` (MCP
  `erinys_save`) mark machine-generated records such as hook or finish-log
  receipts. They are trusted for `evidence` only.
- `erinys_search` and the recent-observation paths (`erinys_context`,
  `erinys_recall` recent) drop receipts unless `intended_use="evidence"`, so
  audit trails no longer crowd out real memories in context recall. Recent
  lookups fetch extra rows so the requested limit is still filled.
- Previously, clients that saved with `--source-class receipt` failed with
  `invalid choice: 'receipt'`.

## [0.6.0] — 2026-07-29

### Added — timestamp-aware historical backfill

- Added `erinys_backfill` and the JSON CLI `erinys backfill` with a mandatory
  plan/apply split. Apply is disabled by default, requires
  `ERINYS_BACKFILL_ENABLED=1`, and accepts only the exact digest returned by the
  reviewed plan.
- Historical `source.recorded_at`, valid time, and evidence-backed `USED`
  events are stored separately. Their projection sets `created_at`,
  `valid_from` / `valid_until`, `access_count`, and `last_accessed` without
  pretending an old Slack or archive record was created today.
- Schema v3 adds `backfill_runs`, an idempotent observation-event ledger, lazy
  legacy baselines, and run membership. Migration from v1/v2 is automatic.
- Apply embeds all redacted content before the first write, uses bounded chunk
  transactions, resumes partial runs, and creates a non-overwriting SQLite
  backup before mutation.
- Added local CLI-only `backfill-rollback`. It defaults to dry-run, restores
  matched temporal projections, and refuses unsafe deletion when later events,
  external edges, derived rows, or collisions depend on a created observation.
- Added `scripts/backfill_slack.py` to normalize reviewed Slack JSONL, hash or
  HMAC source identifiers, and redact secrets, email addresses, and mentions
  before embedding.

### Added — Admission / Activation Sentry

- Every write path now stamps server-controlled `metadata.memory_safety` with
  source class, allowed uses, and admission verdict.
- `erinys_get`, `erinys_search`, `erinys_recall`, and `erinys_context` screen
  each result for its requested `intended_use`.
- Retrieved memory is never action authority by recall alone. External or
  unknown content with risky instruction patterns is blocked and replaced by a
  hash-backed audit placeholder; only server-recorded policy may authorize
  directive use.
- Added `FIRST_PARTY_RECORD`: allowlisted internal archives may support context
  and evidence, but cannot grant action authority.

### Added — Current Valid Claim Evidence Path v0 + GraphRAG read-only shadow

- Added strict Pydantic contracts that separate claim status, valid time,
  recorded time, scope, provenance, and edge verification.
- `ERINYS_CLAIM_SHADOW_MODE=audit` evaluates live RRF candidates through a
  bounded, verified-edge, maximum two-hop evidence path. It records
  content-free comparison receipts but does not change returned IDs, order, or
  scores. The default remains `off`.
- The shadow runs only after v0.5.1 access-policy filtering, so unauthorized
  candidates are neither returned nor included in shadow receipts.
- Added fixed fixtures, report tooling, and a copy-DB soak runner that refuses
  the production database path.

### Changed

- Added typed graph relations for evidence and outcome lineage:
  `supports`, `narrows`, `derived_from`, `applicable_to`, `used_in`,
  `verified_by`, and `resulted_in`.
- Retention-significant historical, legal, and high-risk observations are
  protected from decay pruning.
- Existing v0.5.1 access policy, answerability signal, and temporal date
  grounding remain active and are covered by the combined regression suite.

## [0.5.1] — 2026-07-02

### Added — memory access policy / security gate (P0-7, opt-in, zero-LLM)

- New `erinys_memory.policy` module: `admit_memory()` (gate a write) and
  `retrieve_policy()` (filter results a principal may not see) by project/scope.
  Wired **opt-in** into `erinys_search` / `erinys_save` (via `allowed_projects` /
  `allowed_scopes` args or `ERINYS_ALLOWED_PROJECTS` / `ERINYS_ALLOWED_SCOPES`
  env). No policy configured → behavior unchanged. Blocked writes return
  `POLICY_DENIED` and persist nothing. Tests in `tests/test_policy.py` (23).
  Honest scope: app-level authorization, **not** encryption; `principal` is
  caller-asserted; currently gates `erinys_search`/`erinys_save` (not
  `batch_save`/`get`/`recall`) — documented for follow-up.

### Added — evaluation harnesses (P0-4 + answerability)

- `benchmarks/qa_eval.py`: end-to-end QA eval (accuracy / abstention /
  hallucination) with a **pluggable** `answer_fn` + `judge_fn` (Ollama or offline
  string-match), so retrieval-recall can be complemented by real answer quality.
  Unit-testable with a fake LLM. Tests in `tests/test_qa_eval.py`.
- `benchmarks/answerability_eval.py`: measures `assess_answerability`'s
  abstain-decision precision/recall/F1 with a grounding-threshold sweep. Unit-
  testable with an in-code labeled fixture. Tests in `tests/test_answerability_eval.py`.
- Both harnesses are mock/fixture-tested here; **real runs against
  ConvoMem / LongMemEval-M (with an LLM) are documented but not yet executed**.

## [0.5.0] — 2026-07-02

### Changed — benchmark reporting honesty

- **BENCHMARKS.md now reports numbers reproduced on current dependencies**:
  LongMemEval-S **99.4% R@5 / 100% R@10**, LongMemEval-M **96.8% R@5** (the harder
  ~476-session split, evaluated for the first time), LoCoMo **92.7% R@5** with a
  **fair R@5 ≈ 95.7%** after a miss audit found **42% of LoCoMo R@5 misses are
  benchmark-label defects** (unfair single-gold labels / unanswerable adversarial
  questions), not retrieval failures. Corrects the stated haystack size (~48, not
  ~20) and recommends pinning `fastembed` (embedding pooling changed across
  versions). The retrieval core is unchanged — pristine v0.4.0 reproduces the same
  LoCoMo 92.7%.

### Added — temporal date-proximity grounding (product-side)

- **`rrf_hybrid_search(..., as_of=...)`** now applies a Gaussian date-proximity
  boost: when the caller anchors the query in time (`as_of`) and the query has a
  resolvable relative date ("last Tuesday", "10 days ago"), observations whose own
  date (`metadata.date`, else `created_at`) is near the resolved target are
  promoted. Previously this date-aware temporal ranking existed only in the
  benchmark harness — the shipped MCP `erinys_search` now performs it by default
  (`as_of=now()`). Conservative, non-tuned defaults (`weight=1.0`, `sigma=3.0`);
  fully backward-compatible (no `as_of` → no change; non-temporal query → no
  change). Surfaced as `temporal_date_boost` in results. Tests in
  `tests/test_temporal_date_boost.py`.

### Added — answerability / abstention signal (zero-LLM)

- **`assess_answerability(query, results)`** + an `answerability` block on the
  `erinys_search` response. Judges whether the top result *answers* the query
  (keyword grounding of the query's content terms + score margin) vs merely being
  topically related, so an agent can **abstain** instead of asserting a
  plausible-but-wrong memory (e.g. "what is my hamster's name?" when only a cat
  was ever mentioned → `answerable: false`). Motivated by LongMemEval-M abstention
  questions (gold = "you did not mention this") and ConvoMem plausible-but-wrong
  cases, which retrieval-recall cannot score. Tests in `tests/test_answerability.py`.

## [0.4.1] — 2026-07-01 — release-readiness hardening

### Fixed — SQLite extension portability (release blocker)

- **`sqlite-vec` now loads on interpreters built without loadable-extension
  support.** Previously the package crashed at connection time with a cryptic
  `AttributeError: 'sqlite3.Connection' object has no attribute
  'enable_load_extension'` on macOS system Python and pyenv builds — the test
  suite was 178/193 errors on such interpreters. A single selector module
  (`erinys_memory._sqlite`) now chooses stdlib `sqlite3` when it is capable and
  falls back to `pysqlite3` otherwise; **every module imports `sqlite3` from
  this selector** so exception classes (`IntegrityError`, `OperationalError`, …)
  stay identical across the codebase (previously `except sqlite3.X` clauses in
  `server`/`search`/`cli`/`distill` could silently miss `pysqlite3` errors).
  When neither implementation can load extensions, an **actionable** error with
  remediation is raised instead of the `AttributeError`.

### Added

- **`erinys doctor`** — environment diagnostics for Python, the selected SQLite
  implementation + extension support, `sqlite-vec` loadability, embeddings,
  declared dependencies, and the DB. Each failing check carries a `fix`.
- **Console entry points** — `erinys` (JSON CLI) and `erinys-memory` (MCP server)
  via `[project.scripts]`, so `pip install` yields a runnable `erinys` command.
- **CI build job** — builds the wheel/sdist, installs into an isolated env, and
  runs `erinys doctor` as an install smoke test (in addition to the test matrix).
- **`erinys-memory[fallback]` extra** — pulls `pysqlite3-binary` (Linux wheels)
  for interpreters lacking extension support.
- **[docs/LIMITATIONS.md](docs/LIMITATIONS.md)** — Python requirements, retrieval
  recall vs E2E QA, temporal/abstention gaps, verified-forgetting scope, CJK,
  and scale caveats.

### Changed

- `pydantic` is now a declared dependency (it is imported directly by `cli.py`)
  rather than relied upon transitively via `fastmcp`.

## [0.4.0] — 2026-06-29

### Added — VMG (Verifiable Memory Governance) #151

VMG の2 primitive（Provenance Visibility / Verified Forgetting）を MCP コアに配線。後方互換（破壊変更なし）・`schema_version` 据え置き（provenance は既存 `metadata` 列内）。

- **Provenance Visibility**: 全保存経路（`erinys_save` / `erinys_batch_save` / `distill` / `save_session_summary` / `supersede`）が `metadata.provenance` = `{schema, principal, source, derived_via, parents, recorded_at}` を自動付与。出自はサーバ管理で、呼び出し側が渡した provenance は上書きする。単一定義元 `provenance.py:build_provenance`。`erinys_save` に `principal` 引数を追加（env `ERINYS_PRINCIPAL` → `"unknown"` フォールバック）
- **`erinys_lineage(id, max_depth=10)`** (新 MCP ツール): provenance.parents（無ければ distilled_from）を祖先方向に辿り lineage-complete な系譜を返す。root 不在は NOT_FOUND・深さ100上限・循環安全・親欠落は許容
- **`erinys_forget(id, dry_run=True)`** (新 MCP ツール): 記憶 + distilled 派生 closure を leaf-first 単一トランザクションで削除し、membership test で全 DB substrate（observations / vec_observations / FTS / edges / collisions）残存ゼロを実証（`residual` / `complete`）。`erinys_delete` と異なり子を持つ親も忘却可（distilled_from NO ACTION FK を closure で解消、29,679 行が該当）。closure 探索は反復 post-order DFS（深い連鎖でも RecursionError なし）。closure 外からの `superseded_by` 参照は NULL 化。Obsidian 書庫 / `.bak` は DB 外として検証範囲外を明示
- **`scripts/backfill_provenance.py`**: 既存行へ provenance を後付け（冪等・dry-run 既定・WAL 安全 backup API・BEGIN IMMEDIATE 下走査・既存バックアップ非破壊）。任意（lineage / forget は distilled_from フォールバックで旧行でも動作）
- `erinys_update` は metadata 全置換時も既存 provenance を保全
- Codex 3+周のレビュー（再帰深さ / provenance-only 親 / FTS 健全性 / WAL backup / TOCTOU 等）で発見した P1-P3 を全解消。ERINYS パッケージ 129 tests green

### Added — JSON CLI（CLI-first / MCP-thin-adapter 移行 第一フェーズ + hardening）

- `erinys_memory/cli.py`: 自動化向け JSON CLI（`save` / `summary` / `get` / `search` / `recall` / `context` / `stats` / `undistilled` / `distill` / `dream` / `prune` / `health`）。プロジェクト側ラッパーは `.agent/scripts/erinys_cli.py`
- `--readonly`（search / recall / context）: SQLite `mode=ro` 直読み。server import・migration・audit log 書き込みなし・venv 不要。search は FTS5 キーワード（LIKE フォールバック）
- `undistilled --limit N`: 最古の未蒸留 observation ID リストを返す（/morning Phase 2.5 用）
- `health`: vector 検証不可/劣化時は `status: degraded`・`ok: false` を返す。`--deep` で server import + search smoke test まで実施（正式判定）
- usage error も JSON 契約に統一（`error.code: "USAGE"`、exit 2）
- `prune --execute` は `--confirm-global` 必須化（dream / prune は全プロジェクト横断の GLOBAL operation であることを明示）
- ラッパーの venv 探索を `.venv` / `.erinys-venv`（erinys root・project root）の多段フォールバックに拡張

## [0.3.0] — 2026-06-10

### Changed — 多言語埋め込みモデル移行

- 埋め込みモデルを `BAAI/bge-small-en-v1.5`（英語専用）から `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`（多言語・384次元・0.22GB）へ移行
  - 動機: 日本語クエリの直接意味検索が英語専用モデルでは品質不合格（実測 MRR 0.402）。多言語MiniLMは日→英クロスリンガル検索で MRR 1.0（5問全問rank 1、ベンチ: `outputs/2026-06-10_erinys_multilingual_embedding/`）
  - 次元数384は旧モデルと同一のため vec_observations のスキーマ次元変更なし
  - bge-m3 / multilingual-e5-small は fastembed 0.8.0 非対応のため候補外。multilingual-e5-large (1024d/2.24GB) と mpnet-base-v2 (768d/1.0GB) は同等品質だがサイズ・ロード時間で不採用
- `embedding.py` / `config.py` のデフォルトモデル名を更新。`.mcp.json` / `ha_setup.py` / `erinys_cli.py` / `batch_distill.py` の参照も同期
- `db_metadata` (embedding_model/embedding_dim) を更新済み。全9,744観測を新モデルで再埋め込み済み（embedding計算 約85s）

### Added

- `scripts/migrate_embedding_model.py`: 再埋め込みマイグレーションスクリプト
  - フル再構築（vec_observations DROP→CREATE→全件INSERT、ロック時間最小化のため埋め込み計算はロック外）
  - `--stale-only`: embedding_model が移行先以外の行 + vec欠損行のみ回収（冪等。移行中に並行プロセスが挿入した行や、旧モデルを保持したままの稼働中サーバーが保存した行の修復用）
  - `--dry-run`: 対象件数のみ表示

### Migration Note

- 移行前から稼働中の MCP サーバープロセスは旧モデルをメモリに保持。セッション再起動後に `--stale-only` を一度実行して回収すること
- 移行前バックアップ: `~/.erinys/memory.db.bak-20260610-pre-multilingual`（sqlite backup API・WAL反映済み）

## [0.2.1] — 2026-06-10

### Performance

**Collider**
- `find_collision_candidates` を numpy ベクトル化: O(N²) 純Python cosine + ペア毎の `get_collision` DBクエリを、正規化行列の行ベクトル積 + 既存ペア1クエリ一括ロードに置換
  - 実測: N=400 で 4.02s → 2.5ms（1591倍、結果完全一致）。本番DB (N=9,736) で 16.9s（旧実装は推定数時間 → `erinys_dream` が実用化）
- `_fetch_observations_with_embeddings` は `np.frombuffer` で正規化済み行列を返す形に変更（モジュール内専用API）

**Distill**
- `distill_observation`: source embedding を per-level 再計算（3回）から1回に削減。さらに vec_observations 保存済み embedding を再利用（`_source_embedding`）し、auto-distill 付き保存1回あたりの embedding 計算を 7回 → 4回に削減
- `_create_distillation_record` に `source_embedding` パラメータ追加（None なら従来挙動）

**DB**
- `get_db` に `PRAGMA journal_mode=WAL` / `synchronous=NORMAL` / `cache_size=-16000` を追加（WAL下のcommit fsync削減 + 16MB page cache）

**Temporal**
- `conflict_check` の N+1 クエリ解消: 候補 observation + embedding を `_fetch_candidates_batch` で1クエリ取得（旧: 候補毎に2クエリ）

### Tests
- `test_collider_candidates.py` 追加: band/コンテキスト/既存ペア除外/空DB/ゼロベクトルの回帰テスト4件
- Total: 66 tests (all passing)

## [0.2.0] — 2026-06-04

### Added — MAGMA Improvements (Growth Radar #110, #105, #131, #128, #108)

**Search Pipeline**
- Adaptive retrieval: query complexity classification (L1/L2/L3) with automatic FTS/vec weight adjustment
- CJK/日本語クエリのL2デフォルト化（FTS5 porter tokenizerのCJK弱点を回避）
- CJK+ASCII混在クエリに+2 complexity bonus
- Intent-aware query router (WHY/WHO/WHEN/WHAT/GENERAL) with per-intent boost overrides
- Graph knowledge reranking: graph-reachable nodes get 1.15x score boost after RRF fusion
- FTS5 NEAR句生成による名詞句展開
- Vec search graceful degradation: sqlite-vec未ロード環境でもクラッシュしない

**Distillation**
- Level-aware quality scoring (concrete: keyword重視, meta: semantic重視)
- Compression ratio scoring with ideal ratios per level (concrete=0.7, abstract=0.4, meta=0.2)
- Edge creation の graceful degradation (try/except)

**Collider**
- Dream cycle outcome scoring: novelty/relevance/serendipity_score 自動計算
- Score値の[0,1] clamping
- Collision score の metadata JSON 永続化
- `get_collision` で collision_score をデコードして返却

**Schema & Migration**
- Schema v2.0: edges CHECK制約に `causal`, `entity`, `temporal` を追加
- Collisions テーブルに `metadata` カラム追加 (JSON CHECK制約付き)
- 初期 `schema_version` を 2 に設定
- `_migrate()` 関数: v1→v2 自動マイグレーション (edges 再作成 + collisions ALTER TABLE)

**Graph**
- `graph_search` 関数: intent→edge type mapping + BFS展開

### Added — Tests
- `test_migration.py`: v1→v2 マイグレーション + collision metadata round-trip (8 tests)
- `test_search_regression.py`: rrf_hybrid_search パイプライン回帰テスト (12 tests)
- Total: 55 tests (all passing)

### Changed
- `rrf_hybrid_search` のデフォルト weights がクエリ複雑度に応じて自動調整されるようになった
  - 明示的に weights を指定した場合は従来通り尊重される
- Intent overrides はcallerがデフォルト値を使用している場合のみ適用

---

## [0.1.0] — 2026-04-24

### Added
- Initial release
- SQLite + FTS5 + sqlite-vec hybrid search (RRF fusion)
- Observation CRUD with embedding
- Knowledge distillation (concrete → abstract → meta)
- Dream cycle collision detection
- Graph edge management
- Session management
- Temporal decay
- 25 MCP tools via FastMCP
