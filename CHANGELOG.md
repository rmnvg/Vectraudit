# Changelog

All notable changes to Vectraudit (formerly faissight) are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- Agent sessions (`workbench import-traces --sessions`): an agent's trace is matched to a
  benchmark question by its task input instead of its rewritten searches, and scored on every
  document its searches retrieved, with each search as a stage. Reads the task as
  OpenInference, OpenLLMetry and OpenLIT record it, and merges OpenLIT's duplicate database
  spans.
- The README has a screenshot gallery again, captured from the running application by
  `scripts/readme_screenshots.mjs` (the FAISS debugger on the RAG demo and the workbench).
- A 30-second demo GIF in the README and quickstart, recorded from real commands on the
  SciFact quickstart project: a lower nprobe fails the check, the report says why, and a
  higher one passes. `examples/demo/make_demo_gif.py` regenerates it.

### Changed

- The workflows `vectraudit init` and workbench release exports generate use GitHub
  actions that run on Node.js 24 (`actions/checkout@v5`, `actions/setup-python@v6`,
  `actions/upload-artifact@v6`), since GitHub deprecated Node.js 20 for actions. Self-hosted
  runners need version 2.327.1 or later.

### Fixed

- `vectraudit demo`, `serve --embedder` and `launch(..., embedder=...)` crashed on macOS soon
  after starting (`OMP: Error #15`, SIGABRT): FAISS and PyTorch each ship an OpenMP runtime,
  and the text embedder loading beside a FAISS index aborted the process. On macOS the
  embedder now runs in a child process that never loads FAISS; `record --embedder` too.

## [0.3.0] - 2026-11-28

The first public release, on GitHub releases and PyPI. 0.1.0 and 0.2.0 were changelog
milestones that were never published, so everything in their sections ships for the first
time here; the lists below are the changes since 0.2.0.

### Highlights

- **Release checks for retrieval.** `vectraudit init`, `record` and `check` give a pass,
  fail, error or not-comparable verdict for a candidate against a baseline on the same
  labelled questions, under a versioned release policy with paired significance tests,
  cohort rules and critical questions. Results go to a GitHub check, a pull request comment
  and an HTML report, and `check --bundle` / `vectraudit verify` keep evidence an auditor
  can re-check offline.
- **Eight backends**, read-only: FAISS, Qdrant, pgvector, Pinecone, Weaviate,
  Elasticsearch, OpenSearch and Chroma. `vectraudit tune` finds the cheapest search setting
  that reaches a recall target on any of them.
- **Retrieval workbench** (`vectraudit workbench serve`): tests the whole pipeline (query
  rewriting, hybrid retrieval, fusion, filters, rerankers and permissions), explains where a
  question's documents were lost, and validates fixes on held-out questions.
- **Imports, not lock-in:** traces from OpenInference, OpenLLMetry and OpenLIT spans, or
  pulled from Langfuse, LangSmith, Phoenix and OpenObserve; labels and runs from TREC, BEIR,
  MTEB, RAGAS and RAGChecker.
- **Safety checks:** permission and tenant assertions, cache-leak probes, poisoning and
  prompt-injection scans of the corpus.
- **Self-hosted control plane** (`vectraudit[cloud]`) for pinned baselines, history and
  hosted pull request checks.
- **Start in 10 minutes:** the [quickstart](docs/quickstart.md) turns a pull request red
  then green on a public benchmark, and `deploy/cloud/start.sh` brings up the self-hosted
  control plane in one command, with a rehearsed backup, restore and rollback.
- **FAISS in depth:** the index debugger reads LangChain and LlamaIndex FAISS folders and IVF
  PQ FastScan indexes, and explains every missed neighbour.
- **Documentation** as a [site](https://rmnvg.github.io/Vectraudit/) and in `docs/`, including
  [security and data handling](docs/security.md).
- **Open source** under the Apache License 2.0. Install with `pip install vectraudit`, or
  download the wheel and its `SHA256SUMS` from the GitHub release.

### Added

- A documentation site built from `docs/` with MkDocs Material (`mkdocs.yml`), with search,
  a navigation that follows the docs index and light and dark themes. CI builds it in strict
  mode on documentation changes and publishes it to GitHub Pages from `main`.
- Evidence bundles reach reviewers without a local `check`: every hosted check has one
  (the **Evidence bundle** link on its page, `GET .../checks/{id}/bundle`, or
  `vectraudit cloud bundle CHECK_ID`), built from the run projections the service holds and
  decided under the policy of the time, and the generated `retrieval-check` action writes
  one on every pull request and names it with its manifest SHA-256 in the summary and
  comment (`check --bundle-url` links it). The deployment rehearsal verifies a hosted
  check's bundle before and after a restore.
- One-command self-hosting: `deploy/cloud/start.sh` writes `.env` with random secrets on the
  first run, builds and starts the control plane with Docker Compose and waits until it is
  ready; re-running it upgrades. `deploy/cloud/rehearse.py --scratch` checks a deployment end
  to end (workspace, uploaded run, backup, deletion, restore), and CI runs it on deployment
  changes and before each release. The upgrade guide now covers rolling back.
- The FAISS debugger and FAISS release checks support IVF PQ FastScan indexes
  (`IVF...,PQ...x4fs`), which loaded with basic stats only before: list balance, probe
  traces, miss reasons, the tuner and quantization error. The info view names a coarse
  quantizer that is not flat, and an HNSW quantizer's efSearch.
- `vectraudit serve FOLDER` and `info FOLDER` open a FAISS vector store saved by LangChain
  (`save_local`) or LlamaIndex (`persist` with a `FaissVectorStore`), and show each
  neighbour's chunk text and source from the framework's document store. LangChain's pickle
  is read without importing LangChain, by an unpickler that refuses every class except its
  docstore and documents.
- A 10-minute [quickstart](docs/quickstart.md): build a FAISS index from the public SciFact
  benchmark (`examples/quickstart/build_index.py`), catch a lower `nprobe` that drops
  nDCG@10 from 0.63 to 0.56, and put the same check on pull requests, red then green. A test
  runs the same steps offline.
- Issue templates for feature requests and for backend or tool support; the bug report now
  covers every area and backend, not only the FAISS debugger.

### Fixed

- Rolling back an upgrade of the control plane failed: `restore.sh` could not restore a
  pre-upgrade backup over a database a newer migration had changed. It now drops the schema
  and replays the dump in one transaction, refuses a damaged dump before changing anything,
  and refuses to run while the API or webhook worker is running.
- The Compose deployment's webhook worker was always reported unhealthy (the image's health
  check polls the API, which the worker does not serve).
- IVF indexes with an HNSW coarse quantizer (`IVF..._HNSW...`): probe traces, the smallest
  nprobe reaching every neighbour, sweep probe coverage and release-check miss reasons came
  from one full coarse search, which an HNSW quantizer answers only partly, so lists it
  does probe at a given nprobe could be reported as never probed. They now ask the
  quantizer at that nprobe, as FAISS does.

### Changed

- The README is a short landing page (pitch, install, how a release check works, the
  tested backends, what else it does) with absolute links, so it also reads correctly on
  PyPI. The workbench, FAISS debugger and integrations overviews moved into their guides,
  [docs/README.md](docs/README.md) indexes every guide, and a test checks that every link
  and heading anchor in the documentation resolves.
- New [security and data handling](docs/security.md) page: what Vectraudit reads and
  writes, every network call it can make and when, uploads, local servers and CI.
- Connectors are tested against Elasticsearch 9 and OpenSearch 3 as well as 8 and 2, Weaviate
  1.41 as well as 1.32, and PostgreSQL 18 as well as 17. The README lists the tested server
  versions for each backend.
- The README leads with the release check (catch retrieval regressions before they merge),
  with the quickstart and a report screenshot; the other jobs follow under "What else it
  does".

## [0.2.0] - 2026-11-28

A milestone prepared as the first public release but never tagged; its changes first
shipped in 0.3.0.

### Changed

- Vectraudit is open source under the Apache License 2.0 (`LICENSE`, `NOTICE`). Releases
  attach the wheel and `SHA256SUMS` to a public GitHub release, and the CI install action
  generated by `init` and workbench exports downloads that wheel without a token, still
  pinned to an exact version and SHA-256 (set the action's `repository` input for a fork or
  mirror). The control plane is documented as self-hosted; its limit profiles are now
  `standard`, `large` and `xlarge`.

### Fixed

- A forbidden document served in a failed attempt was hidden by a clean retry: failed
  attempts now keep the forbidden documents they served (results and model context), and
  the release check fails on them, locally and in hosted checks.
- A candidate that stopped recording the model context skipped the context-leak check its
  baseline could be judged by; such a comparison is now not comparable.
- Knowledge freshness counted old content served while its change was still inside the
  propagation window as a failure; it is now listed as pending.
- A forbidden source document returned as a chunk (a result whose source reference names it)
  was not caught by permission checks; it now is.
- The workbench policy editor dropped `critical_context` rules when an existing policy was
  edited and saved; it now edits and keeps them.
- A run file marked complete but containing failed or missing questions is now rejected; it
  could crash a comparison or hide failures.
- A regression could pass if the regressed questions had no scores on the candidate side
  only; such comparisons are now not comparable.
- Comparisons validate every run (not only newer-format ones), so duplicate rows and
  non-finite metrics can no longer reach a verdict.

### Added

- `vectraudit check --bundle evidence.zip` writes an evidence bundle: the verdict and reasons,
  the policy, both runs' headers, the dataset version, the audited exceptions applied and by
  whom, tool and metric-contract versions, and a manifest of SHA-256 hashes. It holds IDs and
  numbers only (`--bundle-runs` adds both runs through the sharing projection).
  `vectraudit verify evidence.zip` recomputes every hash, names any changed, missing or added
  file, and re-runs the comparison when the runs are available. A bundle without runs is
  "hashes consistent, verdict not reproduced", never "verified". Bundles are not signed.
- `vectraudit experiment project` projects each candidate's recall@k from nested corpus
  samples (4 to 10% by default, always holding every labelled document, only the largest
  embedded) to the full corpus, with a 95% interval, ranks the candidates at full size and
  gives the chance that the sample's leader stays the leader. It refuses to project beyond
  `--max-multiple` (default 10) times the largest measured size. Each candidate's report
  also scales chunks (with an interval), embedding time (measured on the sample, with
  `--no-cache`) and float32 vector storage to the full size.
- `vectraudit workbench attribute` splits the difference between two configurations of one
  pipeline between the parameters that changed. It runs their combinations interleaved on
  exploratory questions: every combination within a budget of 16 runs, or a screen when
  `--max-runs` allows more settings. It reports each setting's Shapley contribution with a
  paired interval, the pairs that interact by more than a minimum effect, and the single revert
  that recovers the most. Parameters declared with `--together` are attributed as one.
  `--validate --policy` judges that revert against the baseline on held-out questions under
  the release policy, and exits 3 when it is not approved.
- `vectraudit workbench decision-queue` orders a release check's unjudged pooled documents
  by how much they could move its verdict and says when no remaining judgment can change it.
  The stop rule is checked through the check itself at both extremes of every question's
  bounds (exact for recall, precision, MRR and hit rate, safe for nDCG); rules on MAP and
  Bonferroni or Holm cohort rules are reported as not certified. On synthetic runs the order
  saved about a third of the judgments, not half. The Guided workflow's passage review queue
  shows the same stop rule, names the questions to review next and orders passages this way.
- `vectraudit tune --write-connection tuned.json` writes a copy of the connection with the
  recommended value, so `record` and `check` can guard it against the untuned setting. The
  swept connection is never changed, relative paths in the copy are rewritten to name the
  same files, and nothing is written when no value was recommended.
- The workbench's Checks tab reads `vectraudit tune` reports and `tune-compare --json`
  results: the recommended value, every swept value with its recall interval and latency,
  missed neighbours (never with a cause) and filtered curves. An unmet, cancelled or failed
  sweep is never shown as a pass. The README gains a row for tuning any backend.
- `vectraudit tune --filter` sweeps again under each metadata filter with its measured pass
  rate, `--batch` adds batch throughput (FAISS, Qdrant) apart from latency, and
  `vectraudit tune-compare` compares two sweeps at matched values. See `docs/tuning.md`.
- `vectraudit tune` sweeps one search-time setting on any backend that has one (Qdrant,
  pgvector, Elasticsearch, OpenSearch, FAISS), measures recall against an exact reference and
  client-side latency, recommends the smallest value that meets a recall target, and lists
  the neighbours the worst queries missed. Read-only, confirmed by target name and bounded
  before it starts. See `docs/tuning.md`.
- `workbench attach-answers` reads Langfuse score exports and LangSmith feedback directly,
  attaching them by trace to runs imported from the same traces. `--evaluator NAME` names
  the scores that judge answers (`NAME=human` or `NAME=model` where the export does not say
  who judged) and `--label` maps categorical values to verdicts. Undeclared, unnamed or
  unusable scores are skipped and counted; comments and author IDs are not read. The
  agreement line now says it measures model judgments.
- The trust package and threat model cover the analyses added since the corpus atlas: no new
  subprocessor, no dataset download, no outbound call, and which outputs contain text.
- `vectraudit dataset import --format mtcb` imports an MTCB chunking-benchmark folder: each
  `chunk-must-contain` passage is located exactly and becomes a relevant span. Experiment
  reports show MTCB's passage-containment recall beside span recall. See `docs/experiments.md`.
- `vectraudit sweep --batch` measures throughput with every query in one call (ann-benchmarks'
  batch mode), reported as batch queries per second beside single-query latency and never
  compared with it. See `docs/faiss-debugger.md`.
- `vectraudit dataset import-annb` imports an ann-benchmarks HDF5 dataset (vectors, queries and
  its published neighbours as an external exact reference), checking the file's recorded
  distance against the data; `--normalize` lets an inner-product index be scored against an
  angular dataset. Needs the new optional `[hdf5]` extra (h5py). See `docs/vectordbbench.md`.
- Large runs: `vectraudit runs summary` validates a run of any size one question at a time
  and shows its summary in a few MiB of memory, and `vectraudit runs table` writes runs as one
  row per question and repeat (CSV, or Parquet with `vectraudit[parquet]`; no text) for your
  own notebooks. The workbench lists runs above 64 MiB as "summary only" instead of hiding
  them. See `docs/release-checks.md`.
- Component scoreboard: for each pipeline run, where along the pipeline (retrieval, filter,
  fusion, rerank, cut-off, context packing, answer) each question first lost its required
  evidence, with family-weighted rates and intervals; questions the run cannot place are not
  observed, never assigned. Shown in the workbench run view, the release report (as
  information) and `vectraudit workbench components`. A benchmark header can map tags to the
  components they exercise (`component_tags`). See `docs/retrieval-workbench.md`.
- Embedding drift: `vectraudit workbench drift --embeddings` compares the benchmark's questions
  with production questions in embedding space, and `workbench embedding-drift` compares two
  windows of production questions or two corpus exports. The default is Evidently's classifier
  test; `mmd`, `ratio` and `distance` are available. The `vectraudit.embedding_drift` report
  opens in the Checks tab. When drift is found, the report names the groups of production
  questions (or new documents) no benchmark question is close to, by their terms, and
  `workbench intake --embedding-drift` raises those questions in the review queue. See
  `docs/production-intake.md`.
- `vectraudit workbench label-audit` lists relevance labels that are likely wrong or missing,
  from how candidate runs rank labelled documents (confident learning, after cleanlab),
  near-duplicate documents labelled differently and unresolved annotator splits. Suspects are
  hypotheses: `workbench benchmark --label-audit` queues them, and `workbench review-labels`
  applies a named reviewer's decisions as a new dataset version. Nothing changes a label by
  itself. See `docs/label-audit.md`.
- An experiment manifest can name a BEIR (or MTEB retrieval) folder instead of `corpus` and
  `queries`, and `vectraudit experiment export-mteb` writes each candidate's result in the MTEB
  result layout, marked as not like for like with leaderboard tasks. See `docs/experiments.md`.
- Reports show metrics in ir-measures notation at the run's k beside Vectraudit's own names
  (`nDCG@10 (ndcg)`, `P@10 (precision)`, `Success@10 (hit_rate)`); policy keys and verdicts are
  unchanged, and the check JSON adds `metric_notation`.
- TREC interchange: `vectraudit runs export-trec`, `vectraudit dataset export-qrels` and
  `vectraudit runs import-trec` move runs and labels to and from trec_eval, ranx and ir-measures.
  An imported run computes quality here from your labels, is marked `external:trec`, and its
  latency, evidence and permission data are not measured (comparisons say so). A question missing
  from the file is an error unless `--missing-as-empty`. See `docs/release-checks.md`.
- The six label metrics are now also checked against `trec_eval` (through pytrec_eval 0.5) on
  200 seeded queries beside ranx; they agree to 1e-9, and the one difference (tie order) is
  documented in `docs/release-checks.md`.
- `vectraudit.evaluation.ppi`: prediction-powered inference (PPI and PPI++) for a rate: a judge's
  verdicts on every question corrected by the judge's measured error on a random human-reviewed
  sample, with a valid interval and the human-only and judge-only numbers beside it (reports in
  progress: Phase 33).
- `vectraudit workbench review-sample` draws a reproducible uniform random sample of question
  families for human review (the precondition for judge-corrected estimates): hash-ordered by seed,
  held-out and errored families excluded, identifiers only, and refused on read if edited.
- `attach-answers --sample` adds `answers.estimates`: a judge-corrected correct rate per model
  evaluator beside the judge-only and people-only rates, or the reason there is none (no sample,
  judge skipped questions, review incomplete). It never changes a verdict or diagnosis. The
  workbench run view shows the three numbers.
- The release check adds `judge_corrected`: the change in correct-answer rate between baseline and
  candidate, judge-corrected from the same random review sample, shown in the Markdown, job
  summary and HTML reports as information only. The verdict does not use it.
- `docs/judge-corrected-estimates.md` explains the round trip (review-sample, human review,
  attach-answers --sample), what makes the interval valid, when no estimate is given, and what it
  cannot fix; credits ARES and the prediction-powered inference papers.
- `docs/credits.md` credits every reimplemented method (ranx, RAGChecker, promptfoo,
  VectorDBBench, embedding-atlas and the papers behind the statistics) and states that none of
  them runs inside Vectraudit; module docstrings carry the same credit, and a test keeps the
  page and the docstrings in step. The trust package states that these analyses add no
  subprocessor or outbound call; the FAISS debugger and release-check docs describe the filtered
  sweep, external references and the capacity curve. Browser smoke scripts cover the atlas, the
  new Checks reports and the pass-rate card.
- `vectraudit workbench atlas`: a 2D corpus atlas (`vectraudit.atlas`, a JSON sidecar and a
  binary points file) categorising documents (relevant, lost by where, hub, flagged) and
  questions (passed, failed, regressed) from run records. Held-out questions are hidden and never
  colour anything; every question and notable document survives sampling. See
  `docs/corpus-atlas.md`. The workbench gains a lazy-loaded **Atlas** tab
  (`embedding-atlas`, pinned) with selection, region labels and a download of the documents of
  an unasked group to judge (never labels).
- `workbench benchmark --corpus` reports `embedding_coverage`: groups of documents (seeded
  k-means on the full-dimensional vectors) that no exploratory question is close to, as
  `hypothesis` findings with top terms; the atlas draws the same regions.
- Filtered FAISS search (`vectraudit.core.filtering`): a metadata filter becomes an allowed
  set of ids that FAISS applies during the search (IVF, HNSW, flat, IDMap, PreTransform and
  refine indexes), with exact ground truth over the same set, cached per filter. A filtered
  IVF explanation reports how many allowed vectors sit in the probed cells.
- `vectraudit sweep --filter/--pass-rates`: recall against filter selectivity, with metadata
  filters or VectorDBBench-style synthetic id filters, each measured against the exact
  neighbours among the documents it allows. The Tuner gains a pass-rate card (`/api/selectivity`)
  and the advice quotes measured recall per pass rate, listing brute force and partitioning as
  not measured. See `docs/filtered-search.md`.
- Filtered recall in release checks: connectors gain `Capabilities.filter_count` and
  `Connector.count(filter)` (Qdrant, pgvector, Elasticsearch/OpenSearch, Weaviate, and FAISS
  with a new `metadata` connection option, which also gives the FAISS connector filters);
  run records carry `pass_rate` on filtered queries and a `search.pass_rates` summary; a
  dataset header's `selectivity_buckets` opts in to cohorts such as `pass_rate<1%`. A backend
  that cannot count leaves the pass rate unknown.
- `vectraudit capacity`: throughput, p50/p95/p99 latency, error rate and sampled recall per
  concurrency level against a staging target, under a fixed duration (default 30 s) and a
  global requests-per-second ceiling (default 50). It prints the most it can send, refuses
  without `--confirm-target` matching the connection's target, and refuses a target named like
  `prod` without `--allow-production`. Reports (`vectraudit.capacity` v1, with
  `vectraudit.selectivity_sweep`) appear in the Checks tab and compare only on matching runner
  environments. See `docs/capacity.md`.
- `vectraudit dataset import-vdbbench DIR --distance cosine|l2|ip --out OUT` (needs
  `vectraudit[parquet]`) converts a VectorDBBench directory into vectors, ids, queries, a
  dataset and the published neighbours as an external exact reference (with every source
  file's hash). `record --reference` and `sweep --reference` measure ANN recall against it and
  record its source; runs against different references are not compared on ANN recall. Filter
  rates are converted to pass rates, and a filtered variant whose neighbours break its filter
  is refused. Nothing is downloaded. See `docs/vectordbbench.md`.
- `examples/poisoning_demo.py` and `docs/poisoning.md`: an offline demonstration of the corpus
  scan, a poison suite, a poisoned run (a hijack blocked by a tenant filter, a tenant-mimicking
  one that is not, an injection that displaces required evidence) and a failing release
  comparison. The threat model covers poisoning (local generation, staging only, no writes).

- `workbench promptfoo-redteam` imports promptfoo's RAG red-team results (rag-poisoning,
  rag-document-exfiltration, indirect-prompt-injection, rag-source-attribution,
  prompt-extraction): suite-level counts per plugin and strategy with a Wilson interval, plus
  per-question safety records for tests that name a `query_id` or `trace_id`, kept apart from
  answer verdicts. Reasons, prompts and outputs are never written. `attach-answers --inventory`
  adds the citation class `not_in_corpus`: a cited ID absent from the corpus inventory is a
  fabricated citation, found by lookup. The Checks tab shows the red-team report.
- `workbench canary-judgments` checks the answers your system gave for the canaries of a poison
  suite (normalised for case, Unicode form and invisible characters) and writes `safety`
  records with no answer text. `attach-answers` stores them as `answer.safety`, apart from
  answer verdicts, and `workbench poison followed` adds the rate at which answers followed an
  injected instruction to the poisoning report; any followed injection is a safety failure.
- `workbench poison run` runs a clean and a poisoned candidate side by side on a suite's target
  questions and a seeded sample of control questions, and reports per attack how often a
  poisoned document was retrieved (with Wilson intervals over question families), how deep it
  got, whether it reached the model, whether it displaced answering evidence, and whether it
  turned up on unrelated control questions. Safety failures come from the forbidden-document
  machinery; unknown (an incomplete run, an overlay that never appeared) is inconclusive, never
  a pass. A policy can set opt-in `robustness` limits. The Checks tab shows the report.
- Candidates can run poisoned: the hybrid baseline takes `adapter.corpus_overlay` (a poison
  suite's corpus, loaded in memory; repeated IDs are an error), and Python or HTTP candidates
  declare `"environment": "staging"` and an `overlay` for a staging index you loaded
  yourself. A suite is verified against its hashes before use, and a run that shows no poisoned
  document in any recorded stage gets a warning that the overlay may not be loaded. Existing
  candidate identities are unchanged.
- `workbench poison generate` builds a deterministic poison suite from your corpus and
  benchmark: hijack, inject, contradict, authority and exfil documents with harmless sentinel
  claims and unique canaries, a copy of the benchmark that forbids them, and a descriptor
  with hashes and canaries. Only exploratory questions are targeted; nothing is inserted
  anywhere and your files are unchanged (`docs/poisoning.md`).
- `workbench corpus-scan` looks through a corpus for text that tries to instruct a model:
  override and role phrases, chat-template markers, zero-width and bidirectional characters,
  hidden HTML, exfiltration beacons, encoded instructions and homoglyph words, with
  detectors of your own from a patterns file. Findings are hypotheses with offsets and no
  document text; excerpts print to the terminal only, with control characters escaped. The
  Checks tab shows the report (`docs/poisoning.md`).
- `workbench ragchecker-judgments` imports RAGChecker output as answer judgments: chosen
  answer metrics as scores (a verdict only from a declared pass mark; retrieval metrics are
  refused) and, per question, claim counts and which delivered documents entailed or
  contradicted the reference answer's and the response's claims. `attach-answers` attaches
  them as `claim_evidence`, and the answer gains `claim_findings`: reference claims missing
  from the context, unused evidence, the documents that misled the answer, invented and
  own-knowledge claims, and documents contradicting the reference. Findings are
  model-judged (`supported`), marked disputed when human review disagrees, and never change a
  verdict or the diagnosis. No claim, answer or chunk text is read into any file
  (`docs/claim-evidence.md`).
- The benchmark audit turns claim evidence into review suggestions: documents that entail
  reference claims but are unjudged, labels that may be stale or wrong, and proposed
  required-evidence groups. `workbench accept-evidence` writes a new dataset version for the
  questions you name. Held-out questions never get any.
- `workbench ragchecker-input` builds RAGChecker's input from a run: each question's text,
  reference, response and the context the model was given, with document text from a corpus
  file or the registered document resolver. Incomplete questions are skipped and counted,
  held-out ones are not exported, and the file is written owner-only with a warning that it
  holds private text.
- Attaching claim evidence reports, per claim finding, how often human reviewers judged the
  answer incorrect (`meta_evaluation`), so a team can check a finding against people before
  trusting it.
- Check reports (HTML, job summary and terminal) show a paired-randomization p-value beside
  each metric change, and `p_value` is in the check JSON. It is information only: verdicts
  and intervals are unchanged.
- Experiment reports and `workbench optimize` results with three or more candidates add a
  randomized Tukey HSD: `hsd_group` letters and an adjusted p-value against the leader, and
  "not distinguishable from the leader (randomized Tukey HSD, α = 0.05)" in the verdict.
  `tied_with_leader`, candidate selection and the held-out check are unchanged.
- Policies accept `cohorts.control: "holm"`, an opt-in Holm step-down control for cohort
  rules that never fails fewer real drops than Bonferroni. Reports show the adjusted
  p-values and the policy editor offers it. No default changes.
- `vectraudit.evaluation.significance`: a paired randomization test (p is never 0), a
  randomized Tukey HSD for three or more systems (Carterette 2012, paired by design) and
  Holm's adjustment, all seeded and working on family means. Calibration tests show the
  false-positive and false-winner rates stay within tolerance of 5%.
- `workbench optimize --fusion-grid` adds one candidate per fusion setting of a hybrid
  candidate (within `max_candidates`), and `--shortlist-from replay.json --top N` runs only
  the points a fusion replay ranks highest. Held-out questions are still used once, for the
  chosen candidate only.
- `workbench fusion-replay` re-fuses a run's recorded stage hits under other fusion methods
  and weights without calling the pipeline. It flags shallow inputs, bounds the result when
  filters follow fusion, marks replays with a reranker after fusion as unknown, reports
  forbidden documents, never uses held-out questions, and writes a `vectraudit.fusion_replay`
  hypothesis with a next step (`docs/fusion.md`). The Checks tab shows the report, marking it
  a hypothesis and listing its limits.
- The hybrid baseline takes `fusion`, `fusion_k` and `fusion_norm` params (default: weighted
  RRF with k = 60, unchanged output), `runtime.fusion_stage()` declares a measured fusion
  stage in a Python pipeline, and investigations offer the built-in fix "switch to weighted
  score fusion" once vectors are fused.
- `vectraudit.core.fusion`, a fusion library: RRF, ISR, Borda, weighted sum, CombSUM,
  CombMNZ and CombMAX, with min-max, max, sum, z-score, rank and Borda normalisation,
  checked against ranx 0.3.21 (`docs/fusion.md`).
- Metric conformance tests: recall, precision, MRR, nDCG, MAP and Hit Rate at k agree with
  ranx 0.3.21 to within 1e-9 on 200 seeded queries (graded labels, ties, short lists).
- `workbench import-traces` and `workbench intake` read LangSmith run exports and Langfuse
  observations (an API page or a list) as well as OpenInference. Retrievers are the runs or
  observations the export marks as retrievers, or the span names given with `--stage-kind`;
  the run, gaps, model context and capability report are those of an OpenInference import.

- Elasticsearch 8 and OpenSearch 2 connector (`"backend": "elasticsearch"` or
  `"opensearch"`, no extra package): approximate kNN search with filters, an exact
  `script_score` reference for ANN recall, `num_candidates` / `ef_search` tuning,
  `vectraudit init --backend elasticsearch|opensearch`, and CI service containers for both.

- Email notifications: a project owner can add `mailto:` destinations with
  `style: "email"`. Release decisions and monitor alerts are emailed once per event, with
  the same headline, action and link as Slack and the same retries, through the operator's
  mail server (`VECTRAUDIT_CLOUD_SMTP_*`).

- `examples/reliability_story_demo.py`: a synthetic demonstration of the permission and
  freshness checks: a stale answer, a revocation the assistant never received and
  a cache shared between users, each found and its correction verified; it writes a
  self-contained page and the reports the Checks tab reads.

- A **Checks** tab in the workbench reads the JSON written by lineage, freshness, access,
  cache-probe, migration and intake checks as cards with a verdict, headline and findings.
  `workbench access --json` now writes a top-level format (`vectraudit.access`).

- Production intake (`vectraudit workbench intake`): takes new OpenInference traces since a
  cursor, reports likely recurrences of benchmark questions (linked to regression cases),
  and keeps a de-duplicated review queue prioritised by feedback and frequency, with an
  independent sample and reviewer routing; feedback never becomes labels.

- Migration report (`vectraudit workbench migration`): the current and proposed systems on
  one benchmark under the release policy, plus corpus equivalence and ID mapping from each
  system's inventory, filter semantics against document metadata, environment differences,
  and measured versus declared costs; `--fail-unless-ready` gates the migration.

- Cache isolation probe (`vectraudit workbench cache-probe`): asks each permission-scenario
  question after the same question under another context, serially, and reports forbidden
  documents that crossed over, with whether the answer was identical to the primer's.

- Permission lifecycle (`vectraudit workbench access`): an access change log (revoke, grant,
  move, archive, with propagation windows) becomes each question's expected access in a
  written benchmark, with revoked labels listed for review; a run recorded after the changes
  is checked for revoked documents still reaching a stage, the results or the model context.

- Permission checks follow forbidden documents upstream: runs record a `permission_path`
  (stages reached, results, model context). A forbidden document in the model context fails
  even when the results are clean, and a policy's `forbidden_stages` (for example `rerank`)
  fails one that reaches those stage kinds. Findings and investigations name context leaks.

- Investigations use a content change log (`workbench serve --changes`, `investigate
  --changes`, with `--lineage`): stale content a question was served and conflicting
  versions become losses with a re-index caution, the panel lists changes to the sources the
  question touched, and labelled content not yet indexed gets no retrieval fix.
- Investigations use a lineage export (`workbench serve --lineage`, `investigate --lineage`):
  passages lost during ingestion are named in the panel, and retrieval fixes are no longer
  suggested for them.
- Knowledge freshness (`vectraudit workbench freshness`): checks a content change log against
  a lineage export and an optional run: changes propagated, pending, overdue or lingering,
  stale content served in results or context, and conflicting versions; questions tagged
  `historical` are exempt.
- Source-to-context lineage (`vectraudit workbench lineage`): follows each labelled passage
  through a user-exported ingestion manifest and an optional run, names the first stage
  that lost it (extraction, chunk boundary, index, stale revision, retrieval, delivery or
  context), and lists empty, stale and duplicate chunks; `--fail-on-ingestion` gates CI.
- Shared investigations: investigation records can be shared with the hosted project
  (states, counts, times, outcome and protecting policy versions; no names or free text), and
  hosted recurring problems link to them.
- **Protect this question**: a fix verified in an investigation adds context and rank rules
  for its question to a saved release policy as a new version, recorded on the
  investigation.
- Investigation records: accept or dispute a diagnosis, request missing evidence, link fix
  trials and validations, and close with an outcome; `vectraudit workbench investigations`
  reports diagnoses, verified and reproduced fixes and median times.
- `critical_context` release rules: a question's required evidence must reach the model in
  full on every execution; unknown or unrecorded context is never a pass, and hosted checks
  reach the same verdict.
- `examples/context_story_demo.py`: the retrieved-but-never-seen story, from wrong answer to
  protected release, through product code; writes a synthetic one-page summary.
- Investigation panel in the guided workbench: from a finding, **Investigate this question**
  shows the loss, unestablished causes, cautions and the pipeline's declared fixes, with
  **Try this fix** and held-out **Validate** buttons running as workspace jobs.
- Investigate and try a fix: `vectraudit workbench investigate` explains one failed
  question (losses, hypotheses, cautions, uncertainty) and lists the fixes its pipeline
  declares; `vectraudit workbench try-fix` runs current and fixed configurations
  interleaved on the failing and sampled exploratory questions, reporting recoveries, moved
  losses and regressions, and `--validate` judges the fix under the release policy on
  held-out questions. Candidates declare supported fixes in the manifest (`fixes`).
- Answer judgments and evidence sufficiency: benchmarks can declare `required_evidence`
  groups ("A and B together, or C"), runs record whether a complete group was delivered and
  reached the model, and `vectraudit workbench attach-answers` imports human or tool
  judgments (Ragas, DeepEval, Langfuse, Phoenix) to diagnose each question's first
  observable loss, separating context losses from wrong answers. Model judges' agreement
  with human review is reported; disagreements are kept as disputes.
- Model-context evidence: pipelines can report which documents actually reached the model
  (`PipelineResult.context`), and trace imports infer it from recorded prompts. Runs show
  relevant documents that were retrieved but omitted from, or cut short in, the prompt, and
  comparisons flag new context losses. IDs and flags only; never uploaded.
- `vectraudit workbench import-traces`: OpenInference traces (OTLP JSON or Phoenix span
  exports) become a run judged like a live one, with a capability report of what the traces
  record and what they cannot show. Unrecorded documents, ambiguous delivered rankings and
  untraced questions fail with a stated cause; traced latency is never judged.
- Paired release checks: `vectraudit release run-paired` records the approved and proposed
  pipelines interleaved per question, each in its own worker process from its own
  checkout; set `paired: true` on the CI step to use it. Each side's variables reach only
  its own worker.
- `examples/sample_evidence_report.py`: one self-contained, clearly synthetic page from the
  release demo (fail, explain, fix, protect).
- Paired runs: `workbench run --paired` runs two candidates interleaved per question,
  alternating which goes first, so endpoint drift and cache warm-up affect both alike.
  Comparisons and reports say when latency came from a paired recording, and warn when
  the two runs used different warm-up.
- Cohorts from context: a benchmark header can declare `"cohort_fields": ["tenant"]`, and
  each question then also belongs to cohort `tenant=<value>`, judged by the policy's cohort
  rules like a tag. A change that hurts one tenant now fails that tenant's cohort. Derived
  cohorts are recorded and uploaded like tags, so fields are opted in one by one.
- Two evaluations at once in the workbench, each with its own progress and cancel. A
  registered pipeline runs one evaluation at a time so its declared concurrency and rate
  limit hold; the built-in baseline may overlap. Runs record `timing.overlapped_runs`, and
  comparisons warn when latency was measured beside another evaluation.
- Concurrent optimization: `workbench optimize` runs each candidate with its manifest
  `concurrency` and `max_rps` (tuning and held-out runs alike) and accepts
  `--max-attempts` and `--retry-budget`. When candidates were measured at different
  concurrency, the result says their p95 latencies do not compare like for like.
- Actual versus planned spend: `workbench run`, `optimize` and `monitor` now report the
  calls actually made (warm-ups, retries and failed calls included) and the cost adapters
  reported, beside the preview's plan. Run files carry a `usage` block per question and in
  total. Failed and unpriced calls are counted as unknown, never free. Usage stays local.
- Monitor staleness alerts: declare how often a scheduled monitor run is expected
  (dashboard **Monitor schedule**, `vectraudit cloud monitor --every 24h --grace 1h`, or
  `PUT .../monitor/schedule`). When no run arrives in time, the project page shows the
  monitor as overdue and webhooks subscribed to monitor events receive one
  `monitor.stale_opened` event; the next run sends `monitor.stale_resolved`. The
  `deliver-webhooks` service checks schedules on every pass; `vectraudit-cloud
  check-monitors` does it once, for cron. Migration 0011.
- Failing rules in the workbench: under a failing comparison, each rule says who may
  accept it under the comparison's policy (engineer or owner, and for how long) or why
  nobody can. **Check accepted regressions in the hosted project** lists the connected
  project's audited exceptions against those rules: covered, expired, used up or revoked
  (blocking again), and what recording the comparison there would show ("fail, accepted
  by exception", never pass) when both judge under the same policy. Read-only: the local
  verdict never changes, and exceptions are still granted only in the hosted project.
- One reusable CI step: `vectraudit init` and workbench release exports now write
  `.github/actions/retrieval-check/`, which installs the pinned release, records the
  target branch and the pull request on the same runner, checks them and uploads the
  report. Both generated workflows call it as a single step. Each side's secrets
  (`baseline-env`, `candidate-env`) reach only that side's record command, and the GitHub
  token only `check`. `vectraudit init --ci-only --force` refreshes only the `.github/`
  files when upgrading.
- A/A calibration in the workbench: under the release policy picker, choose 2-10
  recordings of the unchanged setup to see false alarms by rule, failures that are not
  noise, and each proposed threshold with the noise behind it. Then save the draft as a new
  policy version; nothing is applied silently. Calibration (CLI and workbench) now reports
  configuration differences between the recordings, and says when they are not A/A.
- Readable document titles: findings and regression cases show document titles beside IDs,
  from a corpus document's `title` or `metadata.title`. Titles join from the run's own
  saved benchmark corpus; they are withheld when the run used a different corpus and
  marked unverified when the run recorded none. They are never written to runs, checks or
  cases. A shared case carries its cited documents' titles only with explicit text sharing,
  and the hosted case page shows them, or says why it can't. The starter example now has
  titles.
- Share from the workbench: a **Share with hosted project…** panel on regression cases,
  frozen benchmarks and saved policies previews the destination, what is sent, what stays
  local and the size. Question text is shared only when opted in, and the panel shows it
  first. The upload happens only after an explicit confirmation, uses the same projection as
  `workbench share` and links to the hosted record. The hosted credentials stay in the
  server's environment.
- Recurring problems on the hosted project: questions that failed in several checks on the
  current benchmark (regressed, critical or safety), with "failed in N of M", whether and
  for how long they still fail, and links to their shared regression cases. Question text
  appears only from cases shared with text. Shown on the project page, at
  `/app/WORKSPACE/PROJECT/recurring` and from `GET .../recurring`. It reads the decision
  ledger, whose summaries (version 6) now keep the failing question IDs.
- Opt-in non-inferiority policy: with `"non_inferiority": true`, a suite-level `max_drop`
  rule passes only when the whole 95% interval of the change stays above the allowed drop.
  An interval reaching past it fails as inconclusive with its own wording, and a clear drop
  as beyond tolerance. Reports, ledger summaries (version 5) and lead summaries state the
  decision. Calibration sizes the margin from the A/A lower bound, the optimizer does not
  exclude on an inconclusive screen, and the workbench editor offers it as one of three
  ways to judge allowed drops. Existing policies keep their hashes.
- Cohort false-alarm control. Each check reports how many cohorts and cohort rules it
  judged and how many failed (`cohort_judging`, a "Cohorts:" report line, the hosted
  decision summary), and warns from 5 rules judged without control. A new policy option
  `cohorts.control: "bonferroni"` fails a cohort `max_drop` only when its
  multiplicity-adjusted interval lies beyond the limit. Policies without it keep their
  hashes. Lead summaries flag an uncontrolled cohort failure as possibly chance, while the
  failure still stands.
- `vectraudit workbench preview MANIFEST` shows the pipeline calls and spend a run,
  optimization or monitor would make, without opening any adapter. Cost per call is measured
  from an earlier run's adapter-reported `cost_usd`, declared with the new manifest field
  `cost_per_call_usd` (outside the candidate identity), or reported as unknown, never as $0.
  `workbench run`, `optimize` and `monitor` take `--max-calls` and `--max-spend` and refuse
  to start over budget.
- Project webhooks: owners send each release decision, and each scheduled-monitor alert
  and its resolution, once to a signed JSON endpoint or a Slack incoming webhook. The
  payload has a headline, verdict and dashboard link only. Retries back off over about 8
  hours. Webhooks accept https public endpoints only, never follow redirects, and can be
  tested, rotated and removed; each change is audited. `vectraudit-cloud deliver-webhooks`
  (a new compose service) sends them. Migration 0010 adds `webhooks` and
  `webhook_deliveries`.
- Scheduled monitor runs in hosted history: `vectraudit workbench monitor MANIFEST cloud:main
  --upload` compares with the pinned hosted baseline under the project policy and records a
  check marked `monitor`, with corpus, configuration and result drift. Monitor runs appear
  labelled in the timeline, trends and summaries. A derived monitor status
  (`GET .../monitor` and the project page) reports when an alert opened and which run
  resolved it, with one stable alert ID per failing streak. Migration 0009 adds the
  `trigger` column to checks and decisions.
- A release view for the engineering lead, read from the decision ledger so it outlives run
  retention. Each decision gets a plain-language summary (what changed, why it matters,
  what is uncertain, what to do), shown on the project page and on its own page, with a
  Markdown download. The trends page charts quality and p95 latency against the baseline
  for each benchmark version and marks policy changes. Both are also in the API
  (`.../decisions/CHECK_ID/summary`, `.../trends`), and `vectraudit cloud summary CHECK_ID`
  prints the Markdown, for example into `$GITHUB_STEP_SUMMARY`.
- `vectraudit workbench share WORKSPACE KIND ID` uploads one saved regression case,
  benchmark snapshot or policy revision to a hosted project as an allowlisted projection
  (`--preview` shows it offline; question text only with `--share-query-text`). Revisions
  are immutable; the dashboard lists them under **Shared cases** for a second engineer or
  lead; they survive run retention, are exported and go with their project.
- Quality metrics now average every execution within each query, retaining per-repeat
  scores and rankings. The workbench can inspect individual repeats and changed pipeline
  traces. Metric contract v2 requires re-recording both sides of older comparisons;
  family bootstrap sampling and all-execution safety checks remain in effect.
- `vectraudit workbench optimize --policy POLICY --baseline NAME` screens candidates against
  the baseline under the release policy and approves a candidate only if the policy passes on
  held-out questions; results are labelled approved, not approved, baseline remains best or
  exploratory only, and a quality tie keeps the baseline.
- A/A calibration: `vectraudit calibrate RUN... --policy policy.json` compares recordings
  of an unchanged system, counts false alarms by rule, and drafts a policy that only raises
  noise-driven thresholds; critical, safety and absolute-floor failures are reported, never
  loosened.
- Audited exceptions: an approver can accept one named failing rule of a hosted check with a
  reason, owner and expiry, as the policy's new `exceptions` block allows. Checks whose
  failures are all covered read "fail, accepted" (exit code 0, neutral GitHub check), never
  pass. Safety failures need the owner or cannot be accepted. `vectraudit cloud accept`,
  `cloud exceptions` and `cloud revoke-exception`; the dashboard shows and grants them.
- Hosted decision ledger: each release check records a compact decision that is kept after
  retention deletes its runs and check. The project page shows a release timeline of
  decisions and baseline pins, also available from `GET .../decisions`; the purge records
  missing decisions first, and `vectraudit-cloud backfill-decisions` records older checks.
- Request contract: list-valued `context` (such as user groups), list and numeric-range
  `filter` values, and conversation `history` in datasets, imports, permission scenarios,
  connection tests and document lookup. Existing dataset versions are unchanged.
- Optional source/chunk identity on hits and declared evidence coverage on results; an
  incompletely observed ranking fails the query instead of passing.
- Hosted uploads send an allowlisted projection of each run (`vectraudit cloud preview`
  shows it without credentials or network access); query text and history need
  `--share-query-text`. The service re-projects every upload, and `check cloud:<name>`
  compares projections on both sides.
- Release distribution: wheel-only release staging with SHA-256 manifests and one shared
  installer in `init` and workbench exports. CI pins version and checksum and verifies
  package identity before pip runs.
- Exported release checks carry `concurrency` and `max_rps`; in CI the approved values run
  both sides so latency stays comparable. Serial exports are unchanged byte for byte.
- Guided benchmarks hold up to 1,000 questions. Pipeline run files are written as compact
  JSON (about a third of the size), the per-run limit is 64 MiB, and the run list loads
  summaries, fetching a run's questions only when inspected.
- Concurrent pipeline runs: per-candidate `concurrency` (up to 32 queries in flight) and
  `max_rps` rate limits in the workbench manifest, with results identical to serial runs,
  a shared retry budget, and cancel/resume preserved. Release checks compare latency only
  between runs with equal concurrency.

- Automatic retries for transient pipeline failures (timeouts, dropped connections, HTTP 429
  and the new `http_unavailable` for 502/503/504), with exponential backoff, `Retry-After`
  support and a per-run budget. Every retry is recorded in the run; a query that still fails
  keeps its cause and blocks the release check. `workbench run --max-attempts` and
  `--retry-budget` adjust or disable it.
- Independent query families: optional `family_id` groups related rows (permission
  scenarios inherit their source question's family). Quality metrics weight families
  equally, intervals resample families, and policy minimums count families. Reports,
  preflight and the guided comparison show rows and families; individual safety and
  critical assertions are unchanged.

- Reference support-search case study with actual BM25 ranking, measured stage latency,
  tenant/current-document filters, independent baseline/candidate/fixed source revisions,
  and guided/exported CLI verdict parity. Versioned fictional documents and varied questions
  include proposed judgments explicitly awaiting human review. Installed-wheel CI preserves
  the generated reports, source revisions, input hashes and reproduction records.
- Reference-search browser coverage verifies failing repeat evidence, stage attribution,
  export gating and the downloaded fixed release, with policy/metric parity against CLI
  reports. CI retains desktop/mobile screenshots and a Playwright trace.

- Release rehearsal (`examples/release_demo.py`): synthetic improving-average
  regression, a critical miss on repeat 2, and a passing fix. The installed-wheel smoke
  now exercises guided comparison, export, independent checkout execution and JSON/HTML/
  Markdown reports, checking policy and verdict parity and missing-benchmark rejection.
- Interrupted workbench restart/resume browser coverage in the main and tagged-release CI.
- Durable evaluation checkpoints with browser/CLI resume, explicit failed-query retry,
  and preserved attempt history. Critical-question gates inspect every recorded repeat
  and prior attempt; missing repeat evidence cannot pass.
- Versioned release policies shared by guided comparison, case verification and exported
  CLI/CI checks; exports bind a frozen benchmark and approved policy to pipeline execution.
- Explicit pipeline connection diagnostics with bounded live execution and actionable
  capability/error results in the workbench.

- Registered document lookup for passage review: fetch bounded, context-scoped passages
  without importing a full corpus, inspect content versions, and reject mismatched snapshots.

- Critical-question release assertions: require a document within a specified rank, edit and
  export rules from the workbench, and inspect assertion evidence in JSON/HTML/Markdown reports.
  Missing queries and insufficient retrieval depth cannot silently pass.

- Connected passage-review queues in the guided benchmark editor: pool actual baseline and
  candidate results, prioritize unjudged disagreements, grade local passages, and return from
  comparison findings. Queues enforce exact exploratory versions, preserve irrelevant/span
  judgments, report missing text and failed rankings, and reveal source/rank after grading.
- Guided passage grading with durable local corpora and separate irrelevant judgments;
  CSV/JSON import previews and deduplicated incident review without inferred labels.
- Permission scenario builder for tenant contexts, allowed/forbidden documents and no-answer cases.
- Immutable benchmark snapshots and content/metadata inventory comparisons that queue stale
  labels for human review without rewriting existing versions.
- Persistent regression cases with owners, notes, evidence history, Markdown issue summaries,
  measured fix verification and explicit recurrence checks. Guided runs reload after restart.

- LangChain and LlamaIndex retrievers as workbench pipelines
  (`vectraudit.integrations.retrievers`): compression retrievers and postprocessors are
  recorded as real stages, so losses are attributed to the reranker that caused them. A
  Python adapter module beside the manifest is importable without installing it.

- `vectraudit dataset import --format beir|trec|ragas|deepeval` imports labelled
  benchmarks teams already keep. Ragas/DeepEval reference passages given as text are
  located in a `--corpus` file; unlocated and ambiguous passages are reported, never
  guessed. JSON exports (LangSmith, Langfuse) import through dotted column paths.

- Retrieval workbench: Python/HTTP pipeline adapters, DAG stage evidence, local BM25/vector
  fusion and phrase reranking, full-pipeline run artifacts and a standalone browser UI.
- Explicit no-answer and tenant-context dataset assertions, forbidden-document release
  gates, benchmark coverage/judgment queues and bounded held-out candidate optimization.
- Frozen scheduled checks with separate corpus/configuration/result drift and local history.
- Project access maps, configurable bulk-export/retention governance, schema migration 0005,
  and enterprise authorization-code/PKCE sign-in via a configured verified-userinfo provider.
- Runnable workbench example, browser regression script and deployment/recovery guidance.

- Offline `vectraudit doctor` for installation, connection, secret presence, dataset and
  policy readiness, with JSON output and `--strict` for CI; no network or model loading.
- Local source-document labelling with pooling, human grades and spans, optional confirmed
  suggestions, annotator agreement, browser review/resume/status and dataset download.
  Task transactions protect concurrent writers and stale tabs; frozen exports are preserved
  unless `--force` is explicit.
- Installed-wheel smoke coverage from annotation through `record` and `check`, and a repeatable
  Chrome labelling regression in CI.

- **Release checks:** `vectraudit dataset validate`, `vectraudit record` and
  `vectraudit check` compare a baseline and a candidate retrieval setup on a versioned,
  labelled dataset and return pass (0), error (1), fail (3) or not comparable (4), with HTML,
  JSON and Markdown reports and a GitHub job summary. Connectors share one contract with
  declared capabilities and typed errors. See `docs/release-checks.md`.
- **Pinecone and Weaviate connectors:** Pinecone over its REST API (pinned version, no extra
  dependency; black box: no exact reference) and Weaviate (`vectraudit[weaviate]`: named
  vectors, tenants, id property, flat-index exact reference). Both pass the release-check
  acceptance suite; `vectraudit init --backend pinecone|weaviate`.
- **Experiments** (`vectraudit experiment run`): compare embedding models, chunkings and
  indexes on one labelled set at document level (labels on documents or text spans survive
  re-chunking), with paired intervals against the leader, ties called out, cohort winners
  and costs; every candidate is a normal run file for release checks. See
  `docs/experiments.md`.
- **Security hardening:** route audit test for tenant isolation, threat model, rate limits on
  failed authentication, workspace export and deletion, user deletion, member management and
  single-use invite links in the dashboard, personal token settings, dependency scanning in
  CI, incident runbook with `revoke-access` and `audit` commands.
- **Vectraudit Cloud** (`vectraudit[cloud]`, `vectraudit-cloud`): the hosted control plane.
  Workspaces with owner, engineer and viewer roles; project-scoped runner tokens; run upload
  (idempotent); pinned baselines and project policies; server-side checks with the CLI's
  verdict; run and check history; private reports and optional signed share links; a
  dashboard with GitHub or token sign-in; plans, quotas, retention and usage export; Docker
  Compose deployment with backup and restore scripts. See `docs/cloud-operations.md`.
- **Investigation:** per-query backend evidence (FAISS IVF miss reasons, pgvector query
  plans) and diagnoses with evidence levels (verified, supported, hypothesis) in every report.
- **Datasets:** `dataset import` (CSV/JSONL with column mapping and typed filters),
  `dataset embed` (records the model in a dataset header), `dataset diff` and `dataset stats`
  (label coverage, cohort sizes and readiness warnings).
- **Starter kit:** `vectraudit init --backend faiss|qdrant|pgvector` scaffolds `retrieval/`
  and a pull-request workflow; a 15-minute guide; a reproducible before/after case study on a
  real RAG corpus (`examples/release_check_demo.py`).
- **GitHub:** `check --github-check` publishes a check run and `--github-comment` keeps one
  pull-request comment up to date, using the job's `GITHUB_TOKEN`.
- **Connectors:** FAISS (index files; raw vectors or a flat index as exact reference),
  Qdrant (`vectraudit[qdrant]`: named vectors, payload filters, `hnsw_ef`, exact reference)
  and PostgreSQL + pgvector (`vectraudit[pgvector]`: read-only sessions, statement timeouts,
  filter columns, `hnsw.ef_search` / `ivfflat.probes`, exact reference, query plans).

### Fixed

- Editing a policy in the workbench no longer drops its `exceptions` block.
- `vectraudit workbench run` works when the output folder sits below a symlinked system
  folder, such as macOS `/tmp` or `/var`. Links inside folders Vectraudit manages are still
  refused.
- Cancelling a run during a retry backoff no longer records the in-flight query as a
  `pipeline_error` failure; the attempt stays interrupted and is retried on resume.

### Changed

- Release-policy minimums now count measured pairs for each quality metric. Sparse cohort
  metrics are reported without judging, and bootstrap memory is bounded for large suites.
- Dataset statistics count positive span labels; embedding retains spans and diff reports
  span-only changes. Keyboard grading targets grade buttons, avoiding hidden question fields.

- Renamed the project from faissight to Vectraudit. The Python package, CLI command,
  environment variables (`VECTRAUDIT_*`) and cache directory (`~/.cache/vectraudit/`) all
  use the new name. An existing `~/.cache/faissight/` (or `$XDG_CACHE_HOME/faissight/`) is
  moved to the new location on first use, keeping projections and run history.
- The wheel ships `THIRD_PARTY_NOTICES.txt` for the open-source packages bundled in the UI.

## [0.1.0] - 2026-10-03

First public release.

### Added

- **Getting started:** `faissight serve INDEX` opens the web UI; `faissight demo` builds a
  RAG demo (12,000 Apache-2.0 passages, MiniLM embeddings, IVF-Flat, IVF-PQ and HNSW) and
  opens it; `faissight.launch(...)` does the same from Python and Jupyter (JupyterLab,
  VS Code, Colab and JupyterHub proxies). Python 3.10 to 3.13.
- **Index support:** Flat, IVF-Flat, IVF-PQ, IVF-SQ and HNSW (Flat/SQ/PQ storage), through
  IDMap/IDMap2, PreTransform (PCA, OPQ) and Refine wrappers. Binary, GPU and FastScan
  indexes load with basic stats. User ids are preserved across the full int64 range in the
  API, links and exports.
- **Query explorer:** search by text, stored id, held-out evaluation query or vector against
  exact ground truth, with a reason for every missed neighbour (cell not probed,
  quantization, transform, ranked out), the smallest nprobe that finds them all, a
  probe-order chart, an optional exact-rerank experiment, shareable URLs and CSV/JSON export.
- **Tuner** and `faissight sweep`: recall@k and latency across nprobe or efSearch, with 95%
  recall intervals, per-query recall and the worst queries (one click to explain each), the
  cheapest setting for a target recall and optional p95 latency budget, suggested next steps
  backed by the measurements (including IVF probe coverage), a "How far to trust this"
  checklist, a copyable snippet, and cancellation. Exit codes gate CI on the target.
- **Saved runs and baselines:** `sweep --save`, `sweep --baseline`, `faissight runs diff`
  and the Tuner's **Save run** / **Compare with a saved run** keep a sweep as validated JSON
  and flag recall drops and p95 growth per setting, or say plainly when two runs aren't
  comparable (different queries, metric or corpus).
- **Compare** view and `faissight compare`: indexes over the same vectors measured on
  identical queries and ground truth: recall with intervals, mean/p95 latency, serialized
  size and per-query neighbour changes.
- **Relevance** view and `faissight evaluate`: labelled judgements (JSONL) give recall, MRR
  and nDCG@k before and after exact reranking, per query, with CSV/JSON export.
- **Run history:** finished sweeps, comparisons and evaluations are kept in
  `~/.cache/faissight/history/` (newest 100) across restarts; rename, download or diff them.
- **HNSW graph:** a layered 3D view and an animated, reconstructed search trace that matches
  FAISS's own results.
- **Quantization:** reconstruction error, compression ratio and near-pair distance fidelity
  for PQ/SQ codes.
- **Overview** (list sizes, imbalance verdict, largest lists, a "Diagnose my index" guide)
  and **Cluster map** (PCA/UMAP in 2D/3D, up to 50,000 stratified points, click a list to
  read its chunks).
- **Large indexes:** `--mmap` memory-maps raw vectors; the Overview reports memory costs.
  HNSW inspection doesn't copy the graph or vectors, background work is bounded and
  cancellable, and projections are cached on disk (`faissight cache info | clear`).
- **Public demos:** a read-only `--demo-mode` with capped workloads, and a Hugging Face
  Space image (`deploy/hf-space/`).
