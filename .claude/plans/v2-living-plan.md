# Grimoire v2 — Plan

> **This file is the single v2 plan.** It merges the living plan doc (snapshot of 2026-10-21) with every decision made since, through 2026-12-03. The external living doc is retired: edit this file, nowhere else. Site-specific facts (hostnames, endpoints, named policies) live in each site's own profile, outside the repo (§ Site profiles).

## Overview

### How to use this plan

v1 (Phases 0–7) is the shipped baseline, tagged at `80147e9`. v2 is split into four regions. Each is built around one or two interface contracts, so the regions can be developed in parallel:

- **R1 · Harvester interface:** contract C1. Harvester itself lives in its own repo (D33).
- **R2 · Storage, retrieval, cartography:** Grimoire's core, up to contract C2, the Retrieval API.
- **R3 · Model ports:** contract C3 (LLM port) and C5 (decision-model port).
- **R4 · Runners:** contract C4, batch work on local, HPC CPU, HPC GPU or cloud runners.

The rules:

- **Decisions** change only by adding a row that supersedes the old one.
- **Acceptance criteria** are oracle checks, eval scores or conformance suites, written before the code.
- **Schema changes** are reviewed table by table with Rodrigo as they are written (CLAUDE.md rule 5).
- **Retrieval design is open.** New techniques, trained models, graph methods and extra layers are all in scope. The eval set decides what ships (D40).
- **Sections marked *Exploration*** are hypotheses to test, not commitments.
- **Every milestone carries a gate type:**
  - `auto`: tests and evals decide.
  - `human`: Rodrigo reviews and approves.
  - `site`: needs probes or people at a deploying site.

  Automated workflows stop at `human` and `site` gates.

### Context and goals

Grimoire v2 turns a personal literature server (15.5k items) into the information layer for an institutional research-library RAG. The institutional corpus starts at **about 1.4M papers from Elsevier alone**, with more publishers to follow. The personal deployment keeps running on a NAS from the same code.

**Where things stand (2026-12-03):**

- **v1:** Phases 0–7 done, 309 tests passing, 15,547 items and 42 GB migrated from Zotero. The heavy compute has not run on the real library: 0 chunks, 0 embeddings, 2 GROBID TEI artifacts.
- **Harvester prototype:** an earlier Elsevier harvester (`elsevier_access`, May 2026) exists. Its inventory lists 1,382,569 Elsevier articles across 72 journals:
  - 99.6% have a DOI.
  - About 220k are from before 2000.
  - Only 2 have been downloaded; the rest is metadata.
  - The site has an institutional TDM token with data-mining authority.
- **Compute probed at the pilot site:**
  - A CPU cluster and a GPU cluster (H200), both Slurm with Apptainer, sharing one home filesystem.
  - A GPU workstation (DGX Spark) on a restricted network.
  - An LLM gateway (LiteLLM) to Claude, GPT and OpenAI embedding models.

**Two deployments, one codebase:**

|  | Personal (NAS) | Institutional (intranet server) |
| --- | --- | --- |
| Owner | Rodrigo | the hosting institution's library |
| Corpus | ~15k curated items (Zotero) | publisher archives via TDM APIs and SFTP; ≥1.4M papers |
| Scale | ~15k items, ~1M chunks | ~1.4M+ papers, ~60–70M chunks (estimate) |
| Users | one | staff on the internal network, no access control |
| LLM access | Anthropic API, direct | the site's LiteLLM gateway, Anthropic Messages format |
| Batch compute | local, or rented GPU | HPC CPU and GPU clusters (Slurm), optionally AWS |
| Clients | Claude Code | Claude Code, other MCP clients, a future chatbot |

Neither deployment queries the other, and no institutional content ever reaches the NAS (D37).

**v2 must deliver:**

1. Ingest at journal-archive scale from Harvester payloads, idempotently.
2. Store literature at every granularity, with provenance from any retrieved unit back to the most specific anchor available (D29).
3. Retrieval in three modes (raw, filtered, curated) over MCP, web UI and OPDS.
4. Batch compute that runs unchanged on local, Slurm (CPU or GPU) or AWS-style runners.
5. A navigable map of the corpus for routing and big-picture questions (*Exploration*).
6. The v1 quality bars on dedup, metadata and recall, held at the new scale, measured by a domain retrieval eval (E0).

### Scope and non-goals

Grimoire and Harvester are Rodrigo's personal open-source projects (MIT). Each site runs its own deployment; site configuration, secrets and site profiles stay with that site, never in the repo.

**In Grimoire core:** everything generic:

- identification, dedup, parsing orchestration, chunking, embedding, indexing, storage, provenance;
- retrieval modes, the runner interface, the model ports;
- MCP, web UI, OPDS;
- extension points: payload sources, artifact kinds, runners, LLM and decision-model providers.

**Outside the Grimoire repo:**

- Harvester (its own repo, D33).
- Per-site configuration, secrets, publisher credentials and site profiles.
- Query-layer clients such as chatbots.
- HPC wrappers specific to one cluster.

**Non-goals for v2:**

- Access control or multi-tenancy. Each site serves content inside one network; the NAS has one user.
- Any exposure outside the institution of publisher content or anything derived from it: text, chunks, vectors, or models trained on it (D37).
- Answer generation inside Grimoire. Grimoire returns evidence; the client writes answers. Exception: map summaries for big-picture questions.
- Federation between deployments.
- Training an answering LLM. Training effort goes to retrieval (embedders, rerankers, decision models) and extraction.
- A dedicated graph or vector database, unless Postgres measurably fails a performance oracle.
- Per-chunk LLM extraction across the whole corpus (full GraphRAG indexing).
- Designing the query layer. Scope ends at C2; Claude Code is the first consumer.

### Architecture

Grimoire is the information layer. Harvester acquires, Grimoire stores and serves, and Grimoire reaches models and compute only through its ports:

```
 publishers ──TDM API / SFTP──▶ Harvester (own repo, own DB, staging)
                                    │  C1 · Payload API: announce; Grimoire pulls files by sha256
                                    ▼
 consumers ◀──C2 · Retrieval API── Grimoire ──▶ Postgres (pgvector, pg_search) + file store
 (Claude Code via MCP,              │
  later chatbots)                   ├── C3 · LLM port ──────▶ LiteLLM gateway | Anthropic API
                                    ├── C5 · decision port ─▶ decision-model service
                                    ├── extraction service (OCR, body, MathML; also a C4 job)
                                    └── C4 · job contract ──▶ runners: local | slurm-cpu | slurm-gpu | aws-batch
```

- **On the NAS** there is no Harvester. Local ingest paths build C1 manifests internally, the runner is `local`, and the LLM adapter points at the Anthropic API.
- **On the institutional server:**
  - Harvester runs beside Grimoire, plus an optional DMZ edge.
  - The LLM adapter points at the site gateway.
  - Batch work goes to the HPC clusters.

### Interface contracts at a glance

Each contract is a versioned spec with fixtures, a mock of the other side and a conformance suite.

| Contract | Between | Transport | Spec lives in | Defined in |
| --- | --- | --- | --- | --- |
| C1 · Payload API | Harvester → Grimoire | HTTPS + JSON; Grimoire fetches files over HTTPS | `contracts/src/grimoire_contracts/payload/v1/` (OpenAPI + JSON Schema), packaged as `grimoire-contracts` | R1 |
| C2 · Retrieval API | Grimoire → any consumer | HTTPS + JSON; MCP is a thin adapter | `contracts/retrieval/v2/` (OpenAPI) | R2 |
| C3 · LLM port | Grimoire code → LLM providers or gateways | in-process Python interface; adapters speak Anthropic or OpenAI-compatible HTTP | `src/grimoire/llm/port.py` + `contracts/llm/` (task schemas) | R3 |
| C4 · Job contract | Grimoire dispatcher → runners → job containers | JobSpec / result JSON; OCI images under Docker or Apptainer | `contracts/jobs/v1/` (JSON Schema) | R4 |
| C5 · Decision port | Grimoire code → decision-model service | in-process Python interface; adapter speaks HTTP + JSON | `src/grimoire/decide/port.py` + `contracts/decide/` (task schemas) | R3 |

`contracts/` stays in the Grimoire repo and is published as a versioned package, `grimoire-contracts`: schemas, fixtures, mocks and conformance tests. Harvester pins a version of it (D33).

### Cross-cutting conventions

| Topic | Convention |
| --- | --- |
| File identity | `sha256` of the bytes, lowercase hex; the same hash names the file in Grimoire's store, in manifests, in job inputs and in Harvester's staging |
| Record identity | Grimoire IDs are UUIDv7. External IDs (DOI, PII, OpenAlex, publisher IDs) travel in an `identifiers` object, never as primary keys |
| Idempotency | every write carries a client-chosen key (`payload_id`, `job_id`, `request_id`). Repeating it with the same body returns the original result; a different body returns `409` |
| Time | RFC 3339 UTC timestamps (`2026-10-14T18:03:00Z`) |
| Errors | one envelope: `{"error": {"code": "manifest_invalid", "message": "…", "details": {}, "request_id": "…"}}`. Codes are stable strings; messages are not |
| Versioning | major version in the path or a `*_version` field. Within a major version, changes are additive only |
| Auth | service-to-service bearer tokens, even on the intranet. The read-only Retrieval API may run without auth inside the site network, and never outside it (D37) |
| Specs | OpenAPI 3.1 for HTTP, JSON Schema 2020-12 for documents, in `contracts/` |
| Testing | each contract ships fixtures, a mock of the other side and a conformance suite that both sides run in CI |
| Models | every model Grimoire uses (embedder, reranker, decision model, LLM role) is named by an ID and a pinned revision. Any output it produces records that ID |

### Decision log

New rows go on top. A decision changes only by a new row that supersedes it.

- D1–D20 date from 2026-10-14, D21–D27 from 2026-10-20, and D28–D57 from 2026-11-17 to 2026-12-08.
- **Settled** means Rodrigo has agreed. **Proposed** means the plan argues for it and it awaits his explicit yes.

| # | Decision | Why | Status |
| --- | --- | --- | --- |
| D57 | E0's questions are written without a human writing step: a dynamic workflow of sub-agents role-plays researchers (role × expertise × question style) across three model families (Claude, GPT, Grok) via the site gateway, plus citing sentences from the corpus. No family grades its own questions. Rodrigo reviews one representative sample. Real user queries become a second layer once Grimoire is live | scales without a human in the middle; three families give a spread of wording and perspective, and their disagreements are worth knowing; Fable isn't available on the gateway (403) | Settled |
| D56 | **Licences are metadata, never a gate.** TDM terms are agreed with the publishers by the site's research library. Grimoire records each file's `license_id` and shows it, but never uses it to decide what a user may see, download or use, and gives no legal advice; users are bound by the research library's terms and take questions there. Missing or incomplete metadata, the licence included, never blocks ingest or display: the content is stored and the gap flagged in a report. D37 (internal use only) and D39 (model origins) stay: they are institutional policy, not licence mediation. Narrows D14 | the library owns the terms; gating duplicates its role and gets in users' way | Settled |
| D55 | **C1 v1 additions agreed in the H1 draft.** (a) A new record outcome, `attached`: a correction, retraction or withdrawal notice applied to its target (not `merged`, which is a duplicate work joining an item); D30's ledger gains it. (b) `xml_kind` gains `none`: fetched, and the publisher had no XML (D50). (c) `source.license_id` is optional on every channel; a publisher record without one is stored and flagged metadata-incomplete, never rejected (D56). (d) A too-large payload is `413 payload_too_large`, checked before the schema. (e) Error code `not_found` for `404`. (f) The manifest schema is closed: unknown fields give `422`; additions come as a manifest minor version | found while drafting the schema, fixtures and OpenAPI; each is tested by a fixture or the conformance suite | Settled |
| D54 | **Supersedes D23's role and handoff wording.** Roles: `harvester-grimoire` runs inside the enclave beside Grimoire and is the only role with pool and Postgres access; `harvester-dmz` is optional and runs outside, for parties who push to us. harvester-grimoire always pulls from the DMZ (rsync or SFTP over SSH). DMZ back end is one of: (i) harvester-dmz with notify; (ii) harvester-dmz, poll only; (iii) a bare SFTP drop, poll only, with completeness from a done-marker agreed with the sender ("unchanged for N minutes" is a logged fallback); harvester-grimoire needs write access on the drop to remove verified packages. The DMZ never sees the pool and holds publisher content only until harvester-grimoire has verified and fetched it (invariant 14, D37). Publishers we can pull from directly need no DMZ. NAS: no Harvester | a DMZ is needed only when someone pushes to us; a bare SFTP server is often what a site can offer | Settled |
| D53 | **C1 addition.** File URIs carry a scheme: `pool://<sha256>` inside an enclave, `https://` where storage isn't shared; Grimoire verifies sha256 either way. Re-delivering a `pool://` file whose sha256 Grimoire already references gives `duplicate`, adds no second ref and changes nothing else (invariant 5). Outcomes and the D30 ledger are otherwise unchanged. H2's fixtures cover both schemes; the mock side gets a temporary pool | same enclave means no copy; HTTPS stays for split deployments; answers R1's "HTTPS or shared directory?" | Settled |
| D52 | **Supersedes D34's staging layout; refines D4.** One content-addressed pool per enclave, layout `{root}/{ab}/{cd}/{sha256}` (v1's CAS layout). The path function and write rule (`{root}/tmp/<uuid>` → fsync → hash → rename; an existing target means identical bytes) live in `grimoire-contracts`. Harvester writes fetched files into the pool and records its ref; delivery moves no bytes, Grimoire verifies in place and adds its own ref. D4 becomes: Harvester drops its ref once every delivery referencing the file is terminal. A GC worker is the only deleter: a file goes only when its sha256 has zero refs, no non-terminal delivery references it, and it has been unreferenced ≥ 24 h. Invariant 2 applies within each schema; across schemas the pool deduplicates by construction. Service users share a group; directories setgid 2775 | Harvester and Grimoire share one enclave and one volume; copying ~136 GB between two stores buys nothing; two levels keep ~4M objects at ~60 per directory | Settled |
| D51 | **Supersedes D34's database part.** One Postgres server, four schemas, separate roles: `harvester` (written only by the harvester role), `grimoire` (written only by the grimoire role; the harvester role has no access), `c1` (versioned views over Harvester's data, e.g. `c1.works_v1`, owned by Harvester and part of contract C1; Grimoire's only grant on Harvester data is SELECT on `c1`), and `pool` (`refs(sha256, owner, ref_id)`, each role inserts and deletes only its own rows via row-level security). D34's XML classification is unchanged. harvester-dmz never connects to this server and keeps its own local store | one server to run and back up; separate roles keep migrations independent; views make Harvester's data a contract, not a back channel (also gives citation lookup without HTTP, see R1 open questions) | Settled |
| D50 | Elsevier fetch: for every work, Harvester fetches the full PDF (Object Retrieval, `<eid>-main.pdf`) **always**, plus the article XML of whatever kind exists, recording the kind (`structured`, `raw`, `partial`, `metadata_only`, `none`). The PDF is fetched even when structured XML exists | the PDF is ground truth for evaluating, and possibly training, OCR and PDF → XML models (D35, R2 extraction); ~2–4 MB and 2 requests per work | Settled |
| D49 | Elsevier inventory source: ScienceDirect's Article Metadata API (by ISSN and publication date, per year) lists what can be fetched. Scopus stays the source of catalog data (serial titles, source IDs, coverage) and citation counts. Works are keyed by the **unformatted** PII so the two join. Inventory always pages by cursor | ScienceDirect lists what the token can actually retrieve (PNE: 6,719 works vs Scopus's 6,462; 6,368 in both); ~2% of the prototype's keys were formatted old PIIs; offset paging on Scopus repeats and skips works | Settled |
| D48 | The Elsevier adapter talks to the APIs with plain `requests` (same headers, same rate limit as the prototype); `elsapy` is dropped | removes a dependency that only wrapped HTTP calls and pinned `urllib3<2` | Settled |
| D47 | At the pilot site the `slurm` runner uses `posix` staging. Only login nodes reach the network; compute nodes see only the shared filesystems. The dispatcher stages inputs, model weights and `.sif` images into a shared directory over SSH to a login node, and collects outputs the same way. Jobs make no network calls, so any LLM work (e.g. E3's context lines) runs from the server, not inside a job. The runner's submit backend is pluggable, so a REST submission API can replace SSH later without changing C4 | confirmed by the site 2026-12-03; slurmrestd isn't available, and the DOE HPC REST API currently needs a 12-hour token issued by hand | Settled |
| D46 | Add milestone **S0 · Postgres trial**: run the ParadeDB image (pgvector + pg_search) on the NAS hardware and stand up a Postgres test harness for the suite, before S1 | the NAS CPU (Xeon E3 v1/v2) lacks AVX2, and some prebuilt Rust binaries assume it; D8 is still a proposal; 309 tests run on SQLite today | Proposed |
| D45 | First Elsevier targets are Progress in Nuclear Energy (6,330 articles), Annals of Nuclear Energy (12,686) and Nuclear Engineering and Design (17,854), ~37k in all. Progress in Nuclear Energy is the S5 pilot journal | the journals Rodrigo uses most; PNE is small, spans scanned and modern years, and both prototype fixtures come from it. NSE (the old example) is not an Elsevier title | Settled (targets), Proposed (pilot) |
| D44 | The `slurm` runner submits over SSH to login nodes (`sbatch`, `sacct`); a site may declare several Slurm targets (CPU and GPU). The dispatcher picks one by the job's `resources` | probed at the pilot site: no slurmrestd; one CPU cluster and one GPU cluster with shared storage | Settled (by probe, D27) |
| D43 | **Teacher → student.** Large or restricted models (research-only licences; on the restricted workstation, Chinese-origin models if allowed) act as teachers: they label, rerank and mine negatives. Grimoire serves smaller students trained on those labels. Includes a small CPU query encoder aligned to the document encoder | the serving host has no GPU; restricted models can still improve what ships; distillation keeps ~92–98% of teacher quality in published results | Proposed |
| D42 | Retrieval is layered: L0 map routing, L1 papers, L2 passages within candidates, L3 cross-encoder rerank, L4 LLM curation. See R2 § Retrieval layers | each layer is separately measurable and replaceable; matches the strongest published systems for science | Proposed |
| D41 | **Supersedes D26.** The chunk embedder is chosen by experiment E1 on the domain eval set. The chunk text format, including contextual prefixes (E3), is fixed before any large backfill | re-embedding 60M+ chunks is the costliest mistake; the context format changes every vector | Settled |
| D40 | The retrieval design is open to any technique: new models, trained replacements, graph methods, extra layers. The domain retrieval eval (E0) is built first, and each technique ships only if it beats the current baseline there | lets the plan improve without arguing from taste; v1's 20-query oracle is too small to decide anything | Settled |
| D39 | **Model rules.** (a) Licences limited to non-commercial or research use are acceptable: the project is internal and non-commercial. (b) Each site profile declares which model origins may run on each compute target. At the pilot site, Chinese-origin models (including fine-tunes of Chinese base models, and teacher-only use) are not allowed on the HPC clusters. The restricted workstation awaits a cybersecurity answer. (c) A model fine-tuned from a Chinese base stays Chinese. Only a non-Chinese student trained on a Chinese model's labels may move to a restricted target, and only if cybersecurity allows. (d) The NAS has no origin restriction | institutional policy at the pilot site; Rodrigo's own rule for (c) | Settled |
| D38 | TDM rights are settled with the publishers: data mining, embedding and model training are permitted under the agreements. Q7 is closed. Rights are not re-litigated in this plan | the institutional token carries data-mining authority | Settled |
| D37 | **Internal use only.** Publisher content and everything derived from it (chunks, vectors, summaries, trained models) stay inside the institution's network. No institutional content is ever copied to the NAS | the publishers' condition for allowing embedding: no competing with them | Settled |
| D36 | A **decision-model port (C5)**: small trained classifiers that return a label and a calibrated confidence over HTTP. Each task has a confidence band; only the uncertain band escalates to an LLM task through C3 | cheap, fast filtering for cartography, entity mentions, section types and passage pre-filtering; dedup already works this way | Proposed |
| D35 | Extraction (OCR, body extraction, MathML → LaTeX, formula and table recognition) is its own service and image, separate from Harvester. It runs as an HTTP service for new arrivals and as a C4 job for backfills | Harvester stays a plain acquisition server; extraction needs GPUs and heavy dependencies Harvester shouldn't carry | Proposed |
| D34 | Harvester is a scheduled, unattended server with its own Postgres database (never shared with Grimoire) and a content-addressed staging store. It never parses, OCRs or embeds. Its one content judgement is classifying fetched XML as structured, raw, partial or metadata-only | the prototype's 1.38M-row SQLite will be written by a scheduler, the C1 client and a file server at once; classification decides whether the PDF must also be fetched | Settled (XML classification and the no-parsing rule); database and staging parts superseded by D51, D52 |
| D33 | **Supersedes D21.** Harvester lives in its own repo. `contracts/` stays in Grimoire's repo and is published as the `grimoire-contracts` package, which Harvester pins | different runtime (always on, holds credentials, may sit in a DMZ), no ML dependencies, release cadence follows publisher APIs; the conformance kit carries the shared contract | Settled |
| D32 | On the institutional server, Grimoire's `anthropic` adapter points at the site's LiteLLM gateway, which exposes the Anthropic Messages format. On the NAS the same adapter points at the Anthropic API directly. `openai_compatible` is for internal models or the gateway's OpenAI-format endpoints (e.g. embeddings) | the gateway already serves Claude Code this way; keeps structured output, and likely prompt caching | Settled |
| D31 | Vectors carry a model ID. An `embedding_models` registry holds name, revision and dimension. Vector columns have no fixed dimension; a check enforces that each vector matches its model's dimension. Paper vectors get one partial HNSW index per active model. Chunk vectors need no ANN index (D13 compares them exhaustively). Revises invariant 4 | the chunk model is chosen by eval (D41) and may change; models must coexist during a re-embed that takes weeks; deployments may use different models | Proposed |
| D30 | Invariant 1 is restated as a per-outcome ledger. Every C1 record and local ingest ends in exactly one outcome: `created`, `merged`, `new_version`, `duplicate`, `attached` (notices, D55) or `rejected`. Counts per outcome reconcile with `items`, `merge_history`, `files` and the payload log | the old form (items + merge_history = ingest records) breaks on `duplicate` and `new_version` | Settled |
| D29 | **Supersedes D5 and refines D25.** Provenance records the most specific anchor available, and degrades gracefully: page range (+ bbox) → paragraph → section or chapter path → item (title, authors). Each chunk stores an `anchor_level`. Every chunk resolves to an artifact, a file and an item. Page fields are nullable | plan for the best, prepare for the worst: XML has sections but no pages; some sources have no sections | Settled |
| D28 | The plan is one document: this file. The external living doc is retired. Site-specific facts go in site profiles outside the repo | two copies drift; the repo is public | Settled |
| D27 | How the runner reaches the HPC, and which API formats the LiteLLM gateway exposes, are settled by probes at the deploying site. Site-specific adapters and gateway config are built there | both depend on the site's network and services | Settled |
| D26 | ~~The chunk embedding model and its dimension are chosen on the retrieval eval set before any large backfill~~ | — | Superseded by D41 |
| D25 | Provenance granularity: paragraph or chunk → section or chapter → file (sha256) → paper or book; page range too when the source has pages | any result leads to where it came from; XML has sections but no pages | Settled; refined by D29 |
| D24 | Each publisher is a small Python adapter over a shared base. API key and institutional token live only in config. Elsevier first. Whether a config-only generic adapter is enough is decided after the second publisher | one publisher cannot show what is common | Settled (by D34's layout) |
| D23 | ~~Harvester is one codebase with roles: `all` (beside Grimoire) and `edge` (standalone in a DMZ, receiving SFTP drops or running a listener). The inner Harvester always fetches from the edge, after polling or a notification~~ | — | Superseded by D54 |
| D22 | Docker Compose is the deployment format at every site | TrueNAS runs it, and so does any Docker or Podman host | Settled |
| D21 | ~~One repo, two packages and two images (grimoire, harvester); `contracts/` shared; a test forbids Harvester from importing Grimoire code~~ | — | Superseded by D33 |
| D20 | Every plan made before 2026-10-14 is superseded; each old issue gets an explicit disposition | the vision and requirements changed | Settled |
| D19 | Grimoire's scope ends at the Retrieval API (C2); the query layer is designed later; Claude Code is the first consumer | Claude Code exists and is the primary target | Settled |
| D18 | The plan is split into regions, each built around versioned contracts with fixtures, mocks and a conformance suite | regions, including Harvester, can be built in parallel | Settled |
| D17 | The Retrieval API is HTTP + JSON; MCP is a thin adapter over it | one contract for Claude Code, chatbots and any UI | Proposed |
| D16 | LLM access goes through Grimoire's own port with two adapters (Anthropic Messages, OpenAI-compatible); no LiteLLM library dependency. Supersedes D10 | works directly or through any gateway, including LiteLLM | Settled (confirmed by D32) |
| D15 | Start with a small VM; scale up as utility is proven | cost follows proven use | Settled |
| D14 | The server stores the PDFs; ~~serving PDFs, excerpts and links follows each source's TDM terms~~ | negotiated with publishers | Settled; narrowed by D56: terms are the research library's, Grimoire doesn't gate on them |
| D13 | Two-stage retrieval: papers first, then chunks within candidate papers | avoids one ANN index over ~60M chunks; supported by LitSearch (full text hurts dense paper retrieval) | Proposed |
| D12 | Prefer publisher XML (MathML) over PDF parsing; keep GROBID for metadata and references; add a body extractor for equations | exact equations where XML exists | Proposed |
| D11 | Retrieval modes raw / filtered / curated; curated returns evidence, not answers | avoids paying for two LLM passes; curated matches PaperQA2's best-evidenced step | Proposed |
| D10 | ~~LiteLLM is Grimoire's only LLM client~~ | — | Superseded by D16 |
| D9 | No graph database: graphs are edge tables; graph analytics run offline as batch jobs | live queries need 1–2 hops; heavy work is offline | Proposed |
| D8 | Postgres extensions: pgvector for vectors, ParadeDB pg_search for BM25 | one store for relational, vector and keyword search | Proposed; S0 tests it |
| D7 | Postgres replaces SQLite on both deployments (approved 2026-10-14) | invariants become structural; concurrent writers; networked layers | Settled |
| D6 | Batch compute is push-based: Grimoire's queue → dispatcher → configurable runner (local, Slurm, AWS Batch) | pull workers would force an always-on AWS instance | Settled |
| D5 | ~~Full provenance: every retrievable unit resolves to a stored file and page range~~ | — | Superseded by D29 |
| D4 | Harvester is transient storage; it notifies Grimoire, and Grimoire is the permanent store of files and RAG units | one source of truth; Harvester stays simple | Settled; deletion mechanics refined by D52 |
| D3 | Three layers: Harvester (ingestion) → Grimoire (information) → Claude / chat clients (query) | separates acquisition, knowledge and answering | Settled |
| D2 | Independent deployments (personal NAS, institutional server) share one codebase; neither queries the other | sites have separate networks and corpora | Settled |
| D1 | Grimoire and Harvester are Rodrigo's personal projects; each site runs its own deployment | keeps the project independent of any one deployment | Settled |

### Deployment profiles

The same images and schema run everywhere. A profile is configuration only: runners, model endpoints, storage URIs, model rules and which features are on.

| Setting | NAS (personal) | Institutional server | Institutional HPC (batch only) |
| --- | --- | --- | --- |
| Services | Grimoire, Postgres, GROBID, translation-server, extraction (optional) | same + extraction service, decision-model service, dispatcher and collector. `harvester-grimoire` beside it, sharing Postgres and the file pool (D51, D52) | job images under Apptainer |
| Runners | `local` (or `aws-batch` / a rented GPU for a one-off backfill) | `slurm` CPU target, `slurm` GPU target, optionally `aws-batch` | — |
| LLM | `anthropic` adapter → Anthropic API | `anthropic` adapter → site LiteLLM gateway | — |
| Embeddings at query time | local CPU model | CPU query encoder (D43); gateway or GPU service as fallback | — |
| Model rules (D39) | no origin restriction | per site profile | per site profile |
| Files | ZFS dataset (default recordsize); Postgres on a `recordsize=16K` dataset | one shared content-addressed pool on a TB-scale volume (D52); SSD for Postgres | shared staging filesystem |
| Starting size | existing X9SCM-F box | ~8 vCPU, 32 GB RAM, a few hundred GB SSD + bulk storage (first guess) | per job |
| Auth | none, LAN only | none inside the site network; never exposed outside (D37) | cluster accounts |

**Packaging (D22, D33, D54):** each site runs Docker Compose stacks.
- **Grimoire repo:** builds `grimoire`, `grimoire-extract` and `grimoire-decide`, plus one job image per task family.
- **Harvester repo:** builds `harvester`.

What each site runs:
- **NAS:** Grimoire, Postgres and GROBID.
- **Institutional server:** adds `harvester-grimoire`, the extraction service and the decision-model service, sharing one Postgres server and one file pool (D51, D52).
- **DMZ host** (only if someone pushes to us): `harvester-dmz`, or a bare SFTP drop (D54).

### Site profiles

Each deploying site keeps a short **site profile** in its own private config: hostnames, endpoints, cluster names, allowed model origins per target, and probe results. The repo holds only the template (`deploy/site-profile.example.yaml`, written in S0).

The pilot site's profile already records:

- **LLM gateway:** a LiteLLM gateway. It exposes the Anthropic Messages format and OpenAI-format endpoints, including `text-embedding-3-large`, which was smoke-tested on 2026-12-01:
  - 3,072 dims by default; the `dimensions` parameter works.
  - Deterministic output.
  - 190 ms – 1.5 s per call.
- **CPU cluster:**
  - 1,024 nodes, each with 2× 160-core EPYC, ~750 GB RAM, AVX-512 BF16.
  - Slurm over SSH, no slurmrestd; Apptainer 1.5.5.
  - The login node reaches Hugging Face.
- **GPU cluster:**
  - 20 nodes × 8 H200 (159 GPUs), 64 cores and ~1 TB RAM per node.
  - Slurm, Apptainer, CUDA 13.4.
  - Shares the home, `/scratch` and `/projects` filesystems with the CPU cluster.
- **Restricted GPU workstation (DGX Spark):**
  - Network: default-deny, opened by ticket; SSH works.
  - Blocked (2026-12-03): the GPU driver doesn't load (kernel/driver mismatch, fix pending), and the model and package hosts are blocked (ticket filed).
  - Model-origin rules pending cybersecurity review (D39).
- **Network:**
  - From the institutional server, the GPU cluster is reachable only through the CPU cluster's login node (until a firewall fix).
  - Only login nodes reach the network. Compute nodes see the shared filesystems and nothing else (D47).
  - No slurmrestd. A DOE HPC REST API exists, but its tokens last 12 hours and are issued by hand; better access is under discussion with HPC and cybersecurity.
  - Whether an S3-compatible object store is reachable from both the server and the HPC: IT is checking.

### Roadmap

Each region runs its own lane of milestones. Each lane starts by freezing its contract draft, so the others can code against it. Every milestone has a gate type (`auto`, `human`, `site`) and its gates are listed in the region sections.

**The lanes:**

| Lane | Milestones |
| --- | --- |
| R1 · Harvester | H0 port prototype → H1 contract draft → H2 kit → H3 Grimoire implementation → H4 local sources → H5 real Harvester |
| R2 · Storage and retrieval | S0 Postgres trial → S1 Postgres core → S2 Retrieval API → S3 pipeline as tasks → S4 better sources → S5 pilot journal → S6 curated → S7 cartography → S8 full corpus |
| R2 · Retrieval experiments | E0 eval set → E1 embedder choice → E2–E7 (parallel where independent) → E8, E9 exploration |
| R3 · Model ports | L1 LLM port → L2 Anthropic adapter → L3 tasks moved → L4 gateway → L5 query tasks → L6 batch; K1 decision port → K2 first decision models |
| R4 · Runners | J1 contract draft → J2 local runner → J3 first images → J4 Slurm CPU + GPU → J5 AWS Batch |

**Where lanes wait on each other:**

- S1 needs S0. H3 needs S1. L3 needs S1, because the call log lives in Postgres.
- S3 needs J2 and J3. E1 needs E0. The large backfill in S3 or S5 needs E1 and E3's chunk format (D41).
- E1 on the GPU cluster needs J4, or a manual Slurm script until J4 exists.
- S5 needs H5 and J4. S6 needs L5. S7 needs L6 and K2.

**Can start now, with no dependencies:** H0, H1, J1, L1, K1, S0 and E0.

### Pre-session backlog: disposition

Every item planned before 2026-10-14 is folded into a milestone, deferred or closed (D20). No GitHub issue has been changed yet (Q3).

| Old item | What it was | Disposition | Lands in |
| --- | --- | --- | --- |
| [#1](https://github.com/deOliveira-R/grimoire/issues/1) | KOReader OPDS roundtrip oracle | kept as a regression check for OPDS on the NAS; no longer gates a release | R2 |
| [#2](https://github.com/deOliveira-R/grimoire/issues/2) | MCP research walkthrough oracle | replaced by the S2 gate: the walkthrough through the new Retrieval API | R2 · S2 |
| [#3](https://github.com/deOliveira-R/grimoire/issues/3) | 20-query recall@10 oracle | becomes the seed of the E0 eval set | R2 · E0 |
| [#6](https://github.com/deOliveira-R/grimoire/issues/6), [#7](https://github.com/deOliveira-R/grimoire/issues/7), [#9](https://github.com/deOliveira-R/grimoire/issues/9), [#10](https://github.com/deOliveira-R/grimoire/issues/10) | web UI: author facet, keyboard nav, split pane, multi-select | deferred: UI work sits outside the regions for now | — |
| [#12](https://github.com/deOliveira-R/grimoire/issues/12) | upload and URL-submit forms | deferred; when built, it becomes a local C1 payload source | R1 · after H4 |
| [#13](https://github.com/deOliveira-R/grimoire/issues/13) | v2 umbrella (CSL styles, annotations, tags, author disambiguation) | close as superseded by this plan; re-file items individually if still wanted | — |
| [#14](https://github.com/deOliveira-R/grimoire/issues/14) | GROBID fallback for books without a TOC | folded into the extraction tasks, low priority | R2 · S4 |
| [#15](https://github.com/deOliveira-R/grimoire/issues/15) | tier-4 dedup review queue | kept, after the v1 library migration | R2 · after S1 |
| [#16](https://github.com/deOliveira-R/grimoire/issues/16) | citation graph from TEI | broadened: citations from publisher XML, OpenAlex and TEI feed retrieval (E6) and cartography | R2 · E6, S7 |
| [#18](https://github.com/deOliveira-R/grimoire/issues/18) | OCR fallback (migration 005, local subprocess) | superseded: OCR runs in the extraction service (D35), chosen on the old-page set | R2 · S4 |
| [#19](https://github.com/deOliveira-R/grimoire/issues/19) | fuzzy matching for DOI-less references | kept as a citation-graph input | R2 · E6, S7 |
| Old plan, session 2.1 | GROBID backfill of the 15k library on SQLite | replaced: runs as the first real job after S1 and J3 | R2 · S3 |
| Old plan, sessions 3 and 5 | HTMX UI pair; OCR via migration 005 | superseded (see #7, #9, #18) | — |
| v1.0 tag | blocked on #1–#3 | dropped as a goal; tag `80147e9` as the v1 baseline instead | Overview |

### Open questions (cross-region)

| # | Question | Owner | Blocks | Status |
| --- | --- | --- | --- | --- |
| Q1 | Approve the move to Postgres (D7) | Rodrigo | S1 | Answered |
| Q3 | Apply the backlog disposition to GitHub (close #13, relabel the rest by region)? | Rodrigo | — | Open |
| Q4 | How does a deploying site consume Grimoire? Container images plus per-site compose files and config (D22) | Rodrigo | H5, S5 | Answered |
| Q7 | Do the TDM agreements permit training on the content? Yes (D38) | Rodrigo | — | Answered |
| Q8 | Harvester in its own repo (D33) or one repo with two packages (D21)? Own repo (D33) | Rodrigo | H0 | Answered |
| Q9 | Cybersecurity: may Chinese-origin models run on the restricted workstation, and may a non-Chinese student trained there on their labels move to the HPC? | Rodrigo, site cybersecurity | E1 Qwen3 reference; E5 teacher choice | Open, request sent |
| Q10 | Restricted workstation: GPU driver fix and network allow-list (OS updates, NGC, Hugging Face, Python packages, NTP) | Rodrigo, site IT | workstation use | Open, ticket filed |
| Q11 | What margin must `curated` beat `filtered` by on E0? Set after E2, from the measured spread | Rodrigo | S6 | Open |

### Risks and mitigations

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Postgres keyword ranking weaker than FTS5 BM25 | recall drops after migration | pg_search with a domain analyzer (E4); the v1 recall oracle must not regress (≥ 90% hybrid recall@10) |
| pg_search binaries need CPU features the NAS lacks | NAS can't run the v2 schema | S0 tests it first; fallback: Postgres built-in FTS on the NAS only |
| Institution-driven features the NAS doesn't need | personal deployment becomes heavy | profiles are config only; every service optional except Postgres |
| Embedding choice made on benchmark scores, not our domain | costly re-embed later | E0 before E1; D31 lets models coexist; D41 fixes the chunk format first |
| Off-the-shelf non-Chinese models trail Qwen3 | weaker retrieval at the institution | E2 and E5 train on domain data with teachers (D43); Nemotron models first |
| Eval overfitting during training | gains that don't hold | split by paper (citing and cited on the same side), hold out whole journals or years, never tune on the human-judged set, track SciFact and SCIDOCS |
| VLM OCR errors look plausible (dropped subscript, wrong sign) | silent equation errors | keep page images; cross-check against raw-body XML or the OCR layer; flag disagreement |
| `curated` mode drops relevant evidence | answers miss key papers | report withheld IDs; per-mode recall oracle |
| Cartography summaries drift from sources | misleading big-picture answers | `derivations` provenance; reader panel review; exit criteria before rollout |
| HPC network rules block job I/O | runner stalls | probe compute-node reachability in J4; `posix` staging through shared filesystems |
| Publisher XML coverage lower than assumed | more PDF parsing and OCR cost | measure coverage per journal and year in H0 and S5 |
| Author-key collisions ("smith,j") grow with the corpus | false merges at 1M items | ORCID and OpenAlex author IDs where present; re-run the dedup oracle on pairs sampled from the large corpus |
| Metadata API rate limits at 1M lookups | identification stalls | publisher metadata from C1 first; polite-pool headers; cache every response; an OpenAlex snapshot for bulk lookups |
| Publisher content leaks outside the institution | breaks the TDM terms | D37 as a hard rule; no institutional data on the NAS; services bound to the site network |

## R1 · Harvester interface

Harvester acquires literature from publishers and hands it to Grimoire through contract C1, the Payload API. This section defines C1, its conformance kit, and Harvester's own design as far as Grimoire depends on it. Harvester's code lives in its own repo (D33).

### Boundary

| Concern | Harvester | Grimoire |
| --- | --- | --- |
| Publisher credentials, TDM API clients, SFTP intake | owns | never sees |
| Rate limits, retries against publishers, schedules | owns | — |
| Inventory of what each publisher has, and its entitlement | owns | — |
| Classifying fetched XML (structured / raw / partial / metadata-only) | owns | stores the result |
| Grouping deliveries into payloads, writing manifests | owns | validates |
| Temporary storage until acknowledged | owns | — |
| Permanent storage, dedup, identification, parsing, OCR, embedding | — | owns |
| Deciding whether a record is new, a duplicate or a new version | — | owns, and reports back |
| Licence of each file (metadata, D56) | records `license_id` | stores and shows it; never gates on it |

Harvester never writes to Grimoire's database or file store, and Grimoire never calls publishers. On the NAS there is no Harvester. The local ingest paths (`grimoire ingest`, Zotero import, a future upload form) build the same manifest internally and go through the same code.

### Harvester design

Harvester is a plain, unattended server: a scheduler, publisher adapters, a staging store, a C1 client and a small file server (D34). It does no parsing.

**Roles (D54).** One image, two roles. Only `harvester-grimoire` speaks C1, and only it touches the pool and Postgres.

| Role | Where it runs | What it does |
| --- | --- | --- |
| `harvester-grimoire` | inside the enclave, beside Grimoire | runs publisher adapters, pulls from the DMZ if there is one, writes files into the shared pool, speaks C1 |
| `harvester-dmz` (optional) | outside, on a DMZ host | receives pushed deliveries (SFTP or a listener); checks each package is complete; holds it until harvester-grimoire has fetched and verified it |

A DMZ exists only when someone must push to us. Publishers we can pull from directly need none. The DMZ never sees the pool, and holds publisher content only until harvester-grimoire has it (invariant 14, D37).

**DMZ to enclave handoff.** harvester-grimoire always pulls, by rsync or SFTP over SSH. The DMZ back end is one of:

| Back end | How harvester-grimoire learns a package is ready | How completeness is known | Connections the firewall must allow |
| --- | --- | --- | --- |
| (i) harvester-dmz, `notify` | a short "package ready" message, plus a long-interval poll in case one is lost | harvester-dmz checks the package | enclave → DMZ (SSH, HTTPS), plus one HTTPS endpoint DMZ → enclave |
| (ii) harvester-dmz, `poll` (default) | asks the DMZ every `handoff.poll_interval` | harvester-dmz checks the package | enclave → DMZ (SSH, HTTPS) |
| (iii) bare SFTP drop | polls the drop | a done-marker agreed with the sender; "unchanged for N minutes" is a fallback, logged whenever used | enclave → DMZ (SSH); harvester-grimoire needs write access to remove verified packages |

After fetching, harvester-grimoire checks the hashes, then marks the package received (i, ii) or removes it from the drop (iii). The DMZ never holds credentials for the inside network.

**Database (D51).** One Postgres server per enclave, shared with Grimoire, with four schemas and separate roles:

- `harvester`: written only by the harvester role. Tables below.
- `grimoire`: written only by the grimoire role; the harvester role has no access.
- `c1`: versioned views over Harvester's data (`c1.works_v1`, …), owned by Harvester and part of contract C1. Grimoire's only grant on Harvester data is SELECT on `c1`; it never reads `harvester.*`.
- `pool`: `refs(sha256, owner, ref_id)`. Each role inserts and deletes only its own rows (row-level security).

harvester-dmz never connects to this server; it keeps a local store of its own.

`harvester` schema tables, mapped from the prototype:

| Table | Holds | From the prototype |
| --- | --- | --- |
| `publishers`, `journals` | catalog: priority (P0–P2), ISSNs, start year, enabled flag, RAG-use note | same tables |
| `works` | one row per publisher record: identifiers, CSL-JSON metadata, inventory status, entitlement status, XML kind | `articles`; Elsevier-only columns move to a `publisher_data` JSON column |
| `objects` | fetched files: sha256, role, media type, size (the path follows from the sha256, D52) | `article_assets` |
| `requests` | every publisher call, with status and quota headers | `request_log` |
| `inventory_shards` | resumable inventory progress per journal and year | same |
| `deliveries` | C1 payloads sent: manifest, status, per-record outcomes from Grimoire | new |

**Files (D52).** Harvester writes fetched files straight into the enclave's shared content-addressed pool, `{root}/{ab}/{cd}/{sha256}`, and records a ref in `pool.refs`.

- **Writes:** to `{root}/tmp/<uuid>`, then fsync, hash and rename into place. If the target already exists, the bytes are identical.
- **Delivery moves no bytes:** the manifest names `pool://<sha256>` (D53), Grimoire verifies the hash in place and adds its own ref.
- **Harvester drops its ref** once every delivery referencing the file has a terminal outcome (D4).
- **Deletion:** a GC worker is the only deleter. A file goes only when its sha256 has zero refs, no non-terminal delivery references it, and it has been unreferenced for at least 24 h.
- **Permissions:** service users share a group; directories are setgid 2775.

The path function and write rule live in `grimoire-contracts`, so both sides compute them identically.

**Code layout, reorganising the prototype:**

```
harvester/
  core/          config, rate limiter, retry, scheduler, staging, db, c1_client, file_server
  publishers/
    base.py      Publisher protocol: inventory(journal, year) · fetch(work) · probe()
    elsevier/    client (requests), sd_inventory, scopus_catalog, article_retrieval, xml_classify, probe
  roles/edge/    SFTP intake, package check, "what is ready?" endpoint
  cli.py         harvester inventory | fetch | deliver | probe --publisher <name> ...
```

Where the prototype's modules go:

| Prototype module | Destination |
| --- | --- |
| `client.py` | rate limiter → `core/`; HTTP client → `elsevier/`, on plain `requests` (D48) |
| `harvest.py` (1,342 lines) | split into `cli.py`, inventory (ScienceDirect, D49), Scopus catalog enrichment and `article_retrieval` |
| `inventory.py` | schema → `core/db`, with `publisher_key` on every row; XML classification → `elsevier/xml_classify` |
| `capabilities.py` | → `elsevier/probe`, behind a generic `harvester probe` command |
| `epub_tei.py`, `tei_html.py`, bake-off outputs | **leave Harvester**: to the extraction service (D35) and Grimoire's parser test set |

**Publisher adapters (D24).** Each publisher is a small class over the shared base. The base handles auth headers, rate limits, paging, retries and staging. Keys and tokens come from site config and never enter the repo.

Elsevier comes first:

- ScienceDirect and Scopus are one adapter, using the same API key and institutional token.
- **Inventory** comes from ScienceDirect's Article Metadata API, per journal and year. Scopus supplies catalog data and citation counts (D49).
- **Fetch** takes the full PDF for every work, plus the article XML of whatever kind exists, with the kind recorded (D50).
- **Keys:** works are keyed by the unformatted PII (e.g. `S0149197002000987`), never the formatted form (`S0149-1970(02)00098-7`).
- The May 2026 capability audit got HTTP 200 from every retrieval API (Scopus Search, Abstract, Serial Title, ScienceDirect Search, Article Metadata, Article Retrieval in XML, text, JSON, PDF and page PNG, Object Retrieval).
- Hosting-permission and entitlement endpoints returned 403.

Whether a config file alone can describe a publisher is decided once a second publisher exists.

### Contract C1 · Payload API

Harvester announces a payload. Grimoire pulls the files, verifies them and reports an outcome per record. Harvester deletes its copy only after a terminal status. Base path: `/api/ingest/v1`.

| Method and path | Caller | Purpose | Success | Errors |
| --- | --- | --- | --- | --- |
| `POST /payloads` | Harvester | announce a payload with its manifest | `202` with `payload_id`, `status`, `status_url`; `200` if the same ID and an identical manifest were already sent | `400` malformed JSON, `422` schema-invalid, `409` same ID with a different manifest, `413` too large, `401` |
| `GET /payloads/{payload_id}` | Harvester | status and per-record outcomes | `200` | `404` |
| `GET /payloads?status=&since=&cursor=` | Harvester | list payloads for reconciliation | `200`, paged | `400` |
| `POST /payloads/{payload_id}/retry` | Harvester or operator | re-fetch after Harvester fixed a file | `202` | `409` if already `stored` |

**Payload status.** Two working states and three terminal states:

| Status | Kind | Meaning |
| --- | --- | --- |
| `received` | working | manifest accepted, fetching not started |
| `fetching` | working | files being fetched and verified |
| `stored` | terminal | every record ended `created`, `merged`, `new_version`, `duplicate` or `attached` |
| `partially_stored` | terminal | at least one record `rejected`, at least one not |
| `rejected` | terminal | every record `rejected`, or the manifest failed after acceptance |

`POST /retry` moves `partially_stored` or `rejected` back to `fetching`, for the failed records only.

**Status response:**

```json
{
  "payload_id": "elsevier-tdm-2026-10-14-000123",
  "status": "partially_stored",
  "received_at": "2026-10-14T18:03:00Z",
  "finished_at": "2026-10-14T18:05:41Z",
  "records": [
    {"record_id": "r1", "outcome": "created", "item_id": "0192f1c2-…"},
    {"record_id": "r2", "outcome": "new_version", "item_id": "0192a7e0-…"},
    {"record_id": "r3", "outcome": "duplicate", "item_id": "0191ff03-…"},
    {"record_id": "r4", "outcome": "rejected", "error": {"code": "hash_mismatch", "message": "…"}}
  ]
}
```

**Record outcomes:**

| Outcome | Meaning |
| --- | --- |
| `created` | new item |
| `merged` | added to an existing item |
| `new_version` | new file for an existing item, e.g. a correction |
| `duplicate` | identical file already stored; nothing changed |
| `attached` | a notice (correction, retraction, withdrawal) applied to its target work (D55) |
| `rejected` | with an error code |

These outcomes are the ledger for invariant 1 (D30).

**Optional callback.** If the manifest carries `callback_url`, Grimoire POSTs `{payload_id, status, at}` there on every status change. Polling stays authoritative; a missed callback must never lose data.

**Harvester's side of the contract.** Every file `uri` answers `HEAD` and `GET` with `Range` support, and stays available until the payload is terminal.

### Manifest schema v1

A manifest is one payload: a source, and up to 1,000 records. Each record has identifiers, publisher metadata in CSL-JSON, and one or more files.

```json
{
  "manifest_version": 1,
  "payload_id": "elsevier-tdm-2026-10-14-000123",
  "created_at": "2026-10-14T18:02:11Z",
  "source": {
    "publisher": "Elsevier",
    "channel": "tdm-api",
    "license_id": "SITE-TDM-2025",
    "harvester_version": "0.4.2"
  },
  "callback_url": "https://harvester.example.org/api/callbacks/grimoire",
  "records": [
    {
      "record_id": "r1",
      "kind": "work",
      "identifiers": {"doi": "10.1016/j.anucene.2024.110123", "pii": "S0306454924001234", "issn": "0306-4549"},
      "metadata": {"type": "article-journal", "title": "…", "author": [{"family": "…", "given": "…"}], "issued": {"date-parts": [[2024, 3]]}, "container-title": "Annals of Nuclear Energy", "volume": "198", "page": "110123"},
      "xml_kind": "structured",
      "files": [
        {"role": "fulltext_pdf", "uri": "https://harvester.example.org/files/…/a.pdf", "sha256": "…", "size_bytes": 1843211, "media_type": "application/pdf"},
        {"role": "fulltext_xml", "uri": "https://harvester.example.org/files/…/a.xml", "sha256": "…", "size_bytes": 402118, "media_type": "application/xml", "xml_profile": "elsevier-ja", "structured": true}
      ]
    }
  ]
}
```

| Field | Rule |
| --- | --- |
| `payload_id` | unique per Harvester, stable across retries; the idempotency key |
| `source.channel` | `tdm-api`, `sftp`, `manual`, `local` (NAS ingest paths) |
| `source.license_id` | optional on every channel. Recorded as metadata (D56); a publisher record without one is stored and flagged, not rejected |
| `record.kind` | `work` (a paper, book, chapter or report), or a notice: `correction`, `retraction` or `withdrawal`, which points at an existing work by identifiers |
| `identifiers` | at least one of `doi`, `pii`, `publisher_id`, `isbn`, `report_number`; DOI lowercased |
| `metadata` | CSL-JSON; trusted above GROBID extraction, below manual edits |
| `xml_kind` | Harvester's classification: `structured`, `raw`, `partial`, `metadata_only`, or `none` (fetched, no XML from the publisher, D55); optional |
| `files[].role` | `fulltext_pdf`, `fulltext_xml`, `fulltext_epub`, `page_images`, `supplement`, `metadata_xml` |
| `files[].xml_profile` | `jats`, `elsevier-ja`, `springer-a++`, `other`; `structured: false` marks raw-body XML |
| Limits | ≤ 1,000 records and ≤ 5 MB of manifest JSON per payload; no limit on file sizes |

**Versions and corrections.** A record whose identifiers match an existing item, but whose file hash is new, becomes a new file version on that item (`new_version`). The old file stays stored and cited. A `retraction` notice flags the item, and retrieval results carry the flag.

The Elsevier inventory already contains real test data:
- 7,639 Erratum records, for `correction`.
- 746 Retracted records, for `retraction`.

### Transfer, integrity and errors

Grimoire trusts nothing it has not hashed itself, and every step can be repeated without changing the outcome.

- **Pull, not push.** Grimoire fetches each file from its `uri`. Fetches resume with `Range` and run with bounded concurrency (default 4 per payload).
- **Integrity.** Grimoire checks `sha256` and `size_bytes` on every file. A mismatch rejects that record with `hash_mismatch`; the rest of the payload continues.
- **Idempotency.** Re-sending a `payload_id` with an identical manifest returns the existing status. A file whose hash is already stored is linked, not re-downloaded.
- **Atomicity per record.** A record is stored completely or not at all.
- **Retries.** Grimoire retries transient fetch errors (timeouts, `5xx`) with backoff, up to 5 times. After that it rejects the record with `fetch_failed`.
- **Auth.** Harvester calls Grimoire with a bearer token issued per Harvester instance. Grimoire fetches files with a token Harvester issues, or with short-lived signed URLs in the manifest.
- **Versioning.** Within v1, changes are additive. Harvester must ignore unknown response fields, and Grimoire rejects unknown required fields with `422`.

**Error codes (stable):** `manifest_invalid`, `payload_conflict`, `payload_too_large`, `unauthorized`, `hash_mismatch`, `size_mismatch`, `fetch_failed`, `unsupported_media_type`, `identifier_missing`, `notice_target_unknown`.

### Conformance kit

The kit lets Harvester be built and tested against the contract with no running Grimoire, and the other way round.

| Piece | Path in the Grimoire repo | Used by |
| --- | --- | --- |
| OpenAPI spec | `contracts/src/grimoire_contracts/payload/v1/openapi.yaml` | both |
| Manifest JSON Schema | `contracts/src/grimoire_contracts/payload/v1/manifest.schema.json`; `grimoire_contracts.payload.validate_manifest()` | Harvester validates before sending |
| Fixtures (14 payloads) | `contracts/src/grimoire_contracts/payload/v1/fixtures/`, with `expected.json` | both (list below) |
| Mock Grimoire | `python -m grimoire_contracts.mock payload --port 8099 --pool-root DIR` | Harvester's tests: in-memory C1 server; verifies `pool://` and `https://` files, gives D55 outcomes; no Postgres |
| Mock Harvester file server | `python -m grimoire_contracts.mock files --port 8098 [--certfile --keyfile]` | Grimoire's CI; HTTPS with a throwaway cert, since C1 file URIs are `https://` |
| Conformance suite | `pytest contracts/conformance/ --target <url> --pool-root <dir> --files-base <url>` | runs against either side's real implementation |
| Package | `grimoire-contracts` in `contracts/` (D33): schema, fixtures, `validate_manifest`, the D52 `pool_path` and write rule, enums, mocks; depends on jsonschema only, never imports `grimoire` | Harvester pins a tag: `grimoire-contracts @ git+https://github.com/deOliveira-R/grimoire.git@contracts-v1.0.0#subdirectory=contracts` |

The ~12 fixtures:
- valid single-record and multi-record payloads;
- XML + PDF;
- raw-body XML;
- a correction and a retraction;
- a hash mismatch;
- a duplicate;
- an oversize payload;
- an unknown field;
- a publisher payload with no licence, which is still stored (D56).

The two prototype articles are the first real fixtures:
- **Modern:** a 2025 Progress in Nuclear Energy article with structured XML, PDF, figures and a supplement.
- **Old:** a 2003 article with raw XML, PDF and page slices.

### Milestones and gates

- [x] **H0 · Port the prototype** `human`, **closed 2026-12-04**: Harvester repo created; `elsevier_access` moved into the layout above with no new features. `harvester inventory` runs for the three target journals (D45) and reproduces the prototype's counts for them. A Harvester test forbids importing Grimoire code. Secrets come only from config.
  - Done as specified, then extended with Rodrigo's approval: plain `requests` (D48), ScienceDirect inventory (D49), PDF plus any XML (D50), Postgres and the shared pool (D51, D52). The SQLite inventory is retired.
- [x] **H1 · Contract draft** `human`, **approved 2026-12-07**: OpenAPI, JSON Schema and fixtures reviewed by Rodrigo; frozen as `v1.0-draft` (git tag `c1-v1.0-draft`). Drafted jointly by the Grimoire and Harvester sessions in `contracts/payload/v1/`: `openapi.yaml`, `manifest.schema.json`, 14 synthetic fixtures with `expected.json`, and the conformance suite. Additions beyond this section's original text are D55 and D56.
- [x] **H2 · Kit** `auto`, **approved 2026-12-08**: mock Grimoire, mock file server and conformance suite pass against each other in CI; `grimoire-contracts` published.
  - `grimoire-contracts` 1.0.1 (tags `contracts-v1.0.0`, `contracts-v1.0.1`): schema, fixtures, `validate_manifest`, the D52 pool rules, enums and mocks; conformance 27/27 mock-against-mock in Grimoire's CI. Harvester's C1 client (`harvester deliver`) runs against the mock in its own CI and uses the package's pool writer, so there is one implementation.
- [ ] **H3 · Grimoire implementation** `auto`: `/api/ingest/v1` on Postgres (needs S1). Every fixture gives its expected outcome; re-sending every fixture changes nothing; the D30 ledger reconciles.
- [ ] **H4 · Local sources** `auto`: `grimoire ingest` and the Zotero import go through the same manifest path; the v1 ingest tests still pass.
- [ ] **H5 · Real Harvester** `site`: the three journals end to end at the institutional site; conformance suite green against the real Harvester; XML kind measured per journal and year; contract `v1.0` tagged.

### Open questions

- [ ] Does Harvester serve files over HTTPS, or does Grimoire read a shared directory for SFTP-delivered files?
- [ ] Which XML profiles do later publishers deliver (JATS, Springer)?
- [ ] How long must Harvester keep `rejected` payloads for inspection before deleting?
- [ ] Does the site allow one HTTPS call from the DMZ host inward? If not, its edge stays on `poll`.
- [ ] Which publisher is second, to test whether a config-only adapter is enough?
- [ ] How does Grimoire resolve references to works it hasn't received yet? Only ~9% of Elsevier XML references carry a DOI; the rest resolve by journal + volume + first page (88% of in-scope references in the E0 sample). Delivered works resolve against Grimoire's own items, whose CSL-JSON already has container-title, volume and page. Undelivered ones need either a C1 lookup endpoint over Harvester's inventory, or OpenAlex/Crossref. Decide in H1. (E0 reads Harvester's index directly, as a one-off.)

## R2 · Storage, retrieval and cartography

R2 is Grimoire's core. It stores literature at every granularity with provenance, builds the search indexes and the corpus map, and serves everything through contract C2.

### Boundary

| Direction | Contract | What crosses it |
| --- | --- | --- |
| Provides | C2 · Retrieval API | search results, items, full text at any granularity, provenance, map nodes, files |
| Consumes | C1 · Payload API | manifests and files from Harvester or local ingest paths |
| Consumes | C3 · LLM port | dedup judging, metadata fallback, `curated` search, contextual chunk prefixes, map summaries, eval labels |
| Consumes | C5 · Decision port | region membership, edge filtering, entity mentions, section types, passage pre-filter |
| Consumes | C4 · Job contract | extraction, chunking, embedding, training, map builds, run as batch jobs |

R2 owns Postgres and the file store; no other region writes to them. Query-time work that must be fast runs inside Grimoire, not through runners:
- embedding one query with the CPU query encoder (D43);
- reranking ~50 passages.

### Contract C2 · Retrieval API

An HTTP JSON API is the canonical interface. The MCP server is a thin adapter that maps each tool onto one endpoint (D17). Base path: `/api/v2`. Read-only. Reachable only inside the site network (D37).

| Endpoint | Returns | MCP tool |
| --- | --- | --- |
| `POST /search` | ranked evidence units with provenance | `search` |
| `GET /items/{item_id}` | metadata, identifiers, relations, available files and artifacts | `get_item` |
| `GET /items/{item_id}/content?granularity=abstract\|section\|pages\|full&ref=` | text at the requested granularity, with anchors | `get_content` |
| `GET /items/{item_id}/structure` | section and chapter tree | `get_document_structure` |
| `GET /items/{item_id}/related?kind=` | preprint chain, editions, parts, semantic neighbours | `list_related` |
| `GET /items/{item_id}/citation?style=bibtex` | a formatted citation | `get_citation` |
| `GET /items/{item_id}/citations?direction=out\|in` | citing / cited items, with citing sentences | `citations` |
| `GET /provenance/{unit_id}` | the full chain: unit → artifact → file → item, plus derivations | `provenance` |
| `GET /files/{sha256}` | the stored file; `#page=N` links work in viewers | (link only) |
| `GET /tags`, `GET /collections` | the library's tags and collection tree | `list_tags`, `list_collections` |
| `GET /map/locate?q=` | the map regions a question falls in | `map_locate` |
| `GET /map/nodes/{node_id}` | a region's summary, key papers, entities, neighbours, children | `map_node` |

Every one of v1's ten MCP tools keeps a home:
- `get_snippets` becomes `search` with `unit: passage` and an item filter.
- `get_full_text` becomes `get_content`.
- `find_by_tag` becomes `tag` and `collection` filters on `search`.

**Search request:**

```json
{
  "query": "resonance self-shielding in TRISO fuel",
  "mode": "filtered",
  "unit": "passage",
  "k": 20,
  "per_item_max": 3,
  "filters": {"year": {"gte": 1990}, "item_type": ["paper"], "venue": [], "map_node": [], "entity": ["TRISO"], "section_type": ["methods", "results"], "source_tier": ["institutional"]},
  "request_id": "…"
}
```

**Search response (one result shown):**

```json
{
  "request_id": "…",
  "mode": "filtered",
  "results": [{
    "unit": {"type": "passage", "id": "0192f2…"},
    "text": "…the Dancoff factor for a TRISO particle lattice…",
    "score": 0.83,
    "scores": {"bm25": 12.4, "dense": 0.71, "rerank": 0.83},
    "item": {"id": "0191ab…", "doi": "10.13182/NSE…", "title": "…", "authors": ["…"], "year": 2011, "venue": "Nuclear Science and Engineering", "flags": []},
    "provenance": {
      "chunk_id": "0192f2…",
      "anchor_level": "page",
      "section": "3.2 Dancoff factors",
      "pages": [7, 8],
      "artifact": {"id": "…", "tool": "publisher-xml", "tool_version": "1"},
      "file": {"sha256": "…", "media_type": "application/pdf", "url": "/api/v2/files/…#page=7"}
    },
    "models": {"embedder": "…@rev", "reranker": "…@rev"}
  }],
  "withheld": {"count": 14, "unit_ids": ["…"]},
  "usage": {"llm_calls": 0, "latency_ms": 412}
}
```

**Rules:**
- **Provenance.** Every result carries it, down to the most specific anchor available (D29). `anchor_level` is one of `page`, `paragraph`, `section` or `item`. `pages` is present only when the source has pages.
- **Withheld.** `withheld` lists what filters, the per-item cap or `curated` removed, so a consumer can widen.
- **Units and flags.** `unit` may be `passage`, `item` or `map_node`. Retracted items carry `flags: ["retracted"]`.
- **Acceptance.** The E0 eval set is part of the contract's acceptance.

### Data model and provenance

Postgres (D7) with pgvector and ParadeDB pg_search (D8, tested in S0). The v1 invariants that tests check today become constraints the database enforces. Each table is reviewed with Rodrigo as the S1 migration is written.

| Entity | Holds | Notes |
| --- | --- | --- |
| `items` | one bibliographic work | `source_tier` (personal / institutional), `identifiers` (DOI, PII, OpenAlex, ISBN), `flags` (retracted, corrected) |
| `files` | content hash, media type, size, `license_id`, `received_via` (payload ID) | an item can have several files and several versions of one role. No path column: the path follows from the hash in the shared pool (D52), as in v1's CAS. Each row holds a ref in `pool.refs` |
| `payloads` | C1 deliveries | manifest, status, per-record outcomes (the D30 ledger) |
| `item_artifacts` | derived outputs: TEI, Markdown, OCR text, MathML → LaTeX, formula and table crops | unique on (input hash, tool, tool version); a re-parse is a new row, never an overwrite |
| `chunks` | retrievable passages | NOT NULL `artifact_id`, `anchor_level`, `section_path` (empty only when `anchor_level = item`); nullable `page_start`, `page_end`, `bbox`, `paragraph_index`; `section_type`; `context_prefix` (E3) |
| `embedding_models` | registry of models that produced vectors | name, revision, dimension, role (paper / chunk / query), status (active / retired) (D31) |
| `item_embeddings`, `chunk_embeddings` | vectors | `model_id` FK; `halfvec` of the model's dimension, enforced by check (D31) |
| `item_relations` | dedup, editions, parts, citations | citations from publisher XML, OpenAlex, TEI; citing sentence stored on the edge |
| `entities`, `entity_mentions` | nuclides, codes, facilities, benchmarks, materials | dictionary-first; normalized forms feed BM25 (E4) |
| `map_nodes`, `map_memberships` | cartography | per map build, with stable node IDs |
| `derivations` | links any derived unit (map summary, curated passage, context prefix) to its source chunks and the `llm_call_id` or `decision_call_id` that produced it | the provenance spine for model outputs |
| `llm_calls`, `decision_calls` (R3); `tasks` / `jobs` (R4) | logs and queues owned by those regions' code | same database, separate schemas |

**Provenance chain (D29).** The most specific anchor available, degrading gracefully:

1. Page range, plus bbox when known.
2. Paragraph.
3. Section or chapter path.
4. Item: title and authors.

Every chunk also resolves to its artifact (tool, version, input hash), its file (sha256) and its item. LLM-derived units add a derivation, which leads to the source chunks and the model call.

**Section is the main anchor.** Publisher XML has section structure but no page breaks, and book chapters are what readers cite. So every chunk carries its section or chapter path when one exists, and text parsed from a PDF also carries its pages. No matching of XML text to PDF pages is needed.

**Metadata precedence:**

1. Manual edits.
2. Publisher metadata from C1.
3. Crossref, arXiv and Open Library.
4. GROBID.
5. The LLM fallback, last.

On a merge, each field keeps its highest-ranked source, as in v1.

**Invariants** (v1 numbering kept):

| # | Invariant | Enforced by |
| --- | --- | --- |
| 1 | every ingest record ends in exactly one outcome, and outcome counts reconcile with `items`, `merge_history` and `files` (D30) | trigger + test |
| 2 | no two live files share `sha256` | unique index |
| 3 | symmetric relations | deferred constraint trigger |
| 4 | every vector's dimension equals its model's registered dimension (D31) | check constraint |
| 5 | re-ingest is a no-op | unique keys on payload ID and file hash |
| 6 | dedup oracle precision and recall ≥ 0.95 | oracle test |
| 7 | papers with a DOI have a venue | check constraint |
| 8 | search index in step with rows | same-row index (structural) |
| 9 | `non_duplicate_pairs.a_id < b_id` | check constraint |
| 10 | no orphan chunks | foreign key, `ON DELETE CASCADE` |
| 11 | every chunk resolves to an artifact, a file and an item, and its `anchor_level` matches the anchor fields it has (D29) | NOT NULL foreign keys + check |
| 12 | every derived unit lists at least one source chunk | trigger |
| 13 | an artifact is never overwritten | unique key on (input hash, tool, version) |
| 14 | no institutional-tier row exists in a personal deployment (D37) | check on `source_tier` against the deployment profile |

### Processing pipeline

Every step after storage is a versioned task submitted through R4. The same pipeline runs on the NAS, the HPC or AWS, and any step can be re-run with a new tool version without touching the others.

1. **Store** (in Grimoire, synchronous with C1): files hashed and stored; item created or merged using publisher metadata.
2. **Extract** (extraction service or job, D35): pick the best source per item (table below).
3. **Chunk** (task): section-aware chunks from the chosen artifact, each with its anchor (D29) and section type.
4. **Contextualize** (task, E3): title and section path always; an LLM-written context line when E3 adopts it.
5. **Embed** (task): paper vectors and chunk vectors with the models chosen by E1 (D41). An item with no abstract (common among old scans) embeds its first ~500 words for its paper vector and is flagged for review.
6. **Enrich** (tasks): entity mentions, citation links with citing sentences, map placement.
7. **Index** (in Grimoire): the collector loads outputs; search indexes update in the same transaction.

| Content | Body and equations from | Metadata and references from |
| --- | --- | --- |
| Structured publisher XML | XML; MathML converted to LaTeX | XML + OpenAlex / Crossref |
| Born-digital PDF, no XML | body extractor (Docling, Marker or MinerU, by measurement) | GROBID |
| Scanned back issues | OCR on pages without a text layer (ocrmypdf + Tesseract baseline; a VLM by measurement); formula crops via PaddleOCR; page images and the searchable PDF kept as artifacts | OpenAlex / Crossref by DOI; GROBID fallback |
| Raw-body XML | weak text, used to check OCR output | as above |
| Tables | Camelot with a detected table region, or PaddleOCR table recognition | — |

GROBID flattens equations: `∫_{Ec}^{∞} σ_R(E) dE/E` came out as `∞ Ec σ R (E) dE E` in our TEI. So it is never the equation source.

**Extraction evidence so far (May 2026 bake-off, one 2003 Progress in Nuclear Energy article):**

| Tool | Result |
| --- | --- |
| PaddleOCR | best formula recognition; needs notation normalization (`\mathbf{k}_{e f}` → `k_{eff}`) |
| PaddleOCR tables | reconstructed Table 2 with numeric cells intact |
| Camelot | clean when given the table area |
| pdfplumber | gives exact word coordinates |
| Pix2tex | worse than PaddleOCR |
| Marker, Docling, MinerU | failed to install on macOS; untested, re-test on the Linux HPC |

**Test sets.** Scored on text edit distance, normalized-LaTeX equation match and reading order:
- **Parser set:** ~50 papers, covering modern, equation-heavy and 1970s–80s scans.
- **Old-page set:** 100–200 hand-checked pre-XML pages.

The bake-off article and the modern prototype article seed both sets.

**OCR baseline (measured 2026-04-21).** ocrmypdf + Tesseract read a 56-page 1982 NSE scan in 38 s (170 s CPU). Prose, title, authors and DOIs came out clean; Greek letters and math were mangled. Any OCR candidate must beat this baseline on equations.

**Paired PDF and XML for every institutional article (D50).** Harvester always fetches the PDF beside whatever XML exists. Every work with structured XML is therefore a labelled pair for scoring OCR and body extractors on real pages, at no extra cost. Post-2000 articles with structured XML grow the parser and old-page test sets far beyond hand-checked pages.

**PDF → structured XML model (*Exploration*, own repository).** Fine-tune an open vision-language model on recent page images paired with publisher XML, degraded to look like scans. Training rights are settled (D38). This starts only if every off-the-shelf tool falls short on the old-page set.

### Retrieval layers

Search is layered (D42). Each layer is measured on its own and can be replaced without touching the others.

| Layer | What it does | Runs where | Modes |
| --- | --- | --- | --- |
| L0 · Map | route a question to map regions; serve big-picture answers from region summaries | offline build on the HPC; lookup on the server | `curated` (routing), `map_*` endpoints |
| L1 · Papers | domain BM25 over title, abstract, full text and citing sentences, plus paper vectors (pgvector HNSW), fused with RRF (k = 60, as in v1); one-hop citation expansion (E6); filters apply here. Output: ~200 candidate papers | server; ANN index over ~1.4M paper vectors only | all |
| L2 · Passages | contextualized chunks (E3) of the candidate papers, BM25 + chunk vectors compared exhaustively (~10k chunks per query), RRF again | server CPU, no chunk ANN index | all |
| L3 · Rerank | cross-encoder over the top ~50 passages, then at most `per_item_max` per paper | server; a GPU service if latency needs it | `filtered`, `curated` |
| L4 · Curate | LLM via C3: query plan, relevance judgment, passage trimming; a decision-model pre-filter via C5 cuts LLM calls; reports what it withheld | gateway | `curated` |

| Mode | Layers | Latency target (institutional server, first guess) |
| --- | --- | --- |
| `raw` | L1–L2 | < 200 ms, with the CPU query encoder (D43) |
| `filtered` | L1–L3 | < 1.5 s |
| `curated` | L0–L4 | < 15 s |

Query embedding sits inside the `raw` budget, so it runs on the server's CPU with a small query encoder aligned to the document encoder (D43, E7). A gateway embedding call takes 190 ms – 1.5 s, which already breaks `raw`. It stays a fallback only.

`curated` returns evidence, never prose answers, and reports what it withheld. Each mode has its own recall oracle. `curated` must beat `filtered` on E0 by a margin agreed after E2 (Q11), and it degrades to `filtered`, with a flag, when the LLM budget is exhausted.

**Why this shape (evidence from the 2026-12 literature survey):**
- **Papers first, then passages.** In LitSearch, full text hurt dense paper retrieval while BM25 over full text helped, which supports L1 → L2.
- **Rerank and curate are the largest measured wins:**
  - Removing the reranker cut OpenScholar's citation F1 from 47.9 to 28.2.
  - PaperQA2's per-chunk LLM scoring was its most significant ablation (p < 0.001).
  - Anthropic's contextual retrieval cut retrieval failures by 49% without a reranker and by 67% with one.
- **Graph and tree indexes don't help on fact retrieval.** GraphRAG, RAPTOR and LightRAG lose to plain vector search with reranking there, and help only on global or multi-step questions. That's why L0 is a router, not the main index.

### Retrieval experiments

The retrieval design is open (D40). Each experiment compares against the current baseline on E0 and ships only if it wins. The expected gains below are from published results, and our domain may differ.

| # | Experiment | Expected gain | Cost | Gate |
| --- | --- | --- | --- | --- |
| E0 | **Domain eval set and harness** (below) | makes every other gain measurable | ~$300 API + Rodrigo's review | `human` |
| E1 | **Embedder choice:** the shortlist on E0, on the GPU cluster | baseline; picks the D41 model | tens of GPU-hours | `auto` + `human` sign-off |
| E2 | **Reranker:** off-the-shelf first, then a cross-encoder trained on LLM relevance labels (20–50k queries × 20–30 candidates, graded labels, RankNet-style loss) | +3–8 nDCG@10 over off-the-shelf | $0.5–2k API + 10–20 H200-hours | `auto` |
| E3 | **Contextualized chunks:** title + section path (free), then an LLM-written context line per chunk, in both BM25 and vectors | −35–49% retrieval failures (Anthropic) | free → ~$11k via gateway, or days of batch on the GPU cluster with an open model | `auto`; fixes the chunk format before backfill (D41) |
| E4 | **Domain BM25:** analyzer that normalizes nuclides (U-235 / 235U / uranium-235), alloy and formula variants (Zr-2.5Nb, Cr2O3), code names (MCNP6, Serpent 2); entity fields from the dictionary | unmeasured; likely large on exact-term questions | low | `auto`, on E0's exact-term slice |
| E5 | **Embedder fine-tune:** contrastive training on citing sentence → cited paper, title → abstract, heading → section, and LLM-generated questions with round-trip filtering; hard negatives mined by a teacher, dropping any scoring above 95% of the positive; Matryoshka loss | +5–10 nDCG@10 (GPL, Promptagator on science sets) | 20–60 H200-hours | `auto` |
| E6 | **Citation signals:** one-hop citation expansion in L1; citing sentences indexed as text on the cited paper; fuzzy matching for DOI-less references (#19) | recall gain (PaperQA2, p = 0.022) | low | `auto` |
| E7 | **Compression and CPU query encoder:** shorter vectors + int8 (or binary with rescoring); a small query encoder distilled to match the document encoder | −1–3% quality for 4–30× less storage; CPU queries in ~5–15 ms | 30–50 H200-hours | `auto` |
| E8 | **Map routing for `curated`** (*Exploration*) | cartography's exit criteria | thousands of LLM calls | `human` |
| E9 | **HippoRAG 2 on the pilot journal** (*Exploration*): personalized PageRank over a knowledge graph, for multi-step questions | beat dense on multi-step questions in its paper | billions of LLM tokens at pilot scale | `human` |

**Deferred, with reasons:**
- **Corpus-wide multi-vector search (ColBERT-style).** About 160–860 GB at 60M chunks, for a small gain over the reranker. It may return as an L3 option computed only for candidates.
- **Learned sparse retrieval (SPLADE).** Ai2 tested it and dropped it.
- **Full GraphRAG indexing.** A non-goal.
- **Query rewriting (HyDE, reasoning rewrites).** Up to +12 nDCG on reasoning-heavy questions, at one LLM call. Left to the client, through MCP.

**E0 · domain eval set (D57):**
- **Queries, no human writing step.** Rodrigo reviews one representative sample before labelling, and is otherwise out of the loop, so the method scales.
  - **Persona questions** from a dynamic workflow of sub-agents role-playing researchers. Personas combine a role (reactor physicist, thermal-hydraulics engineer, materials scientist, safety analyst, fuel-cycle and waste specialist, regulator, code developer, experimentalist), an expertise level (graduate student, practising engineer, senior expert) and a question style (fact lookup, method comparison, dataset or benchmark search, topic review). Each writes questions at three levels of obscurity (common, specialist, edge-case) plus a reworded version of each that shares no technical terms with the original.
  - **Three model families write and grade:** Claude (Opus 5.5), GPT (GPT-5.6) and Grok (Grok 4.6), all through the site gateway. A question is never graded by the family that wrote it. Where families write different questions on the same topic, or grade the same results differently, that's recorded as a finding in itself.
  - **Personas see a topic, not the passage that answers it**: a topic area and a few paper titles. The answers are found afterwards by pooled retrieval and grading, so questions don't copy their answer's wording. A word-overlap check (plain code) flags any that do.
  - **Citing sentences** from the corpus (no LLM): the sentence is the query and the cited paper the answer. The 2026-12-08 build has 139,007 that cite a paper inside the corpus.
  - **v1's 20 oracle queries** (#3).
- **Corpus:** build `e0-corpus-2026-12-08`: 28,420 structured papers from the three target journals, 1,321,535 passages. It lives only inside the institution (D37). The personal library joins later, on the NAS.
- **Labels:** pool the top 50 from every system variant (BM25, `text-embedding-3-large`, Granite R2, EmbeddingGemma), grade 0–3 (UMBRELA-style) by a family that didn't write the question, and grade a sample by all three families to measure agreement.
- **Review:** Rodrigo reads one representative sample, chosen after measuring the set's spread across roles, expertise, obscurity, journals and decades.
- **Splits:**
  - by paper, with citing and cited papers on the same side;
  - a held-out test split that's never tuned on;
  - a second test made of a held-out journal or year range.
- **Harness:** `grimoire eval retrieval --config <variant>`. It reports:
  - recall@10 and nDCG@10, at paper and passage level;
  - unique papers in the top k;
  - latency p50 and p95;
  - 95% confidence intervals, by bootstrap over queries;
  - SciFact and SCIDOCS as public regression checks.
- **Later layer, not now: real user queries.** Once Grimoire is live, queries users send are stored and become a second eval layer; they show what people actually want. They are likely biased toward current events, while persona questions are largely timeless, so the eval must be able to compare questions over time. Designed when there are users.

**E1 · embedder shortlist.** All are non-Chinese in origin, including their base models. Licences were checked on 2026-12-03, and non-commercial ones are acceptable (D39). Download requests list pinned revisions.

| Model | Base | Size | Licence | Role in the eval |
| --- | --- | --- | --- | --- |
| `nvidia/llama-embed-nemotron-8b` | Llama-3.1-8B | 7.5B, 4096-d | NSCL v1 (research only) | main contender; teacher candidate |
| `nvidia/Nemotron-3.5-Embed-8B` / `-1B` | Ministral-3 | 8.4B / 1.6B | OpenMDW-1.1 | main contenders, permissive |
| `nvidia/NV-Embed-v2` | Mistral-7B | 7.9B, 4096-d | CC-BY-NC-4.0 | reference (declares training on MTEB data) |
| `intfloat/e5-mistral-7b-instruct` | Mistral-7B | 7.1B, 4096-d | MIT | established reference |
| `ibm-granite/granite-embedding-english-r2` | ModernBERT (IBM) | 149M, 768-d | Apache-2.0 | small, fast; student candidate |
| `ibm-granite/granite-embedding-small-english-r2` | ModernBERT (IBM) | 47M | Apache-2.0 | query-encoder candidate (E7) |
| `google/embeddinggemma-300m` | Gemma 3 | 308M, 768-d | Gemma terms | small reference |
| `mixedbread-ai/mxbai-embed-large-v1` | BERT-large | 335M, 1024-d | Apache-2.0 | small reference |
| `allenai/specter2` (+ `specter2_base`) | SciBERT lineage | 110M, 768-d | Apache-2.0 | paper-level vectors (v1's choice) |
| `text-embedding-3-large` (gateway) | — | API, 3072-d | API | external reference |
| Qwen3-Embedding 0.6B / 4B / 8B | Qwen3 | — | Apache-2.0 | reference only, run where allowed (D39): NAS, rented GPU, or the restricted workstation if approved |

E2's rerankers:
- `nvidia/Nemotron-3.5-Rerank-8B` / `-1B` (OpenMDW)
- `ibm-granite/granite-embedding-reranker-english-r2` (Apache-2.0)
- `mixedbread-ai/mxbai-rerank-large-v1` (Apache-2.0; v1 only, because v2 is Qwen-based)

E7's multi-vector reference: `lightonai/LateOn` (ModernBERT, Apache-2.0).

**Training our own models (D43).** Teachers label, students ship. At the pilot site:

1. **Teacher labels.** On the HPC, `llama-embed-nemotron-8b`, the Nemotron-3.5 rerankers and gateway LLMs label pairs and mine hard negatives. If cybersecurity allows (Q9), Qwen3 on the restricted workstation labels too.
2. **Students train on the GPU cluster.** Granite R2, a Nemotron-3.5-1B or a ModernBERT reranker learn from those labels (E2, E5).
3. **Distillation.** A small CPU query encoder is distilled to match the chosen document encoder (E7).
4. **Moving models.** Only non-Chinese students move between targets. A fine-tune of a Chinese base model never moves (D39c).

**Storage at 60M chunks.** It decides compression in E7.

| Format | Size |
| --- | --- |
| 4096-d fp16 | ~490 GB |
| 1024-d fp16 | ~123 GB |
| 1024-d int8 | ~61 GB |
| 256-d int8 | ~15 GB |
| 1024-d binary | ~8 GB |

### Cartography layer (*Exploration*)

**Hypothesis.** A hierarchical map of the corpus, built mostly from the graph scholarly literature already has, gives big-picture answers and query routing at a small fraction of GraphRAG's indexing cost.

| Approach | Graph built from | LLM cost at indexing | Evidence and fit |
| --- | --- | --- | --- |
| Microsoft GraphRAG | LLM entity and relation extraction on every chunk, then community summaries | ~600B tokens at our scale | loses to RAG + rerank on fact retrieval (GraphRAG-Bench); non-goal |
| LazyGraphRAG | noun-phrase concept graph; LLM work deferred to query time | about the same as vector RAG | vendor-only evidence; ideas reused |
| HippoRAG 2 | knowledge graph + personalized PageRank at query time | ~47B tokens at full scale | the one graph method that beat strong dense retrieval; pilot only (E9) |
| RAPTOR | recursive clustering + summaries of chunks | one call per cluster | underperforms dense in independent tests; not built |
| **Cartography (proposed)** | citations + paper embeddings + dictionary entities, clustered into a hierarchy; decision models filter edges and memberships (C5); LLM summaries per region only | thousands of calls | primary candidate |

**Structure:** Field → Subfield → Topic region → Paper → Section → Passage. Each map node holds:
- an LLM-written summary;
- defining papers and key entities;
- its time span;
- neighbouring regions.

Summaries record their sources in `derivations`.

**Inputs:**
- **Citations:** from publisher XML, OpenAlex and TEI. DOI-less references need fuzzy matching (#19).
- **Paper embeddings.**
- **Dictionary-matched entities:**
  - nuclides;
  - reactors and facilities;
  - codes such as MCNP, Serpent, OpenMC, MOOSE and RELAP;
  - benchmarks such as ICSBEP and IRPhE;
  - materials.
- **Decision models (K2)** decide `region_membership`, `edge_keep` and `entity_mention`. Only their uncertain band goes to an LLM.

**Citation build.**
- DOIs are normalized: resolver prefix stripped, lowercased.
- Self-citations are skipped, and a re-run adds nothing.
- Each build reports:
  - edges added;
  - references whose DOI is not in the corpus;
  - references with no DOI.

  The last two counts size the fuzzy matching (#19) needs.

**Uses:**
- routing for `curated` (E8);
- big-picture questions, answered from region summaries plus key papers;
- `map_locate` and `map_node` in C2, for agents to browse.

**Maintenance.** New papers join their nearest region at ingest. The full map is rebuilt periodically as an R4 job, using graph clustering in igraph or graph-tool. Node IDs carry over between builds by membership overlap.

**Exit criteria.** Both must hold on the pilot journal:
- Map routing improves `curated` recall@10 over `filtered`.
- Domain readers judge region summaries accurate, on a sample of 30.

Rodrigo's earlier cartography notes are folded in when found.

### Migrating the v1 library

The 15,547-item personal library moves from SQLite to Postgres once, on the NAS. Derived data that was never built (chunks, embeddings, TEI) is produced afterwards through R4, rather than migrated.

- **Carry over:**
  - items and identifiers;
  - relations and merge history;
  - collections;
  - `non_duplicate_pairs`;
  - file records. The 42 GB of files stay where they are; only their records move.
- **Rebuild, don't migrate:** search indexes, chunks, embeddings and artifacts (only 2 TEI exist today).
- **IDs:** v1 uses INTEGER keys; v2 uses UUIDv7. The migration keeps a `v1_id` column and an old → new ID map, so OPDS links and Zotero cross-references can be redirected.
- **Verify:**
  - row counts;
  - a field-by-field comparison on a 500-item sample;
  - the v1 oracles must hold after the rebuild: metadata ≥ 97%, dedup P/R ≥ 0.95, hybrid recall@10 ≥ 90%.
- **Fallback:** the SQLite database is kept read-only until the comparison passes.

### Milestones and gates

- [ ] **S0 · Postgres trial** `human`:
  - The ParadeDB image runs on the NAS hardware, with pgvector and pg_search loaded.
  - A smoke query works on each.
  - The test suite has a Postgres fixture (containers in CI).
  - `deploy/site-profile.example.yaml` is written.
  - If pg_search won't run on the NAS CPU, a decision row picks the fallback.
- [ ] **S1 · Postgres core** `human`:
  - Schema reviewed table by table.
  - Invariants 1–14 enforced.
  - v1 library migrated and verified.
  - All 309 v1 tests pass on Postgres, or are rewritten with Rodrigo's approval.
- [ ] **S2 · Retrieval API v2** `auto` + `human`:
  - C2 OpenAPI frozen as a draft.
  - `raw` and `filtered` modes, and the MCP adapter.
  - Claude Code runs the v1 research walkthrough (#2) through it.
  - Recall and latency are measured on E0.
- [ ] **S3 · Pipeline as tasks** `auto`:
  - Extract, chunk, contextualize and embed run as C4 jobs on the `local` runner.
  - The personal-library backfill completes.
  - E0 is re-run.
- [ ] **S4 · Better sources** `auto` + `human`: publisher-XML path, body extractor, OCR and formula recognition chosen by the parser and old-page test sets.
- [ ] **S5 · Institutional pilot** `site`:
  - The three target journals (D45) go through C1 → S3 on the HPC runners.
  - Publisher-XML coverage is measured per journal and year.
  - E0 is re-run at pilot scale.
- [ ] **S6 · `curated` mode** `auto`: needs L5 and K2; beats `filtered` on E0 by the Q11 margin.
- [ ] **S7 · Cartography** `human`: exploration on the pilot journals; exit criteria met, or closed with findings.
- [ ] **S8 · Full corpus** `site`: all oracles hold at scale.

### Open questions

- [ ] Can each target site's Postgres run pgvector and pg_search? (S0 answers it for the NAS.)
- [ ] Q11: what margin must `curated` beat `filtered` by? Set after E2, from the measured spread.
- [ ] Where are the earlier cartography-RAG notes?
- [ ] **What the researcher should be asking but isn't** (Rodrigo, 2026-12-08). A research assistant that points out the question behind the question, an overlooked method or a missing piece of evidence, is valuable, but it's probably not the RAG's job. Keep in mind for the query layer (beyond C2), and possibly for `curated` mode or the cartography layer, where map regions near a query could surface what it misses.
- [ ] For the institutional server, a GPU in the request path or not? It decides whether L3 runs on CPU and how large the reranker can be. Answered by E2 and E7 latency.

## R3 · Model ports

R3 gives Grimoire one way to ask a model something. There are two ports with the same shape: features call named **tasks**, tasks call a provider-neutral **port**, and adapters implement the port.
- **C3, the LLM port:** for text and structured generation.
- **C5, the decision port:** for small classifiers that return a label and a confidence.

Swapping a provider, gateway or model is configuration, never a code change in a feature.

### Boundary

- **In scope, C3.** Generation for Grimoire's own tasks:
  - dedup judging and metadata fallback;
  - query planning, relevance judgment and passage trimming;
  - contextual chunk prefixes (E3);
  - eval and training labels (E0, E2, E5);
  - map summaries and entity disambiguation;
  - VLM page OCR, if an OCR tool is an LLM.
- **In scope, C5.** Fast classification:
  - region membership and citation/similarity edge filtering;
  - entity-mention checks;
  - section types;
  - passage pre-filtering.
- **Out of scope:**
  - Embedders and rerankers. These are retrieval models owned by R2: run in-process at query time, or as R4 jobs in batch.
  - Answer generation for users. That's the query layer's job.
- **Bulk work** (thousands of summaries, tens of thousands of labels) still goes through C3, using a provider's batch API where the adapter supports it. R4 is involved only when an open model runs on the HPC.

### Contract C3 · LLM port

```python
# Task layer: what features call
result = llm.run("dedup_judge", DedupJudgeInput(a=item_a, b=item_b))
# -> TaskResult[DedupJudgeOutput] with .output, .call_id, .usage, .model

# Port: what tasks call; what adapters implement
class CompletionPort(Protocol):
    capabilities: Capabilities          # structured_output, prompt_caching, batch, vision
    def complete(self, req: CompletionRequest) -> CompletionResponse: ...
    def submit_batch(self, reqs: list[CompletionRequest]) -> BatchHandle: ...  # if capabilities.batch
    def batch_results(self, handle: BatchHandle) -> list[CompletionResponse]: ...
```

| Object | Fields |
| --- | --- |
| Task definition | `name`, `version`, prompt template, input and output schemas (Pydantic → JSON Schema), `model_role`, eval set path |
| `CompletionRequest` | `model_role`, `system`, `messages` (text and images), `output_schema` (optional), `max_tokens`, `temperature`, `cache_hints`, `request_id`, `task` + `task_version` |
| `CompletionResponse` | `content`, `parsed` (validated against the schema), `usage` (input, output, cache-read and cache-write tokens), `model_id`, `stop_reason`, `latency_ms`, `provider_request_id` |
| Model roles (config) | e.g. `judge`, `router`, `summarizer`, `labeler`, `ocr` → adapter + model ID per deployment |

**Rules:**
- Structured outputs are validated against the task's schema, with one repair retry before failing.
- Every call has a `request_id`, so retries are idempotent.
- Features never see provider-specific types.

### Adapters

| Adapter | Speaks | Targets | Structured output | Prompt caching | Batch |
| --- | --- | --- | --- | --- | --- |
| `anthropic` | Anthropic Messages API (official SDK) | NAS: Anthropic API. Institutional: the site LiteLLM gateway (D32); Claude on Bedrock | yes | yes on the API; to verify through the gateway (L4) | yes on the API; to verify through the gateway |
| `openai_compatible` | OpenAI Chat Completions and Embeddings | the gateway's OpenAI-format models (GPT, embeddings); vLLM or similar serving open models on the HPC | when the backend supports JSON-schema output | backend-dependent; assume no | no |
| `fake` | recorded responses | tests and CI | yes | — | yes |

**Example configuration, institutional site.** The real URL and model IDs live in the site profile:

```yaml
llm:
  adapters:
    gateway: {type: anthropic, base_url: https://litellm.example.org, api_key_env: LITELLM_KEY}
    gateway_openai: {type: openai_compatible, base_url: https://litellm.example.org/v1, api_key_env: LITELLM_KEY}
  roles:
    judge:      {adapter: gateway, model: <claude-haiku id>}
    router:     {adapter: gateway, model: <claude-haiku id>}
    labeler:    {adapter: gateway, model: <claude-sonnet id>}
    summarizer: {adapter: gateway, model: <claude-sonnet id>}
```

On the NAS, the same roles point at one `anthropic` adapter with an Anthropic API key.

### Contract C5 · Decision port

A decision model is a small trained classifier, ranker or scorer. It returns a label from a fixed set, plus a calibrated confidence, at a fraction of an LLM call's cost. It is not conversational: there are no prompts or messages.

```python
result = decide.run("region_membership", RegionInput(paper=p, region=r))
# -> DecisionResult(label="member", confidence=0.93, model="regmem@rev", call_id=...)

class DecisionPort(Protocol):
    def decide(self, req: DecisionRequest) -> DecisionResponse: ...
    def decide_many(self, reqs: list[DecisionRequest]) -> list[DecisionResponse]: ...
```

| Object | Fields |
| --- | --- |
| Decision task | `name`, `version`, input schema, label set, `model_id`, confidence band `[low, high]`, escalation task (a C3 task, or `drop`), eval set path |
| `DecisionResponse` | `label`, `confidence`, `scores` (per label), `model_id`, `latency_ms` |

**The escalation rule:**
- **Above `high`:** the label is used.
- **Below `low`:** the candidate is dropped, or gets the negative label.
- **In between:** the case goes to the escalation task through C3. The LLM's answer is logged as a labelled example for retraining.

Dedup's tiered matcher already works this way. It auto-decides outside its 0.90–0.97 band and sends only that band to `dedup_judge`.

**Serving.** The `grimoire-decide` image is an HTTP service in the compose stack, CPU only, with one generic classifier backbone and a small head per task. Models are trained on the HPC as R4 jobs, from logged LLM decisions plus hand labels.

| Decision task | Used in | Replaces |
| --- | --- | --- |
| `region_membership` | cartography: is this paper in this region? | an LLM read per paper |
| `edge_keep` | cartography: is this citation or similarity edge topical? | keeping every edge |
| `entity_mention` | is this dictionary hit really that entity? | `entity_disambiguate` for most cases |
| `section_type` | chunking: methods, results, … | heading heuristics |
| `passage_relevance` | `curated`: pre-filter before the LLM judge | an LLM read per passage |

### Call logs, provenance and limits

- **Logs:**
  - **`llm_calls`:** call ID, task + version, prompt hash, adapter, model ID, usage, estimated cost, latency, outcome, timestamp. The full prompt and response are kept when the output is persisted (a map summary, a dedup decision, a training label); otherwise for a configurable retention period.
  - **`decision_calls`:** the same shape. Sampled when nothing is persisted; always kept when a decision lands in `derivations`.
- **Provenance:** a persisted model output links through `derivations` to its source chunks and its call ID.
- **Budgets:** per-role token budgets per day. When a budget runs out, `curated` falls back to `filtered` with a flag, and batch tasks pause rather than fail.
- **Retries and timeouts:** backoff on `429` and `5xx`, at most 3 attempts, and a timeout per role.
- **Caching:** prompt caching on the `anthropic` adapter for long shared prefixes. That matters most for E3's per-chunk context, where the whole paper is the shared prefix. An optional response cache, keyed by prompt hash, covers deterministic tasks.
- **Batch:** bulk tasks use `submit_batch` when available.

### Task catalogue

Each task ships with a versioned prompt or model, a schema and an eval set. A change that lowers the eval score does not merge.

| Task | Port | Used by | Output | Eval set | Exists in v1 |
| --- | --- | --- | --- | --- | --- |
| `dedup_judge` | C3 | R2 dedup (band 0.90–0.97) | same work? + reason | the 100-pair dedup oracle | yes, `dedup_llm.py` |
| `metadata_fallback` | C3 | identification when Crossref, arXiv and Open Library fail | CSL-JSON fields | Phase 1 metadata oracle misses | yes, `resolve/llm_fallback.py` |
| `chunk_context` | C3 | E3 contextual prefixes | 50–100 tokens of context per chunk | E0 retrieval delta | no |
| `relevance_label` | C3 | E0, E2, E5 training and eval labels | 0–3 grade per (query, passage) | ~100 hand-checked judgments | no |
| `query_gen` | C3 | E0, E5 synthetic questions | questions per passage | round-trip filter + review | no |
| `query_plan` | C3 | `curated` | rewritten query, sub-queries, extracted filters | E0 | no |
| `relevance_judge` | C3 | `curated` | keep / drop + score per passage | E0 graded labels | no |
| `passage_trim` | C3 | `curated` | sentence spans to keep | hand-labelled sample | no |
| `region_summary` | C3 | cartography | summary + key papers + entities | reader panel, 30 regions | no |
| `entity_disambiguate` | C3 | escalation from `entity_mention` | entity ID or none | hand-labelled mentions | no |
| `page_ocr` | C3 | extraction, if a VLM is chosen | Markdown + LaTeX per page | old-page set | no |
| `region_membership`, `edge_keep`, `entity_mention`, `section_type`, `passage_relevance` | C5 | see the C5 table | label + confidence | per task, from logged escalations | no |

### Milestones and gates

- [ ] **L1 · LLM port** `human`: task and port interfaces, `fake` adapter, `llm_calls` log; contract frozen as a draft.
- [ ] **L2 · Anthropic adapter** `auto`: NAS direct; structured output and prompt caching verified.
- [ ] **L3 · Existing tasks moved** `auto`: `dedup_judge` and `metadata_fallback` run through the port; dedup oracle unchanged (P/R ≥ 0.95). Needs S1.
- [ ] **L4 · Gateway** `site`:
  - `anthropic` adapter through the site gateway, with caching and batch probed.
  - `openai_compatible` adapter for the gateway's OpenAI-format endpoints.
  - The same task evals pass on both adapters.
- [ ] **L5 · Query and label tasks** `auto`: `query_plan`, `relevance_judge`, `passage_trim`, `relevance_label`, `query_gen`, `chunk_context` with evals. Unblocks S6, E0 and E3.
- [ ] **L6 · Batch** `auto`: `submit_batch` on the `anthropic` adapter; `region_summary` at scale for S7.
- [ ] **K1 · Decision port** `human`: interfaces, escalation rule, a `fake` adapter, `decision_calls` log; contract frozen as a draft.
- [ ] **K2 · First decision models** `auto`: `section_type` and `passage_relevance` trained on the HPC; each beats its heuristic or LLM baseline on its eval at a stated cost per thousand calls. Unblocks S6 and S7.

### Open questions

These are answered by probing the gateway at the site while building L4 (D27):

- [ ] Do prompt caching and the batch API work through the gateway's Anthropic endpoint?
- [ ] What rate limits and cost accounting does the gateway expose per key?
- [ ] Does the gateway serve any open models usable on the HPC side, or for vision OCR?

## R4 · Runners

R4 moves heavy work off the Grimoire server. Grimoire queues tasks, batches them and pushes each batch to a configured runner. The runner starts a container that knows nothing about Grimoire beyond contract C4.

### Boundary

| Role | Owns | Knows about |
| --- | --- | --- |
| Task author (R2 or R3, e.g. the GROBID, embedding or training step) | a job image and its task definition | C4 only |
| Dispatcher (Grimoire) | queue, batching, choosing a runner and target, tracking status | tasks, runner adapters |
| Runner adapter | submitting, polling and cancelling on one platform | C4 + its platform (Docker, Slurm, AWS Batch) |
| Job container | doing the work, writing outputs and a result file | C4 only; no database, no Grimoire code required |
| Collector (Grimoire) | validating results and loading them into Postgres | C4 + R2's data model |

Nothing has to stay online between jobs: runners are asked to start work, and the collector reads what finished.

### Contract C4 · Job contract

A job is one container run over one batch. It reads a JobSpec, processes each task in it, writes outputs to the given location, and ends with a result file listing what happened to every task.

**JobSpec v1** (passed as `/job/spec.json`, or by URI in `GRIMOIRE_JOB_SPEC`):

```json
{
  "spec_version": 1,
  "job_id": "0192f5…",
  "task": {"name": "grobid-fulltext", "version": "0.8.1-1"},
  "image": "registry.example.org/grimoire/grobid-fulltext@sha256:…",
  "params": {"consolidate_header": false},
  "models": [{"id": "…", "revision": "…", "uri": "…"}],
  "tasks": [
    {"task_id": "0192f5…a", "input_hash": "…", "inputs": [{"name": "pdf", "uri": "https://grimoire.example.org/api/jobs/v1/blobs/…?sig=…", "sha256": "…"}]}
  ],
  "output": {"uri_prefix": "https://grimoire.example.org/api/jobs/v1/outputs/0192f5…/", "mode": "signed_put"},
  "resources": {"cpus": 8, "mem_gb": 16, "gpus": 0, "gpu_type": null, "walltime_min": 120}
}
```

`models` lists the model weights a job needs (embedders, rerankers, students being trained), pinned by revision. The runner stages them like any other input.

**Result manifest** (written last, at `<uri_prefix>/result.json`):

```json
{
  "job_id": "0192f5…",
  "tasks": [
    {"task_id": "0192f5…a", "status": "ok", "outputs": [{"name": "tei", "uri": "…/0192f5…a/tei.xml", "sha256": "…", "media_type": "application/tei+xml"}], "metrics": {"seconds": 2.4}},
    {"task_id": "0192f5…b", "status": "failed", "error": {"code": "grobid_timeout", "message": "…", "retryable": true}}
  ],
  "runtime": {"image_digest": "sha256:…", "host": "…", "started_at": "…", "finished_at": "…"}
}
```

**Container rules:**

- One OCI image per task family, runnable unchanged by Docker and Apptainer; no root, no writes outside `/tmp` and `/job`.
- Per-task failures go in the result file, and the process exits `0`. A non-zero exit means the whole job failed and may be retried.
- Outputs are keyed by `task_id`, so re-running a job overwrites the same objects. `result.json` is written last and marks completion.
- Network access only to the input and output URIs, and to a declared service such as a GROBID sidecar inside the job.
- The image declares its task name, version and default resources in labels, so the dispatcher needs no separate registry.
- An image declares which model origins it contains, so the dispatcher can refuse a target whose site profile forbids them (D39).

### Runner interface and task lifecycle

A runner adapter is three calls plus a log fetch:

```python
class Runner(Protocol):
    name: str                                   # "local", "slurm", "aws-batch"
    targets: list[RunnerTarget]                 # e.g. a CPU cluster and a GPU cluster (D44)
    capabilities: RunnerCapabilities            # gpus, gpu_types, max_walltime, image_format, staging_modes
    def submit(self, spec: JobSpec, target: str) -> RunHandle: ...
    def status(self, handle: RunHandle) -> RunStatus: ...   # pending | running | exited(code) | lost
    def cancel(self, handle: RunHandle) -> None: ...
    def logs(self, handle: RunHandle, tail: int = 200) -> str: ...
```

The dispatcher:
1. Picks a runner and target by deployment config, the task's needs (GPU, GPU type, walltime) and the model-origin rules.
2. Forms batches of 500–5,000 tasks.
3. Submits each batch and polls `status`.

The collector then reads `result.json`.

**Task states:**

| State | Meaning |
| --- | --- |
| `queued` | waiting for a batch |
| `batched` | in a batch not yet submitted |
| `submitted` | runner accepted the job |
| `running` | runner reports it running |
| `collected` | its `result.json` entry was `ok` and loaded |
| `failed` | its entry was `failed`, or the job exited non-zero or was `lost`; retried in a new batch |
| `dead_letter` | failed three times; listed in an operator report |

A batch whose job exits non-zero, or is `lost`, sends all its unfinished tasks to `failed`. A task marked `failed` in `result.json` goes there alone. Tasks are re-batched on retry, so one bad input cannot hold back the others.

### Data staging and failure handling

Jobs reach their data through URIs, so no runner needs shared storage with Grimoire. The staging mode is chosen per target.

| Staging mode | How inputs and outputs move | Good for |
| --- | --- | --- |
| `signed_get` / `signed_put` (default) | short-lived signed HTTPS URLs to Grimoire's job blob endpoints; the job needs no credentials | NAS; an HPC whose compute nodes can reach the server; AWS |
| `s3` | an S3-compatible bucket both sides can reach | AWS Batch; an HPC site with a shared object store |
| `posix` | a staging directory on the cluster's shared filesystem, filled and emptied through the login node (rsync over SSH) | an HPC whose compute nodes cannot reach the server; also the natural fit when CPU and GPU clusters share one filesystem. **The pilot site's mode (D47)** |

**`posix` staging in detail:**
1. **Stage in.** The dispatcher rsyncs each batch's inputs into `<staging>/<job_id>/in/`, through a login node. Model weights and `.sif` images go into content-addressed caches, `<staging>/models/` and `<staging>/images/`, and are copied once rather than per job.
2. **Spec.** The JobSpec's input, model and output URIs are `file://` paths under that root.
3. **Run.** The job reads and writes only there.
4. **Collect.** The collector polls for `result.json` through the login node, rsyncs the outputs back, then deletes the job directory.

One staging root on the shared filesystem serves both the CPU and GPU clusters.

- **Idempotency.** A task is unique on (task name, version, input hash, model revisions), so a completed one is never queued again.
- **Partial results.** The collector loads every `ok` task from a `result.json`, even if others failed.
- **Lost jobs.** A job not seen in `status` for longer than its walltime plus a grace period is marked `lost`.
- **Poison inputs.** A task that fails three times goes to `dead_letter`, and never blocks its batch again.

### Adapters

| Adapter | Submits with | Status from | Image format | Scales to zero | Where |
| --- | --- | --- | --- | --- | --- |
| `local` | `docker run` (or Podman), bounded concurrency | container exit code | OCI | yes | NAS, laptop, institutional server |
| `slurm` | `sbatch` job arrays over SSH to a login node (D44, D47); pluggable backend for slurmrestd or a site REST API later | `sacct` | Apptainer `.sif` built from the OCI image, pre-staged on the shared filesystem | yes | institutional HPC, CPU and GPU targets |
| `aws-batch` | `SubmitJob` on a spot compute environment | `DescribeJobs` | OCI in ECR | yes | AWS, for one-off backfills or overflow |

GPU tasks (embedding, training, reranking at scale, VLM OCR) declare `gpus` and optionally `gpu_type`. Adapters map these to `--gpus`, Slurm `--gres`, or a GPU compute environment.

**Sizing.** The figures below are estimates to be replaced by measurements in J3 and J4.

| Job | Hardware | Estimate |
| --- | --- | --- |
| GROBID full text, 15k library | NAS `local` | 12–42 h (3–10 s per paper on CPU) |
| GROBID full text, 1.4M papers | CPU cluster | ~35–115 CPU-days; hours of wall time at cluster width |
| Embed 60M chunks, 0.1–0.3B model | CPU cluster | ~1–2k node-hours, about a day on 100 nodes |
| Embed 60M chunks, 8B model | GPU cluster | about a day on 16 H200s |

Training jobs (E2, E5, E7, K2) are tens of H200-hours each.

### Conformance kit

| Piece | Path | Used by |
| --- | --- | --- |
| JobSpec and result JSON Schemas | `contracts/jobs/v1/` | task authors, runner authors |
| `grimoire job validate <image>` | CLI | task authors: runs the image on fixture inputs with the `local` runner; checks `result.json` against the schema, re-run idempotency and the exit-code rule |
| `grimoire runner check <name> [--target <t>]` | CLI | runner authors: submits a no-op image; checks status transitions, cancel and logs |
| Reference image `grimoire/job-echo` | registry | hashes its inputs and writes them back; the smallest valid job |

### Milestones and gates

- [ ] **J1 · Contract draft** `human`: JobSpec and result schemas (with `models` and `gpu_type`), staging modes, reference image; frozen as a draft.
- [ ] **J2 · Local runner** `auto`: dispatcher, collector and `local` adapter. `job-echo` passes `job validate`; a killed job retries and ends `collected`.
- [ ] **J3 · First real images** `auto`: GROBID full text, chunk embedding and the E0 eval harness packaged per C4. Unblocks S3 and E1.
- [ ] **J4 · Slurm runner** `site`:
  - SSH submission to a CPU target and a GPU target.
  - `posix` staging through the login node, with content-addressed model and image caches (D47).
  - `runner check` passes on both targets.
  - The same batch gives byte-identical outputs on `local` and `slurm` (CPU tasks).
- [ ] **J5 · AWS Batch runner** `site`: a backfill batch on spot instances; the compute environment is back at zero afterwards.

### Open questions

These are answered by probes at the deploying site (D27):

- [x] Can the clusters' compute nodes reach the institutional server? No, only the login nodes reach the network, so the site uses `posix` (D47).
- [x] Where do job images live? As `.sif` files in the shared staging cache, which both clusters read (D47).
- [ ] Is an S3-compatible object store reachable from both the server and the HPC? IT is checking. If yes, `s3` becomes an option alongside `posix`.
- [ ] Can submission move off SSH? This depends on a longer-lived token for the DOE HPC REST API, now under discussion with HPC and cybersecurity.
- [ ] What account or service identity should the runner submit under? Rodrigo's account for now; a service account is part of the same discussion.

