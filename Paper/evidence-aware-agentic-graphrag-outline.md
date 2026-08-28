# Evidence-Aware Agentic GraphRAG for Bilingual University Administrative Question Answering

> **Manuscript scaffold — AICON 2026 / Springer LNICST**  
> Target: full paper, 12–16 pages, English.  
> Status legend: **MEASURED** = produced by the current reproducible runner; **IMPLEMENTED** = present in code and unit-tested; **TARGET** = intended design requiring end-to-end validation; **TBD** = not yet measured.  
> Do not remove these labels until every claim has an experiment artifact.

## Paper positioning

**Primary venue fit.** AICON 2026 explicitly includes large language models, agentic AI, knowledge representation, intelligent agents, AI in education, and responsible AI. The paper should be positioned as a trustworthy AI system and evaluation study, not merely a university chatbot implementation.

**Central claim to test.** Combining governed hybrid retrieval, provenance-preserving graph expansion, evidence-quality assessment, and a coverage-aware agent workflow improves answer support and reliability for bilingual, time-sensitive administrative questions without sacrificing reproducibility.

**Current evidence boundary.** Only the seven-question M0 development smoke test is currently measured. It uses draft ground truth and is not a submission-grade result. M1–M4, GraphRAG, agent, citation, and tool evaluations remain **TBD**.

## Proposed abstract (replace bracketed fields after the final benchmark)

University administrative question answering requires more than semantic similarity: answers must respect document validity, organizational authority, temporal scope, and exact procedural or numerical rules. We present **Evidence-Aware Agentic GraphRAG**, a bilingual Vietnamese–English framework that combines filtered BM25 and dense retrieval, a provenance-preserving knowledge graph, deterministic evidence reranking, and a specialist-agent workflow. PostgreSQL acts as the authoritative data store, while Qdrant and Neo4j are rebuildable retrieval projections; every candidate is revalidated against publication, approval, audience, category, and effective-date constraints before generation. The system is evaluated through five cumulative variants, from hybrid retrieval (M0) to coverage-aware agentic GraphRAG (M4), using [N] human-verified questions across [C] administrative categories. Compared with [strongest baseline], M4 improves [primary metric] by [X] while achieving [citation precision/coverage] of [Y] and median latency of [Z] ms. Ablations quantify the effects of graph retrieval, evidence reranking, quality scoring, and coverage-aware retry. The results indicate [main supported finding], while error analysis identifies [main limitation]. This work provides a reproducible design for evidence-grounded administrative assistants in low-resource bilingual settings.

**Keywords:** Retrieval-augmented generation; GraphRAG; agentic AI; evidence provenance; hybrid retrieval; bilingual question answering; university administration.

## 1 Introduction (about 1.5 pages)

### 1.1 Topic and practical context

- University policies and procedures are distributed across regulations, notices, forms, unit websites, and document versions.
- Vietnamese administrative questions frequently mix abbreviations, policy terminology, course codes, and English paraphrases.
- A plausible but outdated or weakly sourced answer can cause financial or academic harm.

### 1.2 Technical background

- Dense retrieval improves semantic matching but may miss exact identifiers and policy terms.
- BM25 captures lexical matches but is weaker for cross-lingual paraphrases.
- Knowledge graphs support multi-hop organizational, procedural, and provenance relations.
- Agentic workflows can choose tools and retry retrieval, but introduce routing, hallucination, latency, and reproducibility risks.

### 1.3 Research gap

Existing RAG studies often optimize relevance while treating authority, effective dates, document approval, evidence coverage, and deterministic calculations as secondary concerns. Evidence from vector, lexical, graph, and live-web sources is also frequently collapsed without preserving source-specific provenance. There is limited empirical evidence on whether a governed, coverage-aware GraphRAG workflow improves bilingual administrative QA over simpler retrieval baselines.

### 1.4 Objective

Design and evaluate a reproducible bilingual administrative QA system that:

1. retrieves complementary lexical, semantic, and graph evidence;
2. preserves document, organization, version, and chunk provenance;
3. enforces governance and temporal metadata filters;
4. routes calculation and procedure requests to typed deterministic tools; and
5. abstains or retries when required facts are not sufficiently supported.

### 1.5 Research questions

- **RQ1 — Retrieval:** Does BM25–dense fusion improve retrieval quality over either source alone for Vietnamese and English questions?
- **RQ2 — Graph contribution:** Does provenance-preserving graph retrieval improve recall and multi-hop question performance beyond M0 hybrid retrieval?
- **RQ3 — Evidence ranking:** Do deterministic reranking and evidence-quality scoring improve top-ranked evidence and citation correctness?
- **RQ4 — Agent contribution:** Does specialist routing plus coverage-aware retrieval improve answer completeness and faithfulness over non-agentic GraphRAG?
- **RQ5 — Reliability–cost trade-off:** What latency and token-cost overhead is introduced by each cumulative component?

### 1.6 Expected contributions

1. A governed architecture separating authoritative records from rebuildable lexical, vector, and graph projections.
2. A triple-retrieval method that concurrently retrieves BM25, dense, and graph candidates, deduplicates evidence, applies rank fusion, reranking, and deterministic tie-breaking.
3. An evidence-aware agent harness with bounded conversation memory, typed specialist tools, coverage assessment, and traceable failure behavior.
4. A bilingual and time-aware evaluation protocol with cumulative M0–M4 variants and component ablations.
5. An empirical analysis of where GraphRAG and agentic control help—and where a strong BM25 baseline remains preferable.

### 1.7 Paper organization

Section 2 reviews related work. Section 3 formalizes the task and evidence constraints. Section 4 presents the architecture. Section 5 describes retrieval and agent methods. Section 6 defines the experimental protocol. Section 7 reports results and ablations. Section 8 discusses errors, limitations, and responsible deployment. Section 9 concludes the paper.

## 2 Related Work (about 1.5 pages)

Create a comparison table with columns: study, domain, language, lexical retrieval, dense retrieval, graph, metadata governance, agent/tools, temporal evaluation, citation evaluation.

### 2.1 Retrieval-augmented generation

- Original RAG formulation and retrieval-grounded generation `[REF: RAG]`.
- Hallucination, attribution, and retrieval failure modes `[REF]`.

### 2.2 Lexical, dense, and hybrid retrieval

- BM25 and lexical ranking `[REF: Robertson et al.]`.
- Multilingual dense embeddings and BGE-M3 `[REF: BGE-M3]`.
- Reciprocal Rank Fusion `[REF: Cormack et al.]`.
- Hybrid-search score calibration and rank fusion `[REF]`.

### 2.3 Knowledge graphs and GraphRAG

- Knowledge-graph-enhanced retrieval and multi-hop QA `[REF]`.
- GraphRAG approaches and provenance limitations `[REF]`.

### 2.4 Agentic RAG, memory, and tool use

- Agentic retrieval, workflow orchestration, reflection/retry `[REF]`.
- Typed tools and deterministic computation `[REF]`.
- Bounded conversational memory and reproducibility `[REF]`.

### 2.5 Administrative and educational QA

- University/education chatbots and bilingual QA `[REF]`.
- State the missing combination: bilingual + versioned governance + GraphRAG + evidence coverage + deterministic tools.

## 3 Problem Formulation

Let a user query be

\[
q=(x,\ell,\mathcal{C},\mathcal{A},t),
\]

where \(x\) is the question text, \(\ell\in\{vi,en\}\) is the language, \(\mathcal{C}\) is a set of category filters, \(\mathcal{A}\) is an optional audience constraint, and \(t\) is the answer date (`as_of`).

The corpus contains versioned documents \(D\), chunks \(E\), organizations \(O\), categories \(C\), assets \(A\), entities \(V\), and reviewed facts \(F\). The objective is to produce answer \(y\) and citations \(Z\subseteq E\) such that:

- evidence is relevant to \(x\);
- each chunk passes approval, publication, audience, category, and effective-date constraints;
- claims in \(y\) are entailed by cited evidence or a deterministic tool output bound to evidence;
- required facts are covered; and
- unsupported answers are refused or qualified.

Define the governance predicate:

\[
G(e,q)=I_{approved}(e)I_{published}(e)I_{category}(e,\mathcal{C})
I_{audience}(e,\mathcal{A})I_{effective}(e,t).
\]

Only evidence with \(G(e,q)=1\) may reach answer generation.

## 4 System Architecture

### 4.1 End-to-end architecture

```mermaid
flowchart LR
    U[User query] --> C[Orchestrator: classify and select agent]
    C --> L1[Academic Affairs and Regulations Agent]
    C --> L2[Training Programs Agent]
    C --> L3[Courses and Subjects Agent]
    C --> L4[Guides and Procedures Agent]
    L1 --> W[Agent-local workflow]
    L2 --> W
    L3 --> W
    L4 --> W
    W <--> MEM[(Shared conversation plus namespaced agent memory)]
    W --> R1[BM25 search tool]
    W --> R2[Dense BGE-M3 search tool]
    W --> R3[Direct graph search tool]
    R1 --> F[Union, deduplicate, RRF]
    R2 --> F
    R3 --> F
    F --> RR[Evidence reranker and soft tie-break]
    RR --> GV[PostgreSQL governance revalidation]
    GV --> T[Agent-authorized typed tools if required]
    GV --> CV[Agent-local evidence coverage assessment]
    T --> CV
    CV -->|insufficient, policy allows| RETRY[Retrieval retry]
    RETRY --> R3
    CV --> GEN[Evidence-only generation]
    GEN --> OUT[Agent answer, citations, coverage and trace]

    PG[(PostgreSQL authoritative store)] --> GV
    PG --> Q[(Qdrant BM25 and dense projection)]
    PG --> N[(Neo4j graph projection)]
    R1 --> Q
    R2 --> Q
    R3 --> N
    R2OBJ[(Cloudflare R2 source objects)] --> PG
```

**Figure 1 caption.** End-to-end Evidence-Aware Agentic GraphRAG architecture. Solid arrows show the online query path; storage nodes distinguish the authoritative database from rebuildable retrieval projections. Add descriptive alt text in the final manuscript.

### 4.2 Data and governance architecture

| Layer | Technology | Role | Authority status |
|---|---|---|---|
| Source-object preservation | Cloudflare R2 (`PaperT9/`) | Original/canonical objects and attachments | Object store, not retrieval authority |
| Authoritative records | PostgreSQL | Documents, versions, categories, organizations, assets, chunks, ingest runs, graph-fact review, agent audit | System of record |
| Lexical/vector projection | Qdrant | BM25 sparse representation, BGE-M3 dense vectors, metadata payload filters | Rebuildable derived index |
| Graph projection | Neo4j | Structural traversal and validated knowledge facts | Rebuildable derived index |
| LLM | OpenRouter / Qwen | Classification, coverage assessment, grounded answer generation | Never a policy authority |
| Embedding | Cloudflare Workers AI / `@cf/baai/bge-m3` | Multilingual dense vectors | Derived representation |

PostgreSQL stores document identity and versions, original/canonical Markdown, full metadata, validity dates, approval/publication state, organizations and roles, categories, assets, ingestion runs, chunks and offsets, reviewed graph facts, and exact evidence provenance. Missing metadata remains nullable rather than being inferred.

### 4.3 Evidence graph

```mermaid
graph TD
    D[Document] -->|HAS_VERSION| DV[DocumentVersion]
    DV -->|HAS_CHUNK| C1[Chunk]
    C1 -->|NEXT| C2[Chunk]
    DV -->|IN_CATEGORY| CAT[Category]
    DV -->|ASSOCIATED_WITH: issuer/responsible/...| ORG[Organization]
    E1[Entity] -->|SUBJECT| F[Validated Fact]
    F -->|OBJECT| E2[Entity]
    F -->|SUPPORTED_BY| C1
```

Only reviewed facts with status `validated` are projected. LLM extractions first enter PostgreSQL as `candidate`; rejected or unreviewed facts cannot become trusted graph edges.

Direct graph retrieval uses a lane-filtered Neo4j full-text seed, then expands to adjacent chunks, shared organizations, and shared validated entities. Returned chunk IDs are hydrated and revalidated in PostgreSQL. A graph timeout is traced and lexical/dense results remain usable.

### 4.4 Cumulative research variants

| Variant | Components | Experimental purpose | Current status |
|---|---|---|---|
| M0 | Filtered BM25 + dense BGE-M3 + RRF | Strong non-graph retrieval baseline | **IMPLEMENTED; smoke MEASURED** |
| M1 | M0 + Neo4j GraphRAG | Isolate graph contribution | **IMPLEMENTED; result TBD** |
| M2 | M1 + orchestrator and four lane agents, each with tools, memory namespace and workflow | Isolate domain-agent routing | **IMPLEMENTED; result TBD** |
| M3 | M2 + agent-local evidence-quality and coverage assessment | Isolate evidence awareness | **IMPLEMENTED; e2e result TBD** |
| M4 | M3 + agent-local coverage-aware retrieval loop and triple retrieval | Test adaptive evidence acquisition | **IMPLEMENTED; end-to-end result TBD** |

### 4.5 Lane agents, tools, memory, and workflows

The four lanes shown in the architecture are **four stateful specialist agents**, not passive labels or retrieval filters. The orchestrator classifies a request and delegates it to exactly one primary lane agent. The selected agent owns its domain prompt/policy, allow-listed tools, namespaced working memory, coverage policy, retry budget, and answer workflow. A controlled handoff may be used for a genuinely cross-lane question; the handoff and contributing evidence must appear in the run trace.

| Lane agent | Primary scope/categories | Authorized domain tools | Agent-specific workflow emphasis |
|---|---|---|---|
| **Academic Affairs and Regulations Agent** | `hoc_vu`, regulations, academic policies, eligibility rules | triple/graph retrieval, policy comparison, GPA tool when policy-grounded | Resolve applicable version, scope, effective date, exceptions, and controlling rule |
| **Training Programs Agent** | `dao_tao`, `chuong_trinh_hoc`, curricula and program requirements | triple/graph retrieval, program structure lookup, procedure context | Connect program, cohort, curriculum version, required blocks, and responsible unit |
| **Courses and Subjects Agent** | `hoc_phan`, `mon_hoc`, course codes, prerequisites and grades | triple/graph retrieval, course lookup, course-grade and GPA tools | Resolve exact course identity, prerequisite relations, assessment rules, and calculations |
| **Guides and Procedures Agent** | `hanh_chinh`, procedures, applications, forms, deadlines and offices | triple/graph retrieval, procedure context, tuition tool, official CTU web search when freshness is explicitly required | Construct ordered steps and verify office, form, deadline, fee, and current source |

`calculation` and `official web` are therefore tool capabilities used by an authorized lane agent, not peer lanes competing with the four domain agents. Graph retrieval is likewise a shared evidence tool, not a user-facing lane.

Each lane agent executes the following workflow with domain-specific policies:

\[
Resolve\ Context \rightarrow Plan\ Required\ Facts \rightarrow Retrieve
\rightarrow Assess\ Evidence \rightarrow Invoke\ Tools
\rightarrow Retry/Handoff/Abstain \rightarrow Generate\ and\ Validate.
\]

Memory has three explicit levels:

| Memory level | Key | Contents | Boundary |
|---|---|---|---|
| Shared conversational memory | `thread_id` | Bounded recent user/assistant turns needed to resolve follow-ups | Readable by orchestrator and selected lane agent; latest 8 messages, max 8,000 characters |
| Lane working memory | (`thread_id`, `agent_id`) | Resolved entities, selected program/course/policy, unresolved required facts and prior handoff summary | Namespaced per agent; no silent cross-lane leakage |
| Run/workflow memory | `run_id` | Plan, retrieval rounds, evidence IDs, coverage, tool inputs/outputs, failures and handoffs | Immutable audit trace after completion |

Long-term personal-profile memory is excluded until consent, retention, correction, and deletion rules are defined. PostgreSQL retains the auditable message and tool history, while only a bounded context is sent to the LLM.

**Implementation boundary.** The four lane agents, runtime tool authorization, newest-first bounded context, namespaced PostgreSQL memory, workflow audit, citation fail-closed validation, M4 graph retry, and reproducible web-evidence manifests are implemented. Their end-to-end routing, memory and answer-quality gains remain unmeasured; explicit cross-lane handoff is deferred. Live web evidence remains restricted to hosts derived from the official CTU unit directory and is never labeled as an approved corpus document.

## 5 Method

### 5.1 Metadata-filtered candidate generation

The same category, approval, publication, validity, latest-version,
effective-date, and optional audience filters are applied to lexical and dense
prefetches. After rank fusion, PostgreSQL performs a second authoritative
governance check. This two-stage filtering prevents stale index payloads from
bypassing policy constraints.

### 5.2 BM25 retrieval

For query \(q\) and document chunk \(d\), standard BM25 is:

\[
s_{BM25}(q,d)=\sum_{w\in q} IDF(w)
\frac{tf(w,d)(k_1+1)}{tf(w,d)+k_1(1-b+b|d|/\overline{|d|})}.
\]

Report the exact Qdrant BM25 tokenizer, \(k_1\), \(b\), language-neutral processing, Vietnamese tokenization, and ASCII-folding configuration in the final implementation table. **TBD: export these parameters from the deployed collection rather than assuming defaults.**

### 5.3 Dense retrieval

Let \(\mathbf{h}_q\) and \(\mathbf{h}_d\) be BGE-M3 embeddings. Dense similarity is cosine similarity:

\[
s_{dense}(q,d)=\frac{\mathbf{h}_q^\top\mathbf{h}_d}
{\|\mathbf{h}_q\|_2\|\mathbf{h}_d\|_2}.
\]

The deployed embedding model is Cloudflare Workers AI `@cf/baai/bge-m3`. Record model revision, vector dimension, normalization, and collection distance in the experiment manifest.

### 5.4 Graph retrieval

Let \(S_q\) be the full-text graph seeds. For each seed chunk, the candidate neighborhood is:

\[
\mathcal{N}(S_q)=\mathcal{N}_{next}(S_q)\cup
\mathcal{N}_{org}(S_q)\cup\mathcal{N}_{entity}(S_q).
\]

Graph candidates preserve traversal reasons and supporting chunk identifiers. The graph is an evidence expansion mechanism, not an authority source; every candidate must satisfy \(G(e,q)=1\) after PostgreSQL hydration.

### 5.5 Triple retrieval and Reciprocal Rank Fusion

BM25, dense, and graph searches execute concurrently. Their raw scores are retained for analysis but never directly added because their scales differ. Results are unioned and deduplicated by `chunk_id`.

For source set \(\mathcal{S}=\{BM25,dense,graph\}\), RRF is:

\[
s_{RRF}(d)=\sum_{s\in\mathcal{S}_d}\frac{1}{k+r_s(d)},
\qquad k=60,
\]

where \(r_s(d)\) is the rank of candidate \(d\) in source \(s\), and \(\mathcal{S}_d\) contains sources that retrieved \(d\).

### 5.6 Deterministic evidence reranker

The current dependency-free reranker provides a reproducible second stage:

\[
s_R(d,q)=0.55R_c+0.25R_h+0.10I_{all}+0.10C_s,
\]

where \(R_c\) is query-term recall in chunk content, \(R_h\) is query-term recall in the heading path, \(I_{all}\) indicates that every normalized query term occurs in the heading or content, and \(C_s=|\mathcal{S}_d|/3\) is cross-source consensus.

Equal primary scores use the deterministic order: higher RRF score, more agreeing sources, better source rank, greater heading overlap, document key, and chunk UUID. This is called a *soft tie-break* because it resolves equal scores rather than replacing the main reranker.

### 5.7 Evidence-quality scoring

For evidence item \(e\), the configurable quality score is:

\[
Q(e)=\frac{0.35R_e+0.20A_e+0.15F_e+0.20P_e+0.10C_e}{1.00},
\]

where \(R_e\), \(A_e\), \(F_e\), \(P_e\), and \(C_e\) denote relevance,
authority, freshness, provenance, and consistency. The deterministic runtime
derives relevance from incoming rank, authority from the issuing-authority or
official-host record, freshness from publication/effective date with one-year
decay, provenance from stable version/path or URL/hash pairs, and consistency
from cross-retriever agreement. Components and the final score are retained per
evidence item before M3/M4 coverage assessment. **Do not claim an M3 gain until
the ablation is run and these heuristic components are calibrated on the
verified development set.**

### 5.8 Required-fact coverage

If \(F_q\) is the set of required facts inferred for query \(q\), and \(F_E\subseteq F_q\) is the supported subset, then:

\[
Coverage(q,E)=
\begin{cases}
1, & |F_q|=0,\\
\frac{|F_E|}{|F_q|}, & \text{otherwise}.
\end{cases}
\]

M4 should retry retrieval only when coverage is below the configured threshold, the retry budget is not exhausted, and the additional retrieval branch has not already been executed successfully. **Implementation note:** the current workflow marks triple retrieval as graph-used before assessment, making the present graph-retry condition unreachable. Fix and test this state transition before the M4 experiment.

### 5.9 Typed deterministic CTU tools

#### Course grade

Each component score is first rounded half-up to one decimal. Given scores \(x_i\) and weights \(w_i\) with \(\sum_i w_i=100\):

\[
S_{10}=Round_{0.1}\left(\sum_i Round_{0.1}(x_i)\frac{w_i}{100}\right).
\]

The current conversion is: A \([9,10]\), B+ \([8,9)\), B \([7,8)\), C+ \([6.5,7)\), C \([5.5,6.5)\), D+ \([5,5.5)\), D \([4,5)\), and F \([0,4)\), mapped to grade points 4, 3.5, 3, 2.5, 2, 1.5, 1, and 0.

#### GPA

For eligible courses \(\mathcal{I}\), credits \(c_i\), and grade points \(g_i\):

\[
GPA=Round_{0.01}\left(\frac{\sum_{i\in\mathcal{I}}c_ig_i}
{\sum_{i\in\mathcal{I}}c_i}\right).
\]

Statuses M, I, and W are excluded. Physical education is excluded from semester/academic-year GPA; conditional courses and zero-point courses are excluded from cumulative GPA, matching the current typed policy implementation. Each rule must be checked against the cited regulation and a human-created oracle test set.

#### Tuition

For line item \(i\), with credits \(c_i\), actual rate \(r_i\), multiplier \(m_i\), exemption basis \(b_i\), and reduction percentage \(p_i\):

\[
Gross_i=c_ir_im_i,
\qquad Reduction_i=c_ib_i\frac{p_i}{100},
\]

\[
Payable_i=Round_{1\ VND}\left(\max(0,Gross_i-Reduction_i)\right).
\]

All computations use decimal arithmetic; arbitrary expressions and `eval` are prohibited. Tool outputs retain evidence identifiers and policy references.

## 6 Experimental Design

### 6.1 Dataset

Report:

- number of source documents, versions, chunks, categories, organizations, reviewed facts, and date range;
- Vietnamese/English distribution and question translation protocol;
- categories such as `hoc_phi`, `hoc_vu`, `hanh_chinh`, `ky_tuc_xa`, `ho_tro_tai_chinh`, and others actually represented;
- question types: direct lookup, multi-document synthesis, multi-hop organization/procedure, temporal conflict, eligibility, calculation, and current official-web lookup;
- annotation procedure, annotator count, disagreements, adjudication, and verified status;
- versioned `as_of` date for each question.

**Submission rule:** use only `review_status=verified` questions for reported paper results. Keep draft questions for development only.

### 6.2 Systems and ablations

**Cumulative systems:** M0, M1, M2, M3, M4.

**Retrieval ablations:**

- BM25 only;
- dense only;
- BM25 + dense RRF;
- graph only;
- triple retrieval;
- triple without graph;
- triple without reranker;
- triple without soft tie-break;
- triple with alternative learned/cross-encoder reranker, if added.

**Agent ablations:**

- no classifier (fixed lane);
- classifier plus passive metadata lane, without autonomous lane-agent workflow;
- shared generic specialist versus four domain lane agents;
- lane working memory disabled;
- cross-lane handoff disabled;
- no evidence-quality scoring;
- no coverage assessment;
- no retry;
- no memory / bounded memory;
- LLM arithmetic vs deterministic tool, for controlled calculation questions only.

### 6.3 Metrics

**Retrieval:** Hit@1/3/5/10, Recall@1/3/5/10, MRR@10, nDCG@10, graph-only recall contribution, and source overlap.

For \(N\) queries:

\[
Hit@k=\frac{1}{N}\sum_q \mathbb{1}[Rel_q\cap Top_k(q)\neq\varnothing],
\]

\[
Recall@k=\frac{1}{N}\sum_q\frac{|Rel_q\cap Top_k(q)|}{|Rel_q|},
\]

\[
MRR@10=\frac{1}{N}\sum_q\frac{1}{rank_q^{first}},
\]

\[
nDCG@10=\frac{1}{N}\sum_q\frac{DCG_q@10}{IDCG_q@10}.
\]

**Answer quality:** exact match/F1 where applicable, semantic correctness with a published rubric, completeness, abstention accuracy, and human preference.

**Evidence quality:** citation precision, citation recall, citation entailment, required-fact coverage, unsupported-claim rate, and temporal-validity accuracy.

**Routing/tools:** category accuracy, lane-agent accuracy, cross-lane handoff precision/recall, tool-selection accuracy, tool-input validity, calculation exactness, memory carry-over accuracy, memory leakage rate, and recovery rate.

**Efficiency:** p50/p95 end-to-end latency, per-source latency, LLM calls, input/output tokens, estimated cost, graph timeout rate, and failure rate.

### 6.4 Statistical analysis

- Use paired bootstrap 95% confidence intervals for retrieval and answer metric differences.
- Use a paired randomization/permutation test or Wilcoxon signed-rank test where assumptions fit.
- Report effect sizes, not only p-values.
- Stratify by language, category, direct vs multi-hop, and temporal vs non-temporal questions.
- Predefine the primary metric: recommended **citation-supported answer completeness**, with retrieval nDCG@10 as the main diagnostic metric.
- Use at least three repeated runs for LLM-dependent variants with fixed model/settings; deterministic retrieval should be checked for identical rankings.

### 6.5 Reproducibility settings

| Setting | Value |
|---|---|
| LLM endpoint | OpenRouter-compatible endpoint |
| LLM model | `qwen/qwen3-next-80b-a3b-instruct` |
| LLM output cap | 1,200 tokens; 512 for routing/coverage |
| Embedding | Cloudflare Workers AI `@cf/baai/bge-m3` |
| RRF constant | 60 |
| Graph timeout | 3 s |
| Conversation window | latest 8 messages, max 8,000 characters |
| Candidate limit | `min(30, max(10, 3 × requested_limit))` |
| Randomness | TBD: record temperature, seed/support, and retry policy |
| Hardware/software | TBD: CPU, RAM, Docker, PostgreSQL, Qdrant, Neo4j, Python/package lock |

## 7 Results

### 7.1 M0 development smoke test — **MEASURED, NOT PAPER-FINAL**

The current artifact contains seven questions with `ground_truth_status=draft_allowed`. It covers a small set of Vietnamese and English tuition, dormitory, and student-loan queries. Therefore, the table is useful for pipeline debugging only and must not be presented as the main empirical result.

| Retrieval mode | Hit@1 | Recall@1 | Hit@3 | Recall@3 | MRR@10 | nDCG@10 | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | **0.7143** | **0.7143** | 1.0000 | 1.0000 | **0.8571** | **0.8946** | **308.34** |
| Dense BGE-M3 | **0.7143** | **0.7143** | 1.0000 | 1.0000 | **0.8571** | **0.8946** | 874.09 |
| Hybrid RRF | 0.5714 | 0.5714 | 1.0000 | 1.0000 | 0.7857 | 0.8418 | 933.30 |

Hit@5/10 and Recall@5/10 are 1.0000 for all three modes in this development sample.

**Honest preliminary interpretation.** The smoke test does not support a claim that hybrid retrieval outperforms either single retriever. BM25 and dense tie on effectiveness, while BM25 is approximately 2.83× faster than dense and 3.03× faster than hybrid by mean latency. Hybrid loses rank-one quality on this small sample. The likely causes to test include RRF candidate ordering, overly broad document-level relevance labels, duplicated/near-duplicated versions, English lexical normalization, metadata filtering, and untuned retrieval depth. No statistical conclusion is valid at \(n=7\).

### 7.2 Submission-grade retrieval results — **TBD**

| System | Hit@1 | Recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 ms | 95% CI vs M0 |
|---|---:|---:|---:|---:|---:|---:|---|
| BM25 | TBD | TBD | TBD | TBD | TBD | TBD | — |
| Dense | TBD | TBD | TBD | TBD | TBD | TBD | — |
| M0 hybrid | TBD | TBD | TBD | TBD | TBD | TBD | reference |
| M1 GraphRAG | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| M4 triple retrieval | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

### 7.3 Triple-retrieval ablation — **TBD**

| Variant | Sources | Reranker | Soft tie-break | nDCG@10 | Multi-hop Recall@10 | Unsupported evidence rate | Latency |
|---|---|---|---|---:|---:|---:|---:|
| Full triple | B+D+G | deterministic | yes | TBD | TBD | TBD | TBD |
| No graph | B+D | deterministic | yes | TBD | TBD | TBD | TBD |
| No reranker | B+D+G | none | yes | TBD | TBD | TBD | TBD |
| No tie-break | B+D+G | deterministic | no | TBD | TBD | TBD | TBD |
| Graph only | G | deterministic | yes | TBD | TBD | TBD | TBD |

### 7.4 Agent and evidence results — **TBD**

| Variant | Answer correctness | Citation precision | Citation recall | Fact coverage | Unsupported claims | Abstention accuracy | p95 latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| M2 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| M3 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| M4 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

### 7.5 Typed-tool correctness — **TBD**

| Tool | Test cases | Exact accuracy | Invalid-input rejection | Evidence binding | Notes |
|---|---:|---:|---:|---:|---|
| Course grade | TBD | TBD | TBD | TBD | Boundary and rounding cases |
| GPA | TBD | TBD | TBD | TBD | M/I/W, PE, conditional, F exclusions |
| Tuition | TBD | TBD | TBD | TBD | Multipliers, bases, reductions, rounding |

### 7.6 Language and category analysis — **TBD**

Report paired VI/EN performance and per-category metrics. Do not average away categories with few or no questions. Include a support count beside every subgroup metric.

### 7.7 Efficiency and failure behavior — **TBD**

Report graph timeouts, fallback success, LLM JSON-validation failures, web fetch failures, per-stage latency, and cost. A degraded run must remain visible in the trace rather than silently becoming a successful full-system sample.

## 8 Discussion

### 8.1 Answers to research questions

Write one evidence-backed paragraph per RQ. Start each paragraph with the measured answer, then effect size and confidence interval, then the likely mechanism. Do not repeat the Results tables.

### 8.2 Why hybrid may underperform a strong lexical baseline

Use the verified benchmark to investigate rank fusion depth, duplicate versions, relevance granularity, cross-lingual query behavior, and whether graph expansion adds genuinely new relevant evidence or merely more candidates. A negative or mixed result is publishable if analyzed rigorously.

### 8.3 Governance and provenance implications

Discuss the value and cost of keeping PostgreSQL authoritative, revalidating derived-index results, preserving document versions and organizational roles, and requiring reviewed facts before graph projection.

### 8.4 Agentic value beyond retrieval

Separate retrieval gains from orchestration gains. An agent is useful only if routing, tool use, coverage, abstention, or recovery improves a defined metric enough to justify added latency and failure modes.

### 8.5 Practical implications

- Safer support for students and staff.
- Auditable citations and calculation traces.
- Rebuildable search infrastructure without losing authoritative history.
- Applicability to other regulated or versioned administrative domains.

## 9 Threats to Validity, Ethics, and Limitations

### 9.1 Internal validity

- Small or uneven categories may favor particular retrievers.
- Draft or document-level labels can inflate Recall@k.
- LLM judges can introduce model bias; use human adjudication and blinded ordering.
- Changing external APIs or model revisions can affect repeatability.

### 9.2 External validity

- Results from CTU policies may not generalize to other universities or legal regimes.
- Vietnamese–English performance does not imply general multilingual performance.
- Official websites change and live-web results are time-dependent.

### 9.3 Construct validity

- Retrieval relevance does not guarantee answer faithfulness.
- Coverage assesses required-fact support but may not capture ambiguity or policy interpretation.
- Latency measured on a development machine may differ from production deployment.

### 9.4 Ethics, privacy, and responsible use

- Do not ingest personal student records into the research corpus.
- Redact credentials and personally identifiable information from traces.
- Present the system as decision support, not the final authority for high-impact academic/financial decisions.
- Preserve source date, validity, approval, and unit authority in every citation.
- Define retention and consent rules before adding long-term user-profile memory.
- Document any generative-AI use in the manuscript as required by the publisher; human authors remain accountable.

### 9.5 Current implementation limitations

- Citation validation is deterministic and lexical; semantic claim entailment still requires human or independently calibrated evaluation.
- Calculation evidence IDs are runtime-validated, but formula/input correctness still requires a larger end-to-end oracle set.
- Evidence-quality component calibration is not yet empirically validated.
- Web traces freeze the exact excerpt used plus its hash and timestamps, but long-term full-HTML archival remains optional future work.
- The agent benchmark runner and draft four-lane seed exist, but no verified M2-M4 paper result has been produced.

## 10 Conclusion (draft only after final results)

This study introduced Evidence-Aware Agentic GraphRAG, a governed bilingual framework combining lexical, dense, and graph retrieval with provenance-aware evidence assessment and typed specialist tools. On [N] verified questions, [main measured result]. The ablation study showed [component effect], while [negative or mixed finding] demonstrates that added agentic or graph complexity is not universally beneficial. The system’s separation of authoritative records from rebuildable projections enables [practical implication]. Future work should address [largest limitation] and evaluate the approach across institutions and policy domains.

Do not repeat the abstract verbatim, introduce new results, or make a stronger claim than the measured evidence.

## Figure and table plan

| ID | Artifact | Purpose | Source/status |
|---|---|---|---|
| Fig. 1 | End-to-end architecture | Show classifier, triple retrieval, ranking, agents, tools, stores | Mermaid above; redraw as vector flowchart |
| Fig. 2 | Evidence graph schema | Show structure, organizations, validated facts, provenance | Mermaid above; derive from Neo4j schema |
| Fig. 3 | Agent state/workflow | Show memory → classify → retrieve → assess → retry/tool → answer | Derive from LangGraph; include failure edges |
| Fig. 4 | M0–M4 cumulative design | Make ablation logic visually explicit | TBD |
| Fig. 5 | Retrieval effectiveness by language/category | Avoid aggregate-only claims | Final benchmark TBD |
| Fig. 6 | Quality–latency Pareto plot | Compare M0–M4 trade-off | Final benchmark TBD |
| Table 1 | Related-work comparison | Establish research gap | Literature review TBD |
| Table 2 | Corpus and benchmark statistics | Establish coverage and balance | Dataset audit TBD |
| Table 3 | M0 retrieval baselines | Core retrieval result | Smoke present; verified run TBD |
| Table 4 | Triple-retrieval ablation | Isolate graph/rerank/tie-break | TBD |
| Table 5 | M0–M4 answer/evidence results | Main system comparison | TBD |
| Table 6 | Typed-tool correctness | Validate deterministic tools | TBD |

All final figures require descriptive alt text. Use flowcharts and data-derived plots rather than generative illustrations.

## Reproducibility and claim checklist

- [ ] Freeze the exact dataset snapshot and record checksums.
- [ ] Human-verify the final retrieval and end-to-end gold sets.
- [ ] Record category/language/question-type support counts.
- [x] Fix and test the M4 coverage-retry transition.
- [x] Replace the generic specialists with the four domain lane agents and agent-local workflows.
- [ ] Add namespaced lane working memory and explicit, traceable cross-lane handoff.
- [x] Verify that each lane agent can invoke only its allow-listed tools.
- [x] Add deterministic claim/citation validation and unsupported-claim measurement.
- [x] Reject calculation-tool evidence IDs that are absent from the current ranked evidence window.
- [ ] Verify formula/input correctness on a larger end-to-end calculation oracle set.
- [x] Enforce and test specialist tool allowlists at runtime.
- [x] Freeze exact official-web evidence excerpts, URLs, timestamps and hashes in run traces.
- [ ] Export Qdrant BM25/vector settings and Neo4j index/schema settings.
- [ ] Record model identifiers, model revisions, prompts, temperature, token caps, and retry policy.
- [ ] Run M0–M4 and all preregistered ablations on the same verified questions.
- [ ] Report confidence intervals, effect sizes, and failed runs.
- [ ] Run at least three repetitions for LLM-dependent systems.
- [ ] Perform blinded human evaluation with agreement statistics.
- [ ] Replace every `TBD`, bracketed value, and `[REF]` marker.
- [ ] Convert to the official Springer LNICST template.
- [ ] Keep the final full paper within 12–16 pages.
- [ ] Add alt text to all figures/tables and disclose reportable AI assistance.

## Evidence map to repository artifacts

| Paper claim/artifact | Repository evidence |
|---|---|
| M0–M4 definitions | `Muagsy/README.md` |
| Authoritative schema and governance | `Muagsy/docs/schema.md` |
| Graph projection and retrieval | `Muagsy/docs/graphrag.md` |
| Agent lifecycle, memory, and tools | `Muagsy/docs/agent-harness.md` |
| Triple retrieval, RRF, reranker, tie-break | `Muagsy/backend/app/retrieval/triple.py` |
| Evidence quality and coverage | `Muagsy/backend/app/domain/schemas.py` |
| CTU calculation formulas | `Muagsy/backend/app/domain/ctu_calculations.py` |
| Benchmark metric implementation | `Muagsy/backend/app/evaluation/benchmark.py` |
| Current smoke artifact | `Muagsy/evaluation/results/m0-smoke.json` |

## References to collect (do not fabricate)

Use primary papers and official technical documentation. At minimum collect and verify:

1. BM25 foundational reference.
2. Reciprocal Rank Fusion foundational reference.
3. Retrieval-Augmented Generation foundational reference.
4. BGE-M3 paper/model technical report.
5. Relevant GraphRAG and knowledge-graph QA papers.
6. Agentic RAG/tool-use and evidence-attribution work.
7. Bilingual/low-resource educational QA studies.
8. Official Qdrant, Neo4j, PostgreSQL, Cloudflare Workers AI, and LangGraph documentation for implementation details only.

## Venue notes (not part of the camera-ready manuscript)

- AICON 2026 full/regular papers: 12–16 pages; short papers: 6–11 pages.
- Manuscript language: English; format: Springer LNICST.
- The main full-paper deadline shown by the conference is closed; the site currently lists a secondary-track deadline of 15 September 2026.
- Camera-ready upload requires both the formatted PDF and a ZIP containing LaTeX or Word sources.
- The conference requires descriptive text/alt text for figures, illustrations, tables, and images.
- Publisher guidance says LLM authorship is not allowed; reportable generative use must be documented and human authors remain accountable.
