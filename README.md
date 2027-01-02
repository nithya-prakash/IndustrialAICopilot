# Industrial AI Copilot

[![CI](https://github.com/nithya-prakash/IndustrialAICopilot/actions/workflows/ci.yml/badge.svg)](https://github.com/nithya-prakash/IndustrialAICopilot/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A diagnosis assistant for maintenance technicians. A technician asks about a machine. A LangGraph
supervisor sends small specialist agents to the equipment manuals, the sensor history and earlier
approved incidents, then writes a diagnosis in which every cause is cited to a passage that was
actually retrieved. Uncertain, severe or unsafe answers wait for a second person to approve them.

![In the browser, in real time: the manual is indexed; a technician asks about an overheating motor and enters a 96 °C reading; the diagnosis arrives in 8 s with four causes, each cited to the manual, and high severity, so it waits for approval; the person who asked cannot approve it, a second reviewer adds a comment and approves](docs/images/demo.gif)

Recorded in Chrome against this version in real time, with no cuts or speed-up, using `openai/gpt-oss-120b` on Groq
(free tier); the diagnosis took 8 s. A local model works too but is much slower: one diagnosis with `qwen2.5:7b` through
Ollama took about 4.5 minutes on a MacBook. Answers vary between runs, so I recorded more than once and kept a take that
needed approval and cited more than one cause; one run cited only one cause.

## How it works

```mermaid
flowchart LR
    Q(["Question + machine id"]) --> S{"Supervisor"}
    S --> D["documents<br/>hybrid search over manuals"]
    S --> SE["sensors<br/>trend + z-score anomalies"]
    S --> H["history<br/>approved past incidents"]
    D & SE & H --> S
    S --> SY["synthesize<br/>drop unverified citations,<br/>compute confidence"]
    SY --> P["planner<br/>steps + safety filter"]
    P --> A{"needs review?"}
    A -- yes --> I["interrupt(): wait for a second person"]
    A -- no --> R(["diagnosis"])
    I --> R
```

- **Retrieval** (`app/rag/`): Qdrant dense search plus BM25, fused with Reciprocal Rank Fusion, then a
  cross-encoder reranker. Two-column PDFs are read column by column (`app/ingestion/`).
- **Citations are checked**: the diagnosis may only cite strings a tool returned. Others are dropped
  and listed under limitations. Sensor findings must use numbers that are in the retrieved data.
- **Confidence is computed, not asked for** (`app/agents/confidence.py`): from which kinds of evidence
  were found, how many causes are cited and how many tool calls failed.
- **Safety filter** (`app/guardrails.py`): advice that bypasses a safety device, skips lockout, exceeds
  a rating or ignores an alarm is replaced and forces a review.
- **Human approval**: the graph pauses with `interrupt()`. The checkpoint is kept in SQLite, so a
  pending approval survives a restart. The person who asked cannot approve their own diagnosis.
- **Incident memory**: approved diagnoses become searchable background for later questions.
- **MCP server**: the same tools for any MCP client, `python -m app.mcp_server`.
- **Ticket triage with n8n** ([`automation/n8n`](automation/n8n)): a flow turns a maintenance ticket into
  a work order (`POST /work-orders`) with a priority from the severity. Work orders that need a review
  stay `awaiting_approval` until a second person approves.
- **Knowledge graph, optional** (`app/graph/`): parts, symptoms, causes and actions from the four
  sample manuals in Neo4j, offered to the documents agent as `search_across_manuals` for questions
  that span machines. Every link keeps a word-for-word quote from its passage.

## Results

| What | Result | How |
|---|---|---|
| Cross-manual questions (21), knowledge graph | recall@10: hybrid over all documents 0.607, over only the 4 manuals 0.921, manuals + graph **0.944** (all passages found on 16 vs 17 of 21) | [details](#knowledge-graph-with-neo4j-optional) |
| Retrieval, 53 questions on the 4 manuals | MRR: BM25 0.887, dense 0.771, hybrid 0.865, hybrid + rerank **0.959** (recall@1 0.943) | `python -m evaluation.retrieval_ablation` |
| Paraphrased questions (50) | BM25 0.442, dense 0.677, hybrid 0.622, + rerank **0.730** (recall@1 0.66, recall@5 0.82) | written to share few words with the manual |
| Real two-column DOE tip sheets (63) | BM25 0.796, dense 0.596, hybrid 0.755, + rerank **0.958** (recall@1 0.937) | evidence-anchored, [details](docs/real-document-evaluation.md) |
| 321-page PNNL O&M guide (24) | BM25 0.809, dense 0.703, hybrid **0.896**, + rerank 0.861 (recall@3 1.00) | here the reranker did not help |
| Blind-sampled questions (24) | BM25 0.664, dense 0.714, hybrid 0.780, + rerank **0.853** (recall@1 0.792) | written by a language model from random passages before any retrieval ran |
| Sensor fault detection, real rig data | AUROC with all 7 sensors: cooler 1.000, pump leak 0.998, valve **0.840**, accumulator **0.738** | 2,205 real 60 s cycles, `python -m evaluation.sensor_fault_eval` |
| Injection screen | 50 of 116 synthetic attacks caught (95% CI 35-52%), 4 of 105 benign texts flagged | `python -m evaluation.injection_eval` |
| Declining unanswerable questions | 7 of 8 declined; fact coverage 0.913 on the 16 answerable; no invented numbers in 24 answers | local `qwen2.5:7b`, `python -m evaluation.abstention_eval` |

Retrieval, sensor and injection numbers were re-run on 2026-12-07 on this version (10 documents,
1,284 chunks; 16 scanned pages of the PNNL guide skipped because Tesseract was not installed). They
are within 0.03 MRR of the earlier, larger version. The abstention row needs a local Ollama model
and was measured on 2026-10-16 on the earlier version; it has not been re-run.

All question sets are small and most were written by me, so they show relative differences between
retrieval stages, not general accuracy.

## Quickstart

```bash
git clone https://github.com/nithya-prakash/IndustrialAICopilot.git && cd IndustrialAICopilot
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env           # Anthropic or Groq key, or a local Ollama model
python scripts/download_real_sensor_data.py && python scripts/seed_demo.py
uvicorn app.api:app            # API docs at http://localhost:8000/docs
```

Open http://localhost:8000 for a small web page (`app/static/index.html`, plain HTML and JavaScript):
upload manuals, ask about a machine, read the cited diagnosis, approve or reject it. Or use the API:

```bash
curl -X POST localhost:8000/diagnoses -H 'content-type: application/json' \
  -d '{"question": "The motor housing is very hot. What could be wrong?", "equipment_id": "MOTOR-001", "requested_by": "ana"}'
curl localhost:8000/approvals/pending
curl -X POST localhost:8000/diagnoses/<id>/decision -H 'content-type: application/json' \
  -d '{"reviewer": "ben", "decision": "approved"}'
```

Or with Docker: `docker compose up --build`. Ticket triage with n8n: see [`automation/n8n`](automation/n8n). Upload your own manuals with `POST /documents` and
sensor readings with `POST /sensors`. Tests: `pytest` (no model downloads, no services).
Evaluations: `make eval`.

### Tracing with Langfuse (optional)

```bash
pip install -r requirements-tracing.txt
# in .env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL (your own server)
```

With both keys set, every diagnosis becomes one [Langfuse](https://langfuse.com) trace: a generation
for each model call (prompt, reply, input and output tokens) and a span for each tool call, failed
ones marked as errors. The reviewer's decision joins the same trace later, because the trace id is
derived from the diagnosis id. Without the keys nothing changes and the package is not needed
(`app/tracing.py`). Traces hold questions, sensor readings and manual passages, so a self-hosted
Langfuse keeps them on site; names of technicians and reviewers are not sent. The tests check the
recorded spans with an in-memory exporter; I have not run it against a Langfuse server.

### Knowledge graph with Neo4j (optional)

```bash
pip install -r requirements-graph.txt
# in .env: NEO4J_URI=bolt://localhost:7687 and your own NEO4J_PASSWORD
docker compose --profile graph up -d neo4j
python scripts/build_graph.py load      # loads data/graph/manual_graph.json
python -m evaluation.graph_eval
```

`python scripts/build_graph.py extract` had a model read each of the 44 passages of the four sample
manuals and return parts, symptoms, causes, actions and the links between them. Nothing it says is
trusted: a link is kept only if its quote appears word for word in the passage and names both of its
entities. 179 entities and 55 links survived; 100 claimed links and 15 entities were dropped. The
result is committed, so loading, the tests and CI need no model. In Neo4j a full-text index finds the
entities a question names; their passages count fully, passages of linked entities half. The
documents agent gets this as a tool; normal search is unchanged. Without `NEO4J_URI` nothing changes.

Measured on the same 10-document index as the Results table, with 21 questions I wrote before
building the graph, each needing 2 to 4 passages from different manuals (61 in all):

| Ranking | recall@5 | recall@10 | All passages in top 10 | MRR |
| --- | --- | --- | --- | --- |
| Hybrid + rerank, all documents (the app's search) | 0.536 | 0.607 | 7 of 21 | 0.738 |
| Same, only the 4 manuals | 0.861 | 0.921 | 16 of 21 | 0.976 |
| Graph only | 0.742 | 0.825 | 13 of 21 | 0.857 |
| Only the 4 manuals + graph, fused | 0.849 | 0.944 | 17 of 21 | 0.940 |

Most of the gain over the app's search comes from searching only the manuals, not from the graph.
On top of that the graph changed one question of 21 (it found the pump's cavitation-noise passage),
which is within noise. Fused into normal search it lowered MRR on the 53 single-passage questions
from 0.959 to 0.921, so it is a separate tool, not part of every search. Groq was not reachable from
my network, so a local `qwen2.5:7b` did the extraction, and the graph is sparse: only 7 entities
appear in more than one manual. CI starts a real Neo4j for the two integration tests.

## Design choices

- **A supervisor with small specialists** instead of one agent holding every tool: each step has a
  short prompt and one or two tools, so it is easier to test and to see what happened.
- **Hybrid search plus a reranker**, because manuals mix exact part names with paraphrased symptoms.
  On these question sets hybrid fusion alone adds little over BM25; the reranker gives most of the gain.
- **Checks around the model rather than trust in it**: citations, sensor numbers, confidence and
  unsafe advice are all checked in plain code.
- **SQLite and embedded Qdrant**, so it runs on a laptop with no services. `DATABASE_URL` and
  `QDRANT_URL` point it at servers instead.

The approval and confidence pattern is also published as a free agent skill:
[Human Approval Gate for AI Agents](https://www.agensi.io/skills/human-approval-gate-for-ai-agents) on Agensi.

## EU AI Act

This is an engineering checklist, not a legal assessment. Whether a deployment counts as high-risk
depends on how it is used, not on the code: the copilot only advises a person and controls no
machine, which points away from the high-risk categories (a safety component of a regulated
product, Article 6(1) and Annex I, or of critical infrastructure, Annex III point 2), but a
deployer would have to check that for their own site. Article 4 (AI literacy of the staff who use
it) applies either way and is the deployer's job.

If a deployment were high-risk, this is what the code already gives and what is missing:

| Article | What it asks for | In this repo | Missing |
| --- | --- | --- | --- |
| 9 Risk management | Known risks identified and reduced | Unsafe advice is replaced and forces review (`app/guardrails.py`); unverified citations are dropped | A written, maintained risk register |
| 10 Data | Suitable, checked data | Sources and licences listed under Data sources; evaluation sets described with their limits | Independent labels; the question sets are small and mostly mine |
| 11 Technical documentation | Annex IV documentation | This README, `docs/` and the measured results | Annex IV is far more than a README |
| 12 Record-keeping | Automatic logs of what the system did | Each diagnosis is stored with its question, evidence, tool calls, confidence and limitations; each approval with reviewer, decision and time; optional Langfuse traces of every model and tool call | A retention policy; the logs are not tamper-evident |
| 13 Information for deployers | Capabilities, limits, accuracy | The Results table and the Limitations below; each diagnosis lists its own limitations and confidence | Instructions for use written for a non-technical deployer |
| 14 Human oversight | People can understand, override and stop it | Severe, uncertain or unsafe diagnoses pause for approval; the requester cannot approve their own; a reviewer can reject; nothing is done to equipment | Training for reviewers; a measure of whether reviewers just click approve |
| 15 Accuracy, robustness, cybersecurity | Declared accuracy, resistance to manipulation | Retrieval, sensor and declining results in the Results table; citations and confidence enforced in code because the injection screen is weak | Login and access control; the injection screen catches under half of the attacks |
| 50 Transparency | People know they deal with AI | The page is titled "AI Copilot" and every answer is shown as a diagnosis to approve | No machine-readable marking of generated text |

## Limitations

- Question sets are small (24 to 63 questions). I wrote most of them; one set was written blind by a
  language model from randomly sampled passages. Nobody else has labelled anything.
- Paraphrased questions are the weakest case. A larger embedding model, a larger reranker and LLM
  query expansion were tried in an earlier version and gave at most +0.03 MRR.
- The relevance floor (-10.0) only drops clearly unrelated passages. It is not an abstention
  mechanism: no cut-off separated answerable from unanswerable questions; the model does the declining.
- The injection screen is a regex tripwire: it catches under half of the synthetic attacks. That is why
  citations and confidence are enforced in code instead.
- Sensor data is one hydraulic rig, per-cycle means, with assumed timestamps. Valve and accumulator
  faults are only weakly detectable with z-scores (AUROC 0.84 and 0.74 at best).
- There is no login. Run it locally or behind your own authentication. The n8n webhook has none either.
- Scanned pages need Tesseract installed; without it they are skipped with a warning.
- The knowledge graph covers only the four synthetic sample manuals and was extracted by a small
  local model. On my 21 cross-manual questions it did not clearly beat hybrid search limited to them.

## Data sources

- Sensor history: [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21), Helwig,
  Pignanelli and Schütze (ZeMA gGmbH / Saarland University), UCI Machine Learning Repository, CC BY 4.0,
  via `scripts/download_real_sensor_data.py`.
- Manuals: US Department of Energy tip sheets and the PNNL "Operations & Maintenance Best Practices
  Guide, Release 3.0" (PNNL-19634), US government publications, via `scripts/download_real_manuals.py`.
  The sample motor manual and three evaluation manuals in `data/manuals/` are synthetic.

## Project history

Until December 2026 this repository also had a React UI, multi-tenant login, Celery workers, a
Prometheus and Grafana stack, load tests and a single-agent mode. I cut it back to the core
described above to keep it focused and readable; the larger version is in the git history.
