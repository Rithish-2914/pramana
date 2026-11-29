# Pramana

**A source-verified Ayurveda clinical copilot built on AyurParam.**
Submission for *AyushTech Innovate: National Open Ayurveda AI Challenge* (Techfest 2026-27, IIT Bombay × Ministry of Ayush × AIIA).

**Live demo:** https://rithish-2914--pramana-web.us-east.modal.run (free CPU hosting; first load after idle takes about 50 s)

Pramana answers only from classical texts. Every sentence must cite a retrieved verse, every citation is checked, and a rule-based Safety Guard removes contraindicated suggestions before the user sees them.

> ⚠️ **Status: scaffold.** `data/corpus/sample_verses.jsonl` holds *sample paraphrases*, not authentic verses, and all safety rules are unreviewed drafts. Not for clinical use.

## How it works

```
question ─► Safety Guard (red flags) ─► BM25 retrieval ─► abstain if low confidence
        ─► AyurParam generates with [cite:ID] tags ─► claim-level Verifier
        ─► Safety Guard (contraindications: pregnancy, age, Ritu, herb–drug) ─► cited answer
```

| Module | File | Role |
|---|---|---|
| Corpus | `backend/pramana/corpus.py` | Loads verse-level JSONL; corpus hash = version |
| Retriever | `backend/pramana/retriever.py` | BM25 with IAST diacritic folding (dense + KG planned) |
| LLM | `backend/pramana/llm.py` | AyurParam via Transformers (4-bit) or Ollama; `mock` for dev |
| Verifier | `backend/pramana/verifier.py` | Splits claims; rejects uncited, invented or unsupported citations. Support is judged by an **NLI cross-encoder** (`cross-encoder/nli-deberta-v3-small`, Apache-2.0): P(passage entails claim) ≥ 0.8, checked against the passage alone and with the previous verse for context |
| Safety | `backend/pramana/safety.py` + `data/safety_rules.yaml` | Deterministic block / warn / refer rules |
| Pipeline | `backend/pramana/pipeline.py` | Orchestration + timings |
| API | `backend/pramana/main.py` | FastAPI: `/api/query`, `/api/search`, `/api/verses/{id}`, `/api/health` |
| UI | `frontend/index.html` | Query form, patient context, claim chips, citation cards |

## Quick start (no GPU needed)

```bash
cd backend
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest
.venv/Scripts/python -m uvicorn pramana.main:app --reload --port 8000
```
Open http://localhost:8000. On Linux or macOS, use `.venv/bin/python` instead.

## Hosted demo

**Live: https://rithish-2914--pramana-web.us-east.modal.run**

The public demo runs on [Modal](https://modal.com) within its free monthly credit, on CPU
(Modal needs a payment method for GPUs), in the prepared-answer mode described below. It
scales to zero after 10 idle minutes; the next visitor sees a startup message for about
50 seconds while the models load. `PRAMANA_GPU=L4` runs the full GPU configuration instead on
an account with a payment method. From the repo root:

```bash
backend/.venv/Scripts/python -m pip install modal
backend/.venv/Scripts/python -m modal setup                          # log in once
backend/.venv/Scripts/python -m modal run deploy/modal_app.py::download   # models -> Modal volume, once
backend/.venv/Scripts/python -m modal deploy deploy/modal_app.py         # prints the public URL
```

## CPU-only fallback

The public demo runs on a free CPU-only server. There AyurParam manages only about 1 token/s
(measured on 2 CPU threads), so it runs with
`GENERATION=cache_first`:

- AyurParam's answers for the gold questions (in each mode) are generated in advance on a GPU
  by `backend/scripts/precompute_answers.py` into `data/answer_cache/ayurparam_answers.jsonl`.
  Only the model's raw text is stored. Retrieval, NLI verification and the safety rules still
  run live on every request, so a cached sentence is shown only if it verifies now.
- Other questions get verified quotes from the texts. A visitor can tick "Ask AyurParam live"
  to run the model on the CPU (top 2 passages, 96 new tokens; 145 s measured on 2 threads;
  one at a time, through `/api/jobs`). `backend/scripts/run_space_local.ps1` runs the app
  this way on a laptop.
- The page labels which of the three happened for every answer.

The demo is hosted on an Oracle Cloud "Always Free" Ampere A1 VM (4 ARM cores, 24 GB RAM;
Hugging Face now needs a paid plan for Docker Spaces). On the VM:

```bash
git clone https://github.com/Rithish-2914/pramana && cd pramana
bash deploy/oracle_setup.sh <public-ip>      # builds the Dockerfile, serves https://<ip>.sslip.io
```

To refresh the prepared answers, run `backend/scripts/precompute_answers.py` on the GPU
machine, push, then `git pull && bash deploy/oracle_setup.sh <public-ip>` on the VM.
The root `Dockerfile` bakes in the pinned AyurParam revision and the other models (about
14 GB) so restarts don't download them again. `backend/scripts/deploy_space.py` deploys the
same image to a Hugging Face Space instead (PRO account needed).

## Running AyurParam

Model: [`bharatgenai/AyurParam`](https://huggingface.co/bharatgenai/AyurParam), 2.86B params, custom model code (`trust_remote_code`), weights stored as FP32 (~11.5 GB download). The Hugging Face metadata says Apache-2.0 but the README badge says CC-BY-4.0, so cite both in reports.

**Tested on an RTX 3050 6 GB laptop (Windows 11):** loads in ~30 s in 4-bit NF4, 3.0 GiB VRAM (4.9 GiB peak), ~6 tok/s, ~8–20 s per answer.

```bash
cd backend
bash scripts/install_torch_cuda.sh                 # resumable + sha256-verified CUDA PyTorch
.venv/Scripts/python -m pip install -r requirements-gpu.txt
# Download the pinned weights into models/AyurParam (see below), then:
.venv/Scripts/python scripts/smoke_ayurparam.py   # load + VRAM + speed check
```
Create `pramana/.env` with `LLM_BACKEND=transformers`. When `models/AyurParam/` exists it is used automatically; otherwise the model is pulled from the Hub.

**Weights:** download revision `27c69eeef492bbc9e2c0048fc1e95959ffc0820e` of the repo files into `models/AyurParam/` (gitignored), and check the `.safetensors` SHA-256 hashes against the Hub's LFS metadata.

**Windows gotchas (all hit and fixed during setup):**
- `pip install torch` without the CUDA index pulls a **CPU-only** build. Use the script.
- **Smart App Control / Application Control** blocks some fresh native binaries: torch 2.11 DLLs, and numpy 2.5's `random/_sfc64`. The numpy block silently breaks `torch._dynamo` (`cannot import name 'NP_SUPPORTED_MODULES'`). Pinned: torch 2.14.1+cu130, numpy 2.2.6.
- transformers is pinned to 4.53.x, the version AyurParam's custom code targets.

**Prompting lessons (2.9B model):** use the native `<context> … <user> question <assistant>` format. Instructions placed in the prompt get echoed back, and long passage IDs get mangled or invented. So passages are labelled with numbers placed *after* each passage, and grounding is enforced after generation by the verifier (with post-hoc attribution) and the safety guard, not by the prompt.

**Ollama** (`LLM_BACKEND=ollama`) is wired up but untested: llama.cpp doesn't support the custom `parambharatgen` architecture yet.

## Adding real texts
Ayurveda team: start with [docs/AYURVEDA_TEAM_TASKS.md](docs/AYURVEDA_TEAM_TASKS.md).

1. Fill `data/templates/verses_template.csv` in Excel or Sheets, then convert it:
   `.venv/Scripts/python scripts/csv_to_jsonl.py ../data/templates/verses.csv ../data/corpus/verses.jsonl`
   (or write JSONL directly; schema: `backend/pramana/models.py::Verse`).
2. Record the edition and licence in `data/LINEAGE.md`.
3. The Ayurveda lead checks each verse and sets `verified: true`.
4. Point `CORPUS_PATH` at the file.

## Why NLI instead of word overlap
`scripts/eval_nli.py` scores 20 hand-labelled (claim, passage) pairs taken from real AyurParam output on the real corpus:

| Checker | Correct | Accepted an unsupported claim |
|---|---|---|
| Word overlap | 14/20 | 3, e.g. *"Hot honey is beneficial for a person suffering from heat"* (0.83) against Charaka Su 26.84, which says the opposite |
| NLI deberta-v3-xsmall | 18/20 | 2 |
| **NLI deberta-v3-small** (used) | **19/20** | **0** |
| NLI deberta-v3-base | 18/20 | 1 |

All the claims for one answer are scored in a single batch (~0.5–1 s on an RTX 3050). If no claim passes, the app shows the most relevant passages instead of an answer.

## Roadmap
- [ ] Authentic verse corpus for 2–3 disease areas (Amavata, Prameha, Amlapitta)
- [ ] Dense retrieval (Qdrant) + cross-encoder reranker + Neo4j knowledge graph
- [x] NLI entailment scorer in place of lexical overlap (`verifier.NLIScorer`)
- [ ] Samprapti graph agent + interactive graph view
- [ ] Hindi and regional-language input/output (IndicTrans2), voice intake
- [ ] NAMASTE / ICD-11 TM2 code suggestions
- [ ] Evaluation harness: Recall@k, citation precision, hallucination rate before/after the verifier, safety recall

## Licence
MIT. See [LICENSE](LICENSE).

*Pramana is decision support for qualified practitioners and does not replace clinical judgement.*
