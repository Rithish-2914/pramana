# Pramana

**A source-verified Ayurveda copilot built on AyurParam.**
Our entry to *AyushTech Innovate: National Open Ayurveda AI Challenge* (Techfest 2026-27, IIT Bombay, with the Ministry of Ayush and AIIA).

### Phase 2 submission (Team TM-A600D0EF501)

| Deliverable | Link |
|---|---|
| 1. Open-source repository (MIT licence) | This repository: https://github.com/Rithish-2914/pramana |
| 2. Live hosted app | https://rithish-2914--pramana-web.us-east.modal.run (after a quiet spell the first load takes about 50 s) |
| 3. Technical and clinical report (PDF) | [docs/Pramana_Technical_Report.pdf](docs/Pramana_Technical_Report.pdf) ([direct download](https://raw.githubusercontent.com/Rithish-2914/pramana/main/docs/Pramana_Technical_Report.pdf)) |

Pramana answers only from the classical texts. Every sentence it shows has been checked against the verse it cites, and fixed safety rules remove or flag unsafe suggestions before anyone reads them.

> **Status: working prototype, not yet clinically reviewed.** The corpus is the real Sushruta Samhita (Bhishagratna's translation, 171 chapters) and Charaka Samhita (11 chapters, GRETIL), 4,960 passages in all. We have checked every claim the system showed, the 149 demo passages (scan errors corrected, Charaka translations read against the Sanskrit) and the 15 safety rules ourselves; a qualified Ayurveda practitioner has not reviewed them yet, and the app marks everything as unreviewed until one does. It is decision support for qualified practitioners, not for clinical use on its own.

## Results on our pilot gold set (45 questions)

| | |
|---|---|
| AyurParam claims the verifier removed as unsupported | 98% |
| Retrieval Recall@5 (Hindi questions) | 0.97 (1.00) |
| Safety recall, and questions outside the texts correctly declined | 1.00 and 1.00 |
| Normal questions answered with verified content | 30 of 31 |
| Response time on a laptop GPU, median | 4.4 s |

Details, and what each number does and does not show, are in the [report](docs/technical_report.md).

## How it works

1. Detect the language. Hindi is translated to English with NLLB-200 and an Ayurveda term glossary.
2. Check for red-flag symptoms and refer the person to a doctor if needed.
3. Search the texts by keyword (BM25) and by meaning (multilingual-e5), combined by rank fusion. Decline if nothing relevant is found.
4. AyurParam writes an answer from the passages it was given.
5. Split the answer into claims and keep only those an NLI model confirms against the cited passage (entailment of at least 0.98), plus checks on numbers, lists and language.
6. Apply the safety rules: pregnancy, children, the elderly, Viruddha Ahara and herb-drug interactions.
7. Add the most relevant sentences quoted word for word from the passages, and run the safety rules on them too.
8. Show the answer with citations and the Sanskrit verse, plus a Hindi version that has passed a round-trip check.

| Part | File | What it does |
|---|---|---|
| Corpus | `backend/pramana/corpus.py` | Loads the verse-level JSONL and applies the review sheet (team text corrections, and expert decisions that mark passages verified); the corpus hash is its version |
| Retrieval | `backend/pramana/retriever.py`, `dense.py` | BM25 with IAST folding, multilingual-e5 embeddings, rank fusion, passages indexed with their chapter titles |
| Generation | `backend/pramana/llm.py` | AyurParam through Transformers (4-bit on a GPU, bfloat16 on a CPU); a `mock` model for development |
| Verification | `backend/pramana/verifier.py` | Splits claims, maps citations to passages, NLI cross-encoder `cross-encoder/nli-deberta-v3-small` plus fixed checks |
| Quotes | `backend/pramana/extract.py` | Picks the key sentences of the retrieved passages, ranked by similarity to the question |
| Safety | `backend/pramana/safety.py`, `data/safety_rules.yaml` | Fixed block, warn, refer and info rules, each citing its source |
| Hindi | `backend/pramana/language.py` | Script detection, NLLB-200 translation with a glossary, round-trip check |
| Samprapti | `backend/pramana/samprapti.py`, `data/samprapti/` | Disease-pathway graphs whose every edge is a cited, verified claim |
| API | `backend/pramana/main.py` | FastAPI: `/api/query`, `/api/jobs`, `/api/search`, `/api/verses/{id}`, `/api/samprapti`, `/api/health` |
| Web page | `frontend/index.html` | Question form, patient context, verified answer, claim list, sources, Samprapti graph |

## Quick start (no GPU needed)

```bash
cd backend
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest
.venv/Scripts/python -m uvicorn pramana.main:app --reload --port 8000
```
Open http://localhost:8000. On Linux or macOS, use `.venv/bin/python` instead. Without the GPU packages this runs with keyword search, word-overlap checking and the mock model, which is enough to try the interface and the safety rules.

## Hosted demo

The public demo runs on [Modal](https://modal.com) within its free monthly credit. Modal asks for a payment method before it allows any GPU, so the demo runs on CPU in the prepared-answer mode below. It goes to sleep after 10 quiet minutes. On the next visit the page appears in about 6 s with a startup message, and the server is ready about 50 s later; it answers one warm-up question before saying it is ready, so the first real question is quick. `PRAMANA_GPU=L4` runs the full GPU setup instead on an account with a payment method. From the repo root:

```bash
backend/.venv/Scripts/python -m pip install modal
backend/.venv/Scripts/python -m modal setup                                # log in once
backend/.venv/Scripts/python -m modal run deploy/modal_app.py::download    # models into Modal storage, once
backend/.venv/Scripts/python -m modal deploy deploy/modal_app.py           # prints the public URL
```

AyurParam is a gated model on Hugging Face. If your account is not approved, copy the weights you already have into Modal storage first: `modal volume put pramana-models models/AyurParam /AyurParam`.

### Prepared-answer mode for CPU servers

On 2 CPU threads AyurParam writes only about 1 token a second, so a CPU server runs with `GENERATION=cache_first`:

- AyurParam's answers for the gold questions, in each mode, are generated in advance on a GPU by `backend/scripts/precompute_answers.py` into `data/answer_cache/ayurparam_answers.jsonl`. Only the model's raw text is stored. Search, NLI verification and the safety rules still run live on every request, so a stored sentence is shown only if it verifies now.
- Other questions get verified quotes from the texts. A visitor can ask for a live AyurParam run on the CPU (top 2 passages, 96 new tokens, measured at 145 s), which goes through `/api/jobs` one at a time.
- The page says which of the three happened for every answer. `backend/scripts/run_space_local.ps1` runs the app this way on a laptop.

### Other hosts

- `Dockerfile` builds the same CPU setup with the models baked in (about 14 GB).
- `deploy/oracle_setup.sh <public-ip>` sets it up on an Oracle Cloud Always Free ARM server with HTTPS at `<ip>.sslip.io`.
- `backend/scripts/deploy_space.py` uploads it to a Hugging Face Docker Space (now needs a PRO account).

## Running AyurParam on a GPU

Model: [`bharatgenai/AyurParam`](https://huggingface.co/bharatgenai/AyurParam), 2.86B parameters, custom model code (`trust_remote_code`), weights stored in FP32 (about 11.5 GB). The Hugging Face metadata says Apache-2.0 but the README badge says CC-BY-4.0, so we cite both.

**Tested on an RTX 3050 6 GB laptop (Windows 11):** loads in about 30 s in 4-bit NF4, uses 3.0 GiB of video memory (4.9 GiB at peak), writes about 6 tokens a second, and answers in 8 to 20 s.

```bash
cd backend
bash scripts/install_torch_cuda.sh                 # resumable, SHA-256 checked CUDA PyTorch
.venv/Scripts/python -m pip install -r requirements-gpu.txt
# Download the pinned weights into models/AyurParam (see below), then:
.venv/Scripts/python scripts/smoke_ayurparam.py   # load, memory and speed check
```
Create `pramana/.env` with `LLM_BACKEND=transformers`. When `models/AyurParam/` exists it is used automatically; otherwise the model is pulled from the Hub.

**Weights:** download revision `27c69eeef492bbc9e2c0048fc1e95959ffc0820e` into `models/AyurParam/` (ignored by git) and check the `.safetensors` SHA-256 hashes against the Hub's LFS metadata.

**Windows problems we hit and fixed:**
- `pip install torch` without the CUDA index installs a **CPU-only** build. Use the script.
- **Smart App Control** blocks some newly downloaded native files: the torch 2.11 DLLs and numpy 2.5's `random/_sfc64`. The numpy block quietly breaks `torch._dynamo` (`cannot import name 'NP_SUPPORTED_MODULES'`). We pin torch 2.14.1+cu130 and numpy 2.2.6.
- transformers is pinned to 4.53.x, the version AyurParam's custom code was written for.

**What we learned prompting a 2.9B model:** use its native context, user and assistant format. Instructions placed in the prompt come back in the answer, and long passage IDs get mangled or invented. So passages are numbered, with the number placed after each passage, and grounding is enforced after generation by the verifier and the safety rules rather than by the prompt.

**Ollama** (`LLM_BACKEND=ollama`) is wired up but untested, because llama.cpp does not yet support AyurParam's custom architecture.

## Why NLI instead of word overlap

`scripts/eval_nli.py` scores hand-labelled claim and passage pairs taken from real AyurParam output on the real corpus (first 20 pairs, threshold 0.8):

| Checker | Correct | Accepted an unsupported claim |
|---|---|---|
| Word overlap | 14 of 20 | 3, for example *"Hot honey is beneficial for a person suffering from heat"* (0.83) against Charaka Su 26.84, which says the opposite |
| NLI deberta-v3-xsmall | 18 of 20 | 2 |
| **NLI deberta-v3-small (used)** | **19 of 20** | **0** |
| NLI deberta-v3-base | 18 of 20 | 1 |

All the claims of one answer are scored together in about half a second to a second on an RTX 3050. We later raised the threshold to 0.98 after reading the claims it let through; the report explains why.

## Review sheets

The review sheets record our check of what the system shows (results in Section 6.5 of the report):
- `data/review/claims_for_review.csv`: every claim shown in the final run, with whether it is faithful to its passage and whether it answers the question.
- `data/review/review_sheet.csv`: the 149 demo passages, with scan errors corrected (`team_corrected_english`) and notes. The `decision` column (yes, fix or wrong) is left for a qualified Ayurveda reviewer; see [docs/AYURVEDA_TEAM_TASKS.md](docs/AYURVEDA_TEAM_TASKS.md).
- `data/safety_rules.yaml`: each rule's `team_check` note says whether its cited verse supports it.

`backend/scripts/record_claim_review.py` and `team_check_passages.py` write these checks, so they can be rerun or corrected.

To add more texts:
1. Fill `data/templates/verses_template.csv` in Excel or Sheets, then convert it with `.venv/Scripts/python scripts/csv_to_jsonl.py ../data/templates/verses.csv ../data/corpus/verses.jsonl` (or write JSONL directly; the schema is `Verse` in `backend/pramana/models.py`).
2. Record the edition and licence in `data/LINEAGE.md`.
3. A qualified Ayurveda reviewer checks each verse against the printed edition and fills in `decision` in the review sheet; only that marks it verified.

## Roadmap

- [x] Real corpus: Sushruta Samhita (171 chapters) and Charaka Samhita (11 chapters)
- [x] Hybrid retrieval with chapter-title indexing
- [x] NLI verification with fixed checks, and verbatim quotes
- [x] Safety rules with sources, including Hindi red flags
- [x] Hindi questions and answers with a round-trip check
- [x] Samprapti graphs with verified edges
- [x] Evaluation harness: Recall@k, safety recall, answer rate, claims removed, latency
- [ ] Expert review of the corpus, the safety rules and the shown claims (in progress)
- [ ] A cross-encoder reranker for picking quotes
- [ ] A gold set of about 200 questions, with more Hindi
- [ ] Madhava Nidana and Chakradatta, once an openly licensed text is available
- [ ] NAMASTE and ICD-11 TM2 code suggestions

## Licence

MIT. See [LICENSE](LICENSE). The Charaka e-text and NLLB-200 are licensed for non-commercial use only.

*Pramana is decision support for qualified practitioners and does not replace clinical judgement.*
