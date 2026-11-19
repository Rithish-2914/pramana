# Pramana — A Source-Verified Clinical Copilot for Vaidyas

**AyushTech Innovate · Techfest 2026-27 · Phase 1: Concept, Architecture & Clinical Grounding Proposal**

Team ID: `<TEAM-ID>` · Team Leader: `<NAME>` · Ayurveda member: `<NAME, BAMS/MD/PhD, Institution>` · Engineering members: `<NAMES>`

> *Pramana* (प्रमाण): a valid means of knowledge. Charaka counts *Aptopadesha* (authoritative textual testimony) as one of them. Pramana applies the same rule to AI: if a claim can't be traced to the classical text, it isn't shown.

---

## 1. Problem

1. **Vaidyas have no fast, reliable way to check classical sources during a consultation.** Building the *Samprapti* (pathogenesis chain) for a patient and confirming which *Yoga* (formulation), *Anupana* and *Pathya-Apathya* the Samhitas recommend means searching thousands of verses across Charaka, Sushruta and Vagbhata. In a busy OPD this rarely happens.
2. **General-purpose LLMs are unsafe for Ayurveda.** They invent shlokas, misattribute chapters and ignore contraindications such as pregnancy, children, season and Anupana. A small domain model (AyurParam, 2.9B) knows the vocabulary far better, but on its own it can still hallucinate.
3. **Ayurvedic clinical records are mostly unstructured.** Few practices produce standardised codes (the NAMASTE terminology, ICD-11 TM2), which blocks research, insurance and integration with the national digital health system (ABDM).

## 2. Proposed Solution

Pramana is an open-source clinical copilot for practitioners and students that does four things:

| # | Capability | What the Vaidya sees |
|---|---|---|
| 1 | **Multilingual case intake** (voice or text in English, Hindi, Sanskrit terms and regional languages) | Symptoms turned into structured *Rupa* (signs and symptoms), suspected *Nidana* (causes), Agni and Koshtha state, and Prakriti cues |
| 2 | **Samprapti Graph reasoning** | An interactive pathogenesis graph *Nidana → Dosha → Dushya → Srotas → Adhishthana → Rupa*, with **every edge linked to a cited verse** |
| 3 | **Cited treatment options** | Candidate *Chikitsa*: Shodhana/Shamana, Yoga, Anupana, Pathya-Apathya. Each one carries a verse citation (text · sthana · adhyaya · verse), the Sanskrit original and a translation |
| 4 | **Safety Guard** | Hard blocks and warnings for pregnancy, children and the elderly, season (*Ritu*), Anupana mismatch, Dosha aggravation, and known herb–drug interactions, plus a visible clinical disclaimer |

Students use the same engine in **Study Mode**: verse-level Q&A and side-by-side comparison of how Charaka, Sushruta and Ashtanga Hridaya treat the same disease.

**What's new compared with "a chatbot with RAG":**
- **Claim-level verification, not answer-level.** Every sentence AyurParam generates is split into atomic claims, and each claim is checked against the retrieved verses. Unsupported claims are removed or flagged before the user sees them.
- **The Samprapti chain is a structured, auditable object** (a graph), not free text, so a Vaidya can inspect, edit and correct each link.
- **Safety is enforced by rules, not left to the model.** Contraindications come from a curated rule base reviewed by the team's Ayurveda member. The LLM cannot override them.
- **Interoperability.** The output includes suggested NAMASTE / ICD-11 TM2 codes, ready for EHR and ABDM integration.

## 3. Target Users and Workflows

- **Vaidya (primary):** intake → Samprapti graph → cited treatment shortlist → safety check → printable case sheet with citations.
- **BAMS/MD student:** "Show me Charaka's Samprapti of Amavata and compare it with Madhava Nidana" → side-by-side verses.
- **Wellness seeker (restricted mode):** Dinacharya and Ritucharya guidance only. No diagnosis or prescription, and an automatic referral message whenever red-flag symptoms appear.

## 4. System Architecture

```
            ┌────────────────────────────── Frontend (Next.js / React) ───────────────────────────────┐
            │  Case intake (voice/text) · Samprapti graph view · Citation panel · Safety banner · Study │
            └──────────────────────────────────────────┬───────────────────────────────────────────────┘
                                                       │ REST/WebSocket
┌──────────────────────────────────────── FastAPI Orchestrator ─────────────────────────────────────────┐
│                                                                                                        │
│  1. Language layer ── ASR (Whisper / IndicConformer) → language ID → IndicTrans2 → English/Sanskrit     │
│                                                                                                        │
│  2. Intake agent (AyurParam) ── extracts structured case JSON: Rupa, Nidana, Agni, Koshtha, Prakriti   │
│                                                                                                        │
│  3. Hybrid retriever ── BM25 (Sanskrit + English) + dense embeddings (Qdrant) + Knowledge-Graph lookup │
│        └── reranker (cross-encoder) → top-k verses with full citation metadata                         │
│                                                                                                        │
│  4. Reasoning agent (AyurParam) ── builds the Samprapti graph & treatment options ONLY from verses      │
│        given in context; must emit [cite:ID] tags per claim                                             │
│                                                                                                        │
│  5. Verifier ── claim splitter → NLI/entailment check of each claim vs. its cited verse                │
│        → drop / flag unsupported claims · reject invented citation IDs                                  │
│                                                                                                        │
│  6. Safety Guard (deterministic) ── rule engine over curated contraindication base                     │
│        (pregnancy, pediatric, Ritu, Anupana, Dosha, herb–drug) → block / warn / disclaim                │
│                                                                                                        │
│  7. Coder ── maps final diagnosis to NAMASTE / ICD-11 TM2 codes                                         │
└──────────────┬───────────────────────────────┬───────────────────────────────┬────────────────────────┘
               │                               │                               │
     Qdrant (verse vectors)          Neo4j (Ayurveda KG:             Audit log (every query,
                                      Dosha–Dushya–Srotas–              retrieved verses, claims,
                                      Vyadhi–Dravya–Yoga)               verdicts) for evaluation
```

### 4.1 AyurParam Integration
- **Role:** AyurParam is the main language engine for intake extraction, Samprapti reasoning, answer generation and Sanskrit-term understanding. Its Ayurveda-specific training is why it's preferred over a general LLM.
- **Serving:** Hugging Face Transformers on a GPU for the hosted demo. A quantised build (GGUF via Ollama / llama.cpp) for offline or edge use on clinic laptops.
- **Constrained generation:** structured JSON output for the case and the graph, and prompts that force verse-ID citations.
- **Optional:** a light LoRA fine-tune on *(question, verses, cited answer)* triples curated with the team's Ayurveda member, to improve citation discipline.

### 4.2 Grounding Pipeline (source traceability)
1. **Corpus:** Charaka Samhita, Sushruta Samhita, Ashtanga Hridaya (core), plus Madhava Nidana and Bhavaprakasha Nighantu (extension). Sources are limited to editions whose licence allows open redistribution. Copyrighted translations are used only where permission is obtained; otherwise we use the public-domain Sanskrit text with our own team-reviewed English glosses.
2. **Chunking at verse level:** each verse is stored with `text · sthana · adhyaya · verse no. · Sanskrit (Devanagari + IAST) · translation · source edition`.
3. **Knowledge graph:** entities (Dosha, Dushya, Srotas, Vyadhi, Dravya, Yoga, Rasa-Guna-Virya-Vipaka) and relations, each relation linked to the verse(s) that support it.
4. **Hybrid retrieval:** Sanskrit-aware BM25 (handles sandhi variants via transliteration normalisation) + multilingual dense embeddings + KG expansion, then reranking.

### 4.3 Hallucination Controls
- **Closed-book is forbidden.** If retrieval confidence is below a threshold, the system answers *"Not found in the indexed classical texts"* instead of generating.
- **Citation integrity:** every `[cite:ID]` must exist in the retrieved set. An invented ID gets the claim removed.
- **Entailment check:** an NLI model scores each claim against its verse. Low-scoring claims are hidden or marked "unverified".
- **Exact quotation:** Sanskrit text shown to the user is always copied from the corpus, never generated.

## 5. Medical Safety & Guardrails

| Risk | Guard |
|---|---|
| Pregnancy (*Garbhini*) | Rule base of *Garbhini-varjya* dravyas and procedures (e.g. strong Virechana, Tikshna/Ushna drugs) → **hard block** with the cited reason |
| Children / elderly | Dose and procedure restrictions by age band → warning + "Vaidya review required" |
| Season (*Ritu*) | Ritucharya rules → flag treatments that conflict with the current season (location-aware) |
| *Anupana* | Validates the suggested vehicle against the Yoga and the Dosha → warns on mismatch |
| Herb–drug interaction | Curated list of documented interactions with common allopathic drugs (e.g. anticoagulants, antidiabetics) → warning |
| Red-flag symptoms | Chest pain, bleeding, high fever in infants, etc. → stop and **refer to emergency care** |
| Public users | No diagnosis or prescription; lifestyle guidance only; a disclaimer on every screen |

All rules are **reviewed and signed off by the team's Ayurveda member**, versioned in the repo, and each one cites its classical or modern source.

## 6. Multilingual Accessibility
- Input: English, Hindi, Marathi, Tamil, Telugu, Kannada, Bengali (MVP: English + Hindi + one regional language), with Sanskrit terms in Devanagari or IAST.
- Translation and speech: open AI4Bharat models (IndicTrans2, IndicConformer) or Whisper.
- Output: answer in the user's language, the original Sanskrit verse, and a hover glossary for Dosha, Dhatu, Agni and Srotas.

## 7. Evaluation Plan

| Metric | How it is measured |
|---|---|
| Retrieval Recall@5 / MRR | Gold set of ~200 clinical questions mapped to the correct verses by the Ayurveda member |
| Citation precision | % of cited verses that actually support the claim (expert-annotated sample) |
| Hallucination rate | % of claims without support, **before vs. after** the verifier (this shows the verifier's value) |
| Safety recall | Adversarial test set (pregnancy, child, wrong-season and interaction cases): % correctly blocked or warned |
| Abstention quality | % of out-of-corpus questions correctly answered "not found" |
| Latency | p50 / p95 end-to-end on the hosted demo |
| Baseline comparison | AyurParam without RAG vs. Pramana on the same gold set |

## 8. Dataset & Text Lineage
Every corpus file records its source edition, licence, digitisation method, curator and checksum (`data/LINEAGE.md`). Every answer in the audit log records the exact verse IDs and corpus version used, so any output can be reproduced.

## 9. Impact & Business Model
- **Open core (MIT/Apache 2.0):** the engine, corpus pipeline and safety rule format are free for colleges, researchers and government hospitals.
- **Pramana Clinic (SaaS):** hosted version for private Vaidyas with patient records, NAMASTE-coded case sheets, ABHA/ABDM-ready export and multilingual patient handouts. Low monthly subscription.
- **Institutional licences:** AYUSH colleges (Study Mode and assessment), and pharma or formulation firms (classical-reference lookup for formulation dossiers).
- **Public good:** the curated gold set and contraindication rule base are released as open benchmarks for Ayurveda AI.

## 10. Execution Plan

| Dates | Milestone |
|---|---|
| 17–22 Nov | Proposal; corpus licensing check; set up the AyurParam serving baseline |
| 23–27 Nov | Verse-level corpus for 2–3 disease areas (e.g. Amavata, Prameha, Amlapitta); hybrid retriever; safety rules v1 |
| 27–30 Nov | Samprapti graph agent, verifier, frontend, Hindi support; gold-set evaluation |
| 1 Dec | Phase 2: repo, hosted demo, technical-clinical report |
| 2–14 Dec | Expand the corpus, regional language, voice, NAMASTE coding, polish for the finale |

**MVP scope:** a deep, fully verified demo on a few disease areas, not shallow coverage of everything.

## 11. Team Roles
- **Ayurveda lead** (`<name>`): corpus curation, gold set, safety rules, clinical validation.
- **ML lead** (`<name>`): AyurParam serving and prompting, retrieval, verifier, evaluation.
- **Full-stack lead** (`<name>`): API, frontend, graph visualisation, deployment.
- **Language/data** (`<name>`): multilingual pipeline, KG construction, lineage docs.

## 12. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Licence restrictions on translations | Use public-domain Sanskrit plus team-written glosses; record the licence per file |
| A 2.9B model is weak at long reasoning | Break the work into small agent steps with structured outputs; rely on retrieval and rules rather than the model's memory |
| Verifier false negatives hide correct content | Show it as "unverified" (collapsed) rather than deleting it; tune the threshold on the gold set |
| GPU cost for the hosted demo | Quantised model, response caching, CPU fallback |

---
*Pramana is a decision-support tool for qualified practitioners. It does not replace clinical judgement.*
