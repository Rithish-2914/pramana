# Pramana: A Source-Verified Clinical Copilot for Vaidyas

**AyushTech Innovate · Techfest 2026-27 · Phase 1: Concept, Architecture & Clinical Grounding Proposal**

Team ID: `<TEAM-ID>` · Team Leader: `<NAME>` · Ayurveda member: `<NAME, BAMS/MD/PhD, Institution>` · Engineering members: `<NAMES>`
Repository: `github.com/Rithish-2914/pramana` (MIT; public before 1 Dec)

> *Pramana* (प्रमाण): a valid means of knowledge. Charaka counts *Aptopadesha* (authoritative textual testimony) as one of them. Pramana applies the same rule to AI: **if a claim cannot be traced to a classical verse, it is not shown.**

---

## 1. Problem

1. **Vaidyas and students can't check the Samhitas quickly.** Confirming what Charaka or Sushruta says about a disease, a contraindication or a food combination means searching thousands of verses across several texts. In a busy OPD this rarely happens.
2. **LLMs hallucinate, and AyurParam is no exception.** We measured this on AyurParam itself (§5). Asked about Prameha, it produced a 40-item list of "causes" not found in any text. Asked about Prameha treatment, it answered with *metformin*. Asked why fish and milk don't combine, it said *fish is cold*, while Charaka says fish is hot. In an early test it recommended *Virechana and Basti* for a **pregnant** patient, which Sushruta contraindicates.
3. **Simple "RAG + citations" is not enough.** Checking citations by word overlap, the usual shortcut, accepted *"Hot honey is beneficial for a person suffering from heat"* as supported by Charaka Su 26.84, **which says the opposite**. A verifier has to understand meaning, including negation.

## 2. Solution: what Pramana does

| # | Capability | Status (19 Nov) |
|---|---|---|
| 1 | **Answers grounded in classical text.** AyurParam answers from retrieved verses; every sentence is cited to text · sthana · adhyaya · verse, with Sanskrit (Devanagari) and English shown | ✅ Working |
| 2 | **Claim-level verification.** Each sentence is checked by a natural-language-inference model: does the cited passage actually entail it? Unsupported, uncited or invented-citation sentences are removed | ✅ Working (19/20 vs 14/20 for word overlap; 0 false accepts) |
| 3 | **Honest fallback.** If nothing verifies, the app shows the most relevant passages instead of a fabricated answer | ✅ Working |
| 4 | **Safety Guard.** Deterministic rules for pregnancy, children and the elderly, season, Anupana, incompatible foods (Viruddha Ahara) and herb–drug interactions, plus red-flag referral. The LLM cannot override them | ✅ Engine working; rules being expanded from the texts, under clinical review |
| 5 | **Samprapti graph.** Nidana → Dosha → Dushya → Srotas → Rupa as an interactive graph; every edge links to its verse | 🔨 Phase 2 |
| 6 | **Hindi and Sanskrit-term queries,** with answers in Hindi | 🔨 Phase 2 |
| 7 | **Expert review loop.** The Ayurveda lead marks each passage yes / fix / wrong in a spreadsheet; the app applies the decisions and shows verification status | ✅ Working |

**Modes:** *Clinical* (Vaidya), *Study* (BAMS student: verse lookup and cross-text comparison), *Public* (Dinacharya/Ritucharya only; never diagnoses or prescribes; red-flag symptoms trigger an emergency referral).

## 3. Classical text corpus (built, with full lineage)

| Source | Coverage | Licence |
|---|---|---|
| **Sushruta Samhita**, English tr. K. L. Bhishagratna (1907–1916), from archive.org scans | 171 of 186 chapters, 4,061 passages, all six sthanas | Public domain |
| **Charaka Samhita**, Sanskrit, ed. Trikamji (Chaukhambha 1994), e-text via GRETIL (Göttingen) | 11 chapters, 899 verses (Devanagari + IAST); Su 26.80–106 translated, more in progress | CC BY-NC-SA 4.0 |

Parsing the scans was the hard part. Running headers, page numbers and OCR errors ("Now vvc shall" for "we") were cleaned automatically, and **chapters whose boundaries couldn't be confirmed were excluded rather than mislabelled**. Every passage records its edition, licence and the scan it came from (`data/LINEAGE.md`). Openly licensed Madhava Nidana and Chakradatta texts do not exist; we have asked the organisers whether the CCRAS e-Samhita may be used.

**Demo topics** (well covered by the corpus, safety-relevant):
- **Prameha:** causes, types, premonitory signs, treatment (Sushruta Ni 6, Ci 11–12)
- **Garbhini Paricharya:** month-by-month care in pregnancy (Sushruta Sha 10)
- **Viruddha Ahara:** incompatible foods (Charaka Su 26.80–106; Sushruta Su 20)

## 4. Architecture

```
            ┌──────────────── Frontend (web; Samprapti graph view in Phase 2) ────────────────┐
            │  Question · patient context · verified answer · per-claim status · verses       │
            └──────────────────────────────────┬───────────────────────────────────────────────┘
┌─────────────────────────────────── FastAPI orchestrator ─────────────────────────────────────┐
│ 0. Language layer (Phase 2): Hindi → English query; answer → Hindi                           │
│ 1. Safety Guard (question): red flags → refer                                                 │
│ 2. Hybrid retrieval: BM25 (IAST diacritic folding) + dense embeddings (Phase 2) → top-k       │
│    abstain if confidence is low                                                               │
│ 3. AyurParam (2.9B, 4-bit, native <context>…<user>…<assistant> format) writes the answer     │
│ 4. Verifier: split into claims → NLI entailment vs. cited verse (and preceding verse)        │
│    → keep only claims with P(entail) ≥ 0.8; post-hoc attribution for uncited sentences       │
│ 5. Safety Guard (answer): rule engine → block / warn / refer, with the rule's source          │
│ 6. Response: verified claims, citations, alerts, corpus version, timings (audit trail)       │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 4.1 AyurParam integration (running locally on a 6 GB laptop GPU)
- `bharatgenai/AyurParam` loaded in 4-bit NF4: 3 GB VRAM, about 6 tokens/s; weights pinned to an exact revision and checked against their SHA-256 hashes.
- We use its **native context-QA format**. Two findings from testing shaped the design: instructions inside the prompt are echoed back, and long passage IDs get mangled. So passages are numbered, and **grounding is enforced after generation** by the verifier rather than by prompting.
- Phase 2: smaller focused questions to AyurParam (one per Samprapti component), so it stays closer to the passages.

### 4.2 Why NLI verification (measured)
20 hand-labelled claim/passage pairs: 8 claims AyurParam actually produced, plus 12 test cases we wrote (faithful restatements and deliberate contradictions of the same passages):

| Checker | Correct | Accepted an unsupported claim |
|---|---|---|
| Word overlap (typical RAG citation check) | 14/20 | 3, including the contradiction above |
| **NLI, deberta-v3-small (used)** | **19/20** | **0** |

All claims of an answer are scored in one batch (about 0.5–1 s).

## 5. Medical safety

| Risk | Guard |
|---|---|
| Pregnancy (*Garbhini*) | Hard block on Shodhana procedures and Tikshna/Ushna drugs; rules cited to Sushruta Sha 10 |
| Children / elderly | Dose and procedure warnings; "Vaidya review required" |
| Season (*Ritu*) | Season-specific restrictions (Charaka Su 26.89 incompatibility by time) |
| **Viruddha Ahara** | Incompatible combinations from Charaka Su 26.82–99: fish + milk, honey + ghee in equal quantity, hot honey, sour + milk… → warning with the verse |
| Herb–drug interaction | Anticoagulants, antidiabetics → warning; coordinate with the prescribing doctor |
| Red flags | Chest pain, bleeding, seizures… → stop and refer to emergency care |
| Public users | No diagnosis or prescription; disclaimer on every screen |

Every rule cites its source and is signed off by the Ayurveda lead (`reviewed_by`). Unreviewed rules are flagged in the UI.

**Observed so far:** across our test queries, every fabricated recommendation AyurParam produced (Virechana in pregnancy, metformin, invented lists, "allergy" claims) was removed before reaching the user.

## 6. Multilingual accessibility (Phase 2)
Hindi questions are translated to English for retrieval and verification; the verified answer is translated back to Hindi. **Verification always runs on the English text, so translation can't introduce unchecked claims.** Sanskrit verses are always shown in Devanagari. Common terms (Dosha, Dhatu, Agni, Srotas) are shown with a glossary.

## 7. Evaluation plan (Phase 2 report)

| Metric | Method |
|---|---|
| Retrieval Recall@5 / MRR | Gold questions mapped to correct verses by the Ayurveda lead |
| Citation precision | % of shown claims whose cited verse truly supports them (expert-checked sample) |
| Hallucination removal | % of AyurParam claims removed; % of those confirmed unsupported |
| Safety recall | Adversarial set (pregnancy, child, warfarin, incompatible foods): % correctly blocked or warned |
| Abstention | % of out-of-corpus questions correctly answered "not found" |
| Verifier accuracy | NLI vs. word overlap on labelled pairs (§4.2, to be extended to 100+ pairs) |
| Latency | p50 / p95 per answer |

## 8. Impact and business model
- **Open core (MIT):** engine, corpus pipeline, verifier and safety rule format, free for colleges, researchers and government hospitals.
- **Hosted service for Vaidyas:** cited case notes and patient handouts in Hindi. (Commercial use of the Charaka e-text needs permission; the Sushruta corpus is public domain.)
- **Institutional:** AYUSH colleges (Study Mode); formulation and pharma teams (classical-reference lookup).
- **Public good:** the verified corpus, labelled verifier pairs and safety rules released as open benchmarks for Ayurveda AI.

## 9. Execution plan

| Dates | Milestone |
|---|---|
| ✅ 16–19 Nov | Working app; AyurParam integration; corpus (Sushruta + Charaka); NLI verifier; review workflow |
| 20–26 Nov | Clinical review of 149 demo passages; cited safety rules; dense retrieval; Hindi |
| 27–30 Nov | Samprapti graph; evaluation run; hosted demo; technical-clinical report |
| 1 Dec | Phase 2 submission |
| 2–14 Dec | More verified chapters, polish, finale rehearsal |

## 10. Team roles
- **Ayurveda lead** (`<name>`): corpus verification, gold questions, safety rule sign-off, clinical validation, finale clinical presentation.
- **Engineering** (`<names>`): AyurParam serving, retrieval, verifier, safety engine, UI, deployment, evaluation.

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| AyurParam ignores the context and answers from memory | Post-generation verification + passage fallback (working); focused sub-questions (Phase 2) |
| OCR errors in the 1907 translation | Expert review sheet; unreviewed passages are labelled; skipped chapters are logged |
| No open digital text for some classical works | Use the openly licensed texts; asked the organisers about CCRAS e-Samhita |
| GPU needed for the live demo | 4-bit model fits a 6 GB GPU; hosted GPU or tunnel, plus a recorded backup demo |
| Non-commercial licence of the Charaka e-text | Documented; public-domain Sushruta corpus has no restriction |

---
*Pramana is a decision-support tool for qualified practitioners. It does not replace clinical judgement.*
