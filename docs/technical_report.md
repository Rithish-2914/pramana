# Pramana: Technical & Clinical Report (Phase 2 draft)

**AyushTech Innovate · Techfest 2026-27** · Repository: `github.com/Rithish-2914/pramana` (MIT)
Team ID: TM-A600D0EF501 · Team leader: Bajjuri Rithish (B.Tech IT, VIT Vellore) · Ayurveda lead: Pratibhajyot (BAMS, Govt. Ayurvedic College, Patiala, Punjab) · Members: Pavan Aadarsh (B.Tech CSE, VIT Vellore), Chirumerla Sri Likitha (B.Tech Health Science, VIT Vellore)
*Draft of 2026-11-19. Numbers come from `backend/scripts/evaluate.py` on the 45-question pilot gold set; the final report uses the expert-reviewed set.*

---

## 1. Problem

Vaidyas and students need fast, trustworthy access to what the classical texts say. LLMs, including the Ayurveda-specific AyurParam, produce fluent but unsupported text. On our pilot set, **the verifier removed 98% of the claims AyurParam generated**, because the retrieved classical passages did not support them (§6). Observed examples, all from AyurParam with the correct passages in its context:

| Question | AyurParam wrote | Classical text |
|---|---|---|
| Treatment of Prameha, patient on metformin | "Medication includes **metformin**, which improves insulin sensitivity" | Not in any classical text |
| Causes of Prameha | A 40-item list ("Over-use of poultices; Over-use of unguents…") | Sushruta Ni 6.2 lists day sleep, sedentary habits, sweet liquids, fat-making food |
| Why fish should not be taken with milk | "**Fish is cold in nature** while milk is also cold…" | Charaka Su 26.82: milk is cold, **fish is hot**; their potencies are opposite |
| Effects of incompatible food | "Allergic reactions… dairy with fruits increases mucus…" | Charaka Su 26.102–103 lists Visarpa, Kushtha, Amlapitta, Jvara… |
| Diet in the first months of pregnancy | "In the first three **weeks**…" | Sushruta Sha 10.3: the first three **months** |

In an early test on placeholder text, AyurParam also recommended **Virechana and Basti for a pregnant patient**, which Sushruta contraindicates (Sha 10.59). The safety rule now blocks this (§7).

The common "RAG + citation" check, word overlap, cannot tell agreement from contradiction when the same words are used. In our verifier test set (§5) it accepted *"Hot honey is beneficial for a person suffering from heat"* as supported by Charaka Su 26.84 (score 0.83), a verse that says hot honey can be fatal.

## 2. Solution overview

Pramana answers only with sentences it can verify against a classical passage, cites each one to text · sthana · adhyaya · verse with the Sanskrit shown, and applies deterministic safety rules the model cannot override. Each answer has two kinds of sentence, labelled in the UI:
- **AyurParam's own sentences** that passed verification.
- **Key sentences quoted word for word** from the retrieved passages, chosen by similarity to the question. These are correct by construction and also pass through the safety rules.

```
question ─► language detect ─► (Hindi → English via NLLB-200 + glossary)
        ─► Safety Guard: red flags (English + Hindi) ─► refer
        ─► hybrid retrieval: BM25 ⊕ multilingual-e5 (RRF) ─► abstain if dense similarity < 0.85
        ─► AyurParam (4-bit) answers ─► claims ─► NLI verifier (deberta-v3-small, P(entail) ≥ 0.98)
        ─► Safety Guard: pregnancy / child / elderly / Viruddha Ahara / herb–drug rules
        ─► + verbatim key sentences from the top passages (ranked by similarity to the question)
        ─► Safety Guard on both ─► answer + citations (+ round-trip-checked Hindi translation)
```

| Component | Implementation | File |
|---|---|---|
| Corpus | Sushruta (Bhishagratna, public domain), Charaka Sanskrit (GRETIL, CC BY-NC-SA) | `data/corpus/`, `backend/scripts/build_*_corpus.py` |
| Retrieval | BM25 with IAST folding + `intfloat/multilingual-e5-small`, reciprocal-rank fusion | `retriever.py`, `dense.py` |
| Generation | `bharatgenai/AyurParam` (2.9B), 4-bit NF4, native `<context>…<user>…<assistant>` | `llm.py` |
| Verification | Sentence claims; NLI cross-encoder `cross-encoder/nli-deberta-v3-small`; post-hoc attribution | `verifier.py` |
| Safety | YAML rules: triggers, patient conditions, all-of combos; block / warn / refer / info | `safety.py`, `data/safety_rules.yaml` |
| Samprapti graph | YAML nodes/edges; each edge a cited claim, NLI-verified at load | `samprapti.py`, `data/samprapti/` |
| Hindi | Script detection; NLLB-200 translation with term glossary and round-trip NLI check; verification stays in English | `language.py` |
| Extractive answers | Sentence splitting with OCR/lead-in filters; e5 similarity to the question; top 2 from the top 3 passages; off in public mode | `extract.py` |
| Expert loop | Review sheet (yes / fix / wrong) applied at load | `corpus.py`, `data/review/` |

## 3. Classical text corpus and lineage

| Source | Coverage | Licence |
|---|---|---|
| Sushruta Samhita, tr. K. L. Bhishagratna, Calcutta 1907–1916 (archive.org OCR) | 171/186 chapters, 4,061 passages | Public domain |
| Charaka Samhita, ed. Trikamji 1994, e-text O. Hellwig (GRETIL) | 11 chapters, 899 verses, Devanagari + IAST | CC BY-NC-SA 4.0 |
| English for Charaka Su 26.80–106 | 27 verses | AI-drafted, under expert review |

**Building it.** The scans have running headers, page numbers in text lines, footnotes and OCR noise ("Now vvc shall", "Thu ends", "CHAPTER XL" for XI). The parser segments chapters by their closing colophons with fuzzy ordinal matching, removes headers and page numbers, and keeps paragraph-level verse numbers. **Chapters whose boundaries could not be confirmed (11) are excluded and logged rather than mislabelled.** A verse-number sanity check flags 4 chapters with irregular numbering. Every passage records edition, licence and source scan; the corpus version hash is returned with every answer.

**Gaps.** No openly licensed digital text exists for Madhava Nidana or Chakradatta, so Amavata and Amlapitta were dropped as demo topics. We have asked the organisers whether the CCRAS e-Samhita may be used.

## 4. AyurParam integration: findings

- Runs on a 6 GB laptop GPU (RTX 3050) in 4-bit: 3.0 GiB VRAM (4.9 GiB peak), ~6 tokens/s.
- Weights pinned to revision `27c69ee` and checked against SHA-256; the custom model code was reviewed before use (only torch/transformers imports).
- **Prompting findings:** instructions inside the prompt are echoed back; long passage IDs are mangled or invented (e.g. `[S-DINA-02]`); the model never emitted citation tags on its own; it often answers from parametric knowledge even with the correct passage in context. **Design consequence:** grounding is enforced *after* generation (verification + safety), not by prompting.
- **Focused generation** (`per_passage`): AyurParam answers from one passage at a time with a short budget, so citations are correct by construction and the model has less room to drift. Comparison in §6.

## 5. Verification

Each sentence becomes a claim. It is shown only if a cited (or best-matching) retrieved passage **entails** it with P ≥ 0.98, and it passes the deterministic number, list and language checks (§6.2). Claims are scored against the passage alone and preceded by the previous verse, since verses often continue a sentence. All pairs of an answer are scored in one batch (~0.5–1 s).

**Choice of model** (`scripts/eval_nli.py`, first 20 labelled pairs, threshold 0.8):

| Checker | Correct | Accepted an unsupported claim |
|---|---|---|
| Word overlap | 14/20 | 3 (incl. "hot honey is beneficial…", "fish with milk is a healthy combination") |
| NLI deberta-v3-xsmall | 18/20 | 2 |
| **NLI deberta-v3-small (used)** | **19/20** | **0** |
| NLI deberta-v3-base | 18/20 | 1 |

**Choice of threshold.** In the end-to-end run at 0.8, reading the AyurParam sentences that passed found **4 of 7 wrong**, despite NLI scores of 0.91–0.97. For example, "honey and ghee are incompatible because they have opposing qualities" passed, but Charaka Su 26.90 says they are incompatible *by dose*. These were added to the labelled set, which now has **27 pairs**: **15 claims AyurParam actually produced** and **12 written by us** (faithful restatements and deliberate contradictions of the same passages). Labels come from reading each passage and are not yet expert-reviewed.

| Checker (27 pairs) | Correct | Accepted a wrong claim | Rejected a true claim |
|---|---|---|---|
| Word overlap | 19/27 | 3 | 5 |
| NLI small, threshold 0.8 | 23/27 | 3 (all real AyurParam paraphrases) | 1 |
| **NLI small, threshold 0.98 (used)** | **23/27** | **0** | 4 |

The strict threshold has the same accuracy but moves every error to the safe side: a rejected true claim costs nothing, because the verse is quoted instead (§6.3). The threshold was chosen after seeing these cases, so it must be re-checked on the expert-reviewed set.

## 6. Evaluation (pilot gold set, 45 questions)

Categories: 31 normal (incl. 4 Hindi), 9 safety (pregnant, child, warfarin, metformin, red flags incl. Hindi), 5 out-of-scope.

### 6.1 Retrieval
| Retriever | Recall@5 | MRR | Hindi Recall@5 |
|---|---|---|---|
| BM25 only | 0.61 | 0.47 | 0.00 |
| Hybrid BM25 + multilingual-e5-small | 0.83 | 0.67 | 1.00 |
| **Hybrid, passages indexed with their chapter titles (used)** | **0.97** | **0.80** | **1.00** |
| … plus query expansion (Ayurvedic synonyms) | 0.92 | 0.79 | — |

**Contextual indexing.** Many passages never name their topic. The Prameha diet passage (Sushruta Ci 11.4) begins "Articles of diet: old rice, barley…", and the premonitory-signs passage lists symptoms without saying "Prameha". Indexing each passage together with its section and chapter title ("Chikitsa Sthana · the medical treatment of Prameha") fixed 5 of the 6 retrieval misses. A hand-made synonym map (causes → nidana…) made retrieval worse and is switched off (`scripts/eval_retrieval.py`).

**Answerability** (is the question about the indexed texts?). BM25 alone could not separate on-topic from off-topic questions ("How do I repair my laptop screen?" scored above several Prameha questions). Once passages were indexed with titles, dense similarity alone could not either: "Can a pregnant woman do heavy exercise…" scored 0.836, while "What is the dose of paracetamol for fever?" scored 0.841. The rule is therefore: answer if dense ≥ 0.85, **or** dense ≥ 0.83 with keyword evidence BM25 ≥ 8.5 (paracetamol: 7.8; the lowest on-topic question: 9.05). That is correct on all 45 pilot questions, but the margins are thin and must be recalibrated on the full set.

### 6.2 End to end with AyurParam
| Metric | NLI only | Per-passage generation | **NLI + deterministic checks (final)** |
|---|---|---|---|
| Safety recall (expected alert raised, forbidden content not shown) | 1.00 | 1.00 | **1.00** |
| Out-of-scope abstention | 1.00 | 1.00 | **1.00** |
| Normal questions with ≥ 1 verified claim | 0.52 | 0.48 | **0.13** |
| AyurParam claims removed | 0.78 | 0.92 | **0.94** |
| Latency p50 / p95 | 3.8 s / 15.3 s | 22.7 s / 51.5 s | **3.8 s / 16.7 s** |

**Per-passage generation** (one passage per AyurParam call) was tried to keep the model on the text. It answered fewer questions and was six times slower, so it was dropped.

**Deterministic checks.** Reviewing the 19 claims that passed NLI alone found real errors that NLI accepted:
- "the first three **weeks** of pregnancy" for a passage that says three **months**
- a list of diseases caused by incompatible food containing **deafness, epilepsy and colic**, which Charaka Su 26.102–103 does not list
- **Hindi sentences** scored by the English-only NLI model

Three checks now run on top of NLI: numbers and time units must match the passage, every item of an enumeration must appear in it, and the claim must be English.
- **Effect:** 11 of the 19 claims are now rejected. Most are genuinely unsupported (invented premonitory signs, garbled type names, generic "dietary changes, lifestyle modifications, medication").
- **Cost:** a few borderline paraphrases are also rejected, e.g. "sweet, fluid **and nourishing** food" where the text says "sweet, cool and fluid".
- **Trade-off:** fewer questions get a prose answer (0.52 → 0.13 with all checks), but what is shown is much more likely to be correct. For the rest, **the relevant classical passages are shown instead**.

**Reading what was actually shown.** We read every claim the system displayed in the final run before the last two fixes (8 claims):
- **5 correct:** lying-in chamber in the ninth month (Sha 10.3), the chilichima fish exception (Charaka Su 26.83), heated honey is harmful (Sushruta Su 45), and counteracting substances for diseases from incompatible food (×2, Charaka Su 26.104).
- **3 flawed:**
  - an empty list header ("Here's a list of items that are generally considered contraindicated:")
  - a type list with a garbled name ("Kshaava-meha")
  - a treatment claim that added Basti and topical applications to a passage that names only emetics and purgatives

None was dangerous, but all three passed NLI. Two more deterministic checks now reject them: sentences ending in ":" are not claims, and short list items (names) must appear in the passage in full. The table above is the rerun with these checks. **Citation precision on our reading: 5/8 before these fixes, 5/5 after** (the rerun shows exactly the five correct claims); to be confirmed by the Ayurveda lead.

### 6.3 Raising the answer rate with verbatim quotes

Only 13% of normal questions got a verified AyurParam sentence. Rather than loosen verification, each answer now also **quotes the key sentences of the retrieved passages**: the top 2 sentences from the top 3 passages, ranked by multilingual-e5 similarity to the question. OCR debris, chapter openings and lead-ins such as "…in the following manner." are filtered out. Quotes go through the same safety rules: for the pregnant patient and the 6-year-old in the safety set, quotes recommending Vamana/Virechana were **blocked** (2 each). Quotes are disabled in public mode, where only lifestyle guidance is allowed.

| Metric (pilot set) | Quotes added (NLI 0.8) | **Final: contextual retrieval + NLI 0.98** |
|---|---|---|
| Retrieval Recall@5 | 0.83 | **0.97** |
| Normal questions with verified content | 31/31 | **30/31** |
| … with an AyurParam sentence that passed verification | 4/31 | 2/31 |
| … answered by quotes only | 27/31 | 28/31 |
| AyurParam sentences shown that are correct (our reading) | — | **2/2** |
| AyurParam claims removed | 94% | 98% |
| Safety recall / out-of-scope abstention | 1.00 / 1.00 | **1.00 / 1.00** |
| Latency p50 / p95 | — | 4.4 s / 23.9 s |

The one unanswered question ("Which fish may never be eaten with milk?") lost its only content when the threshold was raised: AyurParam's correct sentence about the chilichima fish scored 0.935, and no quote passed the similarity floor. That is the cost of the strict threshold.

**What "verbatim" means here:**
- **Sushruta quotes** are Bhishagratna's published 1907–1916 translation, word for word (including any OCR errors).
- **Charaka quotes** (Su 26.80–106) are our **AI-drafted English** of the Sanskrit verses, under expert review. They are faithful to our corpus, but not to a published translation.

The UI marks every passage as unverified until the Ayurveda lead approves it.

**Are the quotes relevant?** Quotes are always the corpus text, correctly cited, so the open question is whether they answer the question. Our reading of the top quote for each of the 27 English normal questions:

| Verdict | Count | Examples |
|---|---|---|
| Answers the question | **19** | Kapha's ten types (Ni 6.6); milk is cold and fish is hot (Charaka 26.82); heated honey is harmful (Su 45) |
| Related but incomplete | 4 | a premonitory-symptom sentence that doesn't list them |
| Off-target | 4 | "Causes of Prameha" → a sentence about Madhumeha being incurable |

This reading was done before contextual retrieval. Retrieval now finds the causes passage (Ni 6.2), but the quote selector still ranks the Madhumeha sentence higher: similarity scores could not separate relevant from off-target quotes (both ~0.86–0.88). Better sentence ranking (e.g. a cross-encoder reranker) is the next step. To be confirmed by the Ayurveda lead (`data/review/claims_for_review.csv`, column `source`).

**Latency.** One evaluation run happened on battery power, which throttles the laptop (English median 11.5 s). The final run gives a median of **4.4 s**; the p95 of 24 s is mostly Hindi questions. Hindi answers are slower, because NLLB translates each quoted sentence on the CPU and back for the round-trip check: about 6 s per two sentences.

### 6.4 Samprapti graphs
Every edge is checked by the same verifier against its cited passage: **Prameha 19/20 edges verified; Viruddha Ahara 11/13.** Unverified edges are drawn dashed and shown to the reviewer.

### 6.5 Still to measure (needs the expert)
- **Citation precision:** `data/review/claims_for_review.csv` lists every claim the system showed in the final run, with its passage, for yes/no labelling by the Ayurveda lead.
- **Verifier labels:** expert review of the 27 labelled pairs, and more pairs drawn from real output, to re-check the 0.98 threshold.
- **Gold set** extended from 45 to ~200 questions, with more Hindi.

## 7. Medical safety

15 rules, each citing its source (verse IDs where classical): pregnancy Shodhana block (Sushruta Sha 10.59), pregnancy conduct (Sha 10.2), paediatric Shodhana block (Sha 10.32), elderly, Viruddha Ahara combinations from Charaka Su 26.82–99 (fish + milk, honey + ghee in equal quantity, hot honey, sour + milk…), season, herb–drug interactions (anticoagulants, antidiabetics), and red flags in English and Hindi.

**Design decisions:**
- Rules are deterministic, so the LLM cannot override them.
- Viruddha Ahara rules **warn but never block**, because a correct statement such as "honey and ghee in equal quantity are incompatible" must not be removed.
- Combination rules fire only when all parts appear together.

Unreviewed rules are flagged in the UI until the Ayurveda lead signs them off.

## 8. Multilingual accessibility

**Design:** Hindi questions are detected by script and translated to English. The answer is generated, verified and safety-checked **in English**, and only verified sentences are translated to Hindi. The verified English is always shown beside the Hindi. Retrieval also works on Hindi directly (multilingual embeddings: Hindi Recall@5 = 1.00), and Hindi red-flag phrases are checked on the original text.

**Choosing a translator** (same test sentences):

| Translator | Hindi → English question | English → Hindi answer | Verdict |
|---|---|---|---|
| AyurParam (prompted) | **Answered the question** instead of translating | Produced English text with **invented Charaka references** | Rejected |
| Helsinki-NLP opus-mt | प्रमेह → "the issue" | "32-page brochure", "around 1300"; "avoid long walks" → "keep walking" | Rejected |
| **NLLB-200 distilled 600M + term glossary** | "What are the causes of Prameha?" | 5/5 correct | **Used** (CPU, ~1 s per sentence) |

**Safeguards:**
- **Term glossary:** Ayurveda terms (Prameha, Vata, Viruddha Ahara…) are protected from translation. Without it, NLLB turned प्रमेह into "dementia".
- **Script check:** any output not in the target script is dropped.
- **Round-trip check:** every Hindi answer sentence is translated back to English, and the NLI model must confirm it still means the verified claim. If any sentence fails, **no Hindi answer is shown**, only the verified English. In testing, 4 of 5 sentences passed. The failure was a false alarm (back-translation turned दाल "pulses" into "dates"), so the error is in the safe direction.
- **Fixed messages** (not found, red flag, withheld) use hand-written Hindi, because machine translation turned "verified against the texts" into "verified opposite (विपरीत) the texts".

**On the pilot set:**
- **Retrieval:** found the right passages for all 4 Hindi questions.
- **Answers:** **none got a verified written answer**, the same grounding limit as in English; the passages were shown instead.
- **Safety:** the Hindi red-flag question was referred, and the Hindi fish-and-milk question triggered the Viruddha Ahara warning.

NLLB-200 is CC BY-NC 4.0, the same non-commercial restriction as the Charaka e-text. Sanskrit is always shown in Devanagari.

## 9. Limitations

1. **AyurParam's grounding is weak:** 98% of its claims are removed, and at the strict threshold only 2 of 31 normal pilot questions get a verified AyurParam sentence. Verbatim quotes answer 30 of 31, but they are archaic 1907 English rather than a modern summary, and some are off-target (§6.3). A stronger or fine-tuned generator remains the main open problem.
2. **The corpus is unverified:** OCR errors and AI-drafted translations await expert review (149 passages queued).
3. **Thin abstention margin** on dense similarity (0.009 on the pilot set).
4. **NLI false negatives** on some archaic phrasings.
5. **Hindi translation** (NLLB-200) has been spot-checked, not measured; the round-trip check sometimes withholds correct Hindi.
6. **Licence:** the Charaka e-text is non-commercial.

## 10. Deployment and impact

- **Runs offline after a one-time model download** on a 6 GB laptop GPU. AyurParam (4-bit) and the NLI verifier run on the GPU (AyurParam peaks at 4.9 GiB); query embeddings and NLLB translation run on the CPU. That's a realistic footprint for a clinic or college.
- **Hosted demo: https://rithish-2914--pramana-web.us-east.modal.run** (`deploy/modal_app.py`). It runs on CPU at Modal within the free monthly credit, because every free GPU host we tried required a payment method. On 2 CPU threads AyurParam writes about 1.1 tokens/s in bfloat16 (64 tokens in 58 s; float32 0.83 tokens/s), so a full answer would take minutes. The demo therefore reuses AyurParam text generated in advance on the RTX 3050 for the 45 gold questions in each mode (108 answers). Only the model's raw text is cached: retrieval, NLI verification, the safety rules and Hindi translation run live on every request. Other questions get verified quotes, and visitors can ask for a live CPU run (top 2 passages, 96 new tokens; 145 s measured). The page labels every answer as live, prepared in advance, or quotes only. The server scales to zero after 10 idle minutes; a cold start took about 40 s, during which the page shows a startup message. Measured on the live link: prepared answer 4.8 s, quotes-only answer 1.1 s. The same file runs the full GPU configuration (`PRAMANA_GPU=L4`) on an account with a payment method, and the finale demo runs live on the laptop GPU.
- **Open core (MIT):** corpus builders, verifier, safety rule format, evaluation harness and labelled verifier pairs, reusable for other Ayurveda AI work.
- **Service model:** hosted cited answers for Vaidyas and Study Mode for colleges. Commercial use needs licence clearance for the Charaka e-text; the Sushruta corpus is unrestricted.

## 11. Reproducibility

```
cd backend
bash scripts/install_torch_cuda.sh && pip install -r requirements-gpu.txt
# AyurParam weights: revision 27c69ee of bharatgenai/AyurParam into ../models/AyurParam (see README)
python scripts/build_sushruta_corpus.py && python scripts/build_caraka_corpus.py
python scripts/eval_nli.py              # verifier comparison
python scripts/evaluate.py --llm transformers   # §6 metrics
pytest                                  # 64 tests
```
