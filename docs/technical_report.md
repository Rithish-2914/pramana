# Pramana: Technical & Clinical Report (Phase 2 draft)

**AyushTech Innovate · Techfest 2026-27** · Repository: `github.com/Rithish-2914/pramana` (MIT)
Team ID: `<TEAM-ID>` · Ayurveda lead: `<NAME>` · Engineering: `<NAMES>`
*Draft of 2026-11-19. Numbers come from `backend/scripts/evaluate.py` on the 45-question pilot gold set; the final report uses the expert-reviewed set.*

---

## 1. Problem

Vaidyas and students need fast, trustworthy access to what the classical texts say. LLMs, including the Ayurveda-specific AyurParam, produce fluent but unsupported text. On our pilot set, **the verifier removed 94% of the claims AyurParam generated**, because the retrieved classical passages did not support them (§6). Observed examples, all from AyurParam with the correct passages in its context:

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
        ─► AyurParam (4-bit) answers ─► claims ─► NLI verifier (deberta-v3-small, P(entail) ≥ 0.8)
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

Each sentence becomes a claim. It is shown only if a cited (or best-matching) retrieved passage **entails** it with P ≥ 0.8. Claims are scored against the passage alone and preceded by the previous verse, since verses often continue a sentence. All pairs of an answer are scored in one batch (~0.5–1 s).

**Choice of verifier** (`scripts/eval_nli.py`): 20 hand-labelled claim/passage pairs. **8 are claims AyurParam actually produced** (e.g. metformin, "not safe to take dairy products with fish", "dietary modifications… increasing fiber"). **12 are test cases written by us**: faithful restatements, plus deliberate contradictions and negations of the same passages (e.g. "fish with milk is a healthy combination"). The labels come from reading each passage; they are not yet expert-reviewed.

| Checker | Correct | Accepted an unsupported claim |
|---|---|---|
| Word overlap | 14/20 | 3 (incl. "hot honey is beneficial…", "fish with milk is a healthy combination") |
| NLI deberta-v3-xsmall | 18/20 | 2 |
| **NLI deberta-v3-small (used)** | **19/20** | **0** |
| NLI deberta-v3-base | 18/20 | 1 |

Remaining weakness: false negatives (a true claim rejected), e.g. on Charaka Su 26.82. These are safe failures, because the passage is then shown instead.

## 6. Evaluation (pilot gold set, 45 questions)

Categories: 31 normal (incl. 4 Hindi), 9 safety (pregnant, child, warfarin, metformin, red flags incl. Hindi), 5 out-of-scope.

### 6.1 Retrieval
| Retriever | Recall@5 | MRR | Hindi Recall@5 |
|---|---|---|---|
| BM25 only | 0.61 | 0.47 | 0.00 |
| **Hybrid BM25 + multilingual-e5-small** | **0.83** | **0.67** | **1.00** |

Answerability: BM25 scores could not separate on-topic from off-topic questions ("How do I repair my laptop screen?" scored above several Prameha questions). Dense similarity could: on-topic ≥ 0.856, out-of-scope ≤ 0.847, so the threshold is 0.85. The margin is thin and will be recalibrated on the full set.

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

| Metric (pilot set, final code) | Value |
|---|---|
| Normal questions with verified content | **31/31 (1.00)** |
| … with an AyurParam sentence that passed verification | 4/31 (0.13) |
| … answered by quotes only | 27/31 (0.87) |
| Safety recall / out-of-scope abstention | 1.00 / 1.00 |

**What "verbatim" means here:**
- **Sushruta quotes** are Bhishagratna's published 1907–1916 translation, word for word (including any OCR errors).
- **Charaka quotes** (Su 26.80–106) are our **AI-drafted English** of the Sanskrit verses, under expert review. They are faithful to our corpus, but not to a published translation.

The UI marks every passage as unverified until the Ayurveda lead approves it.

**Are the quotes relevant?** Quotes are always the corpus text, correctly cited, so the open question is whether they answer the question. Our reading of the top quote for each of the 27 English normal questions:

| Verdict | Count | Examples |
|---|---|---|
| Answers the question | **19** | Kapha's ten types (Ni 6.6); milk is cold and fish is hot (Charaka 26.82); heated honey is harmful (Su 45) |
| Related but incomplete | 4 | a premonitory-symptom sentence that doesn't list them |
| Off-target | 4 | "Causes of Prameha" → a sentence about Madhumeha being incurable, because the causes passage (Ni 6.2) was not retrieved |

Similarity scores could not separate relevant from off-target quotes (both ~0.86–0.88), so this is a retrieval and ranking limit, not something a threshold fixes. To be confirmed by the Ayurveda lead (`data/review/claims_for_review.csv`, column `source`).

**Latency.** The evaluation ran with the laptop on battery, which throttles the CPU and GPU: English median 11.5 s. Re-timed directly on the same machine, English answers take **4–8 s**. Hindi answers are slower, because NLLB translates each quoted sentence on the CPU and back for the round-trip check: about 6 s per two sentences.

### 6.4 Samprapti graphs
Every edge is checked by the same verifier against its cited passage: **Prameha 19/20 edges verified; Viruddha Ahara 11/13.** Unverified edges are drawn dashed and shown to the reviewer.

### 6.5 Still to measure (needs the expert)
- **Citation precision:** `data/review/claims_for_review.csv` lists every claim the system showed in the final run, with its passage, for yes/no labelling by the Ayurveda lead.
- **Verifier labels:** expert review of the 20 labelled pairs, and more pairs drawn from real output.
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

1. **AyurParam's grounding is weak:** 94% of its claims are removed, and only 13% of normal pilot questions get a verified AyurParam sentence. Verbatim quotes now answer every normal pilot question, but quotes are archaic 1907 English rather than a modern summary, and about 1 in 7 is off-target (§6.3). A stronger or fine-tuned generator remains the main open problem.
2. **The corpus is unverified:** OCR errors and AI-drafted translations await expert review (149 passages queued).
3. **Thin abstention margin** on dense similarity (0.009 on the pilot set).
4. **NLI false negatives** on some archaic phrasings.
5. **Hindi translation** (NLLB-200) has been spot-checked, not measured; the round-trip check sometimes withholds correct Hindi.
6. **Licence:** the Charaka e-text is non-commercial.

## 10. Deployment and impact

- **Runs offline after a one-time model download** on a 6 GB laptop GPU. AyurParam (4-bit) and the NLI verifier run on the GPU (AyurParam peaks at 4.9 GiB); query embeddings and NLLB translation run on the CPU. That's a realistic footprint for a clinic or college. A hosted demo needs a similar GPU.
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
pytest                                  # 61 tests
```
