# Pramana: Technical & Clinical Report (Phase 2 draft)

**AyushTech Innovate · Techfest 2026-27** · Repository: `github.com/Rithish-2914/pramana` (MIT)
Team ID: `<TEAM-ID>` · Ayurveda lead: `<NAME>` · Engineering: `<NAMES>`
*Draft of 2026-11-19. Numbers come from `backend/scripts/evaluate.py` on the 45-question pilot gold set; the final report uses the expert-reviewed set.*

---

## 1. Problem

Vaidyas and students need fast, trustworthy access to what the classical texts say. LLMs, including the Ayurveda-specific AyurParam, produce fluent but unsupported text. On our pilot set, **78% of the claims AyurParam generated could not be supported by the retrieved classical passages** (§6). Observed examples:

| Question | AyurParam wrote | Classical text |
|---|---|---|
| Amavata treatment, **pregnant** patient | "…includes Langhana, dry Swedana… **Virechana and Basti**" | Shodhana is contraindicated in pregnancy (Sushruta Sha 10.59) |
| Prameha treatment, patient on metformin | "Medication includes **metformin**, which improves insulin sensitivity" | Not in any classical text |
| Causes of Prameha | A 40-item list ("Over-use of poultices; Over-use of unguents…") | Sushruta Ni 6.2 lists day sleep, sedentary habits, sweet liquids, fat-making food |
| Effects of incompatible food | "Allergic reactions… dairy with fruits increases mucus…" | Charaka Su 26.102–103 lists Visarpa, Kushtha, Amlapitta, Jvara… |

The common "RAG + citation" check, word overlap, does not catch this. It **accepted** *"Hot honey is beneficial for a person suffering from heat"* as supported by Charaka Su 26.84 (score 0.83), a verse that says hot honey can be fatal.

## 2. Solution overview

Pramana answers only with sentences it can verify against a classical passage, cites each one to text · sthana · adhyaya · verse with the Sanskrit shown, applies deterministic safety rules the model cannot override, and **shows the relevant passages instead of an answer when nothing verifies**.

```
question ─► language detect ─► (Hindi → English via AyurParam)
        ─► Safety Guard: red flags (English + Hindi) ─► refer
        ─► hybrid retrieval: BM25 ⊕ multilingual-e5 (RRF) ─► abstain if dense similarity < 0.85
        ─► AyurParam (4-bit) answers ─► claims ─► NLI verifier (deberta-v3-small, P(entail) ≥ 0.8)
        ─► Safety Guard: pregnancy / child / elderly / Viruddha Ahara / herb–drug rules
        ─► verified answer + citations (+ Hindi translation of the verified text)
           or, if nothing verifies, the top passages themselves
```

| Component | Implementation | File |
|---|---|---|
| Corpus | Sushruta (Bhishagratna, public domain), Charaka Sanskrit (GRETIL, CC BY-NC-SA) | `data/corpus/`, `backend/scripts/build_*_corpus.py` |
| Retrieval | BM25 with IAST folding + `intfloat/multilingual-e5-small`, reciprocal-rank fusion | `retriever.py`, `dense.py` |
| Generation | `bharatgenai/AyurParam` (2.9B), 4-bit NF4, native `<context>…<user>…<assistant>` | `llm.py` |
| Verification | Sentence claims; NLI cross-encoder `cross-encoder/nli-deberta-v3-small`; post-hoc attribution | `verifier.py` |
| Safety | YAML rules: triggers, patient conditions, all-of combos; block / warn / refer / info | `safety.py`, `data/safety_rules.yaml` |
| Samprapti graph | YAML nodes/edges; each edge a cited claim, NLI-verified at load | `samprapti.py`, `data/samprapti/` |
| Hindi | Script detection; AyurParam translation; verification stays in English | `language.py` |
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

**Choice of verifier** (20 hand-labelled claim/passage pairs from real AyurParam output, `scripts/eval_nli.py`):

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

### 6.2 End to end with AyurParam + NLI
| Metric | Single answer | Per-passage |
|---|---|---|
| Safety recall (expected alert raised, forbidden content not shown) | 1.00 | {PP_SAFETY} |
| Out-of-scope abstention | 1.00 | {PP_OOS} |
| Normal questions with ≥ 1 verified claim | 0.52 | {PP_ANSWER} |
| AyurParam claims removed by the verifier | 0.78 | {PP_REMOVED} |
| Latency p50 / p95 | 3.8 s / 15.3 s | {PP_LAT} |

### 6.3 Samprapti graphs
Every edge is checked by the same verifier against its cited passage: **Prameha 19/20 edges verified; Viruddha Ahara 11/13.** Unverified edges are drawn dashed and shown to the reviewer.

### 6.4 Still to measure (needs the expert)
- **Citation precision:** `claims_for_review.csv` exports every shown claim with its passage for yes/no labelling by the Ayurveda lead.
- **Gold set** extended from 45 to ~200 questions, with more Hindi.

## 7. Medical safety

15 rules, each citing its source (verse IDs where classical): pregnancy Shodhana block (Sushruta Sha 10.59), pregnancy conduct (Sha 10.2), paediatric Shodhana block (Sha 10.32), elderly, Viruddha Ahara combinations from Charaka Su 26.82–99 (fish + milk, honey + ghee in equal quantity, hot honey, sour + milk…), season, herb–drug interactions (anticoagulants, antidiabetics), and red flags in English and Hindi.

**Design decisions:**
- Rules are deterministic, so the LLM cannot override them.
- Viruddha Ahara rules **warn but never block**, because a correct statement such as "honey and ghee in equal quantity are incompatible" must not be removed.
- Combination rules fire only when all parts appear together.

Unreviewed rules are flagged in the UI until the Ayurveda lead signs them off.

## 8. Multilingual accessibility

Hindi questions are detected by script and translated to English by AyurParam. Retrieval also works on Hindi directly (multilingual embeddings: Hindi Recall@5 = 1.00). The answer is generated, verified and safety-checked **in English**; only the verified text is translated to Hindi, and the English original is always shown. This keeps translation from introducing unverified claims. Sanskrit is shown in Devanagari.

## 9. Limitations

1. **AyurParam's grounding is weak:** most of its claims are removed. Pramana makes this safe, but answers are often passage lists rather than prose.
2. **The corpus is unverified:** OCR errors and AI-drafted translations await expert review (149 passages queued).
3. **Thin abstention margin** on dense similarity (0.009 on the pilot set).
4. **NLI false negatives** on some archaic phrasings.
5. **Hindi translation quality** depends on AyurParam and is not yet measured.
6. **Licence:** the Charaka e-text is non-commercial.

## 10. Deployment and impact

- **Runs fully offline** on a 6 GB laptop GPU: AyurParam 4-bit + NLI + embeddings. That's a realistic footprint for a clinic or college.
- **Open core (MIT):** corpus builders, verifier, safety rule format, evaluation harness and labelled verifier pairs, reusable for other Ayurveda AI work.
- **Service model:** hosted cited answers for Vaidyas and Study Mode for colleges. Commercial use needs licence clearance for the Charaka e-text; the Sushruta corpus is unrestricted.

## 11. Reproducibility

```
cd backend
bash scripts/install_torch_cuda.sh && pip install -r requirements-gpu.txt
python scripts/build_sushruta_corpus.py && python scripts/build_caraka_corpus.py
python scripts/eval_nli.py              # verifier comparison
python scripts/evaluate.py --llm transformers   # §6 metrics
pytest                                  # 50 tests
```
