# Pramana: Technical and Clinical Report

**AyushTech Innovate, Techfest 2026-27, Phase 2 submission**

Live demo: https://rithish-2914--pramana-web.us-east.modal.run
Code (MIT licence): https://github.com/Rithish-2914/pramana

Team ID: TM-A600D0EF501. Team leader: Bajjuri Rithish (B.Tech IT, VIT Vellore). Members: Pratibhajyot (BAMS, Govt. Ayurvedic College, Patiala, Punjab), Pavan Aadarsh (B.Tech CSE, VIT Vellore) and Chirumerla Sri Likitha (B.Tech Health Science, VIT Vellore).

*Updated 6 December 2026. All numbers come from `backend/scripts/evaluate.py` on our 45-question pilot gold set. Section 6.5 reports our check of every claim, passage and safety rule the system uses.*

---

## 1. The problem we set out to fix

Vaidyas and students need a quick and trustworthy way to find what the classical texts actually say. Language models, including the Ayurveda-specific AyurParam, write fluent text that the texts often do not support. On our pilot set, **our verifier removed 98% of the claims AyurParam generated**, because the retrieved passages did not back them up (Section 6). Here are some real examples. In every case AyurParam had the correct passage in front of it.

| Question | What AyurParam wrote | What the classical text says |
|---|---|---|
| Treatment of Prameha, patient on metformin | "Medication includes **metformin**, which improves insulin sensitivity" | No classical text says this |
| Causes of Prameha | A 40-item list ("Over-use of poultices; Over-use of unguents...") | Sushruta Ni 6.2 lists day sleep, a sedentary life, sweet liquids and fattening food |
| Why fish should not be taken with milk | "**Fish is cold in nature** while milk is also cold" | Charaka Su 26.82: milk is cold and **fish is hot**, so their potencies clash |
| Effects of incompatible food | "Allergic reactions... dairy with fruits increases mucus" | Charaka Su 26.102-103 lists Visarpa, Kushtha, Amlapitta, Jvara and others |
| Diet in early pregnancy | "In the first three **weeks**" | Sushruta Sha 10.3 says the first three **months** |

In an early test, AyurParam even recommended **Virechana and Basti for a pregnant patient**, which Sushruta warns against (Sha 10.59). A safety rule now blocks this (Section 7).

The usual "RAG with citations" check is word overlap, and it cannot tell agreement from contradiction when both use the same words. In our test set it accepted *"Hot honey is beneficial for a person suffering from heat"* as supported by Charaka Su 26.84 (score 0.83). That verse says hot honey can kill.

## 2. How Pramana works

Pramana only shows a sentence if it can check that sentence against a classical passage. Every sentence is cited to text, sthana, adhyaya and verse, with the Sanskrit shown beside it, and a set of fixed safety rules runs on top that the model cannot override. An answer can contain two kinds of sentence, and the app labels them:

- **AyurParam's own sentences** that passed verification.
- **Key sentences quoted word for word** from the retrieved passages, picked by how closely they match the question. These are correct by construction, and they go through the same safety rules.

The path a question takes:

<!-- flow -->
1. Detect the language. Hindi is translated to English with NLLB-200 and a term glossary.
2. Check for red-flag symptoms in English and Hindi, and refer the person to a doctor if needed.
3. Search the texts with keywords (BM25) and meaning (multilingual-e5), combined by rank fusion. Stop if nothing relevant is found.
4. AyurParam writes an answer from the passages it was given.
5. Split the answer into claims and check each one with an NLI model (deberta-v3-small, entailment of at least 0.98).
6. Apply the safety rules: pregnancy, children, the elderly, Viruddha Ahara and herb-drug interactions.
7. Add the best verbatim sentences from the top passages and run the safety rules on them too.
8. Show the answer with citations, plus a Hindi version that has passed a round-trip check.

| Part | How it is built | Where |
|---|---|---|
| Corpus | Sushruta (Bhishagratna, public domain) and Charaka in Sanskrit (GRETIL, CC BY-NC-SA) | `data/corpus/`, `backend/scripts/build_*_corpus.py` |
| Retrieval | BM25 with IAST folding plus `intfloat/multilingual-e5-small`, joined by reciprocal-rank fusion | `retriever.py`, `dense.py` |
| Generation | `bharatgenai/AyurParam` (2.9B) in 4-bit NF4, using its native context, user and assistant format | `llm.py` |
| Verification | Sentence-level claims, NLI cross-encoder `cross-encoder/nli-deberta-v3-small`, citations added after the fact when missing | `verifier.py` |
| Safety | YAML rules with triggers, patient conditions and combinations; each rule blocks, warns, refers or informs | `safety.py`, `data/safety_rules.yaml` |
| Samprapti graph | YAML nodes and edges; each edge is a cited claim, checked by the verifier when it loads | `samprapti.py`, `data/samprapti/` |
| Hindi | Script detection, NLLB-200 with a term glossary, and a round-trip NLI check; verification stays in English | `language.py` |
| Verbatim quotes | Sentence splitting with OCR and lead-in filters; single sentences and consecutive pairs from the top 3 passages, ranked by a cross-encoder and e5 similarity together; a second quote only when it scores close to the first; switched off in public mode | `extract.py` |
| Expert loop | A review sheet (yes, fix or wrong) applied when the corpus loads | `corpus.py`, `data/review/` |

## 3. The classical texts and where they come from

| Source | Coverage | Licence |
|---|---|---|
| Sushruta Samhita, tr. K. L. Bhishagratna, Calcutta 1907-1916 (archive.org OCR) | 171 of 186 chapters, 4,061 passages | Public domain |
| Charaka Samhita, ed. Trikamji 1994, e-text by O. Hellwig (GRETIL) | 11 chapters, 899 verses, in Devanagari and IAST | CC BY-NC-SA 4.0 |
| English for Charaka Su 26.80-106 | 27 verses | Our own draft, checked against the Sanskrit |

**Building the corpus.** The scans come with running headers, page numbers inside lines, footnotes and OCR noise ("Now vvc shall", "Thu ends", "CHAPTER XL" where XI was meant). Our parser splits chapters at their closing colophons using fuzzy matching on the chapter number, strips headers and page numbers, and keeps the paragraph-level verse numbers. **We left out 11 chapters whose boundaries we could not confirm, and logged them, rather than risk mislabelling them.** A check on verse numbering flags 4 chapters as irregular. Every passage records its edition, licence and source scan, and every answer carries the corpus version.

**What is missing.** We could not find an openly licensed digital text of Madhava Nidana or Chakradatta, so we dropped Amavata and Amlapitta as demo topics. We have asked the organisers whether we may use the CCRAS e-Samhita.

## 4. What we learned integrating AyurParam

- It runs on a 6 GB laptop GPU (RTX 3050) in 4-bit, using 3.0 GiB of video memory (4.9 GiB at peak) at about 6 tokens per second.
- The weights are pinned to revision `27c69ee` and checked against SHA-256. We read the model's custom code before running it; it only imports torch and transformers.
- **How it behaves with prompts:** instructions placed in the prompt come back as part of the answer, long passage IDs get mangled or invented (for example `[S-DINA-02]`), it never adds citation tags by itself, and it often answers from memory even when the right passage is in its context. **So we enforce grounding after generation**, through verification and safety rules, instead of hoping the prompt will do it.
- **Focused generation:** we also tried having AyurParam answer from one passage at a time with a short budget, so every citation is right by construction. Section 6 shows how that compared.

## 5. Verification

Every sentence becomes a claim. A claim is shown only when a cited (or best-matching) retrieved passage **entails** it with a probability of at least 0.98, and it also passes fixed checks on numbers, lists and language (Section 6.2). Each claim is scored against the passage alone and again with the previous verse in front of it, because verses often carry a sentence over. All the claims of one answer are scored together in about half a second to a second.

**Choosing the model** (`scripts/eval_nli.py`, the first 20 labelled pairs, threshold 0.8):

| Checker | Correct | Accepted an unsupported claim |
|---|---|---|
| Word overlap | 14 of 20 | 3, including "hot honey is beneficial" and "fish with milk is a healthy combination" |
| NLI deberta-v3-xsmall | 18 of 20 | 2 |
| **NLI deberta-v3-small (the one we use)** | **19 of 20** | **0** |
| NLI deberta-v3-base | 18 of 20 | 1 |

**Choosing the threshold.** In a full run at 0.8 we read every AyurParam sentence that got through and found **4 of 7 were wrong**, even with NLI scores between 0.91 and 0.97. For example, "honey and ghee are incompatible because they have opposing qualities" passed, but Charaka Su 26.90 says they are incompatible *by dose*. We added these to the labelled set, which now has **27 pairs: 15 claims AyurParam really produced** and 12 we wrote ourselves (faithful restatements and deliberate contradictions of the same passages). We labelled them by reading each passage; they have not yet been reviewed by a qualified practitioner.

| Checker (27 pairs) | Correct | Accepted a wrong claim | Rejected a true claim |
|---|---|---|---|
| Word overlap | 19 of 27 | 3 | 5 |
| NLI small, threshold 0.8 | 23 of 27 | 3, all real AyurParam paraphrases | 1 |
| **NLI small, threshold 0.98 (used)** | **23 of 27** | **0** | 4 |

The strict threshold is just as accurate, but every mistake it makes is now on the safe side. Rejecting a true claim costs very little, because the verse itself gets quoted instead (Section 6.3). We picked the threshold after seeing these cases, so we will check it again on a larger labelled set.

## 6. Evaluation on the pilot gold set (45 questions)

The set has 31 normal questions (4 of them in Hindi), 9 safety questions (pregnancy, a child, warfarin, metformin, and red flags including one in Hindi) and 5 questions outside the texts.

### 6.1 Retrieval

| Retriever | Recall@5 | MRR | Hindi Recall@5 |
|---|---|---|---|
| BM25 only | 0.61 | 0.47 | 0.00 |
| BM25 plus multilingual-e5-small | 0.83 | 0.67 | 1.00 |
| **The same, with passages indexed under their chapter titles (used)** | **0.97** | **0.80** | **1.00** |
| The same, plus query expansion with Ayurvedic synonyms | 0.92 | 0.79 | not measured |

**Indexing passages with their chapter titles.** Many passages never name their own topic. The Prameha diet passage (Sushruta Ci 11.4) begins "Articles of diet: old rice, barley", and the passage on premonitory signs lists symptoms without ever saying "Prameha". Indexing each passage together with its section and chapter title ("Chikitsa Sthana, the medical treatment of Prameha") fixed 5 of the 6 retrieval misses. A synonym map we made by hand (causes to nidana and so on) made things worse, so it is switched off (`scripts/eval_retrieval.py`).

**Is the question about the texts at all?** BM25 alone could not separate on-topic from off-topic questions: "How do I repair my laptop screen?" scored higher than several Prameha questions. After we added chapter titles, meaning-based similarity alone could not do it either. "Can a pregnant woman do heavy exercise" scored 0.836, while "What is the dose of paracetamol for fever?" scored 0.841. So the rule is: answer if similarity is at least 0.85, **or** at least 0.83 with keyword evidence of BM25 8.5 or more (paracetamol scored 7.8, the lowest on-topic question 9.05). That gets all 45 pilot questions right, but the margins are thin and we will recalibrate them on the full set.

### 6.2 End to end with AyurParam

| Metric | NLI only | One passage at a time | **NLI plus fixed checks (final)** |
|---|---|---|---|
| Safety recall (the right alert raised and nothing forbidden shown) | 1.00 | 1.00 | **1.00** |
| Questions outside the texts correctly declined | 1.00 | 1.00 | **1.00** |
| Normal questions with at least one verified claim | 0.52 | 0.48 | **0.13** |
| Share of AyurParam claims removed | 0.78 | 0.92 | **0.94** |
| Response time, median and 95th percentile | 3.8 s and 15.3 s | 22.7 s and 51.5 s | **3.8 s and 16.7 s** |

**Answering from one passage at a time** was meant to keep the model close to the text. It answered fewer questions and took six times longer, so we dropped it.

**Fixed checks on top of NLI.** When we read the 19 claims that passed NLI alone, we found real mistakes it had let through:
- "the first three **weeks** of pregnancy", against a passage that says three **months**
- a list of diseases from incompatible food that included **deafness, epilepsy and colic**, which Charaka Su 26.102-103 does not mention
- **Hindi sentences** being scored by an English-only NLI model

So three checks now run after NLI: numbers and time units must match the passage, every item in a list must appear in it, and the claim must be in English.
- **What it caught:** 11 of the 19 claims are now rejected. Most of them really were unsupported: invented premonitory signs, garbled type names, and generic advice like "dietary changes, lifestyle modifications, medication".
- **What it cost:** a few close paraphrases are also rejected, such as "sweet, fluid **and nourishing** food" where the text says "sweet, cool and fluid".
- **The trade-off:** fewer questions get a written answer (from 0.52 down to 0.13), but what is shown is far more likely to be right. For the others, **we show the relevant classical passages instead**.

**Reading what was actually shown.** We read every claim the system displayed in the final run before our last two fixes. There were 8:
- **5 were correct:** the lying-in chamber in the ninth month (Sha 10.3), the chilichima fish exception (Charaka Su 26.83), heated honey being harmful (Sushruta Su 45), and two claims on counteracting substances for diseases from incompatible food (Charaka Su 26.104).
- **3 had problems:** an empty list header ("Here's a list of items that are generally considered contraindicated:"), a type list with a garbled name ("Kshaava-meha"), and a treatment claim that added Basti and topical applications to a passage that only names emetics and purgatives.

None of these was dangerous, but all three had passed NLI. Two more fixed checks now catch them: a sentence ending in a colon is not a claim, and short list items such as names must appear in the passage in full. The table above is the rerun with these checks. **By our own reading, citation precision went from 5 of 8 before these fixes to 5 of 5 after**, as the rerun shows exactly the five correct claims.

### 6.3 Answering more questions with verbatim quotes

Only 13% of normal questions got a verified sentence from AyurParam. Instead of loosening verification, every answer now also **quotes the key sentences of the retrieved passages**: the top 2 sentences from the top 3 passages, ranked by how close they are in meaning to the question. We filter out OCR debris, chapter openings and lead-ins like "in the following manner". The quotes go through the same safety rules. For the pregnant patient and the 6-year-old in the safety set, quotes recommending Vamana or Virechana were **blocked** (two in each case). Quotes are switched off in public mode, where only lifestyle guidance is allowed.

| Metric on the pilot set | Quotes added (NLI 0.8) | **Final: chapter-title retrieval and NLI 0.98** |
|---|---|---|
| Retrieval Recall@5 | 0.83 | **0.97** |
| Normal questions with verified content | 31 of 31 | **30 of 31** |
| ...of which have a verified AyurParam sentence | 4 of 31 | 2 of 31 |
| ...of which are answered by quotes only | 27 of 31 | 28 of 31 |
| AyurParam sentences shown that are correct (our reading) | not measured | **2 of 2** |
| Share of AyurParam claims removed | 94% | 98% |
| Safety recall and correct declines | 1.00 and 1.00 | **1.00 and 1.00** |
| Response time, median and 95th percentile | not measured | 4.4 s and 23.9 s |

The one question left unanswered ("Which fish may never be eaten with milk?") lost its only content when we raised the threshold. AyurParam's correct sentence about the chilichima fish scored 0.935, and no quote passed the similarity floor. That is what the strict threshold costs.

**What "verbatim" means here.** Sushruta quotes are Bhishagratna's published 1907-1916 translation, word for word, including any OCR errors. Charaka quotes (Su 26.80-106) are our **own draft English** of the Sanskrit verses, which we checked against the Sanskrit (Section 6.5). They are not a published translation. The app marks every passage as unverified until a qualified reviewer approves it.

**Are the quotes relevant?** A quote is always the real corpus text with a correct citation, so the only question is whether it answers what was asked. We read the top quote for each of the 27 English normal questions:

| Verdict | Count | Examples |
|---|---|---|
| Answers the question | **19** | Kapha's ten types (Ni 6.6); milk is cold and fish is hot (Charaka 26.82); heated honey is harmful (Su 45) |
| Related but incomplete | 4 | a premonitory-sign sentence that does not list them |
| Off target | 4 | "Causes of Prameha" answered with a sentence saying Madhumeha is incurable |

We did this reading before adding chapter-title retrieval. Retrieval now finds the causes passage (Ni 6.2), but the quote picker still ranks the Madhumeha sentence higher, because similarity scores could not separate relevant from off-target quotes (both around 0.86 to 0.88). A better sentence ranker, such as a cross-encoder, is our next step. Section 6.5 repeats this check on everything the final system showed.

**Speed.** One evaluation run happened on battery, which slows the laptop down (median 11.5 s in English). The final run has a median of **4.4 s**. The 95th percentile of 24 s comes mostly from Hindi questions, which are slower because NLLB translates each quoted sentence on the CPU and then back again for the round-trip check, about 6 s for two sentences.

### 6.4 Samprapti graphs

Every edge is checked by the same verifier against the passage it cites. At the strict threshold of 0.98, **Prameha has 12 of 20 edges verified and Viruddha Ahara 10 of 13** (our earlier measurement, made before we raised the threshold, gave 19 of 20 and 11 of 13). Unverified edges are drawn dashed and shown to the reviewer, who decides whether the edge or the passage needs fixing.

### 6.5 Our check of what the system shows

We went through everything the system shows a user and recorded the results in the review sheets (`data/review/`). This is our own check, not a review by a qualified Ayurveda practitioner: we read the scan and the Sanskrit for errors but could not compare against the printed editions. The `decision` column in the passage sheet, which marks a passage clinically verified in the app, is left empty for such a reviewer.

**The 59 claims shown in the final run** (`claims_for_review.csv`). For each one we asked two things: is it faithful to the passage it cites, and does it answer the question it was shown for?

| Result | Count |
|---|---|
| Faithful to the cited passage | **59 of 59** (57 verbatim quotes, checked word for word, and 2 AyurParam sentences, both correct) |
| Answers the question | **29 of 59** |
| Faithful and on topic, but only part of an answer | 4 |
| Faithful, but does not answer the question | 26 |

So nothing the system showed misquoted its source, but half of what it showed did not answer the question. The cause is the quote picker: for example, "What are the causes of Prameha?" gets the sentence saying Madhumeha is incurable, from the right chapter but the wrong verse. Two cases were misleading rather than just unhelpful: a diet for a different disease shown for a pregnancy diet question, and a remedy containing sour curd shown for "Can sour food be taken with milk?". Better quote ranking is our most important next step (Section 9).

**The 149 passages behind the demo topics** (`review_sheet.csv`).

| Result | Count |
|---|---|
| No errors found | 63 |
| Scan errors corrected (stray symbols, page headers, typos, and garbled Sanskrit names such as the ten Kaphaja Prameha types) | 81 |
| Too garbled to correct with confidence; flagged for the printed book | 5 |

The 27 draft English verses of Charaka Su 26.80-106 were each read against the Sanskrit: 26 are faithful, and one (26.97) was corrected. Corrections change the text the app shows, but the passages stay marked unverified.

**The 15 safety rules** (`data/safety_rules.yaml`, field `team_check`). Ten are supported by the verses they cite. One is only partly supported: Sushruta Sha 10.59 forbids emetics in pregnancy, while our rule also blocks the other purification therapies, which is safer but needs its own source. Three have no classical source (the elderly rule and the two herb-drug rules, which rest on modern interaction reports), and the red-flag rule is general emergency triage. We fixed one wrong trigger: makhana is fox nut, not the lotus seed Charaka names.

**Still to do:** a review of the sheets by a qualified Ayurveda practitioner, a second look at the 27 verifier pairs, and a gold set of about 200 questions with more in Hindi.

### 6.6 Better quote selection (after the 3 December submission)

The check above showed that quote selection was the weak point, so we replaced it:

- **Two scores instead of one.** Each candidate from the top 3 passages is scored by a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, Apache-2.0), which reads the question and the sentence together, and by the e5 similarity used before. The two scores are standardised and added.
- **Sentence pairs as well as single sentences.** Explanations often depend on the sentence before them: "Both are sweet ... and strongly block the channels" never mentions fish or milk, so on its own it scored low for "Why should fish not be eaten with milk?". Pairs of consecutive sentences from the same passage are now scored too, and a quote never repeats a sentence already quoted.
- **A second quote only when it is close.** Most off-target sentences were second quotes, so a second one is shown only when its score is within 0.5 of the first.

We read every quote the new picker chooses for the 31 normal questions (`data/review/quote_review_v2.csv`) and compared it with the same questions under the old picker:

| Quotes for the 31 normal questions | Old picker (e5) | **New picker** |
|---|---|---|
| Quotes shown | 53 | **34** |
| Quotes that answer the question | 27 (51%) | **25 (74%)** |
| Off-target quotes | 22 (42%) | **7 (21%)** |
| Misleading quotes | 2 | **0** |
| Questions with at least one quote that answers | 22 | **23** |

Along the way we tried the cross-encoder alone and a larger reranker (`BAAI/bge-reranker-base`). The cross-encoder alone put a sentence from the expected passage first more often (21 of 27 English questions, against 18 with e5), but when we read its choices it answered the question no more often than e5, because it sometimes preferred a neighbouring verse ("rules of avoidance" for a question on order of eating). The combination fixed those cases, and the larger reranker did no better. One question got worse: for the dose of medicine at one month, the new picker quotes the dose for older children. These choices were made on the same 31 questions they are measured on, so the numbers need confirming on a larger gold set.

Most of the remaining misses are retrieval misses rather than selection misses: the passages that answer "What are the causes of Prameha?" (Ni 6.2), "What diet is recommended?" (Ci 11.4) and "When does incompatible food not cause harm?" (Charaka Su 26.106) are not among the top 3 passages, so no quote picker can choose them.

## 7. Medical safety

We have 15 rules, each citing its source (with verse IDs where it is classical): the pregnancy Shodhana block (Sushruta Sha 10.59), pregnancy conduct (Sha 10.2), the paediatric Shodhana block (Sha 10.32), the elderly, Viruddha Ahara combinations from Charaka Su 26.82-99 (fish with milk, honey and ghee in equal amounts, hot honey, sour food with milk and others), the season, herb-drug interactions (blood thinners and diabetes medicines), and red flags in English and Hindi.

**How we designed them:**
- The rules are fixed code, so the language model cannot override them.
- Viruddha Ahara rules **warn but never block**, because a correct sentence like "honey and ghee in equal amounts are incompatible" must not be removed.
- Combination rules only fire when every part appears together.

We checked every rule against its source (Section 6.5). Until a qualified practitioner signs a rule off, the app marks it as not yet clinically reviewed.

## 8. Hindi support

**How it works:** Hindi questions are recognised by their script and translated to English. The answer is written, verified and safety-checked **in English**, and only the verified sentences are translated to Hindi. The verified English is always shown next to the Hindi. Search also works on Hindi directly (multilingual embeddings found the right passage for all Hindi questions), and Hindi red-flag phrases are checked on the original text.

**Choosing a translator** (same test sentences for each):

| Translator | Hindi question to English | English answer to Hindi | Verdict |
|---|---|---|---|
| AyurParam, prompted to translate | **Answered the question** instead of translating it | Wrote English with **invented Charaka references** | Not used |
| Helsinki-NLP opus-mt | Turned प्रमेह into "the issue" | Produced "32-page brochure" and "around 1300", and turned "avoid long walks" into "keep walking" | Not used |
| **NLLB-200 distilled 600M with a term glossary** | "What are the causes of Prameha?" | 5 of 5 correct | **Used** (on the CPU, about 1 s a sentence) |

**Safeguards:**
- **Term glossary:** Ayurveda terms such as Prameha, Vata and Viruddha Ahara are kept out of translation. Without it, NLLB turned प्रमेह into "dementia".
- **Script check:** any output that is not in the target script is dropped.
- **Round-trip check:** every Hindi sentence is translated back into English, and the NLI model must confirm it still means the verified claim. If any sentence fails, **no Hindi answer is shown**, only the verified English. In testing, 4 of 5 sentences passed. The one failure was a false alarm (the back-translation turned दाल, pulses, into "dates"), so the mistake was on the safe side.
- **Fixed messages** such as "not found", red-flag warnings and "translation withheld" use Hindi we wrote by hand, because machine translation turned "verified against the texts" into "verified opposite (विपरीत) the texts".

**On the pilot set,** search found the right passages for all 4 Hindi questions. **None got a verified written answer**, the same grounding limit we see in English, so the passages were shown instead. The Hindi red-flag question was referred to a doctor, and the Hindi fish-and-milk question raised the Viruddha Ahara warning.

NLLB-200 is licensed CC BY-NC 4.0, the same non-commercial limit as the Charaka e-text. Sanskrit is always shown in Devanagari.

## 9. Limitations

1. **AyurParam's grounding is weak.** We remove 98% of its claims, and at the strict threshold only 2 of 31 normal pilot questions get a verified AyurParam sentence. Verbatim quotes answer 30 of 31, but they are archaic English from 1907 rather than a modern summary, and some are off target (Section 6.3). A stronger or fine-tuned generator is still the main open problem.
2. **The corpus is not yet clinically verified.** We corrected the scan errors we could find in the 149 demo passages and checked the Charaka translations, but no qualified practitioner has reviewed them, and 5 passages still need the printed book.
3. **Not every quote answers the question.** All shown sentences are faithful to their source, but in the submitted run only 29 of 59 answered the question. The new quote picker (Section 6.6) raises this to 25 of 34 quotes and removes the misleading ones; the rest are mostly retrieval misses.
4. **The margin for declining off-topic questions is thin**, only 0.009 in similarity on the pilot set.
5. **The NLI model sometimes rejects true claims** written in archaic English.
6. **Hindi translation** has been spot-checked but not measured, and the round-trip check sometimes withholds correct Hindi.
7. **Licence:** the Charaka e-text may not be used commercially.

## 10. Deployment and impact

- **Runs offline after a one-time download** on a 6 GB laptop GPU. AyurParam (4-bit) and the NLI verifier use the GPU (AyurParam peaks at 4.9 GiB), while search embeddings and NLLB translation use the CPU. That is a realistic setup for a clinic or a college.
- **Hosted demo at https://rithish-2914--pramana-web.us-east.modal.run** (`deploy/modal_app.py`). It runs on CPU on Modal within the free monthly credit, because every free GPU host we tried asked for a payment method. On 2 CPU threads AyurParam writes about 1.1 tokens a second in bfloat16 (64 tokens in 58 s; float32 managed 0.83 tokens a second), so a full answer would take minutes. The demo therefore reuses AyurParam's text generated in advance on our RTX 3050 for the 45 gold questions in each mode, 108 answers in all. Only the model's raw text is stored. Search, NLI verification, the safety rules and Hindi translation still run live on every request. Other questions get verified quotes, and a visitor can ask for a live run on the CPU (top 2 passages, 96 new tokens, measured at 145 s). The page labels every answer as live, prepared in advance, or quotes only. The server sleeps after 10 quiet minutes. After a cold start the page appears in about 6 s with a startup message, and the server is ready about 50 s later; it answers one warm-up question itself before saying it is ready, so the first visitor does not wait again. On the live link, a prepared answer took 4.8 s and a quotes-only answer 1.1 s. The same file runs the full GPU setup (`PRAMANA_GPU=L4`) on an account with a payment method, and at the finale we will demo live on the laptop GPU.
- **Open core under the MIT licence:** the corpus builders, the verifier, the safety rule format, the evaluation harness and the labelled verifier pairs can all be reused for other Ayurveda AI work.
- **How it could be offered:** cited answers for Vaidyas and a Study Mode for colleges. Commercial use would need licence clearance for the Charaka e-text; the Sushruta corpus has no such limit.

## 11. The web application

The screenshots below are from the live demo, taken on 29 November 2026 with real answers from the deployed server. The page is built for two kinds of reader: a Vaidya who wants the verse behind every sentence, and a student or member of the public who needs plain cautions.

![Figure 1. The home page. The opening section explains in one sentence what Pramana does, and three cards summarise the method: read the Samhitas, check every line, protect the patient.](images/site_home.png)

**Asking a question.** The form keeps the essentials in view: the question, who is asking (Vaidya, student or public, which changes how cautious the answer is), and a switch for pregnancy. Age, season and current medicines sit under "More patient details". First-time visitors can click one of four example questions, including one in Hindi, so they see a full answer without typing.

![Figure 2. An answer to "Why should fish not be eaten with milk?". The Viruddha Ahara caution comes first, then the answer with numbered citations, the list of claims showing which were verified and which were held back, and the source verse in Devanagari with its translation and edition.](images/site_answer.png)

**Reading an answer.** Every answer is laid out in the same order: safety cautions, the answer, how each claim fared, and the sources. Sentences quoted from the text are in quotation marks; anything AyurParam wrote that the verse did not support is listed as held back rather than hidden, so a Vaidya can see exactly what was removed and why.

![Figure 3. The same pipeline with the pregnancy switch on. The pregnancy rule from the Sushruta Samhita is raised, and AyurParam's generic advice (diet plans and herbs that the retrieved verse does not mention) is held back as unsupported.](images/site_safety.png)

![Figure 4. A question asked in Hindi. It is understood as "Why should fish not be eaten with milk?", answered and verified in English, and the verified answer is shown in Hindi after passing the round-trip check.](images/site_hindi.png)

![Figure 5. The Samprapti graph for Prameha, from Nidana through Dosha and Dushya to the Srotas and Purvarupa. Solid links are verified against their verse and dashed links are not; clicking a box shows the verses behind it.](images/site_samprapti.png)

**Designed for the hosted setting.** When the server has been asleep, the page appears within a few seconds and shows a short startup message until the models are ready. Any answer can be shared as a link (for example `?q=What are the causes of Prameha?`), which asks the question as soon as the page opens. The layout works on phones as well as desktops.

## 12. Reproducing our results

```
cd backend
bash scripts/install_torch_cuda.sh && pip install -r requirements-gpu.txt
# AyurParam weights: revision 27c69ee of bharatgenai/AyurParam into ../models/AyurParam (see README)
python scripts/build_sushruta_corpus.py && python scripts/build_caraka_corpus.py
python scripts/eval_nli.py                     # verifier comparison
python scripts/evaluate.py --llm transformers  # the numbers in Section 6
pytest                                         # 69 tests
```
