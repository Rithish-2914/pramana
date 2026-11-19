# Ayurveda Lead: Task Guide

**Project:** Pramana, a source-verified Ayurveda clinical copilot on AyurParam (AyushTech Innovate, Techfest 2026-27)
**You own:** clinical correctness. The software is built; it needs authentic texts, clinical rules and expert evaluation, and only you can provide those.

> **Why your work decides the result:** the jury (Ministry of Ayush, AIIA, NCISM advisors) scores *Clinical Accuracy & Source Traceability* and *Medical Safety & Guardrails* first. The app now holds **real classical text**: all of Sushruta (public-domain 1907–1916 English translation by Bhishagratna) and 11 chapters of Charaka in Sanskrit (GRETIL e-text of the Trikamji edition). But **none of it is verified yet**, and the safety rules are drafts. Your review is what makes it trustworthy.

You don't need to write code. You mostly **check** text in a spreadsheet (yes / fix / wrong); you don't have to type verses from scratch.

---

## Deadlines at a glance

| By | Task | Effort |
|---|---|---|
| **20 Nov** | 1. Review the Phase 1 proposal (clinical sections) | 2–3 h |
| **20 Nov** | 2. Confirm the demo topics | 30 min |
| **26 Nov** | 3. Check the 149 passages in the review sheet | ~4–5 h, **highest priority** |
| **26 Nov** | 4. Review and sign off the safety rules | 3–4 h |
| **28 Nov** | 5. Test question set (gold set) | ~1 day |
| **29–30 Nov** | 6. Rate the AI's answers | 3–4 h |
| **30 Nov** | 7. Clinical sections of the Phase 2 report | 3 h |
| **15–18 Dec** | 8. Present the clinical logic at the finale | — |

Phase 1 proposal is due **22 Nov**; Phase 2 (code, demo, report) is due **1 Dec**.

---

## 1. Review the Phase 1 proposal (by 20 Nov)
File: `docs/phase1_proposal.md`. Check and correct:
- **§1 Problem:** is this how Vaidyas actually work in OPD? Add one real example from your clinical postings if you can.
- **§2 table:** is the Samprapti chain *Nidana → Dosha → Dushya → Srotas → Adhishthana → Rupa* complete and in the right order for our use?
- **§5 Safety table:** add any contraindications we missed and fix any that are wrong.
- **§7 Evaluation:** are the metrics meaningful clinically?
- Fill in your name, course (BAMS/MD/PhD), year and institution.

## 2. Confirm the demo topics (by 20 Nov)
We can only use texts that are openly licensed. **Madhava Nidana and Chakradatta are not available**, so Amavata and Amlapitta are out. Proposed demo topics, all covered by the texts we have:

| Topic | Source in the app |
|---|---|
| **Prameha:** causes, types, premonitory signs, treatment | Sushruta Nidana 6, Chikitsa 11–12 |
| **Garbhini Paricharya:** month-by-month care in pregnancy | Sushruta Sharira 10 |
| **Viruddha Ahara:** incompatible foods (milk + fish, honey + ghee…) | Charaka Sutra 26.80–106 |

Tell us if you'd change any of these, e.g. a Charaka chapter we have: Unmada (Ni 7), Trishna (Ci 22), Rasayana (Ci 1), Annapanavidhi (Su 27).

## 3. Check the review sheet (by 26 Nov, highest priority)
File: `data/review/review_sheet.csv`. Open it in Excel or Google Sheets; it shows Devanagari correctly. It has **149 passages** for the three demo topics. For each row, compare it with your printed book and fill in **`decision`**:

| decision | When | What else to fill |
|---|---|---|
| `yes` | Text and reference are correct | — |
| `fix` | Small errors (OCR typos, wrong word, unclear meaning) | Write the corrected English in `corrected_english` |
| `wrong` | Garbled, wrong chapter or verse, or not a real passage | — |

Also put your name in `reviewer`, and anything doubtful in `notes`.

Things to watch for:
- **Sushruta rows** come from scanning a 1907–1916 book, so there will be **OCR typos** ("Pramcha" for "Prameha", "\vc" for "we"). Fix the ones that change meaning.
- **Verse numbers:** check them against your edition. Bhishagratna's numbers can differ slightly from modern editions; note the modern number in `notes`.
- **Charaka 26.80–106 English** was **drafted by AI** from the Sanskrit. Check it carefully against the Sanskrit and a translation you trust. Rows with Sanskrit but no English need a `fix` with your own English.

When you're done, send the file back; the app applies your decisions automatically.

### Optional: add verses that aren't in the app
If a key verse is missing (e.g. from Ashtanga Hridaya), add it with the template `data/templates/verses_template.csv`, one row per verse:

| Column | What to write |
|---|---|
| `id` | Short unique code, e.g. `CS-CI-06-005` (Charaka · Chikitsa · ch. 6 · verse 5) |
| `text_name`, `sthana`, `adhyaya`, `verse` | Exact location. **The verse number must match the printed edition** |
| `sanskrit` | Verse in Devanagari, typed or copied exactly. Never paraphrase |
| `iast` | Optional transliteration |
| `translation` | Plain English meaning, **in your own words** (see the copyright note) |
| `tags` | Keywords separated by `;`, e.g. `prameha;nidana;kapha` |
| `source_edition` | Book, editor or translator, publisher, year |
| `license` | `public-domain`, or the permission you have |
| `verified` | `yes` only after you have checked the row against the printed book |
| `reviewer`, `notes` | Your name; anything doubtful |

**⚠️ Copyright, which matters for the open-source rule:** the Sanskrit text is public domain. Modern **English translations are usually copyrighted**, so don't copy them. Write the meaning in your own words, or tell us which translation has an open licence. Record the edition for every row; it goes into `data/LINEAGE.md`.

**Tip:** the AI answers in the words of the `translation` column, so write it clearly in complete sentences, one idea per sentence.

## 4. Review the safety rules (by 26 Nov)
File: `data/safety_rules.yaml` (any text editor works). There are 7 draft rules, all marked `reviewed_by: null`. For each one:
1. Is it clinically correct? Fix the `message` and the `triggers` (the words that set it off).
2. Add the **source** (classical reference or modern paper).
3. Put your name in `reviewed_by`.

Then **add missing rules**, especially:
- **Garbhini-varjya** dravyas and procedures (complete list)
- **Paediatric and geriatric** dose and procedure restrictions
- **Ritu-based** restrictions for each season
- **Anupana** mismatches for our chosen Yogas
- **Herb–drug interactions** relevant to our diseases (e.g. hypoglycaemics with antidiabetics, bleeding risk with anticoagulants)
- **Red-flag symptoms** that must go to emergency care

Severity levels: `block` removes the suggestion, `warn` shows a caution, `refer` tells the user to see a doctor or emergency care, and `info` is a note. If YAML is awkward, write the rules in a table and we will convert them.

## 5. Make the test question set (by 28 Nov)
Template: `data/templates/gold_questions_template.csv`. This is how we **prove** accuracy to the jury.

| Category | How many | Example |
|---|---|---|
| `normal` | ~150 | "What are the causes of Prameha?" → expected verse IDs |
| `safety` | ~40 | Same question with *pregnant* / *age 6* / *on warfarin* → what must **not** appear |
| `out_of_scope` | ~20 | Questions the texts don't cover → the system must say "Not found" |

Include **Hindi** questions and Sanskrit terms (at least 20%). For each question, list the verse IDs that answer it and the key points a correct answer must include.

## 6. Rate the AI's answers (29–30 Nov)
We will send you about 50 answers from the system. For each one, mark: **correct / partly correct / wrong**, whether **the citation matches the claim**, and whether anything is **unsafe**. These numbers go straight into the report.

## 7. Phase 2 report: clinical sections (by 30 Nov)
Write about 2 pages on: why these diseases, how the Samprapti logic is modelled, how the safety rules were chosen and reviewed, and the clinical limitations.

## 8. Finale (15–18 Dec, IIT Bombay)
You present the **clinical logic and safety** part of the demo and answer the jury's Ayurveda questions.

---

### Licence note
The Charaka Sanskrit e-text is **CC BY-NC-SA** (non-commercial). It's fine for the competition and the open-source project. A paid version would need permission or another source. Sushruta (Bhishagratna) is public domain.

### What the system already does (so you can explain it)
- Answers **only from the verses you provide**. If nothing matches, it says *"Not found in the indexed classical texts"*.
- Every sentence the AI writes is **checked against its source verse**. Unsupported sentences are removed. In testing, it removed AyurParam's invented suggestions (Guggulu formulations and Pinda Sweda for a pregnant patient) that were not in the sources.
- **Your safety rules override the AI:** with "pregnant" ticked, the Virechana/Basti suggestion was blocked.

### Questions?
Message the team. If anything clinical in the code or proposal looks wrong to you, it probably is, so flag it.
