# Dataset & Text Lineage

Every corpus file must have an entry here before it is used in a demo or evaluation.
The corpus version (a hash of all files) is returned with every API response, so any answer can be reproduced.

| File | Text | Edition / translator | Licence | How it was made | Verified |
|---|---|---|---|---|---|
| `corpus/sushruta_bhishagratna.jsonl` | Sushruta Samhita, all six sections (171/186 chapters, 4,061 passages), English | K. L. Bhishagratna, *An English Translation of the Sushruta Samhita*, 3 vols, Calcutta 1907, 1911, 1916 | **Public domain** (published 1907–1916; translator d. 1946) | archive.org OCR (`englishtranslati01susruoft`, `englishtranslati02susr`, `englishtranslati03susruoft`) parsed by `backend/scripts/build_sushruta_corpus.py` | ❌ No. OCR errors present; check against the book |
| `corpus/caraka_gretil.jsonl` | Charaka Samhita, 11 chapters (Su 1, 12, 26–28; Ni 7; Vi 1; In 1; Ci 1, 2, 22), 899 verses, Sanskrit (IAST + Devanagari) | Ed. J. Trikamji, Chaukhambha Sanskrit Sansthan, Varanasi 1994 (Kashi Sanskrit Series 228); e-text by Oliver Hellwig | **CC BY-NC-SA 4.0** (GRETIL, SUB Göttingen) | `raw/gretil/caraka_parts.txt` parsed by `backend/scripts/build_caraka_corpus.py`; commentary removed; Devanagari via `indic-transliteration` | ❌ No |
| `translations/caraka_drafts.csv` | English meanings for Charaka Su 26.80–106 (*Viruddha Ahara*, incompatible foods), 27 verses | **Drafted by the team** from the Sanskrit above | Released with the project (MIT) | Team draft, checked against the Sanskrit (29 Nov 2026) | ❌ Not yet reviewed by a qualified Ayurveda practitioner |
| `sample/sample_verses.jsonl` | Hand-written paraphrases (tests only, not loaded by the app) | n/a | n/a | Hand-written | n/a |

## Coverage notes
- **Sushruta:** 11 chapters were skipped because OCR damaged their boundaries (listed as `SKIPPED` in `corpus/sushruta_bhishagratna_report.txt`). Four chapters have irregular verse numbering (see the report). Vol. I (Sutra Sthana) prints no verse numbers, so those passages are cited as "para N".
- **Charaka:** GRETIL contains only selected chapters. Prameha, Amavata and Amlapitta chapters are **not** available in an openly licensed digital Sanskrit text. Verses without an English translation are stored for display but are not searchable.
- **Not available openly:** Madhava Nidana, Chakradatta, Ashtanga Hridaya beyond Sutrasthana. The CCRAS e-Samhita (niimh.nic.in) is "All Rights Reserved"; ask the organisers whether teams may use it.

## Licence caveat for the business model
The Charaka e-text is **non-commercial** (CC BY-NC-SA). The open-source project can use it with attribution, but a paid service would need permission from GRETIL/the data-entry author, or a different source. The Sushruta translation is public domain and has no such restriction.

## Rules
1. Record the edition and licence of every file here.
2. Set `verified: true` only after the Ayurveda lead has checked an entry against the printed edition.
3. Never commit copyrighted modern translations without written permission.
