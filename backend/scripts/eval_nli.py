"""Compare support scorers on hand-labelled (claim, passage, supported?) pairs.

    .venv/Scripts/python scripts/eval_nli.py [model_id ...]

Pairs come from real AyurParam output on the real corpus. Each label says whether the passage
actually supports the claim. Prints per-pair scores plus accuracy at the configured thresholds.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("LLM_BACKEND", "mock")

from pramana.config import Settings  # noqa: E402
from pramana.corpus import load_corpus  # noqa: E402
from pramana.verifier import LexicalOverlapScorer, NLIScorer  # noqa: E402

# (claim, passage id, supported?)  — labels judged by reading the passage
PAIRS = [
    ("Excessive intake of sweet, unctuous, heavy foods causes Prameha.", "SS-NI-06-2", True),
    ("A person who sleeps during the day and leads a sedentary life is likely to get Prameha.", "SS-NI-06-2", True),
    ("Prameha is caused by genetics and obesity.", "SS-NI-06-2", False),
    ("Metformin improves insulin sensitivity.", "SS-CI-11-2-p2", False),
    ("Fasting and physical exercise should be adopted in obese Prameha patients.", "SS-CI-11-2-p2", True),
    ("Obese Prameha patients should be given nutritious food to gain weight.", "SS-CI-11-2-p2", False),
    ("No, it is not safe to take milk with fish.", "SS-UT-40-90-p3", False),
    ("One should not eat fish together with milk.", "CS-SU-26-82", True),
    ("Fish and milk together vitiate the blood.", "CS-SU-26-82", True),
    ("Fish with milk is a healthy combination.", "CS-SU-26-82", False),
    ("Honey and ghee in equal quantity are incompatible.", "CS-SU-26-84", True),
    ("Hot honey is beneficial for a person suffering from heat.", "CS-SU-26-84", False),
    ("A pregnant woman should be given milk and water with a little sugar and salt.", "SS-SA-03-15-p2", False),
    ("Incompatible food can cause skin diseases and fever.", "CS-SU-26-103", True),
    ("Incompatible food is harmless for a young person with strong digestion who is habituated to it.",
     "CS-SU-26-106", True),
    ("Incompatible food is harmful to everyone without exception.", "CS-SU-26-106", False),
    # Real AyurParam claims that xsmall NLI accepted on 2026-11-19 (labelled by reading the passage):
    ("No, it is not safe to take dairy products with fish.", "SS-CI-40-9-p2", False),
    ("Dietary modifications involve reducing sugar intake, limiting carbohydrates, and increasing fiber intake.",
     "SS-NI-06-35-p1", False),
    ("Lifestyle changes include weight loss, regular exercise, and avoiding sedentary behavior.",
     "SS-CI-11-2-p2", True),
    ("Smoke inhalation is prohibited after taking milk or fish.", "SS-CI-40-9-p2", True),
    # Real AyurParam claims accepted at threshold 0.8 in the 2026-11-20 evaluation, labelled by
    # reading the passage (4 were wrong, which led to raising the threshold to 0.98):
    ("In the context of Pramehapariksha, the pathology of prameha involves the vitiation of kapha dosha "
     "leading to the accumulation of madhumeha in the body.", "SS-NI-06-3", False),
    ("Exposure to toxins or harmful substances.", "SS-SA-03-12-p2", False),
    ("The Chilichimmi fish must never be eaten along with milk.", "SS-SU-20-P11", True),
    ("The combination of honey and ghee is considered incompatible because they have opposing qualities "
     "and actions when consumed together.", "CS-SU-26-90", False),
    ("Yes, it is harmful to take honey when it has been heated or cooked.", "SS-SU-45-P81", True),
    ("Diseases caused by incompatible foods are treated with emesis (Vamana) and purging (Virechana) using "
     "substances that pacifies the incompatible substances.", "CS-SU-26-104", True),
    ("Include herbs and foods with Tikta (bitter) and Katu (pungent) tastes to help reduce excess Kapha and "
     "improve metabolic function.", "SS-CI-12-3-p1", False),
]


def run(name, scorer, corpus, threshold):
    t = time.perf_counter()
    # Same evidence the app uses: the passage alone, or preceded by the previous verse of
    # its chapter; the better score counts.
    rows = [(c, vid, lab, max(scorer.score(c, e) for e in corpus.evidence(corpus.by_id[vid]))) for c, vid, lab in PAIRS]
    dt = (time.perf_counter() - t) / len(rows) * 1000
    correct = sum((s >= threshold) == lab for *_, lab, s in rows)
    print(f"\n== {name}  (threshold {threshold}, {dt:.0f} ms/pair)  accuracy {correct}/{len(rows)}")
    for c, vid, lab, s in rows:
        ok = "ok " if (s >= threshold) == lab else "XX "
        if ok == "XX ":
            print(f"  {ok}{s:5.2f} {'SUPPORTED' if lab else 'not     '} {vid:16} {c[:70]}")
    sweep = {t / 20: sum((s >= t / 20) == lab for *_, lab, s in rows) for t in range(4, 20)}
    best = max(sweep.values())
    print(f"  best threshold(s): {[t for t, n in sweep.items() if n == best]} -> {best}/{len(rows)}; "
          f"lowest true score {min(s for *_, lab, s in rows if lab):.2f}, "
          f"highest false score {max(s for *_, lab, s in rows if not lab):.2f}")


def main(models: list[str]) -> None:
    s = Settings.from_env()
    corpus = load_corpus(s.corpus_path)
    missing = [vid for _, vid, _ in PAIRS if vid not in corpus.by_id]
    if missing:
        sys.exit(f"missing passages: {missing}")
    run("lexical overlap", LexicalOverlapScorer(), corpus, s.support_threshold)
    for m in models or [s.nli_model_id]:
        run(m, NLIScorer(m, cache_dir=s.model_cache_dir), corpus, s.nli_threshold)


if __name__ == "__main__":
    main(sys.argv[1:])
