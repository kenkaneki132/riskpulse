"""How much sale traffic should the retraining window contain? Prints a markdown table.

    python scripts/compare_mixes.py

Each model is trained on 40k transactions with a different share of festival traffic, then evaluated with
its own thresholds on fresh festival and fresh normal traffic. Max PSI shows how far each traffic type is
from the model's training sample (what the drift monitor would report).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskpulse.data import FEATURES, generate  # noqa: E402
from riskpulse.drift import psi  # noqa: E402
from riskpulse.pipeline import evaluate, run  # noqa: E402
from riskpulse.registry import Registry  # noqa: E402


def main(fracs=(0.0, 0.5, 0.8, 1.0), seed=2):
    Xf, yf = generate(20000, 777, "festival")
    Xn, yn = generate(20000, 778, "normal")
    print("| Sale share in training | Sale: review rate | Sale: precision@review | Sale: PR-AUC | Normal: review rate | Normal: PR-AUC | Max PSI sale / normal |")
    print("|---|---|---|---|---|---|---|")
    for frac in fracs:
        with tempfile.TemporaryDirectory() as tmp:
            run(n=40000, seed=seed, festival_frac=frac, registry=tmp, log=lambda *_: None)
            reg = Registry(tmp)
            model, meta = reg.load("v1"), reg.meta("v1")
            ef, _ = evaluate(model, Xf, yf, meta["thresholds"])
            en, _ = evaluate(model, Xn, yn, meta["thresholds"])
            ref = np.array(meta["reference"]["X"])
            worst = lambda X: max(psi(ref[:, j], X[:2000, j]) for j in range(len(FEATURES)))  # noqa: E731
            print(f"| {frac:.0%} | {ef['review_rate']:.1%} | {ef['precision_at_review']:.2f} | {ef['pr_auc']:.3f} | "
                  f"{en['review_rate']:.1%} | {en['pr_auc']:.3f} | {worst(Xf):.2f} / {worst(Xn):.2f} |")


if __name__ == "__main__":
    main()
