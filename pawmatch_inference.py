"""PawMatch inference wrapper (Stage 1 Step 2 export, reused by Stage 2).

Usage:
    from pawmatch_inference import PawMatchPredictor
    p = PawMatchPredictor.load()                 # models/pawmatch_bundle.joblib
    r = p.predict({"Type": 1, "Age": 3, "Name": "Milo",
                   "Description": "Playful puppy ...", "PhotoAmt": 4})
    # r = {fast_adopt_probability, fundraising_difficulty, expected_cycle_bucket,
    #      review_priority_score, review_level, risk_reasons, disclaimer}

Honesty: probability is a FastAdopt (AdoptionSpeed<=2) proxy, not measured
donations. Review score is weak-label triage priority, NOT fraud.
Never raises on weird field values: inputs are coerced/clipped in
pawmatch_features.make_features.
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd

from pawmatch_features import FEATURES, make_features, risk_components, risk_level

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BUNDLE = os.path.join(HERE, "models", "pawmatch_bundle.joblib")
DISCLAIMER = ("FastAdopt proxy probability (AdoptionSpeed<=2), not measured donations. "
              "Review-priority score is weak-label triage, not a fraud verdict.")


class PawMatchPredictor:
    def __init__(self, bundle: dict):
        self.model = bundle["completion_model"]
        self.baseline = bundle.get("baseline_model")
        self.cycle_model = bundle.get("cycle_model")
        self.features = bundle.get("features", FEATURES)
        self.rescuer_counts = bundle.get("rescuer_counts", {})
        self.desc_counts = bundle.get("desc_counts", {})
        self.metadata = bundle.get("metadata", {})

    @classmethod
    def load(cls, path: str = DEFAULT_BUNDLE) -> "PawMatchPredictor":
        return cls(joblib.load(path))

    def _frame(self, rows) -> pd.DataFrame:
        if isinstance(rows, dict):
            rows = [rows]
        df = pd.DataFrame(list(rows))
        return make_features(df, rescuer_counts=self.rescuer_counts,
                             desc_counts=self.desc_counts)[self.features]

    def predict(self, row: dict) -> dict:
        return self.predict_many([row])[0]

    def predict_many(self, rows) -> list[dict]:
        rows = [rows] if isinstance(rows, dict) else list(rows)
        X = self._frame(rows)
        prob = np.clip(self.model.predict_proba(X)[:, 1], 0.001, 0.999)
        cycle = (np.clip(self.cycle_model.predict(X), 0, 4)
                 if self.cycle_model is not None else [None] * len(rows))
        comps = risk_components(pd.DataFrame(rows), self.rescuer_counts, self.desc_counts)
        scores = comps.sum(axis=1).clip(0, 100)
        out = []
        for i in range(len(rows)):
            p = float(prob[i])
            reasons = [{"signal": k, "points": float(v)}
                       for k, v in comps.iloc[i].items() if v > 0]
            reasons.sort(key=lambda r: -r["points"])
            out.append({
                "fast_adopt_probability": round(p, 4),
                # 0 = easy to fund/adopt fast, 100 = hardest. Stage 2 uses
                # this to size micro-pledge packs and match progress bars.
                "fundraising_difficulty": round((1 - p) * 100, 1),
                "expected_cycle_bucket": (None if cycle[i] is None
                                          else round(float(cycle[i]), 2)),
                "review_priority_score": round(float(scores.iloc[i]), 1),
                "review_level": risk_level(float(scores.iloc[i])),
                "risk_reasons": reasons,
                "disclaimer": DISCLAIMER,
            })
        return out


if __name__ == "__main__":
    predictor = PawMatchPredictor.load()
    demo = {"Type": 1, "Age": 3, "Breed1": 307, "Gender": 1, "Color1": 1,
            "MaturitySize": 2, "FurLength": 1, "Vaccinated": 1, "Dewormed": 1,
            "Sterilized": 2, "Health": 1, "Quantity": 1, "Fee": 0,
            "Name": "Milo", "PhotoAmt": 4, "VideoAmt": 0,
            "Description": "Playful rescued puppy, vaccinated and dewormed, "
                           "loves people and is ready for a loving home."}
    weird = {"Type": 2, "Age": -5, "Fee": 99999, "Quantity": 0,
             "Name": "", "Description": "", "PhotoAmt": 0}
    for label, row in [("demo", demo), ("weird", weird)]:
        print(label, predictor.predict(row))
