"""PawMatch shared features + explainable review-priority risk score.

Stage 1 Step 2 (Leo spec, 2026-12-16). Used by training AND Stage-2 app,
so train/serve skew is impossible if both import this file.

Honesty contract (must stay in report/video):
- Source data has NO real fundraising or fraud labels.
- Task A target FastAdopt = (AdoptionSpeed <= 2) is a *proxy* for
  fundraising conversion / listing activity, not measured donations.
- Task B is a transparent weak-label *review-priority* score (0-100).
  It is NOT a fraud verdict and must never be shown as "fraud probability".

Robustness: any missing / weird new input is coerced and clipped; value
problems never raise. Only a completely wrong input type may raise.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

RAW_NUM = [
    "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
    "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
]

FEATURES = RAW_NUM + [
    "AgeLog", "FeeLog", "DescLen", "DescWords", "DescAvgWordLen",
    "NameLen", "HasName", "IsYoung", "IsSenior", "HealthCare", "UnknownCare",
    "HasPhoto", "MixedBreed", "FeePerPet", "DescExclaim", "DescUpperRatio",
    "DescDigitRatio", "DescTemplateHits", "HasContactHint",
    "RescuerListings", "RescuerListingsLog", "DescDuplicateCount",
]

# Task A model features: rescuer-frequency features are excluded because
# grouped CV showed they hurt cold-start generalisation (AUC 0.6779 -> 0.6815,
# logloss 0.6593 -> 0.6467); they remain in Task B risk scoring only.
MODEL_FEATURES = [f for f in FEATURES
                  if f not in ("RescuerListings", "RescuerListingsLog")]

# Generic / templated listing phrases (template-ness signal for Task B).
TEMPLATE_PHRASES = [
    "please call", "pls call", "please contact", "pls contact", "whatsapp",
    "interested", "for adoption", "looking for", "good home", "serious adopter",
    "first come", "no tying", "no caging",
]
CONTACT_RE = re.compile(r"(?:whatsapp|call|contact|phone|tel\b|\b01\d[\d\-\s]{7,})", re.I)
GENERIC_NAMES = {"", "no name yet", "unnamed", "none", "no name", "kitten", "puppy", "cat", "dog"}


def _as_frame(df) -> pd.DataFrame:
    if isinstance(df, dict):
        return pd.DataFrame([df])
    if isinstance(df, pd.Series):
        return df.to_frame().T
    return df.copy()


def desc_hash(text: str) -> str:
    """Stable hash of normalised description (duplicate-template lookup)."""
    norm = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return hashlib.md5(norm.encode("utf-8", "ignore")).hexdigest()[:16]


def make_features(df, rescuer_counts: dict | None = None,
                  desc_counts: dict | None = None) -> pd.DataFrame:
    """Raw PetFinder rows -> numeric feature frame with columns == FEATURES.

    rescuer_counts / desc_counts: optional {RescuerID: n} / {desc_hash: n}
    lookups built from *training* data only. Unknown rescuer/description
    at inference -> 0 (cold start), which is the honest grouped-CV setting.
    """
    df = _as_frame(df)
    out = pd.DataFrame(index=df.index)
    for c in RAW_NUM:
        col = df[c] if c in df.columns else pd.Series([0] * len(df), index=df.index)
        out[c] = pd.to_numeric(col, errors="coerce").fillna(0)
    # Clip to sane ranges: new-input safety, never crash on outliers.
    out["Age"] = out["Age"].clip(0, 360)
    out["Fee"] = out["Fee"].clip(0, 5000)
    out["Quantity"] = out["Quantity"].clip(1, 50)
    out["PhotoAmt"] = out["PhotoAmt"].clip(0, 30)
    out["VideoAmt"] = out["VideoAmt"].clip(0, 10)

    desc = (df["Description"] if "Description" in df.columns
            else pd.Series([""] * len(df), index=df.index)).fillna("").astype(str)
    name = (df["Name"] if "Name" in df.columns
            else pd.Series([""] * len(df), index=df.index)).fillna("").astype(str)
    desc_low = desc.str.lower()

    out["AgeLog"] = np.log1p(out["Age"])
    out["FeeLog"] = np.log1p(out["Fee"])
    out["DescLen"] = desc.str.len().clip(0, 5000)
    out["DescWords"] = desc.str.split().str.len().fillna(0).clip(0, 1000)
    out["DescAvgWordLen"] = (out["DescLen"] / out["DescWords"].replace(0, np.nan)).fillna(0).clip(0, 20)
    out["NameLen"] = name.str.len().clip(0, 50)
    out["HasName"] = (~name.str.strip().str.lower().isin(GENERIC_NAMES)).astype(int)
    out["IsYoung"] = (out["Age"] <= 6).astype(int)
    out["IsSenior"] = (out["Age"] >= 84).astype(int)
    # PetFinder coding: 1 = Yes, 2 = No, 3 = Not Sure for care fields.
    out["HealthCare"] = sum((out[c] == 1).astype(int) for c in ["Vaccinated", "Dewormed", "Sterilized"])
    out["UnknownCare"] = sum((out[c] == 3).astype(int) for c in ["Vaccinated", "Dewormed", "Sterilized"])
    out["HasPhoto"] = (out["PhotoAmt"] > 0).astype(int)
    out["MixedBreed"] = (out["Breed2"] > 0).astype(int)
    out["FeePerPet"] = (out["Fee"] / out["Quantity"]).clip(0, 5000)
    out["DescExclaim"] = desc.str.count("!").clip(0, 20)
    letters = desc.str.count(r"[A-Za-z]").replace(0, np.nan)
    out["DescUpperRatio"] = (desc.str.count(r"[A-Z]") / letters).fillna(0).clip(0, 1)
    out["DescDigitRatio"] = (desc.str.count(r"\d") / desc.str.len().replace(0, np.nan)).fillna(0).clip(0, 1)
    out["DescTemplateHits"] = sum(desc_low.str.contains(re.escape(p), regex=False).astype(int)
                                   for p in TEMPLATE_PHRASES).clip(0, len(TEMPLATE_PHRASES))
    out["HasContactHint"] = desc.str.contains(CONTACT_RE).astype(int)

    if rescuer_counts and "RescuerID" in df.columns:
        out["RescuerListings"] = df["RescuerID"].map(rescuer_counts).fillna(0).astype(float)
    elif "RescuerListings" in df.columns:  # caller precomputed (e.g. app form)
        out["RescuerListings"] = pd.to_numeric(df["RescuerListings"], errors="coerce").fillna(0)
    else:
        out["RescuerListings"] = 0.0
    out["RescuerListings"] = out["RescuerListings"].clip(0, 1000)
    out["RescuerListingsLog"] = np.log1p(out["RescuerListings"])

    if desc_counts:
        out["DescDuplicateCount"] = desc.map(lambda t: desc_counts.get(desc_hash(t), 0)).astype(float)
    elif "DescDuplicateCount" in df.columns:
        out["DescDuplicateCount"] = pd.to_numeric(df["DescDuplicateCount"], errors="coerce").fillna(0)
    else:
        out["DescDuplicateCount"] = 0.0
    out["DescDuplicateCount"] = out["DescDuplicateCount"].clip(0, 1000)
    return out[FEATURES].astype(float)


def risk_components(df, rescuer_counts: dict | None = None,
                    desc_counts: dict | None = None) -> pd.DataFrame:
    """Per-signal points for Task B. Columns sum (clipped) to the 0-100 score.

    Every point is explainable to a human reviewer. High publishing
    frequency alone is weak evidence (legit shelters post a lot), so it
    contributes few points and only raises review priority.
    """
    f = make_features(df, rescuer_counts=rescuer_counts, desc_counts=desc_counts)
    c = pd.DataFrame(index=f.index)
    c["no_photo"] = (f["PhotoAmt"] == 0) * 20
    c["single_photo"] = (f["PhotoAmt"] == 1) * 5
    c["no_video"] = (f["VideoAmt"] == 0) * 3
    c["no_name"] = (f["HasName"] == 0) * 12
    c["desc_too_short"] = np.select(
        [f["DescWords"] < 10, f["DescWords"] < 30], [18, 8], default=0)
    c["desc_templated"] = ((f["DescTemplateHits"] >= 3) & (f["DescWords"] < 60)) * 7
    c["desc_duplicated"] = np.select(
        [f["DescDuplicateCount"] >= 10, f["DescDuplicateCount"] >= 3], [8, 4], default=0)
    c["unknown_care"] = f["UnknownCare"] * 5            # max 15
    c["large_quantity"] = np.select(
        [f["Quantity"] > 10, f["Quantity"] > 5], [10, 6], default=0)
    c["high_fee"] = np.select([f["Fee"] > 1000, f["Fee"] > 500], [10, 6], default=0)
    c["rescuer_high_frequency"] = np.select(
        [f["RescuerListings"] >= 50, f["RescuerListings"] >= 20,
         f["RescuerListings"] >= 10], [8, 5, 3], default=0)
    c["rescuer_new_or_unknown"] = (f["RescuerListings"] <= 1) * 4
    return c.astype(float)


def risk_rule_score(df, rescuer_counts: dict | None = None,
                    desc_counts: dict | None = None) -> pd.Series:
    """Task B review-priority score 0-100 (weak label, NOT fraud)."""
    return risk_components(df, rescuer_counts, desc_counts).sum(axis=1).clip(0, 100)


def risk_level(score: float) -> str:
    if score >= 50:
        return "high_review_priority"
    if score >= 30:
        return "review"
    if score >= 15:
        return "watch"
    return "low"
