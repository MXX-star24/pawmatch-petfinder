"""PawMatch & Micro-Pledge — Stage 2 Streamlit app.

Real inference only: PawMatchPredictor + models/pawmatch_bundle.joblib.
No hard-coded prediction scores. If the model cannot load, the UI says so
instead of inventing numbers.

Honesty: probability = FastAdopt proxy (AdoptionSpeed<=2), not measured
donations. Review score = weak-label review priority, NOT a fraud verdict.
Run: streamlit run app.py
"""
from __future__ import annotations

import math
import os
import sys
import traceback

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

st.set_page_config(page_title="PawMatch & Micro-Pledge", page_icon="🐾",
                   layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
.block-container{padding-top:1.2rem;max-width:1280px}
.hero{background:linear-gradient(135deg,#0f766e,#115e59);color:#fff;
 border-radius:20px;padding:26px 30px;margin-bottom:18px;
 box-shadow:0 10px 30px rgba(15,118,110,.25)}
.hero h1{margin:0;font-size:2rem}.hero p{margin:.4rem 0 0;opacity:.92}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:18px;
 padding:20px 22px;margin-bottom:16px;box-shadow:0 4px 18px rgba(0,0,0,.05)}
.card h3{margin-top:0;color:#134e4a}
.metric{font-size:2.1rem;font-weight:800;color:#0f766e;line-height:1.1}
.label{color:#64748b;font-size:.85rem;text-transform:uppercase;letter-spacing:.06em}
.pack{border:2px solid #99f6e4;border-radius:16px;padding:16px;text-align:center;background:#f0fdfa}
.pack .amt{font-size:1.7rem;font-weight:800;color:#115e59}
.floor{border-color:#f59e0b;background:#fffbeb}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;background:#ccfbf1;
 color:#115e59;font-size:.8rem;font-weight:700}
.warn{background:#fffbeb;border:1px solid #fde68a;border-radius:14px;padding:14px 16px}
.small{color:#64748b;font-size:.88rem}
@media (prefers-color-scheme:dark){
 .card{background:#1e293b;border-color:#334155}.card h3{color:#5eead4}
 .pack{background:#042f2e}.floor{background:#451a03}.warn{background:#451a03}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

PRESETS = {
    "🐶 Milo — playful puppy": dict(
        Name="Milo", Type=1, Age=3, Breed1=307, Breed2=0, Gender=1, Color1=1,
        Color2=0, Color3=0, MaturitySize=2, FurLength=1, Vaccinated=1,
        Dewormed=1, Sterilized=2, Health=1, Quantity=1, Fee=0, State=41326,
        PhotoAmt=4, VideoAmt=1, RescuerListings=12, Goal=150,
        Description="Playful rescued puppy, vaccinated and dewormed, loves "
                    "people, toilet-training well and ready for a loving home."),
    "🐱 Luna — senior cat": dict(
        Name="Luna", Type=2, Age=132, Breed1=266, Breed2=0, Gender=2, Color1=7,
        Color2=0, Color3=0, MaturitySize=2, FurLength=2, Vaccinated=1,
        Dewormed=1, Sterilized=1, Health=2, Quantity=1, Fee=50, State=41326,
        PhotoAmt=3, VideoAmt=0, RescuerListings=30, Goal=200,
        Description="Gentle senior cat rescued from the street. Calm, "
                    "affectionate, litter trained, needs a quiet retirement "
                    "home and regular vet check-ups."),
    "🩹 Rocky — injured dog, needs care": dict(
        Name="Rocky", Type=1, Age=36, Breed1=307, Breed2=0, Gender=1, Color1=2,
        Color2=1, Color3=0, MaturitySize=3, FurLength=1, Vaccinated=3,
        Dewormed=3, Sterilized=2, Health=3, Quantity=1, Fee=0, State=41326,
        PhotoAmt=2, VideoAmt=0, RescuerListings=2, Goal=300,
        Description="Found injured by the roadside. Under treatment, brave "
                    "and friendly despite the pain. Medical support urgently "
                    "needed before rehoming."),
    "⚠️ Sparse listing (review demo)": dict(
        Name="", Type=2, Age=2, Breed1=266, Breed2=0, Gender=3, Color1=1,
        Color2=0, Color3=0, MaturitySize=1, FurLength=1, Vaccinated=3,
        Dewormed=3, Sterilized=3, Health=0, Quantity=8, Fee=800, State=41326,
        PhotoAmt=0, VideoAmt=0, RescuerListings=80, Goal=500,
        Description="kittens for adoption please call"),
}
DEFAULTS = dict(PRESETS["🐶 Milo — playful puppy"])


@st.cache_resource(show_spinner="Loading PawMatch model…")
def load_predictor():
    from pawmatch_inference import PawMatchPredictor
    for rel in (("models", "pawmatch_bundle.joblib"),
                ("pawmatch_bundle.joblib",)):
        path = os.path.join(HERE, *rel)
        if os.path.exists(path):
            return PawMatchPredictor.load(path)
    return PawMatchPredictor.load(
        os.path.join(HERE, "models", "pawmatch_bundle.joblib"))


def safe_float(x, default=0.0):
    try:
        v = float(x)
        return default if (math.isnan(v) or math.isinf(v)) else v
    except Exception:
        return default


def clamp(x, lo, hi):
    return max(lo, min(hi, safe_float(x, lo)))


def init_state():
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(f"f_{k}", v)
    st.session_state.setdefault("pledged", 0.0)
    st.session_state.setdefault("claimed", [])


def apply_preset(name):
    try:
        for k, v in PRESETS[name].items():
            st.session_state[f"f_{k}"] = v
        st.session_state["pledged"] = 0.0
        st.session_state["claimed"] = []
    except Exception:
        st.warning("Could not apply that preset — form unchanged.")


def select(label, options, key):
    """options: {label: code}; session stores code."""
    labels = list(options)
    cur = st.session_state.get(key, options[labels[0]])
    idx = next((i for i, l in enumerate(labels) if options[l] == cur), 0)
    chosen = st.selectbox(label, labels, index=idx, key=f"sel_{key}")
    st.session_state[key] = options[chosen]
    return options[chosen]


CARE = {"Yes": 1, "No": 2, "Not sure": 3}
init_state()

st.markdown(
    '<div class="hero"><h1>🐾 PawMatch &amp; Micro-Pledge</h1>'
    "<p>Smart micro-pledge splitting + review-priority engine for shelters "
    "and rescuers. Real LightGBM inference — no fake scores.</p></div>",
    unsafe_allow_html=True)

# ---------------- Sidebar form ----------------
with st.sidebar:
    st.header("🐾 Pet & rescue profile")
    preset = st.selectbox("Quick demo preset", list(PRESETS))
    if st.button("▶ Load preset", use_container_width=True):
        apply_preset(preset)
        st.rerun()
    st.divider()
    try:
        st.text_input("Pet name", key="f_Name", max_chars=50)
        select("Species", {"Dog": 1, "Cat": 2}, "f_Type")
        st.number_input("Age (months)", 0, 360, key="f_Age", step=1)
        select("Gender", {"Male": 1, "Female": 2, "Mixed group": 3}, "f_Gender")
        st.number_input("Breed code (PetFinder Breed1)", 0, 400, key="f_Breed1", step=1)
        st.number_input("Second breed code (0 = pure)", 0, 400, key="f_Breed2", step=1)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("Color 1", 0, 10, key="f_Color1", step=1)
        with c2:
            st.number_input("Color 2", 0, 10, key="f_Color2", step=1)
        with c3:
            st.number_input("Color 3", 0, 10, key="f_Color3", step=1)
        select("Maturity size", {"Not specified": 0, "Small": 1, "Medium": 2,
                                 "Large": 3, "Extra large": 4}, "f_MaturitySize")
        select("Fur length", {"Not specified": 0, "Short": 1, "Medium": 2,
                              "Long": 3}, "f_FurLength")
        select("Vaccinated", CARE, "f_Vaccinated")
        select("Dewormed", CARE, "f_Dewormed")
        select("Sterilized", CARE, "f_Sterilized")
        select("Health", {"Not specified": 0, "Healthy": 1, "Minor injury": 2,
                          "Serious injury": 3}, "f_Health")
        st.number_input("Quantity (pets in listing)", 1, 50, key="f_Quantity", step=1)
        st.number_input("Adoption fee (RM)", 0, 5000, key="f_Fee", step=10)
        st.number_input("State code", 0, 99999, key="f_State", step=1)
        st.number_input("Photos in listing", 0, 30, key="f_PhotoAmt", step=1)
        st.number_input("Videos in listing", 0, 10, key="f_VideoAmt", step=1)
        uploads = st.file_uploader("Upload pet photos (demo)",
                                   type=["jpg", "jpeg", "png", "webp"],
                                   accept_multiple_files=True)
        st.number_input("Rescuer listings so far (history / frequency)",
                        0, 1000, key="f_RescuerListings", step=1)
        st.text_area("Rescue description", key="f_Description", height=120,
                     max_chars=5000)
        st.number_input("Fundraising goal ($)", 10, 100000, key="f_Goal", step=10)
    except Exception:
        st.error("Form error — please adjust the inputs and try again.")

# ---------------- Build row + real inference ----------------
try:
    n_uploads = len(uploads) if uploads else 0
except Exception:
    n_uploads, uploads = 0, []
row = {
    "Name": str(st.session_state.get("f_Name", "") or "")[:50],
    "Type": int(clamp(st.session_state.get("f_Type", 1), 1, 2)),
    "Age": clamp(st.session_state.get("f_Age", 0), 0, 360),
    "Breed1": clamp(st.session_state.get("f_Breed1", 0), 0, 400),
    "Breed2": clamp(st.session_state.get("f_Breed2", 0), 0, 400),
    "Gender": clamp(st.session_state.get("f_Gender", 1), 1, 3),
    "Color1": clamp(st.session_state.get("f_Color1", 0), 0, 10),
    "Color2": clamp(st.session_state.get("f_Color2", 0), 0, 10),
    "Color3": clamp(st.session_state.get("f_Color3", 0), 0, 10),
    "MaturitySize": clamp(st.session_state.get("f_MaturitySize", 0), 0, 4),
    "FurLength": clamp(st.session_state.get("f_FurLength", 0), 0, 3),
    "Vaccinated": clamp(st.session_state.get("f_Vaccinated", 3), 1, 3),
    "Dewormed": clamp(st.session_state.get("f_Dewormed", 3), 1, 3),
    "Sterilized": clamp(st.session_state.get("f_Sterilized", 3), 1, 3),
    "Health": clamp(st.session_state.get("f_Health", 0), 0, 3),
    "Quantity": clamp(st.session_state.get("f_Quantity", 1), 1, 50),
    "Fee": clamp(st.session_state.get("f_Fee", 0), 0, 5000),
    "State": clamp(st.session_state.get("f_State", 0), 0, 99999),
    "PhotoAmt": clamp(max(safe_float(st.session_state.get("f_PhotoAmt", 0)),
                          n_uploads), 0, 30),
    "VideoAmt": clamp(st.session_state.get("f_VideoAmt", 0), 0, 10),
    "RescuerListings": clamp(st.session_state.get("f_RescuerListings", 0), 0, 1000),
    "Description": str(st.session_state.get("f_Description", "") or "")[:5000],
}
goal = clamp(st.session_state.get("f_Goal", 150), 10, 100000)
pet = row["Name"].strip() or "This pet"

result, model_error = None, None
try:
    result = load_predictor().predict(row)
except Exception:
    model_error = traceback.format_exc(limit=3)

if uploads:
    try:
        cols = st.columns(min(len(uploads), 4))
        for i, up in enumerate(uploads[:4]):
            with cols[i]:
                st.image(up, caption=getattr(up, "name", "photo"),
                         use_container_width=True)
    except Exception:
        st.info("Photos uploaded (preview unavailable).")

# ---------------- Prediction cards ----------------
if result is None:
    st.markdown('<div class="card"><h3>⚠️ Model unavailable</h3>'
                "<p>The PawMatch model could not be loaded, so no prediction "
                "is shown — we never display invented scores. Check that "
                "<code>models/pawmatch_bundle.joblib</code> exists and "
                "requirements are installed.</p></div>",
                unsafe_allow_html=True)
    with st.expander("Technical detail"):
        st.code(model_error or "unknown error")
    prob, cycle, risk, level, reasons = None, None, None, "—", []
else:
    prob = clamp(result.get("fast_adopt_probability", 0), 0.001, 0.999)
    cycle = result.get("expected_cycle_bucket")
    risk = clamp(result.get("review_priority_score", 0), 0, 100)
    level = str(result.get("review_level", "low")).replace("_", " ")
    reasons = result.get("risk_reasons", []) or []
    difficulty = clamp(result.get("fundraising_difficulty", (1 - prob) * 100), 0, 100)
    cycle_txt = ("—" if cycle is None else
                 f"{safe_float(cycle):.2f} / 4")
    cycle_label = {0: "same day", 1: "1–7 days", 2: "8–30 days",
                   3: "31–90 days", 4: "90+ days"}.get(
                       int(round(safe_float(cycle, 4))), "—") if cycle is not None else "—"
    a, b, c = st.columns(3)
    with a:
        st.markdown(f'<div class="card"><div class="label">Fundraising activity '
                    f'probability (FastAdopt proxy)</div>'
                    f'<div class="metric">{prob:.0%}</div>'
                    f'<span class="badge">difficulty {difficulty:.0f}/100</span>'
                    f'<p class="small">LightGBM grouped-CV AUC 0.6815. '
                    f'Proxy for fast adoption (≤30 days), not measured '
                    f'donations.</p></div>', unsafe_allow_html=True)
        st.progress(prob)
    with b:
        st.markdown(f'<div class="card"><div class="label">Expected cycle '
                    f'bucket (0–4)</div><div class="metric">{cycle_txt}</div>'
                    f'<span class="badge">{cycle_label}</span>'
                    f'<p class="small">AdoptionSpeed regression, MAE ≈0.91 '
                    f'buckets vs 1.04 mean baseline.</p></div>',
                    unsafe_allow_html=True)
    with c:
        st.markdown(f'<div class="card"><div class="label">Review-priority '
                    f'score (weak label)</div>'
                    f'<div class="metric">{risk:.0f}/100</div>'
                    f'<span class="badge">{level}</span>'
                    f'<p class="small">Triage priority for human review — '
                    f'<b>not a fraud verdict</b>.</p></div>',
                    unsafe_allow_html=True)
        st.progress(risk / 100)
    if reasons:
        st.markdown('<div class="card"><h3>Why this review score?</h3>' +
                    "".join(f"<p>• <b>{r.get('signal','signal').replace('_',' ')}</b>"
                            f" — +{safe_float(r.get('points')):.0f} pts</p>"
                            for r in reasons[:8]) + "</div>",
                    unsafe_allow_html=True)
    st.markdown('<div class="warn">⚠️ <b>Honesty note:</b> source data has no '
                "real fundraising or fraud labels. Probability is a FastAdopt "
                "proxy; the review score is weak-label triage priority and "
                "must never be read as fraud probability.</div>",
                unsafe_allow_html=True)

# ---------------- Micro-pledge packs ----------------
st.markdown(f"## 💚 Micro-Pledge Packs for {pet}")
st.caption("Simulated claiming for demo — no real money moves. "
           "Harder-to-fund pets keep a guaranteed $5 floor pack so seniors "
           "and injured animals are never left with nothing.")
try:
    difficulty = 100 - (prob * 100 if prob is not None else 50)
    # Recommended split of the goal; floor pack always present.
    packs = [
        ("🍚 Food Pack", 5, "One week of food — the guaranteed floor pack.", True),
        ("💊 Deworming Pack", 15, "Deworming + basic parasite prevention.", False),
        ("🏥 Medical Pack", 30, "Vet visit, vaccination or treatment share.", False),
    ]
    # Suggested counts scale with goal and difficulty (more small packs
    # when funding looks hard, so the ask stays bite-sized).
    small_share = 0.25 + 0.45 * (difficulty / 100)
    counts = [max(1, round(goal * small_share / 5)),
              max(1, round(goal * 0.35 / 15)),
              max(1, round(goal * (1 - small_share - 0.35) / 30))]
    cols = st.columns(3)
    for i, ((title, amt, desc, is_floor), n) in enumerate(zip(packs, counts)):
        with cols[i]:
            st.markdown(
                f'<div class="pack{" floor" if is_floor else ""}">'
                f"<h3>{title}</h3><div class='amt'>${amt}</div>"
                f"<p>{desc}</p><p class='small'>Suggested × {n} "
                f"(≈${amt * n}){' · floor guaranteed' if is_floor else ''}"
                f"</p></div>", unsafe_allow_html=True)
            if st.button(f"Claim ${amt} pack (simulate)", key=f"claim_{i}",
                         use_container_width=True):
                st.session_state["pledged"] = safe_float(
                    st.session_state.get("pledged")) + amt
                st.session_state["claimed"] = list(
                    st.session_state.get("claimed", [])) + [title]
                st.rerun()
except Exception:
    st.error("Pledge packs could not be generated for these inputs.")

# ---------------- Brand 1:1 match progress ----------------
try:
    pledged = clamp(st.session_state.get("pledged", 0), 0, goal)
    matched = min(pledged, goal / 2)          # brand matches 1:1, capped
    total = min(pledged + matched, goal)
    st.markdown('<div class="card"><h3>🤝 Brand 1:1 match</h3>'
                f"<p>Donors pledged <b>${pledged:,.0f}</b> · brand match "
                f"<b>${matched:,.0f}</b> · total <b>${total:,.0f}</b> of "
                f"<b>${goal:,.0f}</b> goal ({total / goal:.1%})</p></div>",
                unsafe_allow_html=True)
    st.progress(total / goal if goal else 0)
    claimed = st.session_state.get("claimed", [])
    if claimed:
        st.success("Claimed (simulated): " + ", ".join(claimed))
    if st.button("↺ Reset simulated pledges"):
        st.session_state["pledged"] = 0.0
        st.session_state["claimed"] = []
        st.rerun()
    st.caption("Money flow in production: donors pay the shelter/rescuer's own "
               "payment link directly — PawMatch never holds funds. Brand "
               "match is capped at 50% of goal and paid against verified "
               "pledges, which limits abuse.")
except Exception:
    st.error("Match progress unavailable for these inputs.")

st.divider()
st.caption("PawMatch & Micro-Pledge · PetFinder.my AI Fur Good · "
           "Model: LightGBM (grouped CV AUC 0.6815) + explainable "
           "review-priority score · Simulated pledges only.")
