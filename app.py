"""
Hospital Readmission Risk — Streamlit demo
Predicts 30-day readmission risk for a diabetic inpatient at discharge,
assigns a Low / Medium / High tier, and explains the top reasons with SHAP.

Portfolio project — NOT for clinical use.
"""

import json
import numpy as np
import pandas as pd
import joblib
import shap
import scipy.sparse as sp
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Readmission Risk", page_icon="🏥", layout="wide")
st.markdown("<style>.block-container{padding-top:2rem;padding-bottom:1rem;max-width:1200px}</style>",
            unsafe_allow_html=True)

ART = "."


# ---------------------------------------------------------------- loading
@st.cache_resource
def load():
    pipe = joblib.load(f"{ART}/readmission_model.pkl")
    with open(f"{ART}/model_meta.json") as f:
        meta = json.load(f)
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    return pipe, meta, explainer


pipe, meta, explainer = load()
CATS = meta["categories"]
DEFAULTS = meta["defaults"]
CAT_COLS = meta["cat_cols"]
NUM_COLS = meta["num_cols"]


# ---------------------------------------------------------------- lookups
DISCHARGE = {
    "1": "Home",
    "6": "Home with home-health nurse",
    "3": "Skilled nursing facility",
    "22": "Rehab facility",
    "2": "Another short-term hospital",
    "5": "Another inpatient care institution",
    "4": "Intermediate care facility",
}
ADMIT_TYPE = {"1": "Emergency", "2": "Urgent", "3": "Elective"}
ADMIT_SOURCE = {
    "7": "Emergency room",
    "1": "Physician referral",
    "2": "Clinic referral",
    "4": "Transfer from another hospital",
}
CHARLSON = {
    "Heart attack (MI)": 1, "Heart failure": 1, "Peripheral vascular disease": 1,
    "Stroke": 1, "Dementia": 1, "COPD / chronic lung disease": 1,
    "Rheumatic disease": 1, "Peptic ulcer": 1, "Mild liver disease": 1,
    "Diabetes (uncomplicated)": 1, "Diabetes with complications": 2,
    "Hemiplegia": 2, "Kidney disease": 2, "Cancer": 2,
    "Severe liver disease": 3, "Metastatic cancer": 6, "HIV/AIDS": 6,
}
FRIENDLY = {
    "discharge_disposition_id": "Discharge destination",
    "number_inpatient": "Admissions in past year",
    "number_emergency": "ER visits in past year",
    "number_outpatient": "Outpatient visits in past year",
    "total_visits": "Total hospital visits in past year",
    "age": "Age",
    "charlson": "Comorbidity score (Charlson)",
    "LACE": "LACE score",
    "num_lab_procedures": "Lab tests during stay",
    "num_medications": "Medications during stay",
    "time_in_hospital": "Length of stay (days)",
    "number_diagnoses": "Number of diagnoses",
    "num_meds_used": "Diabetes drugs used",
    "num_med_changes": "Diabetes drug dose changes",
    "discharged_home": "Discharged home",
    "admission_type_id": "Admission type",
    "admission_source_id": "Admission source",
    "medical_specialty": "Treating specialty",
    "diag_1_grp": "Primary diagnosis",
    "diag_2_grp": "Secondary diagnosis",
    "diag_3_grp": "Third diagnosis",
    "insulin": "Insulin",
    "metformin": "Metformin",
    "A1Cresult": "HbA1c result",
    "max_glu_serum": "Glucose serum test",
    "num_procedures": "Procedures during stay",
    "change": "Any diabetes drug changed",
    "diabetesMed": "On diabetes medication",
    "race": "Race",
    "gender": "Gender",
    "num_diag_recorded": "Diagnoses recorded (of 3)",
}
FRIENDLY.update({f"has_{g}": f"Has {g} condition" for g in
                 ["circulatory", "respiratory", "diabetes", "digestive",
                  "genitourinary", "neoplasms", "musculoskeletal", "injury"]})


def available(mapping, col):
    """Keep only options the model actually saw in training."""
    return {k: v for k, v in mapping.items() if k in CATS.get(col, [])}


def L_pts(d):
    if d < 1:
        return 0
    if d <= 3:
        return d
    if d <= 6:
        return 4
    if d <= 13:
        return 5
    return 7


# ---------------------------------------------------------------- inputs
st.title("🏥 30-Day Hospital Readmission Risk")
st.caption("Diabetic inpatients · LightGBM + SHAP · trained on the UCI Diabetes 130-US Hospitals dataset")

st.sidebar.header("Patient at discharge")

with st.sidebar.expander("👤 Patient", expanded=True):
    age = st.select_slider("Age band", options=list(range(5, 100, 10)), value=65,
                           format_func=lambda a: f"{a-5}–{a+5}")
    gender = st.selectbox("Gender", [g for g in ["Female", "Male"] if g in CATS["gender"]])

with st.sidebar.expander("🏨 This admission", expanded=True):
    adm_type_opts = available(ADMIT_TYPE, "admission_type_id")
    adm_type = st.selectbox("Admission type", list(adm_type_opts), format_func=adm_type_opts.get)
    adm_src_opts = available(ADMIT_SOURCE, "admission_source_id")
    adm_src = st.selectbox("Admission source", list(adm_src_opts), format_func=adm_src_opts.get)
    time_in_hospital = st.slider("Length of stay (days)", 1, 14, 4)
    num_lab = st.slider("Lab tests", 1, 120, 44)
    num_proc = st.slider("Procedures", 0, 6, 1)
    num_meds = st.slider("Medications given", 1, 80, 15)
    disc_opts = available(DISCHARGE, "discharge_disposition_id")
    discharge = st.selectbox("Discharge destination", list(disc_opts), format_func=disc_opts.get)

with st.sidebar.expander("🩺 Diagnoses", expanded=True):
    grp_opts = [g for g in CATS["diag_1_grp"] if g != "Missing"]
    d1 = st.selectbox("Primary diagnosis", grp_opts,
                      index=grp_opts.index("Circulatory") if "Circulatory" in grp_opts else 0)
    d2 = st.selectbox("Secondary diagnosis", ["None"] + grp_opts,
                      index=1 + grp_opts.index("Diabetes") if "Diabetes" in grp_opts else 0)
    d3 = st.selectbox("Third diagnosis", ["None"] + grp_opts, index=0)
    n_diag = st.slider("Total diagnoses recorded", 1, 16, 8)
    conditions = st.multiselect("Chronic conditions (for comorbidity score)", list(CHARLSON),
                                default=["Diabetes (uncomplicated)"])
    spec = st.selectbox("Treating specialty", CATS["medical_specialty"],
                        index=CATS["medical_specialty"].index("Unknown")
                        if "Unknown" in CATS["medical_specialty"] else 0)

with st.sidebar.expander("📅 Past year", expanded=True):
    n_inp = st.number_input("Inpatient admissions", 0, 25, 0)
    n_er = st.number_input("ER visits", 0, 50, 0)
    n_out = st.number_input("Outpatient visits", 0, 50, 0)

with st.sidebar.expander("💊 Diabetes care", expanded=False):
    med_opts = ["No", "Steady", "Up", "Down"]
    insulin = st.selectbox("Insulin", med_opts, index=1)
    metformin = st.selectbox("Metformin", med_opts, index=0)
    a1c = st.selectbox("HbA1c result", CATS["A1Cresult"],
                       index=CATS["A1Cresult"].index("None") if "None" in CATS["A1Cresult"] else 0)
    glu = st.selectbox("Glucose serum test", CATS["max_glu_serum"],
                       index=CATS["max_glu_serum"].index("None") if "None" in CATS["max_glu_serum"] else 0)


# ---------------------------------------------------------------- build row
row = dict(DEFAULTS)
row.update({
    "age": age, "gender": gender,
    "admission_type_id": adm_type, "admission_source_id": adm_src,
    "discharge_disposition_id": discharge,
    "time_in_hospital": time_in_hospital, "num_lab_procedures": num_lab,
    "num_procedures": num_proc, "num_medications": num_meds,
    "number_inpatient": n_inp, "number_emergency": n_er, "number_outpatient": n_out,
    "number_diagnoses": n_diag, "medical_specialty": spec,
    "diag_1_grp": d1,
    "diag_2_grp": "Missing" if d2 == "None" else d2,
    "diag_3_grp": "Missing" if d3 == "None" else d3,
    "A1Cresult": a1c, "max_glu_serum": glu,
})
for med, val in [("insulin", insulin), ("metformin", metformin)]:
    if med in row:
        row[med] = val

# engineered features — same logic as the notebook
med_cols = [c for c in ["metformin", "repaglinide", "glimepiride", "glipizide", "glyburide",
                        "pioglitazone", "rosiglitazone", "insulin"] if c in row]
row["total_visits"] = n_inp + n_er + n_out
row["num_meds_used"] = sum(row[c] != "No" for c in med_cols)
row["num_med_changes"] = sum(row[c] in ("Up", "Down") for c in med_cols)
if "change" in row:
    row["change"] = "Ch" if row["num_med_changes"] > 0 else "No"
if "diabetesMed" in row:
    row["diabetesMed"] = "Yes" if row["num_meds_used"] > 0 else "No"
row["discharged_home"] = int(discharge == "1")

charlson = sum(CHARLSON[c] for c in conditions)
row["charlson"] = charlson
row["LACE"] = (L_pts(time_in_hospital) + (3 if adm_type == "1" else 0)
               + (charlson if charlson <= 3 else 5) + min(n_er, 4))

grps = [row["diag_1_grp"], row["diag_2_grp"], row["diag_3_grp"]]
for g in ["Circulatory", "Respiratory", "Diabetes", "Digestive", "Genitourinary",
          "Neoplasms", "Musculoskeletal", "Injury"]:
    row["has_" + g.lower()] = int(g in grps)
row["num_diag_recorded"] = sum(g != "Missing" for g in grps)

X = pd.DataFrame([row])[meta["feature_order"]]
for c in NUM_COLS:
    X[c] = pd.to_numeric(X[c])
for c in CAT_COLS:
    X[c] = X[c].astype(str)


# ---------------------------------------------------------------- predict
risk = float(pipe.predict_proba(X)[0, 1])
if risk >= meta["t_high"]:
    tier, colour, action = "HIGH", "#d62728", "Nurse follow-up call within 48 h + medication review"
elif risk >= meta["t_med"]:
    tier, colour, action = "MEDIUM", "#ff7f0e", "SMS reminder + early clinic appointment"
else:
    tier, colour, action = "LOW", "#2ca02c", "Standard discharge"

with st.container(border=True):
    c1, c2, c3 = st.columns([1, 0.8, 1.6])
    c1.metric("30-day readmission risk", f"{risk*100:.1f}%",
              f"{(risk - meta['base_rate'])*100:+.1f} pts vs average", delta_color="inverse")
    c2.markdown(f"<div style='font-size:0.875rem'>Risk tier</div>"
                f"<div style='font-size:2.2rem;font-weight:700;color:{colour};line-height:1.3'>{tier}</div>",
                unsafe_allow_html=True)
    c3.markdown(f"<div style='font-size:0.875rem'>Suggested action</div>"
                f"<div style='font-size:1.1rem;font-weight:600;padding-top:8px'>{action}</div>",
                unsafe_allow_html=True)
    st.caption(f"Average patient: {meta['base_rate']*100:.1f}% · "
               f"Medium ≥ {meta['t_med']*100:.1f}% · High ≥ {meta['t_high']*100:.1f}% · "
               f"LACE (computed): {row['LACE']}")


# ---------------------------------------------------------------- explain
prep = pipe.named_steps["prep"]
Xt = prep.transform(X)
if sp.issparse(Xt):
    Xt = Xt.toarray()
sv = explainer.shap_values(Xt)
if isinstance(sv, list):
    sv = sv[1]
sv = np.asarray(sv).reshape(-1)

names = [n.replace("cat__", "").replace("num__", "") for n in prep.get_feature_names_out()]


def original_col(n):
    if n in NUM_COLS:
        return n
    matches = [c for c in CAT_COLS if n.startswith(c + "_")]
    return max(matches, key=len) if matches else n


# fold one-hot columns back into their original feature
contrib = pd.Series(sv, index=[original_col(n) for n in names]).groupby(level=0).sum()
top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)


def show_value(col):
    v = row.get(col)
    if col == "discharge_disposition_id":
        return DISCHARGE.get(str(v), v)
    if col == "admission_type_id":
        return ADMIT_TYPE.get(str(v), v)
    if col == "admission_source_id":
        return ADMIT_SOURCE.get(str(v), v)
    if col == "age":
        return f"{int(v)-5}–{int(v)+5}"
    if col == "discharged_home":
        return "Yes" if v else "No"
    return v


st.subheader("Why this score?")
left, right = st.columns([1, 1.4], gap="large")

with left:
    lines = []
    for col, val in top.items():
        icon = "🔺" if val > 0 else "🔻"
        lines.append(f"{icon} **{FRIENDLY.get(col, col.capitalize())}**: {show_value(col)}")
    st.markdown("  \n".join(lines))
    st.caption("🔺 raises risk · 🔻 lowers risk")

with right:
    t = top[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.barh([FRIENDLY.get(c, c) for c in t.index], t.values,
            color=["#d62728" if v > 0 else "#1f77b4" for v in t.values], height=0.6)
    ax.axvline(0, color="grey", lw=0.8)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=11)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xticks([])
    ax.set_xlabel("←  lowers risk   ·   raises risk  →", fontsize=10)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with st.expander("How to read this"):
    st.write("Each bar shows how much one feature pushed this patient's risk up (red) or down (blue), "
             "compared with an average patient. These are SHAP values: they show how the model uses each "
             "feature given all the others, not a causal effect. For example, a long stay can *lower* risk "
             "once LACE and comorbidities are accounted for, likely reflecting thorough inpatient care.")

st.divider()
st.caption("⚠️ Portfolio demo only — not a medical device and not for clinical decisions. "
           "Trained on US hospital data from 1999–2008; would need local validation before any real use.")
