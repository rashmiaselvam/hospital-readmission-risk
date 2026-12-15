# 🏥 Hospital Readmission Risk — 30-Day Prediction for Diabetic Patients

Predicting which diabetic inpatients will be readmitted within 30 days of discharge, so a care team with limited staff knows **who to call first**.

**[▶ Live demo](https://hospital-readmission-risk-analysis.streamlit.app/)** · Built with LightGBM, SHAP and Streamlit

---

## The problem

An unplanned readmission within 30 days usually means something went wrong after discharge — a missed medicine, an infection, no follow-up. In the US, Medicare penalises hospitals with high readmission rates; everywhere, readmissions cost money and beds.

A care team can't give every patient a follow-up call. So the model's real job isn't "predict the future" — it's to **rank patients at discharge by risk** so limited follow-up effort goes where it matters most.

## Headline result

> **Flagging just 30% of patients (High + Medium tier) catches half of all 30-day readmissions.**
> The model's top 10% reaches **25% of all readmissions — 2.5× better than random, 2× better than an approximate LACE score.**

## Data

[UCI Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296) — 101,766 inpatient encounters, 50 features (demographics, diagnoses, lab tests, medications, prior utilisation).

**Target:** readmitted within 30 days (`<30`) = 1, otherwise 0. Readmissions after 30 days (`>30`) count as 0 — a deliberate choice matching the standard 30-day metric.

## Approach

| Phase | What | Key decisions |
|---|---|---|
| 1. Explore | Shape, target balance, missingness | 11.2% readmitted → accuracy is useless as a metric |
| 2. Clean | Remove impossible cases, fix leakage | See *Leakage handling* below |
| 3. Features | ICD-9 grouping, utilisation, meds, LACE | Domain features built from clinical scoring systems |
| 4. Model | LACE baseline → Logistic Regression → LightGBM | Preprocessing inside sklearn Pipelines |
| 5. Explain | SHAP, calibration, risk tiers | Tiers set by team capacity, thresholds from training data |
| 6. Ship | Streamlit app | Risk %, tier, suggested action, top reasons |

### Leakage handling
- **Repeat patients:** 101,766 encounters but only 71,518 patients. Kept the **first encounter per patient** so no patient appears in both train and test.
- **Patients who can't be readmitted:** removed 2,423 encounters discharged as expired or to hospice — otherwise "very sick → not readmitted" teaches the model nonsense.
- **Preprocessing:** encoding and scaling fitted on training data only, via `Pipeline`.
- **Risk-tier thresholds:** derived from training-set scores, never test.

Final dataset: **69,987 patients**, 8.98% readmitted, 45 features.

### Feature engineering
- **ICD-9 → disease groups:** 700+ diagnosis codes collapsed into 9 clinical families (Circulatory, Respiratory, Diabetes, Neoplasms…), for all three diagnosis positions.
- **"Has condition anywhere" flags** across the top-3 diagnoses.
- **Utilisation:** total visits in the past year (inpatient + ER + outpatient).
- **Medications:** number of diabetes drugs used and number with dose changes.
- **Charlson comorbidity score**, approximated from the three recorded diagnoses.
- **LACE score** (Length of stay, Acuity, Comorbidities, ER visits) — the tool clinicians already use.

## Results

Test set: 13,998 patients.

| Model | ROC-AUC | PR-AUC | Recall @ top 10% | Precision @ top 10% | Lift @ top 10% |
|---|---|---|---|---|---|
| LACE (approx., baseline) | 0.550 | 0.102 | 12.3% | 11.0% | 1.23× |
| Logistic Regression | 0.648 | 0.171 | 23.4% | 21.0% | 2.34× |
| **LightGBM** | **0.657** | **0.185** | **24.9%** | **22.4%** | **2.49×** |

Most of the gain comes from using a multi-feature model at all; LightGBM adds a small, consistent improvement over Logistic Regression on every metric.

### Risk tiers (LightGBM)

| Tier | Threshold | % of patients | Readmit rate | % of all readmissions | Lift |
|---|---|---|---|---|---|
| **High** | ≥ 15.6% | 9.1% | **22.9%** | 23.2% | 2.55× |
| **Medium** | ≥ 9.9% | 20.9% | 11.6% | 27.1% | 1.30× |
| **Low** | < 9.9% | 70.0% | 6.4% | 49.6% | 0.71× |

Suggested use: **High** → nurse call within 48 h + medication review · **Medium** → SMS reminder + early clinic appointment · **Low** → standard discharge.

### Calibration

LightGBM's probabilities closely match reality (top decile: predicted 22.2%, actual 22.4%), so its risk percentages can be shown directly. Logistic Regression with `class_weight='balanced'` ranks well but inflates probabilities ~3× (says 73% when the truth is ~21%) — class weighting helps ranking but distorts probabilities.

![Calibration](calibration.png)

## What drives risk (SHAP)

![SHAP summary](shap_summary.png)

1. **Discharge destination** — by far the strongest signal. Going home lowers risk; discharge to rehab or a nursing facility raises it. Going home *with* a home-health nurse also lowers risk.
2. **Prior inpatient admissions** — the largest individual pushes (up to +1.8 log-odds). Readmission rate rises from 8.4% (0 prior) to 36.4% (5+ prior).
3. **Age, Charlson score, LACE** — older and sicker patients are at higher risk.

**Interpreting with care:** more medications, more lab tests and longer stays *lower* predicted risk once LACE and Charlson are in the model. These features overlap (LACE already contains length of stay), so the remaining signal likely reflects **thorough inpatient care and stabilisation** before discharge. SHAP describes how the model uses a feature given the others — it is **not** a causal effect.

### Example explanations
- **Highest-risk patient (76.8%):** 7 admissions in the past year, Charlson score 8, cancer as a secondary condition. Not readmitted — plausibly moved to palliative care or died after discharge, which this data can't see. In practice, such patients belong with palliative teams rather than readmission-prevention calls.
- **Lowest-risk patient (~0.9%):** age 30–40, planned orthopaedic procedure, 1-day stay, no chronic conditions, no prior admissions, discharged home.

## Other findings
- **Cancer is riskier as a background condition than as the reason for admission:** 12.9% readmission when it's the secondary diagnosis vs 9.1% when primary.
- **Diagnosis group alone is a weak signal** (7.3%–10.8% across groups) — *why* someone was admitted matters less than *how fragile* they are at discharge.
- **"Diabetes listed" appears protective** (8.6% vs 9.2%) — an artefact of only three diagnosis slots being recorded, not biology.

## Limitations
- **Half of readmissions still come from the Low tier.** Social factors (living alone, income, transport, medication affordability) drive readmission but aren't in the data — a known ceiling for these models.
- **LACE is approximate:** ER visits cover the past year (not 6 months) and Charlson uses only three diagnosis codes. Real LACE would likely score higher than 0.55.
- **Blind spots:** readmissions to other hospitals and deaths after discharge are invisible.
- **Old, US-only data (1999–2008):** would need local validation and recalibration before use in any other setting, including Indian hospitals.

## Run it

```bash
git clone https://github.com/rashmiaselvam/hospital-readmission-risk.git
cd hospital-readmission-risk
pip install -r requirements.txt
streamlit run app.py
```

## Repo structure
```
├── app.py                          # Streamlit demo
├── hospital_readmission_risk.ipynb # full analysis, phase by phase
├── requirements.txt
└── artifacts/
    ├── readmission_model.pkl       # sklearn Pipeline (encoder + LightGBM)
    ├── model_meta.json             # tier thresholds, feature list, defaults
    ├── model_comparison.csv
    ├── risk_tiers.csv
    ├── shap_summary.png
    └── calibration.png
```

---

⚠️ *Portfolio project — not a medical device and not for clinical decisions.*

**Author:** Rashmi Ananda Selvam · Biomedical engineer & ML practitioner · [GitHub](https://github.com/rashmiaselvam)
