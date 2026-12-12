# Feature Reference — NHAMCS Pure Experiments

All features used in this experiment folder. Null rates are from `aligned_nhamcs.csv` (10,207 rows).

---

## Vital Signs (7)

| Feature | Type | Null % | Range | Notes |
|---------|------|--------|-------|-------|
| `heart_rate` | float | 2.0% | 3–217 bpm | |
| `respiratory_rate` | float | 2.6% | 1–60 br/min | |
| `spo2` | float | 2.1% | 0–100 % | Pulse oximetry |
| `temperature_c` | float | 2.9% | 32.9–40.6 °C | Converted from NHAMCS Fahrenheit (stored as 10×) |
| `systolic_bp` | float | 8.1% | 43–289 mmHg | |
| `diastolic_bp` | float | 8.3% | 22–190 mmHg | |
| `pain_score` | float | 29.2% | 0–10 | Highest null rate — not always recorded |

---

## Derived Vitals (3)

| Feature | Type | Null % | Range | Formula |
|---------|------|--------|-------|---------|
| `shock_index` | float | 9.2% | 0.0–3.0 | HR / SBP |
| `pulse_pressure` | float | 8.3% | 0–156 mmHg | SBP − DBP |
| `mean_arterial_pressure` | float | 8.3% | 31–210 mmHg | DBP + PP/3 |

---

## Missing-Data Flags (3)

| Feature | Type | Null % | Values | Notes |
|---------|------|--------|--------|-------|
| `bp_missing` | int | 0% | 0 / 1 | 1 if BP not recorded at triage |
| `respiratory_rate_missing` | int | 0% | 0 / 1 | 1 if RR not recorded |
| `temperature_missing` | int | 0% | 0 / 1 | 1 if temp not recorded |

---

## Demographics (2)

| Feature | Type | Null % | Values |
|---------|------|--------|--------|
| `age` | float | 0% | 0–94 years |
| `sex` | str | 0% | M, F — NHAMCS has no Other category |

---

## Age Group (1)

| Feature | Type | Null % | Values |
|---------|------|--------|--------|
| `age_group` | str | 0% | infant, toddler, child, adolescent, young_adult, adult, middle_aged, older_adult, elderly |

Binned from `age`. Redundant with `age` for tree models but useful for linear models.

---

## Arrival & Timing (6)

| Feature | Type | Null % | Values / Range | Notes |
|---------|------|--------|----------------|-------|
| `arrival_hour` | float | 0.8% | 0–23 | |
| `arrival_day` | int | 0% | 1–7 | Day of week |
| `arrival_month` | int | 0% | 1–12 | |
| `arrival_season` | str | 0% | winter, spring, summer, fall | Derived from month |
| `shift` | str | 0.8% | day (7–15), evening (15–23), night | Derived from hour |
| `arrival_mode` | str | 1.6% | walk-in, ambulance, transfer | Coarser than competition (no helicopter/police/family) |

---

## Insurance (1)

| Feature | Type | Null % | Values | Notes |
|---------|------|--------|--------|-------|
| `insurance_type` | str | 7.5% | private, public, none, unknown | NHAMCS has no military category |

---

## Comorbidities (15)

All binary 0/1, 0% null.

| Feature | Condition |
|---------|-----------|
| `hx_hypertension` | Hypertension |
| `hx_diabetes_type1` | Type 1 diabetes |
| `hx_diabetes_type2` | Type 2 diabetes |
| `hx_asthma` | Asthma |
| `hx_copd` | COPD |
| `hx_heart_failure` | Congestive heart failure |
| `hx_coronary_artery_disease` | CAD |
| `hx_ckd` | Chronic kidney disease |
| `hx_obesity` | Obesity |
| `hx_depression` | Depression |
| `hx_dementia` | Alzheimer's / dementia |
| `hx_malignancy` | Cancer / malignancy |
| `hx_stroke_prior` | Prior stroke / cerebrovascular disease |
| `hx_hiv` | HIV |
| `hx_substance_use_disorder` | Substance use disorder (incl. alcohol abuse) |

---

## Other (1)

| Feature | Type | Null % | Range | Notes |
|---------|------|--------|-------|-------|
| `num_comorbidities` | float | 1.1% | 0–13 | Total chronic condition count from NHAMCS `TOTCHRON` |

---

## Target

| Feature | Values | Distribution (NHAMCS) |
|---------|--------|----------------------|
| `triage_acuity` | 1–5 | 1=1.4%, 2=15.6%, 3=52.3%, 4=27.7%, 5=3.0% |

1 = Immediate, 2 = Emergent, 3 = Urgent, 4 = Semi-urgent, 5 = Non-urgent.
**Heavily imbalanced** — class 3 dominates, classes 1 and 5 are rare.

---