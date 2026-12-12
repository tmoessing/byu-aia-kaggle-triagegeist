# Shared Features: Competition ↔ NHAMCS

Features present and populated (<50% null) in both `clean_train.csv` and `aligned_nhamcs.csv`.
These are the features used in the shared-features OOD generalization test.

---

## Demographics (4)

| Competition Feature | NHAMCS Source | Notes |
|---------------------|---------------|-------|
| `age` | `AGE` | Continuous, years |
| `age_group` | Derived from `AGE` | Binned: infant/toddler/child/adolescent/young_adult/adult/middle_aged/older_adult/elderly |
| `sex` | `SEX` | M/F only — NHAMCS has no "Other" category |
| `insurance_type` | `PAYTYPER` | ~7.5% null in NHAMCS; private/public/none/unknown |

---

## Arrival & Timing (6)

| Competition Feature | NHAMCS Source | Notes |
|---------------------|---------------|-------|
| `arrival_hour` | `ARRTIME // 100` | ~0.8% null |
| `arrival_day` | `VDAYR` | Day of week (1–7) |
| `arrival_month` | `VMONTH` | Month (1–12) |
| `arrival_season` | Derived from `VMONTH` | winter/spring/summer/fall |
| `shift` | Derived from `ARRTIME` | day (7–15) / evening (15–23) / night |
| `arrival_mode` | `ARREMS` + `AMBTRANSFER` | ~1.6% null; walk-in/ambulance/transfer only — no helicopter/police/brought_by_family |

---

## Vital Signs (7)

| Competition Feature | NHAMCS Source | Null Rate | Notes |
|---------------------|---------------|-----------|-------|
| `heart_rate` | `PULSE` | 2.0% | bpm |
| `spo2` | `POPCT` | 2.1% | pulse oximetry % |
| `respiratory_rate` | `RESPR` | 2.6% | breaths/min |
| `temperature_c` | `TEMPF / 10`, converted F→C | 2.9% | NHAMCS stores as 10× Fahrenheit |
| `systolic_bp` | `BPSYS` | 8.1% | mmHg |
| `diastolic_bp` | `BPDIAS` | 8.3% | mmHg |
| `pain_score` | `PAINSCALE` | 29.2% | 0–10; highest null rate of shared features |

---

## Derived Vitals (3)

| Competition Feature | Derived From | Null Rate |
|---------------------|--------------|-----------|
| `pulse_pressure` | `systolic_bp − diastolic_bp` | 8.3% |
| `mean_arterial_pressure` | `diastolic_bp + pulse_pressure/3` | 8.3% |
| `shock_index` | `heart_rate / systolic_bp` | 9.2% |

---

## Missing-Data Flags (3)

| Feature | Meaning |
|---------|---------|
| `bp_missing` | 1 if BP was not recorded at triage |
| `respiratory_rate_missing` | 1 if RR was not recorded |
| `temperature_missing` | 1 if temperature was not recorded |

These are 0% null — always known — and carry real signal (patients who skip vitals tend to be lower acuity or LWBS).

---

## Comorbidities (15)

All are binary 0/1, 0% null in NHAMCS.

| Competition Feature | NHAMCS Source |
|---------------------|---------------|
| `hx_hypertension` | `HTN` |
| `hx_diabetes_type1` | `DIABTYP1` |
| `hx_diabetes_type2` | `DIABTYP2` |
| `hx_asthma` | `ASTHMA` |
| `hx_copd` | `COPD` |
| `hx_heart_failure` | `CHF` |
| `hx_coronary_artery_disease` | `CAD` |
| `hx_ckd` | `CKD` |
| `hx_obesity` | `OBESITY` |
| `hx_depression` | `DEPRN` |
| `hx_dementia` | `ALZHD` |
| `hx_malignancy` | `CANCER` |
| `hx_stroke_prior` | `CEBVD` |
| `hx_hiv` | `EDHIV` |
| `hx_substance_use_disorder` | `SUBSTAB` + `ETOHAB` (merged) |

---

## Other (1)

| Feature | NHAMCS Source | Null Rate | Notes |
|---------|---------------|-----------|-------|
| `num_comorbidities` | `TOTCHRON` | 1.1% | Total chronic condition count |

---

## Features NOT Shared (competition-only → NaN in NHAMCS)

These are zeroed out or filled with -1 in the shared-features eval run. If the model relies heavily on these, OOD performance will suffer.

| Feature | Why Missing in NHAMCS |
|---------|-----------------------|
| `gcs_total` | Not collected in NHAMCS |
| `news2_score` | Not computed (missing consciousness component) |
| `bmi` / `weight_kg` / `height_cm` | Not in NHAMCS |
| `num_prior_ed_visits_12m` | NHAMCS only captures 72-hour return (`SEEN72`) |
| `num_prior_admissions_12m` | Not in NHAMCS |
| `num_active_medications` | NHAMCS tracks meds given *this visit*, not home meds |
| `mental_status_triage` | Not in NHAMCS |
| `language` | Not in NHAMCS |
| `pain_location` | Not in NHAMCS |
| `transport_origin` | Not in NHAMCS |
| `hx_anxiety` | Not in NHAMCS comorbidity list |
| `hx_atrial_fibrillation` | Not in NHAMCS |
| `hx_liver_disease` | Not in NHAMCS |
| `hx_epilepsy` | Not in NHAMCS |
| `hx_hypothyroidism` / `hx_hyperthyroidism` | Not in NHAMCS |
| `hx_coagulopathy` | Not in NHAMCS |
| `hx_immunosuppressed` | Not in NHAMCS |
| `hx_pregnant` | Only a test flag (`PREGTEST`) in NHAMCS, not diagnosis |
| `hx_peripheral_vascular_disease` | Not in NHAMCS |
| `triage_nurse_id` | No per-nurse ID in NHAMCS |

---

## Summary Counts

| Category | Count |
|----------|-------|
| Demographics | 4 |
| Arrival & timing | 6 |
| Vital signs | 7 |
| Derived vitals | 3 |
| Missing-data flags | 3 |
| Comorbidities | 15 |
| Other | 1 |
| **Total shared** | **39** |
| Competition-only (NaN in NHAMCS) | 20 |
