# NEWS2 Score — How It's Calculated

**National Early Warning Score 2 (NEWS2)** is a point-based clinical deterioration score. Each of 7 physiological parameters earns 0–3 points based on how far it deviates from normal. The points are summed into a total score (0–20).

---

## Scoring Tables

### 1. Respiratory Rate (breaths/min)

| Range | Points |
|-------|--------|
| ≤8 | 3 |
| 9–11 | 1 |
| 12–20 | 0 |
| 21–24 | 2 |
| ≥25 | 3 |

### 2. SpO2 — Scale 1 (no hypercapnic respiratory failure)

| Range | Points |
|-------|--------|
| ≤91% | 3 |
| 92–93% | 2 |
| 94–95% | 1 |
| ≥96% | 0 |

> Scale 2 (for known hypercapnic patients, e.g. COPD on target O2 88–92%) uses different thresholds. The competition dataset does not distinguish between scales, so Scale 1 is assumed.

### 3. Supplemental Oxygen

| Condition | Points |
|-----------|--------|
| On supplemental O2 | 2 |
| Breathing room air | 0 |

> Not available as a raw column in the competition dataset. Not captured in ed2022 directly either.

### 4. Systolic Blood Pressure (mmHg)

| Range | Points |
|-------|--------|
| ≤90 | 3 |
| 91–100 | 2 |
| 101–110 | 1 |
| 111–219 | 0 |
| ≥220 | 3 |

### 5. Heart Rate (bpm)

| Range | Points |
|-------|--------|
| ≤40 | 3 |
| 41–50 | 1 |
| 51–90 | 0 |
| 91–110 | 1 |
| 111–130 | 2 |
| ≥131 | 3 |

### 6. Consciousness (AVPU Scale)

| State | Points |
|-------|--------|
| Alert | 0 |
| New confusion, or responds to Voice / Pain / Unresponsive | 3 |

> The competition dataset has `mental_status_triage` (alert, drowsy, confused, etc.) which partially maps to this. It is not a clean 1:1 mapping.

### 7. Temperature (°C)

| Range | Points |
|-------|--------|
| ≤35.0 | 3 |
| 35.1–36.0 | 1 |
| 36.1–38.0 | 0 |
| 38.1–39.0 | 1 |
| ≥39.1 | 2 |

---

## Total Score Interpretation

| Score | Risk Level | Response |
|-------|------------|----------|
| 0–4 | Low | Routine monitoring |
| 5–6 | Medium | Urgent review by clinician |
| Any single parameter = 3 | Medium | Urgent review by clinician |
| ≥7 | High | Emergency response |

---

## Recomputing NEWS2 from the Competition Dataset

You can reconstruct a partial NEWS2 from the raw vitals columns:

```python
import numpy as np

def score_rr(rr):
    if rr <= 8:   return 3
    if rr <= 11:  return 1
    if rr <= 20:  return 0
    if rr <= 24:  return 2
    return 3

def score_spo2(spo2):
    if spo2 <= 91: return 3
    if spo2 <= 93: return 2
    if spo2 <= 95: return 1
    return 0

def score_sbp(sbp):
    if sbp <= 90:  return 3
    if sbp <= 100: return 2
    if sbp <= 110: return 1
    if sbp <= 219: return 0
    return 3

def score_hr(hr):
    if hr <= 40:  return 3
    if hr <= 50:  return 1
    if hr <= 90:  return 0
    if hr <= 110: return 1
    if hr <= 130: return 2
    return 3

def score_temp(temp_c):
    if temp_c <= 35.0: return 3
    if temp_c <= 36.0: return 1
    if temp_c <= 38.0: return 0
    if temp_c <= 39.0: return 1
    return 2

def score_consciousness(mental_status):
    if mental_status == 'alert': return 0
    return 3  # drowsy, confused, unresponsive all map to 3

def compute_news2(row):
    rr    = score_rr(row['respiratory_rate'])          if not np.isnan(row['respiratory_rate']) else np.nan
    spo2  = score_spo2(row['spo2'])                    if not np.isnan(row['spo2']) else np.nan
    sbp   = score_sbp(row['systolic_bp'])              if not np.isnan(row['systolic_bp']) else np.nan
    hr    = score_hr(row['heart_rate'])                if not np.isnan(row['heart_rate']) else np.nan
    temp  = score_temp(row['temperature_c'])           if not np.isnan(row['temperature_c']) else np.nan
    avpu  = score_consciousness(row['mental_status_triage'])
    o2    = 0  # unknown — assume room air

    components = [rr, spo2, sbp, hr, temp, avpu, o2]
    if any(np.isnan(c) for c in components if c is not None):
        return np.nan
    return sum(components)
```

**What's missing vs. the pre-computed `news2_score`:**
- Supplemental O2 flag — assumed 0 (room air), which underestimates score for patients on O2
- `mental_status_triage` is not a clean AVPU mapping
- For MNAR rows (acuity 4–5 with missing vitals), recomputed NEWS2 will be NaN — but the pre-computed column has values, meaning it was calculated from complete data before vitals were dropped

**Recommendation:** Use the pre-computed `news2_score` column as-is. Only recompute if you need to validate or impute specific rows.
