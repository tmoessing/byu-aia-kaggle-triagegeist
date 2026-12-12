"""
Aligns NHAMCS ED data (2011-2022) to a common schema.
Keeps ALL raw columns from every year (NaN-filling gaps) and appends
derived features. Output: aligned_nhamcs_all_years.csv
"""

import pandas as pd
import numpy as np
import zipfile
import glob
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE
YEARS = range(2011, 2023)

def clean_neg(series, upper=None):
    s = series.copy().astype(float)
    s[s < 0] = np.nan
    if upper is not None:
        s[s > upper] = np.nan
    return s

def add_derived(df, year):
    """Filter rows and append derived columns to the raw dataframe."""
    df = df[df["IMMEDR"].isin([1, 2, 3, 4, 5])].copy()

    df["year"]          = year
    df["triage_acuity"] = df["IMMEDR"].astype(int)

    # cleaned vitals
    sys_bp  = clean_neg(df["BPSYS"],     upper=300)
    dia_bp  = clean_neg(df["BPDIAS"],    upper=200)
    hr      = clean_neg(df["PULSE"],     upper=300)
    rr      = clean_neg(df["RESPR"],     upper=60)
    tempf   = clean_neg(df["TEMPF"],     upper=1100)

    df["systolic_bp"]      = sys_bp
    df["diastolic_bp"]     = dia_bp
    df["heart_rate"]       = hr
    df["respiratory_rate"] = rr
    df["spo2"]             = clean_neg(df["POPCT"],     upper=100)
    df["pain_score"]       = clean_neg(df["PAINSCALE"], upper=10)
    df["temperature_c"]    = (tempf / 10.0 - 32) * 5 / 9

    # derived vitals
    pp = sys_bp - dia_bp
    df["shock_index"]            = hr / sys_bp
    df["pulse_pressure"]         = pp
    df["mean_arterial_pressure"] = dia_bp + pp / 3

    # missing flags
    df["bp_missing"]               = (df["BPSYS"].values < 0).astype(int)
    df["respiratory_rate_missing"] = (df["RESPR"].values < 0).astype(int)
    df["temperature_missing"]      = (df["TEMPF"].values < 0).astype(int)

    # demographics
    age = clean_neg(df["AGE"], upper=120)
    df["age_clean"] = age
    age_bins   = [0, 1, 5, 12, 18, 35, 50, 65, 80, np.inf]
    age_labels = ["infant","toddler","child","adolescent","young_adult",
                  "adult","middle_aged","older_adult","elderly"]
    df["age_group"] = pd.cut(age, bins=age_bins, labels=age_labels, right=False)
    df["sex_label"] = df["SEX"].map({1: "M", 2: "F"})

    # arrival timing
    arrtime = clean_neg(df["ARRTIME"])
    arrival_hour = (arrtime // 100).astype("Int64")
    df["arrival_hour"]   = arrival_hour
    df["arrival_day"]    = clean_neg(df["VDAYR"],   upper=7).astype("Int64")
    df["arrival_month"]  = clean_neg(df["VMONTH"],  upper=12).astype("Int64")

    season_map = {12:"winter",1:"winter",2:"winter",
                  3:"spring",4:"spring",5:"spring",
                  6:"summer",7:"summer",8:"summer",
                  9:"fall",10:"fall",11:"fall"}
    df["arrival_season"] = df["arrival_month"].map(season_map)

    def hour_to_shift(h):
        if pd.isna(h): return np.nan
        if 7 <= h < 15:  return "day"
        if 15 <= h < 23: return "evening"
        return "night"
    df["shift"] = arrival_hour.apply(hour_to_shift)

    # arrival mode
    arr_cols = ["ARREMS"] + (["AMBTRANSFER"] if "AMBTRANSFER" in df.columns else [])
    def map_arrival(row):
        ambt = row.get("AMBTRANSFER", np.nan)
        ems  = row.get("ARREMS", np.nan)
        if ambt == 1: return "transfer"
        if ems  == 1: return "ambulance"
        if ems  == 2: return "walk-in"
        return np.nan
    df["arrival_mode"] = df[arr_cols].replace({-8: np.nan, -9: np.nan}).apply(map_arrival, axis=1)

    # insurance
    pay_map = {1:"private", 2:"public", 3:"public", 4:"unknown", 5:"none", 6:"none", 7:"unknown"}
    df["insurance_type"] = df["PAYTYPER"].map(pay_map)

    # harmonised comorbidities (merge ETOHAB into substance use)
    comorbidity_map = {
        "HTN":     "hx_hypertension",
        "DIABTYP1":"hx_diabetes_type1",
        "DIABTYP2":"hx_diabetes_type2",
        "ASTHMA":  "hx_asthma",
        "COPD":    "hx_copd",
        "CHF":     "hx_heart_failure",
        "CAD":     "hx_coronary_artery_disease",
        "CKD":     "hx_ckd",
        "OBESITY": "hx_obesity",
        "DEPRN":   "hx_depression",
        "ALZHD":   "hx_dementia",
        "CANCER":  "hx_malignancy",
        "CEBVD":   "hx_stroke_prior",
        "EDHIV":   "hx_hiv",
        "SUBSTAB": "hx_substance_use_disorder",
        "ETOHAB":  "hx_substance_use_disorder",
    }
    for src, tgt in comorbidity_map.items():
        col = clean_neg(df[src], upper=1) if src in df.columns else pd.Series(np.nan, index=df.index)
        if tgt in df.columns:
            df[tgt] = df[tgt].fillna(0).add(col.fillna(0)).clip(upper=1)
        else:
            df[tgt] = col

    df["num_comorbidities"] = clean_neg(df["TOTCHRON"], upper=50) if "TOTCHRON" in df.columns else np.nan

    return df

RFV_TEXT_COLS = ["RFV13D", "RFV23D", "RFV33D", "RFV43D", "RFV53D"]

def find_zip(year):
    pattern = str(DATA / f"*{year}*stata*.zip")
    matches = glob.glob(pattern, flags=glob.IGNORECASE) if hasattr(glob, 'IGNORECASE') else glob.glob(pattern)
    if not matches:
        # case-insensitive fallback
        matches = [p for p in glob.glob(str(DATA / "*.zip")) if str(year) in p]
    return matches[0] if matches else None

def load_rfv_text(zip_path):
    """Extract RFV verbatim text columns by applying value labels manually."""
    with zipfile.ZipFile(zip_path) as z:
        dta = next(n for n in z.namelist() if n.endswith(".dta"))
        with z.open(dta) as f:
            reader = pd.io.stata.StataReader(f)
            value_labels = reader.value_labels()
            df = reader.read(convert_categoricals=False)

    avail = [c for c in RFV_TEXT_COLS if c in df.columns]
    # RFV text cols share a single label dict — find it by checking known names
    rfv_label_dict = (value_labels.get("RFV3DF")
                      or value_labels.get("RFVF")
                      or {})
    result = pd.DataFrame(index=df.index)
    for col in avail:
        result[col] = df[col].map(rfv_label_dict)
    return result

def load_year(year):
    zip_path = find_zip(year)
    if zip_path is None:
        raise FileNotFoundError(f"No stata zip found for {year}")
    with zipfile.ZipFile(zip_path) as z:
        dta = next(n for n in z.namelist() if n.endswith(".dta"))
        with z.open(dta) as f:
            raw = pd.read_stata(f, convert_categoricals=False)
    # attach verbatim text columns (re-read with labels)
    text_df = load_rfv_text(zip_path)
    for col in text_df.columns:
        raw[col] = text_df[col].values
    return raw

# ── stack all years ───────────────────────────────────────────────────────────
frames = []
for yr in YEARS:
    print(f"Loading {yr}...", end=" ")
    raw = load_year(yr)
    aligned = add_derived(raw, yr)
    # build combined chief complaint text from verbatim RFV fields
    text_parts = []
    for col in RFV_TEXT_COLS:
        if col in aligned.columns:
            text_parts.append(aligned[col].astype(str).str.strip().replace("nan", ""))
    if text_parts:
        aligned["chief_complaint_text"] = (
            pd.concat(text_parts, axis=1)
            .apply(lambda r: " | ".join(p for p in r if isinstance(p, str) and p), axis=1)
        )
    print(f"{len(aligned)} rows, {len(aligned.columns)} cols")
    frames.append(aligned)

combined = pd.concat(frames, ignore_index=True)
print(f"\nTotal rows: {len(combined)}")
print(f"Total columns: {len(combined.columns)}")
print(f"Class distribution:\n{combined['triage_acuity'].value_counts().sort_index()}")

out_path = DATA / "aligned_nhamcs_all_years.csv"
combined.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

# subset: only years with verbatim chief complaint text
text_years = combined[combined["chief_complaint_text"].notna() & (combined["chief_complaint_text"] != "")]
text_out = DATA / "aligned_nhamcs_text_years.csv"
text_years.to_csv(text_out, index=False)
print(f"Saved: {text_out}  ({len(text_years)} rows, years: {sorted(text_years['year'].unique())})")
