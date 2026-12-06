"""Deterministic clinical calculators (no LLM math) for mgmoe."""

from __future__ import annotations

import math
from typing import Any, Callable


def _egfr_ckd_epi_2021(
    creatinine_mg_dl: float,
    age: float,
    sex: str,
) -> dict[str, Any]:
    """CKD-EPI 2021 race-free eGFR (mL/min/1.73m^2)."""
    is_female = sex.strip().lower() in ("f", "female")
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0
    ratio = creatinine_mg_dl / kappa
    egfr = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age) * sex_factor
    egfr_r = round(egfr, 1)

    if egfr_r >= 90:
        stage = "G1 (Normal or high)"
    elif egfr_r >= 60:
        stage = "G2 (Mildly decreased)"
    elif egfr_r >= 45:
        stage = "G3a (Mildly to moderately decreased)"
    elif egfr_r >= 30:
        stage = "G3b (Moderately to severely decreased)"
    elif egfr_r >= 15:
        stage = "G4 (Severely decreased)"
    else:
        stage = "G5 (Kidney failure)"

    return {"egfr_ml_min_1_73m2": egfr_r, "ckd_stage": stage}


def _cockcroft_gault(
    age: float,
    weight_kg: float,
    creatinine_mg_dl: float,
    sex: str,
) -> dict[str, Any]:
    """Cockcroft-Gault Creatinine Clearance (mL/min)."""
    is_female = sex.strip().lower() in ("f", "female")
    crcl = ((140.0 - age) * weight_kg) / (72.0 * creatinine_mg_dl)
    if is_female:
        crcl *= 0.85
    return {"crcl_ml_min": round(crcl, 1)}


def _anion_gap_corrected_na(
    na: float,
    cl: float,
    hco3: float,
    glucose_mg_dl: float = 100.0,
    albumin_g_dl: float = 4.0,
) -> dict[str, Any]:
    """Anion Gap, Albumin-corrected Anion Gap, and Katz-corrected Sodium."""
    ag = na - (cl + hco3)
    ag_corr = ag + 2.5 * (4.0 - albumin_g_dl)
    na_corr = na + 0.016 * (glucose_mg_dl - 100.0) if glucose_mg_dl > 100.0 else na
    return {
        "anion_gap": round(ag, 1),
        "albumin_corrected_ag": round(ag_corr, 1),
        "glucose_corrected_na": round(na_corr, 1),
        "elevated_ag": ag_corr > 12.0,
    }


def _cha2ds2_vasc(
    age: int,
    sex: str,
    chf: bool = False,
    hypertension: bool = False,
    stroke_tia_te: bool = False,
    vascular_disease: bool = False,
    diabetes: bool = False,
) -> dict[str, Any]:
    """CHA2DS2-VASc stroke risk score for atrial fibrillation."""
    score = 0
    if chf:
        score += 1
    if hypertension:
        score += 1
    if age >= 75:
        score += 2
    elif age >= 65:
        score += 1
    if diabetes:
        score += 1
    if stroke_tia_te:
        score += 2
    if vascular_disease:
        score += 1
    if sex.strip().lower() in ("f", "female"):
        score += 1

    risk = "Low" if score == 0 else ("Low-Moderate" if score == 1 else "High (anticoagulation generally recommended)")
    return {"score": score, "risk_category": risk}


def _curb65(
    confusion: bool = False,
    bun_gt_19_mg_dl: bool = False,
    rr_gte_30: bool = False,
    sbp_lt_90_or_dbp_lte_60: bool = False,
    age_gte_65: bool = False,
) -> dict[str, Any]:
    """CURB-65 Pneumonia Severity Score."""
    score = sum(
        bool(x)
        for x in (confusion, bun_gt_19_mg_dl, rr_gte_30, sbp_lt_90_or_dbp_lte_60, age_gte_65)
    )
    if score <= 1:
        disposition = "Low risk — consider outpatient care"
    elif score == 2:
        disposition = "Moderate risk — consider short inpatient stay or close outpatient follow-up"
    else:
        disposition = "High risk — inpatient admission; consider ICU if 4-5"
    return {"score": score, "disposition": disposition}


def _wells_pe(
    clinical_dvt: bool = False,
    pe_most_likely: bool = False,
    hr_gt_100: bool = False,
    immobilization_or_surgery: bool = False,
    previous_dvt_pe: bool = False,
    hemoptysis: bool = False,
    malignancy: bool = False,
) -> dict[str, Any]:
    """Wells' Criteria for Pulmonary Embolism."""
    score = 0.0
    if clinical_dvt:
        score += 3.0
    if pe_most_likely:
        score += 3.0
    if hr_gt_100:
        score += 1.5
    if immobilization_or_surgery:
        score += 1.5
    if previous_dvt_pe:
        score += 1.5
    if hemoptysis:
        score += 1.0
    if malignancy:
        score += 1.0
    two_tier = "PE Likely (>4)" if score > 4.0 else "PE Unlikely (<=4)"
    return {"score": score, "two_tier_interpretation": two_tier}


def _meld_na(
    creatinine_mg_dl: float,
    bilirubin_mg_dl: float,
    inr: float,
    sodium_meq_l: float,
    dialysis_twice_past_week: bool = False,
) -> dict[str, Any]:
    """MELD-Na score (UNOS 2016) for end-stage liver disease."""
    cr = max(1.0, min(4.0, 4.0 if dialysis_twice_past_week else creatinine_mg_dl))
    bili = max(1.0, bilirubin_mg_dl)
    inr_c = max(1.0, inr)
    na = max(125.0, min(137.0, sodium_meq_l))

    meld_i = 0.957 * math.log(cr) + 0.378 * math.log(bili) + 1.120 * math.log(inr_c) + 0.643
    meld = round(meld_i * 10.0)
    if meld > 11:
        meld_na = round(meld + 1.32 * (137.0 - na) - (0.033 * meld * (137.0 - na)))
    else:
        meld_na = meld
    meld_na = max(6, min(40, int(meld_na)))
    return {"meld_base": int(meld), "meld_na": meld_na}


def _map_bmi_bsa(
    sbp: float,
    dbp: float,
    weight_kg: float,
    height_cm: float,
) -> dict[str, Any]:
    """Mean Arterial Pressure (MAP), Body Mass Index (BMI), and Mosteller BSA."""
    map_val = dbp + (sbp - dbp) / 3.0
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    bsa = math.sqrt((height_cm * weight_kg) / 3600.0)
    return {
        "map_mmhg": round(map_val, 1),
        "bmi_kg_m2": round(bmi, 1),
        "bsa_mosteller_m2": round(bsa, 2),
    }


CALCULATORS: dict[str, dict[str, Any]] = {
    "egfr_ckd_epi_2021": {
        "title": "eGFR (CKD-EPI 2021 Race-Free)",
        "fn": _egfr_ckd_epi_2021,
        "params": ["creatinine_mg_dl", "age", "sex"],
    },
    "cockcroft_gault": {
        "title": "Cockcroft-Gault CrCl",
        "fn": _cockcroft_gault,
        "params": ["age", "weight_kg", "creatinine_mg_dl", "sex"],
    },
    "anion_gap_corrected_na": {
        "title": "Anion Gap & Corrected Na",
        "fn": _anion_gap_corrected_na,
        "params": ["na", "cl", "hco3", "glucose_mg_dl", "albumin_g_dl"],
    },
    "cha2ds2_vasc": {
        "title": "CHA2DS2-VASc Score",
        "fn": _cha2ds2_vasc,
        "params": ["age", "sex", "chf", "hypertension", "stroke_tia_te", "vascular_disease", "diabetes"],
    },
    "curb65": {
        "title": "CURB-65 Pneumonia Severity",
        "fn": _curb65,
        "params": ["confusion", "bun_gt_19_mg_dl", "rr_gte_30", "sbp_lt_90_or_dbp_lte_60", "age_gte_65"],
    },
    "wells_pe": {
        "title": "Wells' Criteria for PE",
        "fn": _wells_pe,
        "params": [
            "clinical_dvt",
            "pe_most_likely",
            "hr_gt_100",
            "immobilization_or_surgery",
            "previous_dvt_pe",
            "hemoptysis",
            "malignancy",
        ],
    },
    "meld_na": {
        "title": "MELD-Na Score",
        "fn": _meld_na,
        "params": ["creatinine_mg_dl", "bilirubin_mg_dl", "inr", "sodium_meq_l", "dialysis_twice_past_week"],
    },
    "map_bmi_bsa": {
        "title": "MAP, BMI & Mosteller BSA",
        "fn": _map_bmi_bsa,
        "params": ["sbp", "dbp", "weight_kg", "height_cm"],
    },
}


def list_calculators() -> list[dict[str, Any]]:
    """Return metadata for all available deterministic clinical calculators."""
    return [
        {"id": cid, "title": spec["title"], "params": spec["params"]}
        for cid, spec in CALCULATORS.items()
    ]


def run_calculator(calc_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Execute a deterministic clinical calculator by ID."""
    if calc_id not in CALCULATORS:
        raise ValueError(f"Unknown calculator: {calc_id}")
    fn: Callable[..., dict[str, Any]] = CALCULATORS[calc_id]["fn"]
    result = fn(**params)
    return {
        "calculator": calc_id,
        "title": CALCULATORS[calc_id]["title"],
        "inputs": params,
        "result": result,
    }
