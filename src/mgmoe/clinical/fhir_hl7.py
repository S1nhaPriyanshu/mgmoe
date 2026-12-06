"""FHIR R4 & HL7 v2 parser with compact Markdown clinical summaries and PHI redaction."""

from __future__ import annotations

import json
from typing import Any

from .phi import redact_phi_text


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def parse_fhir_bundle(raw_json: str, redact_phi: bool = True) -> dict[str, Any]:
    """Parse a FHIR R4 Bundle or single resource into compact clinical tables."""
    data = json.loads(raw_json)
    if data.get("resourceType") == "Bundle":
        resources = [e.get("resource", {}) for e in data.get("entry", []) if isinstance(e, dict)]
    else:
        resources = [data]

    demographics: list[str] = []
    conditions: list[str] = []
    observations: list[dict[str, str]] = []
    medications: list[str] = []

    for res in resources:
        rtype = res.get("resourceType", "")
        if rtype == "Patient":
            gender = res.get("gender", "unknown")
            birth = res.get("birthDate", "")
            age_note = f"born {birth[:4]}" if birth and not redact_phi else "age/DOB redacted"
            demographics.append(f"Patient: {gender}, {age_note}")
        elif rtype == "Condition":
            code = res.get("code", {})
            text = code.get("text") or (code.get("coding", [{}])[0].get("display") if code.get("coding") else "")
            status = res.get("clinicalStatus", {}).get("coding", [{}])[0].get("code", "")
            if text:
                conditions.append(f"{text}" + (f" ({status})" if status else ""))
        elif rtype == "Observation":
            code = res.get("code", {})
            name = code.get("text") or (code.get("coding", [{}])[0].get("display") if code.get("coding") else "Obs")
            vq = res.get("valueQuantity", {})
            if vq:
                val = f"{vq.get('value', '')} {vq.get('unit', '')}".strip()
            else:
                val = str(res.get("valueString", res.get("valueCodeableConcept", {}).get("text", "")))
            ref = ""
            if res.get("referenceRange"):
                rr = res["referenceRange"][0]
                low = rr.get("low", {}).get("value", "")
                high = rr.get("high", {}).get("value", "")
                if low != "" or high != "":
                    ref = f"{low}-{high}"
            flag = ""
            if res.get("interpretation"):
                flag = res["interpretation"][0].get("coding", [{}])[0].get("code", "")
            observations.append({"name": name, "value": val, "ref": ref, "flag": flag})
        elif rtype in ("MedicationRequest", "MedicationStatement"):
            med = res.get("medicationCodeableConcept", {})
            mname = med.get("text") or (med.get("coding", [{}])[0].get("display") if med.get("coding") else "")
            dosage = ""
            if res.get("dosageInstruction"):
                dosage = res["dosageInstruction"][0].get("text", "")
            if mname:
                medications.append(f"{mname}" + (f" — {dosage}" if dosage else ""))

    lines: list[str] = ["## Clinical Summary (FHIR R4)"]
    if demographics:
        lines.append("**Demographics:** " + "; ".join(demographics))
    if conditions:
        lines.append("\n### Active Conditions\n" + "\n".join(f"- {c}" for c in conditions))
    if observations:
        lines.append("\n### Observations / Labs\n| Test | Value | Ref Range | Flag |\n|---|---|---|---|")
        for obs in observations:
            lines.append(f"| {obs['name']} | {obs['value']} | {obs['ref']} | {obs['flag']} |")
    if medications:
        lines.append("\n### Medications\n" + "\n".join(f"- {m}" for m in medications))

    summary_md = "\n".join(lines)
    phi_count = 0
    if redact_phi:
        res_phi = redact_phi_text(summary_md)
        summary_md = res_phi["redacted_text"]
        phi_count = res_phi["redaction_count"]

    raw_tokens = _estimate_tokens(raw_json)
    compact_tokens = _estimate_tokens(summary_md)
    reduction_pct = round(max(0.0, (1.0 - compact_tokens / max(1, raw_tokens)) * 100.0), 1)

    return {
        "format": "fhir_r4",
        "summary_markdown": summary_md,
        "counts": {
            "resources": len(resources),
            "conditions": len(conditions),
            "observations": len(observations),
            "medications": len(medications),
            "phi_redactions": phi_count,
        },
        "tokens": {
            "raw_est": raw_tokens,
            "compact_est": compact_tokens,
            "reduction_pct": reduction_pct,
        },
    }


def parse_hl7_v2(raw_hl7: str, redact_phi: bool = True) -> dict[str, Any]:
    """Parse HL7 v2.x pipe-delimited messages (PID, OBR, OBX, DG1, RXE) into compact Markdown."""
    segments = [line.strip() for line in raw_hl7.replace("\r", "\n").splitlines() if line.strip()]
    patient_info: list[str] = []
    orders: list[str] = []
    observations: list[dict[str, str]] = []
    diagnoses: list[str] = []

    for seg in segments:
        fields = seg.split("|")
        seg_id = fields[0].upper()
        if seg_id == "PID":
            sex = fields[8] if len(fields) > 8 else ""
            if sex:
                patient_info.append(f"Sex: {sex}")
            if not redact_phi and len(fields) > 7 and fields[7]:
                patient_info.append(f"DOB: {fields[7]}")
        elif seg_id == "OBR":
            proc = fields[4] if len(fields) > 4 else ""
            if proc:
                orders.append(proc.replace("^", " ").strip())
        elif seg_id == "OBX":
            obs_id = (fields[3] if len(fields) > 3 else "").split("^")
            name = obs_id[1] if len(obs_id) > 1 and obs_id[1] else obs_id[0]
            val = fields[5] if len(fields) > 5 else ""
            unit = (fields[6] if len(fields) > 6 else "").split("^")[0]
            ref = fields[7] if len(fields) > 7 else ""
            flag = fields[8] if len(fields) > 8 else ""
            observations.append({
                "name": name or "OBX",
                "value": f"{val} {unit}".strip(),
                "ref": ref,
                "flag": flag,
            })
        elif seg_id == "DG1":
            dx = (fields[3] if len(fields) > 3 else "").replace("^", " ").strip()
            if dx:
                diagnoses.append(dx)

    lines = ["## Clinical Summary (HL7 v2)"]
    if patient_info:
        lines.append("**Patient:** " + ", ".join(patient_info) + (" (PHI redacted)" if redact_phi else ""))
    if orders:
        lines.append("\n### Orders\n" + "\n".join(f"- {o}" for o in orders))
    if diagnoses:
        lines.append("\n### Diagnoses\n" + "\n".join(f"- {d}" for d in diagnoses))
    if observations:
        lines.append("\n### Results (OBX)\n| Test | Value | Ref Range | Flag |\n|---|---|---|---|")
        for obs in observations:
            lines.append(f"| {obs['name']} | {obs['value']} | {obs['ref']} | {obs['flag']} |")

    summary_md = "\n".join(lines)
    phi_count = 0
    if redact_phi:
        res_phi = redact_phi_text(summary_md)
        summary_md = res_phi["redacted_text"]
        phi_count = res_phi["redaction_count"]

    raw_tokens = _estimate_tokens(raw_hl7)
    compact_tokens = _estimate_tokens(summary_md)
    reduction_pct = round(max(0.0, (1.0 - compact_tokens / max(1, raw_tokens)) * 100.0), 1)

    return {
        "format": "hl7_v2",
        "summary_markdown": summary_md,
        "counts": {
            "segments": len(segments),
            "orders": len(orders),
            "observations": len(observations),
            "diagnoses": len(diagnoses),
            "phi_redactions": phi_count,
        },
        "tokens": {
            "raw_est": raw_tokens,
            "compact_est": compact_tokens,
            "reduction_pct": reduction_pct,
        },
    }


def parse_clinical_record(raw_text: str, fmt: str = "auto", redact_phi: bool = True) -> dict[str, Any]:
    """Auto-detect or parse FHIR R4 JSON or HL7 v2 text into a compact clinical summary."""
    stripped = raw_text.strip()
    if fmt == "fhir" or (fmt == "auto" and stripped.startswith("{")):
        return parse_fhir_bundle(stripped, redact_phi=redact_phi)
    return parse_hl7_v2(stripped, redact_phi=redact_phi)
