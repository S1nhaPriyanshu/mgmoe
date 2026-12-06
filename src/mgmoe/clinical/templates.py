"""Clinical prompt templates with MedGemma E4B/26B routing hints & watermarked draft export."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any

DRAFT_WATERMARK = "AI-GENERATED DRAFT — NOT FOR CLINICAL DIAGNOSIS WITHOUT CLINICIAN REVIEW"

CLINICAL_TEMPLATES: dict[str, dict[str, Any]] = {
    "soap_note": {
        "id": "soap_note",
        "title": "SOAP Note",
        "recommended_model": "e4b",
        "description": "Structured Subjective, Objective, Assessment, and Plan note from encounter text or dictation.",
        "system_prompt": (
            "You are a clinical documentation assistant. Convert the de-identified encounter "
            "information into a concise, structured SOAP Note (Subjective, Objective, Assessment, Plan). "
            "Do not invent vitals or labs not present in the source."
        ),
        "user_prefix": "Draft a structured SOAP Note from the following de-identified clinical data:\n\n",
    },
    "discharge_summary": {
        "id": "discharge_summary",
        "title": "Discharge Summary",
        "recommended_model": "26b",
        "description": "Hospital course, discharge diagnoses, reconciled medications, and follow-up plan.",
        "system_prompt": (
            "You are a hospitalist documentation assistant. Produce a clear Discharge Summary "
            "with Admission/Discharge Diagnoses, Hospital Course, Discharge Medications, and Follow-Up."
        ),
        "user_prefix": "Draft a Discharge Summary from the following de-identified record:\n\n",
    },
    "radiology_report": {
        "id": "radiology_report",
        "title": "Radiology Report (with BBox)",
        "recommended_model": "e4b",
        "description": "Structured Findings & Impression; requests [ymin, xmin, ymax, xmax] JSON boxes for focal findings.",
        "system_prompt": (
            "You are a radiology assistant. Provide a structured report with Indication, Technique, "
            "Findings, and Impression. For any focal abnormality, output a JSON object with "
            '{"box_2d": [ymin, xmin, ymax, xmax], "label": "<finding>"} using 0-1000 normalized coordinates.'
        ),
        "user_prefix": "Analyze the attached de-identified medical image and clinical context:\n\n",
    },
    "derm_path_ddx": {
        "id": "derm_path_ddx",
        "title": "Derm / Pathology DDx",
        "recommended_model": "e4b",
        "description": "Morphologic description and ranked differential diagnosis for dermatology or pathology images.",
        "system_prompt": (
            "You are a dermatology/pathology assistant. Describe key morphologic features and "
            "provide a ranked differential diagnosis with suggested confirmatory workup."
        ),
        "user_prefix": "Evaluate the attached de-identified image and clinical history:\n\n",
    },
    "renal_med_safety": {
        "id": "renal_med_safety",
        "title": "Renal & Med Safety Review",
        "recommended_model": "26b",
        "description": "Cross-check medications against eGFR/CrCl for renal dosing and nephrotoxicity.",
        "system_prompt": (
            "You are a clinical pharmacology assistant. Review the patient's medication list "
            "against their renal function (eGFR / CrCl) and flag drugs requiring dose adjustment or avoidance."
        ),
        "user_prefix": "Review renal dosing and medication safety for:\n\n",
    },
    "patient_handout": {
        "id": "patient_handout",
        "title": "Patient-Friendly Handout",
        "recommended_model": "e4b",
        "description": "Plain-language (6th-8th grade) summary of diagnosis, medications, and return precautions.",
        "system_prompt": (
            "You are a patient education assistant. Translate the clinical summary into clear, "
            "empathetic, plain-language instructions with red-flag return precautions."
        ),
        "user_prefix": "Create a patient-friendly handout from:\n\n",
    },
}


def list_templates() -> list[dict[str, Any]]:
    """Return all clinical prompt templates."""
    return list(CLINICAL_TEMPLATES.values())


def get_template(template_id: str) -> dict[str, Any]:
    """Return a single clinical template by ID."""
    if template_id not in CLINICAL_TEMPLATES:
        raise ValueError(f"Unknown template: {template_id}")
    return CLINICAL_TEMPLATES[template_id]


def export_clinical_draft(
    content: str,
    title: str = "Clinical Draft",
    fmt: str = "md",
    model_id: str = "",
) -> dict[str, str]:
    """Export a clinical draft in md, json, or html format with mandatory safety watermark."""
    ts = datetime.now(timezone.utc).isoformat()
    fmt_l = fmt.lower()

    if fmt_l == "json":
        payload = {
            "watermark": DRAFT_WATERMARK,
            "title": title,
            "model": model_id,
            "generated_at_utc": ts,
            "content": content,
        }
        return {
            "filename": "clinical_draft.json",
            "mime_type": "application/json",
            "content": json.dumps(payload, indent=2),
        }

    if fmt_l == "html":
        escaped_title = html.escape(title)
        escaped_body = html.escape(content).replace("\n", "<br>\n")
        doc = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{escaped_title}</title>"
            "<style>body{font-family:Georgia,serif;max-width:820px;margin:2rem auto;padding:1rem;}"
            ".wm{border:2px solid #991b1b;color:#991b1b;padding:0.75rem;font-weight:bold;margin-bottom:1.5rem;}"
            "</style></head><body>"
            f"<div class='wm'>{DRAFT_WATERMARK}</div>"
            f"<h1>{escaped_title}</h1>"
            f"<p><small>Generated: {ts} | Model: {html.escape(model_id or 'local')}</small></p>"
            f"<div>{escaped_body}</div></body></html>"
        )
        return {
            "filename": "clinical_draft.html",
            "mime_type": "text/html",
            "content": doc,
        }

    md = (
        f"> **WARNING:** {DRAFT_WATERMARK}\n\n"
        f"# {title}\n"
        f"- **Generated (UTC):** {ts}\n"
        f"- **Model:** {model_id or 'local'}\n\n"
        f"---\n\n{content}\n"
    )
    return {
        "filename": "clinical_draft.md",
        "mime_type": "text/markdown",
        "content": md,
    }
