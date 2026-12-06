"""Tests for mgmoe.clinical modules and /api/clinical/* endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from mgmoe.clinical import (
    export_clinical_draft,
    extract_bounding_boxes,
    parse_clinical_record,
    prepare_e4b_audio_wav,
    redact_phi_text,
    render_dicom_bytes,
    run_calculator,
)
from mgmoe.server import create_app

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


def test_phi_redaction() -> None:
    raw = "Patient: Jane Doe, SSN 123-45-6789, MRN-998877, Phone (555) 123-4567, Email jane@example.com, DOB: 03/20/1965."
    res = redact_phi_text(raw)
    assert res["redaction_count"] >= 5
    assert "123-45-6789" not in res["redacted_text"]
    assert "jane@example.com" not in res["redacted_text"]
    assert "[REDACTED_SSN]" in res["redacted_text"]


def test_dicom_render_and_phi_strip() -> None:
    dcm_path = SAMPLES_DIR / "synthetic_chest_phantom.dcm"
    res = render_dicom_bytes(dcm_path.read_bytes(), preset="lung", strip_phi=True)
    assert res["preset"] == "lung"
    assert res["window_center"] == -600.0
    assert res["window_width"] == 1500.0
    assert res["metadata"]["phi_stripped"] is True
    assert "PatientName" in res["metadata"]["stripped_phi_tags"]
    assert res["data_url"].startswith("data:image/png;base64,")


def test_bbox_extraction() -> None:
    text = 'Finding: {"box_2d": [120, 340, 260, 480], "label": "Right lung nodule"}'
    boxes = extract_bounding_boxes(text)
    assert len(boxes) == 1
    assert boxes[0]["box_2d"] == [120, 340, 260, 480]
    assert boxes[0]["label"] == "Right lung nodule"


def test_fhir_and_hl7_parsing() -> None:
    fhir_res = parse_clinical_record((SAMPLES_DIR / "synthetic_fhir_r4_bundle.json").read_text(encoding="utf-8"))
    assert fhir_res["format"] == "fhir_r4"
    assert "Serum Creatinine" in fhir_res["summary_markdown"]

    hl7_res = parse_clinical_record((SAMPLES_DIR / "synthetic_hl7_oru_r01.hl7").read_text(encoding="utf-8"))
    assert hl7_res["format"] == "hl7_v2"
    assert "Glucose" in hl7_res["summary_markdown"]


def test_calculators() -> None:
    egfr = run_calculator("egfr_ckd_epi_2021", {"creatinine_mg_dl": 1.0, "age": 50, "sex": "female"})
    assert egfr["result"]["egfr_ml_min_1_73m2"] > 60.0

    curb = run_calculator("curb65", {"confusion": True, "age_gte_65": True})
    assert curb["result"]["score"] == 2


def test_audio_prepare_and_export() -> None:
    wav_res = prepare_e4b_audio_wav((SAMPLES_DIR / "synthetic_dictation_16k.wav").read_bytes())
    assert wav_res["sample_rate"] == 16000
    assert wav_res["channels"] == 1
    assert wav_res["duration_seconds"] == 1.0

    exp = export_clinical_draft("Test note", title="SOAP", fmt="md", model_id="e4b")
    assert "AI-GENERATED DRAFT" in exp["content"]


def test_clinical_api_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    r_samples = client.get("/api/clinical/samples")
    assert r_samples.status_code == 200
    names = {s["name"] for s in r_samples.json()["samples"]}
    assert "synthetic_chest_phantom.dcm" in names

    r_calc = client.post(
        "/api/clinical/calculators/run",
        json={"calculator": "map_bmi_bsa", "params": {"sbp": 120, "dbp": 80, "weight_kg": 70, "height_cm": 175}},
    )
    assert r_calc.status_code == 200
    assert r_calc.json()["result"]["map_mmhg"] == 93.3
