"""Deterministic HIPAA Safe Harbor PHI redaction for clinical text & DICOM tags."""

from __future__ import annotations

import re
from typing import Any

# Standard DICOM tags that commonly carry Protected Health Information (PHI).
HIPAA_DICOM_PHI_TAGS: tuple[str, ...] = (
    "PatientName",
    "PatientID",
    "IssuerOfPatientID",
    "OtherPatientIDs",
    "OtherPatientNames",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "PatientMotherBirthName",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "OperatorsName",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "AccessionNumber",
    "StudyID",
    "DeviceSerialNumber",
)

_PHI_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "phone",
        re.compile(r"(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\b\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
    (
        "mrn",
        re.compile(r"\b(?:MRN|Medical\s+Record\s+(?:No|Number|#))[:\s#-]*[A-Za-z0-9-]{4,20}\b", re.IGNORECASE),
        "[REDACTED_MRN]",
    ),
    (
        "dob_labeled",
        re.compile(
            r"\b(?:DOB|Date\s+of\s+Birth|Birth\s*Date)[:\s-]*\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b",
            re.IGNORECASE,
        ),
        "[REDACTED_DOB]",
    ),
    (
        "date_iso",
        re.compile(r"\b(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])\b"),
        "[REDACTED_DATE]",
    ),
    (
        "date_us",
        re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b"),
        "[REDACTED_DATE]",
    ),
    (
        "patient_name_labeled",
        re.compile(
            r"\b(?:Patient\s+Name|Patient|Pt\s+Name)[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}|[A-Z][a-z]+,\s*[A-Z][a-z]+)",
        ),
        "Patient: [REDACTED_NAME]",
    ),
    (
        "street_address",
        re.compile(
            r"\b\d{1,5}\s+[A-Za-z0-9.\s]{2,30}\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct)\b\.?",
            re.IGNORECASE,
        ),
        "[REDACTED_ADDRESS]",
    ),
    (
        "zip_code",
        re.compile(r"\b\d{5}(?:-\d{4})?\b"),
        "[REDACTED_ZIP]",
    ),
)


def redact_phi_text(text: str) -> dict[str, Any]:
    """Redact common HIPAA Safe Harbor identifiers from clinical text.

    Returns a dictionary containing ``redacted_text``, ``redaction_count``,
    and ``counts_by_type``.
    """
    if not text:
        return {"redacted_text": "", "redaction_count": 0, "counts_by_type": {}}

    redacted = text
    counts_by_type: dict[str, int] = {}
    total = 0

    for label, pattern, replacement in _PHI_PATTERNS:
        redacted, n = pattern.subn(replacement, redacted)
        if n > 0:
            counts_by_type[label] = n
            total += n

    return {
        "redacted_text": redacted,
        "redaction_count": total,
        "counts_by_type": counts_by_type,
    }
