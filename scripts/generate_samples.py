"""Generate synthetic, de-identified medical sample fixtures in samples/ (<200 KB total)."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid


def generate_synthetic_dicom(out_path: Path) -> None:
    """Create a 256x256 synthetic chest phantom DICOM with dummy PHI tags for redaction testing."""
    rows, cols = 256, 256
    y, x = np.ogrid[:rows, :cols]
    cy, cx = rows // 2, cols // 2

    # Background air (-1000 HU)
    img = np.full((rows, cols), -1000.0, dtype=np.float32)

    # Soft tissue torso ellipse (~40 HU)
    torso = ((x - cx) / 105.0) ** 2 + ((y - cy) / 90.0) ** 2 <= 1.0
    img[torso] = 40.0

    # Left and right lung fields (~ -700 HU)
    left_lung = ((x - (cx - 42)) / 32.0) ** 2 + ((y - cy) / 55.0) ** 2 <= 1.0
    right_lung = ((x - (cx + 42)) / 32.0) ** 2 + ((y - cy) / 55.0) ** 2 <= 1.0
    img[left_lung | right_lung] = -700.0

    # Spine (~700 HU)
    spine = ((x - cx) / 12.0) ** 2 + ((y - (cy + 40)) / 14.0) ** 2 <= 1.0
    img[spine] = 700.0

    # Synthetic pulmonary nodule in right lung (~ -100 HU)
    nodule = ((x - (cx + 45)) / 8.0) ** 2 + ((y - (cy - 12)) / 8.0) ** 2 <= 1.0
    img[nodule] = -100.0

    # Store as uint16 with RescaleIntercept = -1024
    raw_u16 = np.clip(img + 1024.0, 0, 4095).astype(np.uint16)

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.StudyDescription = "Synthetic Chest Phantom"
    ds.SeriesDescription = "Axial Lung Phantom"
    ds.BodyPartExamined = "CHEST"
    ds.PatientName = "SYNTHETIC^PHANTOM"
    ds.PatientID = "SYN-0001"
    ds.PatientBirthDate = "19700101"
    ds.InstitutionName = "Synthetic Demo Clinic"
    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleIntercept = -1024.0
    ds.RescaleSlope = 1.0
    ds.WindowCenter = -600.0
    ds.WindowWidth = 1500.0
    ds.PixelData = raw_u16.tobytes()
    ds.save_as(str(out_path), enforce_file_format=True)


def generate_synthetic_fhir(out_path: Path) -> None:
    """Create a synthetic FHIR R4 Bundle JSON."""
    bundle = {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {
                "resource": {
                    "resourceType": "Patient",
                    "gender": "female",
                    "birthDate": "1958-04-12",
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "code": {"text": "Chronic kidney disease stage 3b"},
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "code": {"text": "Serum Creatinine"},
                    "valueQuantity": {"value": 1.65, "unit": "mg/dL"},
                    "referenceRange": [{"low": {"value": 0.6}, "high": {"value": 1.1}}],
                    "interpretation": [{"coding": [{"code": "H"}]}],
                }
            },
            {
                "resource": {
                    "resourceType": "MedicationRequest",
                    "medicationCodeableConcept": {"text": "Metformin 1000 mg"},
                    "dosageInstruction": [{"text": "1 tablet PO BID"}],
                }
            },
        ],
    }
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")


def generate_synthetic_hl7(out_path: Path) -> None:
    """Create a synthetic HL7 v2.5 ORU^R01 message."""
    hl7 = "\n".join([
        "MSH|^~\\&|LAB|SYN_HOSP|EHR|SYN_HOSP|202501151030||ORU^R01|MSG001|P|2.5",
        "PID|1||MRN-998877||DOE^JANE||19650320|F|||123 Main Street^^Springfield^IL^62701||(555) 123-4567",
        "OBR|1|ORD100|RES100|BMP^Basic Metabolic Panel",
        "OBX|1|NM|2345-7^Glucose^LN||142|mg/dL|70-99|H|||F",
        "OBX|2|NM|2160-0^Creatinine^LN||1.4|mg/dL|0.6-1.1|H|||F",
        "DG1|1||E11.9^Type 2 diabetes mellitus without complications",
    ])
    out_path.write_text(hl7 + "\n", encoding="utf-8")


def generate_synthetic_wav(out_path: Path) -> None:
    """Create a 1.0-second 16 kHz mono 16-bit PCM sine-tone WAV fixture."""
    sr = 16000
    duration = 1.0
    freq = 440.0
    n_frames = int(sr * duration)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_frames):
            val = int(8000 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def main() -> None:
    """Generate all synthetic clinical sample fixtures."""
    root = Path(__file__).resolve().parent.parent / "samples"
    root.mkdir(parents=True, exist_ok=True)
    generate_synthetic_dicom(root / "synthetic_chest_phantom.dcm")
    generate_synthetic_fhir(root / "synthetic_fhir_r4_bundle.json")
    generate_synthetic_hl7(root / "synthetic_hl7_oru_r01.hl7")
    generate_synthetic_wav(root / "synthetic_dictation_16k.wav")
    total_kb = sum(p.stat().st_size for p in root.iterdir() if p.is_file()) / 1024.0
    print(f"Generated synthetic samples in {root} ({total_kb:.1f} KB total)")


if __name__ == "__main__":
    main()
