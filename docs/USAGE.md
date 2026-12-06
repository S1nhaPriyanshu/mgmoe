# Usage Guide

## 1. Using the Lamplit Terminal GUI

Launch from your desktop menu (**mgmoe — Lamplit Terminal**) or run `mgmoe gui`.

### Library Shelf (Model Picker & Memory Planner)
1. **Choose a model:**
   - **E4B · Daily Driver:** Fits wholly in 8 GB VRAM. Best for fast text, medical images, and 16 kHz audio dictation.
   - **26B Q3 · 16G Fallback:** Recommended 26B MoE build for 16 GB RAM laptops.
   - **26B MoE · Heavy:** Full 4-bit 26B MoE (needs ~10 GB free host RAM).
2. **Download:** If the model isn't on disk yet, click **`Pull <model> GGUF`** in the right-hand **Resource Ledger**.
3. **Adjust GPU / RAM Split (26B only):** Click or drag the 30 numbered books between **GPU Desk** (gold) and **Host RAM Stacks** (brown), or use the `-ncmoe` slider. Watch the **Verdict** badge (`OK`, `TIGHT`, or `THRASH RISK`).
4. **Launch:** Click the red wax-seal **`Summon Server`** button.

### Séance CRT (Live Logs & Telemetry)
Streams `llama-server` output in real time, shows `DECODE (tok/s)`, `MAJFLT/S` (SSD thrash guard), and free VRAM/RAM. Once `STATE` shows `ready`, click **`Open Chat`**.

### Chat (Clinical Manuscript)
- Type a question (`Enter` to send, `Shift+Enter` for newline) or click a **sample prompt**.
- **Attach Images:** Click **`Image`** or drag-and-drop a PNG/JPG onto the input box (enable **Vision mmproj** on Library Shelf first).
- **Thinking Mode:** Toggle step-by-step reasoning; hidden thoughts appear in collapsible **Marginalia** and are stripped from follow-up turns.

### Clinical Studio
- **DICOM Radiology:** Load a local `.dcm` file or click **Load Synthetic Chest Phantom**. Switch HU window/level presets (`auto`, `lung`, `bone`, `soft_tissue`, `brain`, `mediastinum`), strip HIPAA PHI tags, and click **Send Image to MedGemma Chat** for one-click handoff.
- **FHIR / HL7 & PHI:** Paste FHIR R4 JSON or HL7 v2 messages (or load the bundled synthetic samples), apply deterministic HIPAA Safe Harbor PHI redaction, inspect token-reduction metrics, and hand off the compact Markdown summary to Chat.
- **Calculators:** Run 8 deterministic clinical calculators (`egfr_ckd_epi_2021`, `cockcroft_gault`, `anion_gap_corrected_na`, `cha2ds2_vasc`, `curb65`, `wells_pe`, `meld_na`, `map_bmi_bsa`) with zero LLM math.
- **Templates:** Pick from 6 clinical prompt templates (`soap_note`, `discharge_summary`, `radiology_report`, `derm_path_ddx`, `renal_med_safety`, `patient_handout`) with E4B/26B routing hints and one-click Chat handoff.
- **Dictation (E4B):** Upload a `.wav` file (or load the synthetic 16 kHz sample) to resample to 16 kHz mono 16-bit PCM and trim to `<= 30s` for MedGemma E4B.

### Ledger (Auto-Tune) & Help
- **Ledger:** Click **`Sweep`** to benchmark `-ncmoe ± 2` and P-core thread counts via `llama-bench` and cache the fastest profile in `profiles.json`.
- **Help:** Built-in searchable plain-English glossary for non-technical users.

## 2. Using the OpenAI-Compatible Local API

While a model is `ready`, `mgmoe` exposes `http://127.0.0.1:8742/v1/chat/completions`:

```bash
curl -s http://127.0.0.1:8742/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "medgemma-2",
    "messages": [{"role": "user", "content": "What is normal adult fasting glucose?"}]
  }'
```

### Clinical REST API (`/api/clinical/*`)
- `GET /api/clinical/samples` — list bundled synthetic de-identified fixtures
- `POST /api/clinical/dicom/render` — decode `.dcm`, apply HU window/level, strip PHI, return PNG base64
- `GET /api/clinical/dicom/presets` — list HU window/level presets
- `POST /api/clinical/bbox/extract` — extract `[ymin, xmin, ymax, xmax]` bounding boxes
- `POST /api/clinical/parse` — parse FHIR R4 / HL7 v2 into compact Markdown + token metrics
- `POST /api/clinical/redact` — deterministic HIPAA Safe Harbor PHI redaction
- `GET /api/clinical/calculators` & `POST /api/clinical/calculators/run` — list and run deterministic calculators
- `GET /api/clinical/templates` & `POST /api/clinical/export` — list templates and export watermarked `md`/`json`/`html` drafts
- `POST /api/clinical/audio/prepare` — resample WAV to 16 kHz mono (`<= 30s`) for E4B

## 3. Using with Antigravity IDE (MCP)

Register `mgmoe mcp` in `~/.gemini/config/mcp_config.json` to let Antigravity agents call runtime tools (`probe`, `plan`, `start`, `stop`, `status`, `logs`, `bench`) and clinical tools (`clinical_calc`, `parse_clinical_record`, `redact_phi`, `inspect_dicom`) directly.
