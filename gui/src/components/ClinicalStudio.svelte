<script>
  import { onMount } from 'svelte';

  export let onHandoff = null;

  let subTab = 'dicom';
  const SUBTABS = [
    { id: 'dicom', label: 'DICOM Radiology' },
    { id: 'records', label: 'FHIR / HL7 & PHI' },
    { id: 'calc', label: 'Calculators' },
    { id: 'templates', label: 'Templates' },
    { id: 'audio', label: 'Dictation (E4B)' },
  ];

  // DICOM state
  let dicomPreset = 'auto';
  let dicomStripPhi = true;
  let dicomResult = null;
  let dicomError = '';
  let dicomLoading = false;
  let dicomFile = null;

  // FHIR/HL7 & PHI state
  let recordText = '';
  let recordFmt = 'auto';
  let recordRedactPhi = true;
  let recordResult = null;
  let recordError = '';

  // Calculators state
  let calculators = [];
  let selectedCalc = 'egfr_ckd_epi_2021';
  let calcParams = {
    creatinine_mg_dl: 1.4,
    age: 62,
    sex: 'female',
    weight_kg: 70,
    height_cm: 168,
    sbp: 128,
    dbp: 78,
    na: 138,
    cl: 102,
    hco3: 24,
    glucose_mg_dl: 110,
    albumin_g_dl: 4.0,
    bilirubin_mg_dl: 1.0,
    inr: 1.1,
    sodium_meq_l: 138,
    chf: false,
    hypertension: true,
    stroke_tia_te: false,
    vascular_disease: false,
    diabetes: true,
    confusion: false,
    bun_gt_19_mg_dl: false,
    rr_gte_30: false,
    sbp_lt_90_or_dbp_lte_60: false,
    age_gte_65: false,
    clinical_dvt: false,
    pe_most_likely: false,
    hr_gt_100: false,
    immobilization_or_surgery: false,
    previous_dvt_pe: false,
    hemoptysis: false,
    malignancy: false,
    dialysis_twice_past_week: false,
  };
  let calcOutput = null;
  let calcError = '';

  // Templates state
  let templates = [];

  // Audio state
  let audioResult = null;
  let audioError = '';
  let audioFile = null;

  onMount(async () => {
    try {
      const [cRes, tRes] = await Promise.all([
        fetch('/api/clinical/calculators'),
        fetch('/api/clinical/templates'),
      ]);
      if (cRes.ok) {
        const d = await cRes.json();
        calculators = d.calculators || [];
      }
      if (tRes.ok) {
        const d = await tRes.json();
        templates = d.templates || [];
      }
    } catch (_) {}
  });

  async function renderDicom(sampleName = null) {
    dicomLoading = true;
    dicomError = '';
    try {
      const fd = new FormData();
      fd.append('preset', dicomPreset);
      fd.append('strip_phi', String(dicomStripPhi));
      if (sampleName) {
        fd.append('sample_name', sampleName);
      } else if (dicomFile) {
        fd.append('file', dicomFile);
      } else {
        throw new Error('Select a .dcm file or load the synthetic sample.');
      }
      const res = await fetch('/api/clinical/dicom/render', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'DICOM render failed');
      dicomResult = data;
    } catch (e) {
      dicomError = e.message;
    } finally {
      dicomLoading = false;
    }
  }

  function sendDicomToChat() {
    if (!dicomResult) return;
    onHandoff?.({
      prompt: `Analyze this de-identified ${dicomResult.metadata.modality} image (${dicomResult.preset} window, WC=${dicomResult.window_center}, WW=${dicomResult.window_width}). Provide Findings, Impression, and {"box_2d": [ymin, xmin, ymax, xmax], "label": "..."} for any focal abnormality.`,
      imageDataUrl: dicomResult.data_url,
    });
  }

  async function parseRecord(sampleName = null) {
    recordError = '';
    try {
      const res = await fetch('/api/clinical/parse', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: sampleName ? '' : recordText,
          sample_name: sampleName,
          format: recordFmt,
          redact_phi: recordRedactPhi,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Parse failed');
      recordResult = data;
    } catch (e) {
      recordError = e.message;
    }
  }

  function sendRecordToChat() {
    if (!recordResult) return;
    onHandoff?.({
      prompt: `Review this de-identified clinical summary:\n\n${recordResult.summary_markdown}`,
    });
  }

  async function executeCalculator() {
    calcError = '';
    const spec = calculators.find((c) => c.id === selectedCalc);
    const payload = {};
    if (spec) {
      for (const p of spec.params) {
        payload[p] = calcParams[p];
      }
    }
    try {
      const res = await fetch('/api/clinical/calculators/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ calculator: selectedCalc, params: payload }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Calculation failed');
      calcOutput = data;
    } catch (e) {
      calcError = e.message;
    }
  }

  function useTemplate(tpl) {
    onHandoff?.({
      prompt: `${tpl.system_prompt}\n\n${tpl.user_prefix}[Paste de-identified clinical context here]`,
    });
  }

  async function prepareAudio(sampleName = null) {
    audioError = '';
    try {
      const fd = new FormData();
      if (sampleName) {
        fd.append('sample_name', sampleName);
      } else if (audioFile) {
        fd.append('file', audioFile);
      } else {
        throw new Error('Select a .wav file or load the synthetic sample.');
      }
      const res = await fetch('/api/clinical/audio/prepare', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Audio prepare failed');
      audioResult = data;
    } catch (e) {
      audioError = e.message;
    }
  }

  $: activeCalcSpec = calculators.find((c) => c.id === selectedCalc);
</script>

<div class="clinical-studio">
  <div class="studio-header">
    <div>
      <h2>Clinical Studio</h2>
      <p class="subtitle">Local-first medical imaging, HL7/FHIR parsing, HIPAA PHI redaction & deterministic calculators.</p>
    </div>
    <span class="safety-badge">LOCAL-ONLY • RESEARCH / DRAFTING SUPPORT</span>
  </div>

  <div class="subtabs">
    {#each SUBTABS as t}
      <button
        class="subtab-btn"
        class:active={subTab === t.id}
        on:click={() => (subTab = t.id)}
      >
        {t.label}
      </button>
    {/each}
  </div>

  {#if subTab === 'dicom'}
    <div class="panel-grid">
      <div class="card">
        <h3>DICOM Controls</h3>
        <label class="field">
          <span>Window / Level Preset</span>
          <select bind:value={dicomPreset}>
            <option value="auto">Auto (DICOM / Percentile)</option>
            <option value="lung">Lung (WC -600, WW 1500)</option>
            <option value="bone">Bone (WC 300, WW 1500)</option>
            <option value="soft_tissue">Soft Tissue (WC 40, WW 400)</option>
            <option value="brain">Brain (WC 40, WW 80)</option>
            <option value="mediastinum">Mediastinum (WC 50, WW 350)</option>
          </select>
        </label>
        <label class="checkbox-row">
          <input type="checkbox" bind:checked={dicomStripPhi} />
          <span>Strip HIPAA PHI tags from metadata</span>
        </label>
        <label class="field">
          <span>Upload .dcm file</span>
          <input type="file" accept=".dcm,application/dicom" on:change={(e) => (dicomFile = e.target.files?.[0] || null)} />
        </label>
        <div class="btn-row">
          <button class="btn primary" on:click={() => renderDicom(null)} disabled={dicomLoading}>
            {dicomLoading ? 'Rendering...' : 'Render DICOM'}
          </button>
          <button class="btn" on:click={() => renderDicom('synthetic_chest_phantom.dcm')} disabled={dicomLoading}>
            Load Synthetic Chest Phantom
          </button>
        </div>
        {#if dicomError}<p class="error">{dicomError}</p>{/if}
        {#if dicomResult}
          <div class="meta-box">
            <div><strong>Modality:</strong> {dicomResult.metadata.modality}</div>
            <div><strong>Window:</strong> {dicomResult.preset} (WC {dicomResult.window_center}, WW {dicomResult.window_width})</div>
            <div><strong>PHI Stripped:</strong> {dicomResult.metadata.phi_stripped ? `Yes (${dicomResult.metadata.stripped_phi_tags.length} tags)` : 'No'}</div>
          </div>
          <button class="btn primary full" on:click={sendDicomToChat}>Send Image to MedGemma Chat</button>
        {/if}
      </div>

      <div class="card preview-card">
        <h3>De-identified Viewport</h3>
        {#if dicomResult}
          <img src={dicomResult.data_url} alt="DICOM preview" class="dicom-img" />
        {:else}
          <div class="empty-state">Load a local .dcm file or click "Load Synthetic Chest Phantom".</div>
        {/if}
      </div>
    </div>
  {:else if subTab === 'records'}
    <div class="panel-grid">
      <div class="card">
        <h3>FHIR R4 / HL7 v2 Input</h3>
        <div class="btn-row">
          <button class="btn" on:click={() => parseRecord('synthetic_fhir_r4_bundle.json')}>Load Sample FHIR R4</button>
          <button class="btn" on:click={() => parseRecord('synthetic_hl7_oru_r01.hl7')}>Load Sample HL7 v2</button>
        </div>
        <label class="checkbox-row">
          <input type="checkbox" bind:checked={recordRedactPhi} />
          <span>Apply HIPAA Safe Harbor PHI Redaction</span>
        </label>
        <textarea bind:value={recordText} rows="10" placeholder="Paste FHIR R4 JSON or HL7 v2 pipe-delimited message..."></textarea>
        <button class="btn primary" on:click={() => parseRecord(null)}>Parse & Redact</button>
        {#if recordError}<p class="error">{recordError}</p>{/if}
      </div>

      <div class="card">
        <h3>Compact Clinical Summary</h3>
        {#if recordResult}
          <div class="meta-box">
            <strong>Format:</strong> {recordResult.format} |
            <strong>Tokens:</strong> {recordResult.tokens.raw_est} → {recordResult.tokens.compact_est}
            ({recordResult.tokens.reduction_pct}% reduction) |
            <strong>PHI Redactions:</strong> {recordResult.counts.phi_redactions}
          </div>
          <pre class="md-preview">{recordResult.summary_markdown}</pre>
          <button class="btn primary full" on:click={sendRecordToChat}>Send Summary to MedGemma Chat</button>
        {:else}
          <div class="empty-state">Parsed summary and token-reduction metrics will appear here.</div>
        {/if}
      </div>
    </div>
  {:else if subTab === 'calc'}
    <div class="panel-grid">
      <div class="card">
        <h3>Deterministic Clinical Calculators</h3>
        <label class="field">
          <span>Calculator</span>
          <select bind:value={selectedCalc}>
            {#each calculators as c}
              <option value={c.id}>{c.title}</option>
            {/each}
          </select>
        </label>
        {#if activeCalcSpec}
          <div class="calc-fields">
            {#each activeCalcSpec.params as p}
              {#if typeof calcParams[p] === 'boolean'}
                <label class="checkbox-row">
                  <input type="checkbox" bind:checked={calcParams[p]} />
                  <span>{p}</span>
                </label>
              {:else if p === 'sex'}
                <label class="field">
                  <span>sex</span>
                  <select bind:value={calcParams[p]}>
                    <option value="female">female</option>
                    <option value="male">male</option>
                  </select>
                </label>
              {:else}
                <label class="field">
                  <span>{p}</span>
                  <input type="number" step="any" bind:value={calcParams[p]} />
                </label>
              {/if}
            {/each}
          </div>
        {/if}
        <button class="btn primary" on:click={executeCalculator}>Calculate</button>
        {#if calcError}<p class="error">{calcError}</p>{/if}
      </div>

      <div class="card">
        <h3>Result</h3>
        {#if calcOutput}
          <pre class="md-preview">{JSON.stringify(calcOutput.result, null, 2)}</pre>
        {:else}
          <div class="empty-state">Deterministic calculation output appears here (zero LLM math).</div>
        {/if}
      </div>
    </div>
  {:else if subTab === 'templates'}
    <div class="tpl-grid">
      {#each templates as tpl}
        <div class="card tpl-card">
          <div class="tpl-head">
            <h3>{tpl.title}</h3>
            <span class="model-pill">{tpl.recommended_model.toUpperCase()}</span>
          </div>
          <p class="tpl-desc">{tpl.description}</p>
          <button class="btn primary" on:click={() => useTemplate(tpl)}>Open in Chat</button>
        </div>
      {/each}
    </div>
  {:else if subTab === 'audio'}
    <div class="panel-grid">
      <div class="card">
        <h3>Medical Dictation Prep (MedGemma E4B)</h3>
        <p class="tpl-desc">Resamples WAV audio to 16 kHz mono 16-bit PCM and trims to ≤ 30 seconds.</p>
        <label class="field">
          <span>Upload .wav file</span>
          <input type="file" accept=".wav,audio/wav" on:change={(e) => (audioFile = e.target.files?.[0] || null)} />
        </label>
        <div class="btn-row">
          <button class="btn primary" on:click={() => prepareAudio(null)}>Prepare WAV</button>
          <button class="btn" on:click={() => prepareAudio('synthetic_dictation_16k.wav')}>Load Sample WAV</button>
        </div>
        {#if audioError}<p class="error">{audioError}</p>{/if}
      </div>

      <div class="card">
        <h3>Prepared E4B Audio</h3>
        {#if audioResult}
          <div class="meta-box">
            <div><strong>Sample Rate:</strong> {audioResult.sample_rate} Hz</div>
            <div><strong>Channels:</strong> {audioResult.channels} (Mono)</div>
            <div><strong>Duration:</strong> {audioResult.duration_seconds}s {audioResult.trimmed_to_max ? '(trimmed to 30s)' : ''}</div>
          </div>
          <audio controls src={audioResult.data_url} style="width: 100%; margin-top: 0.75rem;"></audio>
        {:else}
          <div class="empty-state">Prepared 16 kHz mono WAV preview will appear here.</div>
        {/if}
      </div>
    </div>
  {/if}
</div>

<style>
  .clinical-studio { display: flex; flex-direction: column; gap: 1rem; padding: 0.5rem; }
  .studio-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; flex-wrap: wrap; }
  .studio-header h2 { margin: 0; font-size: 1.25rem; }
  .subtitle { margin: 0.25rem 0 0; opacity: 0.8; font-size: 0.85rem; }
  .safety-badge { font-size: 0.72rem; padding: 0.25rem 0.6rem; border: 1px solid #991b1b; color: #fca5a5; border-radius: 4px; }
  .subtabs { display: flex; gap: 0.5rem; flex-wrap: wrap; border-bottom: 1px solid rgba(255,255,255,0.12); padding-bottom: 0.5rem; }
  .subtab-btn { background: transparent; border: 1px solid rgba(255,255,255,0.18); color: inherit; padding: 0.4rem 0.75rem; border-radius: 4px; cursor: pointer; font-size: 0.85rem; }
  .subtab-btn.active { background: rgba(212, 163, 115, 0.2); border-color: #d4a373; }
  .panel-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }
  .tpl-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; }
  .card { background: rgba(0,0,0,0.25); border: 1px solid rgba(255,255,255,0.12); border-radius: 6px; padding: 1rem; display: flex; flex-direction: column; gap: 0.75rem; }
  .card h3 { margin: 0; font-size: 1rem; }
  .field { display: flex; flex-direction: column; gap: 0.25rem; font-size: 0.85rem; }
  .field input, .field select, textarea { background: rgba(0,0,0,0.35); border: 1px solid rgba(255,255,255,0.2); color: inherit; padding: 0.45rem; border-radius: 4px; font-family: inherit; }
  .checkbox-row { display: flex; align-items: center; gap: 0.5rem; font-size: 0.85rem; }
  .btn-row { display: flex; gap: 0.5rem; flex-wrap: wrap; }
  .btn { padding: 0.45rem 0.85rem; border-radius: 4px; border: 1px solid rgba(255,255,255,0.25); background: rgba(255,255,255,0.06); color: inherit; cursor: pointer; font-size: 0.85rem; }
  .btn.primary { background: #d4a373; color: #1a1612; border-color: #d4a373; font-weight: 600; }
  .btn.full { width: 100%; }
  .meta-box { font-size: 0.8rem; padding: 0.5rem; background: rgba(255,255,255,0.05); border-radius: 4px; }
  .dicom-img { max-width: 100%; max-height: 420px; object-fit: contain; background: #000; border-radius: 4px; }
  .md-preview { white-space: pre-wrap; font-size: 0.82rem; background: rgba(0,0,0,0.35); padding: 0.75rem; border-radius: 4px; max-height: 360px; overflow: auto; }
  .empty-state { opacity: 0.65; font-size: 0.85rem; padding: 2rem 0; text-align: center; }
  .error { color: #f87171; font-size: 0.82rem; margin: 0; }
  .tpl-head { display: flex; justify-content: space-between; align-items: center; }
  .model-pill { font-size: 0.7rem; padding: 0.15rem 0.45rem; border: 1px solid #d4a373; border-radius: 999px; }
  .tpl-desc { font-size: 0.82rem; opacity: 0.85; margin: 0; }
  .calc-fields { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 0.5rem; }
</style>
