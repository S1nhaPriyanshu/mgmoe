<script>
  import { gsap } from 'gsap';
  import { playClick, playSeal } from '../lib/sfx.js';

  let {
    models = [],
    plan = null,
    geometry = null,
    serverStatus = null,
    selectedModel = $bindable('e4b'),
    ctxLen = $bindable(16384),
    kvType = $bindable('q8_0'),
    vision = $bindable(false),
    ncmoeOverride = $bindable(null),
    busy = false,
    onReplan,
    onStart,
    onStop,
    onPull
  } = $props();

  let sealEl = $state();
  let pulling = $state(false);
  let pullError = $state('');

  const activeModelMeta = $derived(models.find((m) => m.key === selectedModel));
  const vramPct = $derived(
    plan && plan.usable_vram_mib > 0
      ? Math.min(100, Math.round((plan.vram_total_mib / plan.usable_vram_mib) * 100))
      : 0
  );
  const ramPct = $derived(
    plan && plan.ram_available_mib > 0
      ? Math.min(100, Math.round((plan.ram_total_needed_mib / plan.ram_available_mib) * 100))
      : 0
  );

  function selectModel(key) {
    selectedModel = key;
    ncmoeOverride = null;
    playClick();
    onReplan?.();
  }

  function moveBookToShelf(layerIdx, target) {
    // Book idx 0..(gpu-1) live on GPU desk; idx gpu..29 live in RAM stacks.
    const nextNcmoe = target === 'gpu'
      ? Math.max(0, (plan?.total_layers ?? 30) - (layerIdx + 1))
      : Math.min(plan?.total_layers ?? 30, (plan?.total_layers ?? 30) - layerIdx);
    ncmoeOverride = nextNcmoe;
    playClick();
    onReplan?.();
  }

  function handleDrop(e, target) {
    e.preventDefault();
    const raw = e.dataTransfer?.getData('text/plain');
    const idx = Number(raw);
    if (!Number.isNaN(idx)) moveBookToShelf(idx, target);
  }

  async function stampAndLaunch() {
    playSeal();
    if (sealEl && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      gsap.fromTo(
        sealEl,
        { scale: 1.35, rotate: -8 },
        { scale: 1, rotate: 0, duration: 0.35, ease: 'back.out(2.4)' }
      );
    }
    await onStart?.();
  }

  async function triggerPull() {
    pulling = true;
    pullError = '';
    try {
      await onPull?.(selectedModel);
    } catch (e) {
      pullError = e.message;
    } finally {
      pulling = false;
    }
  }
</script>

<section class="shelf-layout">
  <header class="oak-panel control-bar">
    <div class="model-tabs">
      {#each models as m}
        <button
          class="btn-retro"
          class:active={selectedModel === m.key}
          onclick={() => selectModel(m.key)}
        >
          <img
            src={m.is_moe ? '/assets/icons/pixelarticons/book-open.svg' : '/assets/icons/pixelarticons/zap.svg'}
            alt=""
            class={selectedModel === m.key ? 'pixel-icon-dark' : 'pixel-icon'}
          />
          <span>{m.key === 'e4b' ? 'E4B · Daily Driver' : m.key === '26b' ? '26B MoE · Heavy' : '26B Q3 · 16G Fallback'}</span>
        </button>
      {/each}
    </div>

    <div class="tuning-row">
      <label class="field">
        <span>Context</span>
        <select bind:value={ctxLen} onchange={() => onReplan?.()}>
          <option value={8192}>8K</option>
          <option value={16384}>16K</option>
          <option value={32768}>32K</option>
          <option value={65536}>64K</option>
          <option value={131072}>128K</option>
        </select>
      </label>

      <label class="field">
        <span>KV Quant</span>
        <select bind:value={kvType} onchange={() => onReplan?.()}>
          <option value="q8_0">Q8_0</option>
          <option value="q4_0">Q4_0</option>
          <option value="f16">F16</option>
        </select>
      </label>

      <label class="field check">
        <input type="checkbox" bind:checked={vision} onchange={() => onReplan?.()} />
        <span>Vision mmproj</span>
      </label>

      {#if plan?.is_moe}
        <label class="field slider-field">
          <span>-ncmoe: <strong>{plan.cpu_expert_layers}</strong></span>
          <input
            type="range"
            min="0"
            max={plan.total_layers}
            value={plan.cpu_expert_layers}
            oninput={(e) => {
              ncmoeOverride = Number(e.currentTarget.value);
              onReplan?.();
            }}
          />
        </label>
      {/if}
    </div>
  </header>

  <div class="grid-two">
    <!-- Left: Interactive Bookshelf -->
    <div class="oak-panel shelf-panel">
      {#if plan?.is_moe}
        <div class="shelf-head">
          <h2>The Expert Library Shelf (30 Routed Layers)</h2>
          <span class="subnote">Drag or click a volume to shift the GPU / RAM split</span>
        </div>

        <div
          class="desk-shelf gpu-shelf"
          role="region"
          aria-label="GPU Desk Shelf"
          ondragover={(e) => e.preventDefault()}
          ondrop={(e) => handleDrop(e, 'gpu')}
        >
          <div class="shelf-label">
            <span>GPU Desk (VRAM · {plan.gpu_expert_layers} volumes)</span>
            <span class="mono-num">{plan.vram_experts_mib.toFixed(0)} MiB</span>
          </div>
          <div class="books-row">
            {#each Array(plan.gpu_expert_layers) as _, i}
              <button
                class="book-spine gpu-book"
                draggable="true"
                ondragstart={(e) => e.dataTransfer?.setData('text/plain', String(i))}
                onclick={() => moveBookToShelf(i, 'ram')}
                title={`Layer ${i} (~${geometry?.expert_layer_mib?.[i] ?? 481} MiB) · click to move to RAM`}
              >
                <span class="book-num">{i + 1}</span>
              </button>
            {/each}
            {#if plan.gpu_expert_layers === 0}
              <span class="empty-shelf">No expert layers pinned to GPU (-ncmoe 30)</span>
            {/if}
          </div>
        </div>

        <div
          class="desk-shelf ram-shelf"
          class:thrash={plan.ram_verdict === 'thrash_risk'}
          role="region"
          aria-label="RAM Stacks Shelf"
          ondragover={(e) => e.preventDefault()}
          ondrop={(e) => handleDrop(e, 'ram')}
        >
          <div class="shelf-label">
            <span>Host RAM Stacks ({plan.cpu_expert_layers} volumes)</span>
            <span class="mono-num">{(plan.ram_experts_mib / 1024).toFixed(2)} GiB</span>
          </div>
          <div class="books-row">
            {#each Array(plan.cpu_expert_layers) as _, j}
              {@const idx = plan.gpu_expert_layers + j}
              <button
                class="book-spine ram-book"
                draggable="true"
                ondragstart={(e) => e.dataTransfer?.setData('text/plain', String(idx))}
                onclick={() => moveBookToShelf(idx, 'gpu')}
                title={`Layer ${idx} (~${geometry?.expert_layer_mib?.[idx] ?? 481} MiB) · click to pull onto GPU`}
              >
                <span class="book-num">{idx + 1}</span>
              </button>
            {/each}
          </div>
        </div>
      {:else if plan}
        <div class="shelf-head">
          <h2>MedGemma 2 E4B — Resident Desk Folio</h2>
          <span class="subnote">Dense 42-layer edge model · runs wholly inside 8 GB VRAM</span>
        </div>
        <div class="e4b-card">
          <div class="folio-badge">DAILY DRIVER</div>
          <p>
            All 42 layers remain resident on your RTX 4070 Laptop GPU.
            KV sharing across 18 layers keeps a {ctxLen.toLocaleString()}-token {kvType.toUpperCase()} window at
            <strong>{plan.vram_kv_mib} MiB</strong>.
          </p>
          <p class="mono-note">
            Supports text, vision ({vision ? 'mmproj enabled on GPU' : 'mmproj off'}), and prerecorded 16 kHz audio.
          </p>
        </div>

        <div class="desk-map">
          <div class="shelf-label">
            <span>8 GB VRAM Desk Allocation</span>
            <span class="mono-num">{plan.vram_total_mib.toFixed(0)} / {plan.usable_vram_mib} MiB usable</span>
          </div>
          <div class="segmented-bar" aria-label="VRAM allocation breakdown">
            <span
              class="seg seg-base"
              style="width: {Math.min(100, (plan.vram_non_expert_mib / Math.max(1, plan.usable_vram_mib)) * 100)}%"
              title="Base weights"
            ></span>
            {#if plan.vram_mmproj_mib > 0}
              <span
                class="seg seg-vision"
                style="width: {Math.min(100, (plan.vram_mmproj_mib / Math.max(1, plan.usable_vram_mib)) * 100)}%"
                title="Vision mmproj"
              ></span>
            {/if}
            <span
              class="seg seg-kv"
              style="width: {Math.min(100, (plan.vram_kv_mib / Math.max(1, plan.usable_vram_mib)) * 100)}%"
              title="KV cache"
            ></span>
            <span
              class="seg seg-scratch"
              style="width: {Math.min(100, (plan.vram_scratch_mib / Math.max(1, plan.usable_vram_mib)) * 100)}%"
              title="Compute scratch"
            ></span>
          </div>
          <div class="cap-pills">
            <span class="cap-pill">Text · 128K Max</span>
            <span class="cap-pill">Vision · Radiographs &amp; Slides</span>
            <span class="cap-pill">Audio · 16 kHz Dictation (&le;30s)</span>
          </div>
        </div>
      {/if}

      {#if plan}
        <div class="command-preview crt-screen">
          <code>$ {plan.cli_preview.join(' ')}</code>
        </div>
      {/if}
    </div>

    <!-- Right: Gauges, Verdicts, and Wax Seal Launch -->
    <aside class="leather-panel gauge-panel">
      <h3>Resource Ledger</h3>

      {#if plan}
        <div class="gauge-block">
          <div class="gauge-head">
            <span>VRAM Budget (RTX 4070)</span>
            <span class="mono-num">{plan.vram_total_mib.toFixed(0)} / {plan.usable_vram_mib} MiB</span>
          </div>
          <div class="meter-track">
            <div
              class="meter-fill"
              class:danger={!plan.vram_fits}
              class:warn={plan.vram_fits && vramPct > 88}
              style="width: {vramPct}%"
            ></div>
          </div>
          <div class="breakdown">
            <span>Base: {plan.vram_non_expert_mib}M</span>
            <span>Experts: {plan.vram_experts_mib}M</span>
            <span>KV: {plan.vram_kv_mib}M</span>
            <span>Scratch: {plan.vram_scratch_mib}M</span>
          </div>
        </div>

        <div class="gauge-block">
          <div class="gauge-head">
            <span>Host RAM Offload</span>
            <span class="mono-num">{(plan.ram_total_needed_mib / 1024).toFixed(2)} / {(plan.ram_available_mib / 1024).toFixed(2)} GiB</span>
          </div>
          <div class="meter-track">
            <div
              class="meter-fill"
              class:warn={plan.ram_verdict === 'tight'}
              class:danger={plan.ram_verdict === 'thrash_risk'}
              style="width: {ramPct}%"
            ></div>
          </div>
          <div class="verdict-row">
            <span>Verdict:</span>
            <span class="verdict-pill {plan.ram_verdict}">{plan.ram_verdict.replace('_', ' ').toUpperCase()}</span>
          </div>
        </div>

        {#if plan.warnings.length > 0}
          <ul class="warning-list">
            {#each plan.warnings as w}
              <li>{w}</li>
            {/each}
          </ul>
        {/if}

        <div class="launch-actions">
          {#if activeModelMeta?.files?.downloading && !activeModelMeta?.files?.downloaded}
            <div class="dl-progress-box">
              <div class="dl-head">
                <span>Downloading {selectedModel}...</span>
                <span class="mono-num">{(activeModelMeta.files.partial_mib / 1024).toFixed(2)} GiB fetched</span>
              </div>
              <div class="dl-bar-track"><div class="dl-bar-sweep"></div></div>
            </div>
          {:else if !activeModelMeta?.files?.downloaded}
            <button class="btn-retro" disabled={pulling} onclick={triggerPull}>
              <img src="/assets/icons/pixelarticons/download.svg" alt="" class="pixel-icon" />
              <span>{pulling ? 'Starting Hugging Face pull...' : `Pull ${selectedModel} GGUF`}</span>
            </button>
            {#if pullError}
              <p class="err-txt">{pullError}</p>
            {/if}
          {/if}

          <div class="seal-row">
            <button
              bind:this={sealEl}
              class="btn-wax"
              disabled={busy || !activeModelMeta?.files?.downloaded || !plan.vram_fits}
              onclick={stampAndLaunch}
            >
              <img src="/assets/icons/pixelarticons/fire.svg" alt="" class="pixel-icon" />
              <span>{serverStatus?.state === 'ready' && serverStatus?.model_key === selectedModel ? 'Re-Summon' : 'Summon Server'}</span>
            </button>

            {#if serverStatus && serverStatus.state !== 'stopped'}
              <button class="btn-retro danger" onclick={() => onStop?.()}>
                <img src="/assets/icons/pixelarticons/power.svg" alt="" class="pixel-icon" />
                <span>Extinguish</span>
              </button>
            {/if}
          </div>
        </div>
      {/if}
    </aside>
  </div>
</section>

<style>
  .shelf-layout {
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }

  .control-bar {
    padding: 0.85rem 1rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
  }

  .model-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
  }

  .tuning-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.85rem;
  }

  .field {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-family: var(--font-typewriter);
    font-size: 0.85rem;
    color: var(--parchment-dim);
  }

  .field select {
    background: var(--ink-night);
    color: var(--parchment);
    border: 1px solid var(--brass);
    font-family: var(--font-pixel);
    padding: 0.25rem 0.45rem;
  }

  .slider-field input[type='range'] {
    accent-color: var(--brass);
    width: 110px;
  }

  .grid-two {
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr);
    gap: 1rem;
  }

  @media (max-width: 980px) {
    .grid-two {
      grid-template-columns: minmax(0, 1fr);
    }
  }

  .shelf-panel,
  .gauge-panel {
    min-width: 0;
    padding: 1rem 1.15rem;
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
  }

  .shelf-head h2,
  .gauge-panel h3 {
    margin: 0;
    font-family: var(--font-display);
    color: var(--brass);
    letter-spacing: 0.03em;
  }

  .subnote {
    font-style: italic;
    color: var(--parchment-dim);
    font-size: 0.95rem;
  }

  .desk-shelf {
    padding: 0.75rem;
    background: rgba(18, 14, 11, 0.78);
    border: 2px solid var(--brass-dark);
    border-bottom: 6px solid #4c3726;
    border-radius: 3px;
  }

  .desk-shelf.thrash {
    border-color: var(--oxblood-bright);
    background: rgba(65, 16, 16, 0.35);
  }

  .shelf-label {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-typewriter);
    font-size: 0.84rem;
    color: var(--parchment-dim);
    margin-bottom: 0.55rem;
  }

  .mono-num {
    font-family: var(--font-pixel);
    color: var(--candle);
  }

  .books-row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    min-height: 54px;
    align-items: flex-end;
  }

  .book-spine {
    width: 24px;
    height: 48px;
    border: 1px solid #0e0b09;
    box-shadow: 2px 2px 0 #090705;
    cursor: grab;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: transform 90ms ease;
    padding: 0;
  }

  .book-spine:hover {
    transform: translateY(-5px);
  }

  .gpu-book {
    background: linear-gradient(180deg, #b88c3a, #7d5b22);
    color: #16130f;
  }

  .ram-book {
    background: linear-gradient(180deg, #6b3528, #462017);
    color: var(--parchment);
  }

  .book-num {
    font-family: var(--font-pixel);
    font-size: 0.7rem;
  }

  .empty-shelf {
    font-family: var(--font-typewriter);
    font-size: 0.85rem;
    color: var(--parchment-dim);
  }

  .e4b-card {
    padding: 1rem;
    background: rgba(22, 19, 15, 0.7);
    border: 1px dashed var(--brass);
  }

  .desk-map {
    padding: 0.75rem;
    background: rgba(18, 14, 11, 0.78);
    border: 1px solid var(--brass-dark);
    display: flex;
    flex-direction: column;
    gap: 0.55rem;
  }

  .segmented-bar {
    height: 20px;
    display: flex;
    background: #100d0a;
    border: 2px solid var(--brass-dark);
    overflow: hidden;
  }

  .seg {
    height: 100%;
    border-right: 1px solid #16130f;
  }
  .seg-base { background: var(--brass); }
  .seg-vision { background: var(--candle); }
  .seg-kv { background: var(--sage); }
  .seg-scratch { background: #6b4b38; }

  .cap-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
  }

  .cap-pill {
    font-family: var(--font-pixel);
    font-size: 0.74rem;
    padding: 0.18rem 0.5rem;
    border: 1px solid var(--brass-dark);
    background: rgba(59, 42, 32, 0.45);
    color: var(--parchment);
  }

  .dl-progress-box {
    padding: 0.6rem 0.75rem;
    background: rgba(18, 14, 11, 0.85);
    border: 1px solid var(--brass);
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
  }

  .dl-head {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-typewriter);
    font-size: 0.82rem;
  }

  .dl-bar-track {
    height: 10px;
    background: #120f0c;
    border: 1px solid var(--brass-dark);
    overflow: hidden;
  }

  .dl-bar-sweep {
    width: 40%;
    height: 100%;
    background: repeating-linear-gradient(90deg, var(--candle) 0 8px, var(--brass) 8px 16px);
    animation: dl-slide 1.3s linear infinite;
  }

  @keyframes dl-slide {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(260%); }
  }

  .folio-badge {
    display: inline-block;
    font-family: var(--font-pixel);
    font-size: 0.75rem;
    padding: 0.15rem 0.5rem;
    background: var(--sage);
    color: var(--ink-night);
    margin-bottom: 0.5rem;
  }

  .mono-note {
    font-family: var(--font-typewriter);
    font-size: 0.85rem;
    color: var(--parchment-dim);
  }

  .command-preview {
    padding: 0.65rem 0.8rem;
    font-size: 0.96rem;
    max-width: 100%;
    white-space: pre-wrap;
    word-break: break-word;
  }

  .gauge-block {
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
  }

  .gauge-head {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-typewriter);
    font-size: 0.85rem;
  }

  .breakdown {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    font-family: var(--font-pixel);
    font-size: 0.75rem;
    color: var(--parchment-dim);
  }

  .verdict-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-family: var(--font-typewriter);
    font-size: 0.85rem;
  }

  .verdict-pill {
    font-family: var(--font-pixel);
    font-size: 0.75rem;
    padding: 0.1rem 0.5rem;
    border: 1px solid currentColor;
  }

  .verdict-pill.ok {
    color: var(--phosphor);
  }
  .verdict-pill.tight {
    color: var(--candle);
  }
  .verdict-pill.thrash_risk {
    color: #ff9a9a;
    background: var(--oxblood);
  }

  .warning-list {
    margin: 0;
    padding-left: 1.15rem;
    font-size: 0.92rem;
    color: #f4c68c;
  }

  .launch-actions {
    margin-top: auto;
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
  }

  .seal-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem;
    align-items: center;
  }

  .err-txt {
    color: #ff9c9c;
    font-family: var(--font-typewriter);
    font-size: 0.85rem;
    margin: 0;
  }
  @media (max-width: 640px) {
    .book-spine {
      width: 21px;
      height: 42px;
    }
    .seal-row {
      flex-direction: column;
      align-items: stretch;
    }
    .gauge-head {
      flex-wrap: wrap;
      gap: 0.25rem;
    }
  }
</style>
