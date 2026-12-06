<script>
  import { onMount } from 'svelte';
  import { fade } from 'svelte/transition';
  import { apiGet, apiPost, wsUrl } from './lib/api.js';
  import { isSoundEnabled, playClick, setSoundEnabled } from './lib/sfx.js';
  import OwlMascot from './components/OwlMascot.svelte';
  import EmberCanvas from './components/EmberCanvas.svelte';
  import LibraryShelf from './components/LibraryShelf.svelte';
  import ExaminationCard from './components/ExaminationCard.svelte';
  import SeanceTerminal from './components/SeanceTerminal.svelte';
  import ManuscriptChat from './components/ManuscriptChat.svelte';
  import ClinicalStudio from './components/ClinicalStudio.svelte';
  import LedgerBench from './components/LedgerBench.svelte';
  import SpecimenGallery from './components/SpecimenGallery.svelte';
  import HelpGuide from './components/HelpGuide.svelte';

  let tab = $state('shelf');
  let probe = $state(null);
  let models = $state([]);
  let selectedModel = $state('e4b');
  let ctxLen = $state(16384);
  let kvType = $state('q8_0');
  let vision = $state(false);
  let ncmoeOverride = $state(null);
  let plan = $state(null);
  let geometry = $state(null);
  let busy = $state(false);

  let serverStatus = $state({ state: 'stopped' });
  let liveGpu = $state(null);
  let liveRam = $state(null);
  let owlMood = $state('sleep');
  let logs = $state([]);
  let profiles = $state({});
  let benchHistory = $state([]);
  let toast = $state('');
  let soundOn = $state(isSoundEnabled());
  let appShutdown = $state(false);
  let clinicalHandoff = $state(null);

  const e4bDownloaded = $derived(Boolean(models.find((m) => m.key === 'e4b')?.files?.downloaded));
  const anyDownloading = $derived(models.some((m) => m.files?.downloading));

  const TABS = [
    { id: 'shelf', label: 'Library Shelf', icon: 'book-open.svg' },
    { id: 'chat', label: 'Chat', icon: 'feather.svg' },
    { id: 'clinical', label: 'Clinical Studio', icon: 'heart.svg' },
    { id: 'seance', label: 'Séance CRT', icon: 'terminal.svg' },
    { id: 'exam', label: 'Examination', icon: 'cpu.svg' },
    { id: 'bench', label: 'Ledger', icon: 'chart-line.svg' },
    { id: 'specimen', label: 'Specimen', icon: 'sparkles.svg' },
    { id: 'help', label: 'Help', icon: 'info-box.svg' }
  ];

  async function refreshAll() {
    const [p, m, prof] = await Promise.all([
      apiGet('/api/probe'),
      apiGet('/api/models'),
      apiGet('/api/profiles')
    ]);
    probe = p;
    models = m.models;
    profiles = prof.profiles;
    benchHistory = prof.history;
    await recomputePlan();
  }

  async function recomputePlan() {
    const res = await apiPost('/api/plan', {
      model_key: selectedModel,
      ctx_len: ctxLen,
      kv_type: kvType,
      vision,
      ncmoe_override: ncmoeOverride
    });
    plan = res.plan;
    geometry = res.geometry;
  }

  async function handleStart() {
    busy = true;
    toast = '';
    try {
      const res = await apiPost('/api/start', {
        model_key: selectedModel,
        ctx_len: ctxLen,
        kv_type: kvType,
        vision,
        ncmoe_override: ncmoeOverride
      });
      serverStatus = res.status;
      tab = 'seance';
    } catch (e) {
      toast = e.message;
    } finally {
      busy = false;
    }
  }

  async function handleStop() {
    playClick();
    const res = await apiPost('/api/stop');
    serverStatus = res.status;
  }

  async function quickSummonE4B() {
    busy = true;
    toast = '';
    selectedModel = 'e4b';
    ncmoeOverride = null;
    try {
      await recomputePlan();
      await handleStart();
    } catch (e) {
      toast = e.message;
    } finally {
      busy = false;
    }
  }

  function toggleSound() {
    soundOn = !soundOn;
    setSoundEnabled(soundOn);
  }

  function switchTab(id) {
    tab = id;
    playClick();
  }

  async function handleQuitApp() {
    playClick();
    try {
      await apiPost('/api/shutdown');
    } catch {
      // server may close socket immediately
    }
    appShutdown = true;
    serverStatus = { state: 'stopped' };
    owlMood = 'sleep';
  }

  async function handlePull(modelKey) {
    await apiPost('/api/pull', { model_key: modelKey, include_mmproj: true });
    // Poll pull status until download completes.
    while (true) {
      await new Promise((r) => setTimeout(r, 1500));
      const st = await apiGet('/api/pull');
      if (st.error) throw new Error(st.error);
      if (!st.active) break;
    }
    await refreshAll();
  }

  onMount(() => {
    refreshAll().catch((e) => (toast = e.message));

    const logWs = new WebSocket(wsUrl('/ws/logs'));
    logWs.onmessage = (ev) => {
      logs = [...logs.slice(-450), ev.data];
    };

    const telWs = new WebSocket(wsUrl('/ws/telemetry'));
    telWs.onmessage = (ev) => {
      const data = JSON.parse(ev.data);
      serverStatus = data.server;
      liveGpu = data.gpu;
      liveRam = data.ram;
      owlMood = data.owl_mood;
    };

    const pollTimer = setInterval(() => {
      if (anyDownloading) {
        apiGet('/api/models')
          .then((m) => {
            models = m.models;
          })
          .catch(() => {});
      }
    }, 10000);

    return () => {
      clearInterval(pollTimer);
      logWs.close();
      telWs.close();
    };
  });
</script>

<!-- Hidden SVG filter for ink-bleed text reveals -->
<svg width="0" height="0" style="position:absolute;pointer-events:none;" aria-hidden="true">
  <filter id="ink-bleed">
    <feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="3" result="noise" />
    <feDisplacementMap in="SourceGraphic" in2="noise" scale="16" xChannelSelector="R" yChannelSelector="G" />
  </filter>
</svg>

<EmberCanvas active={owlMood === 'reading'} />

<div class="study-backdrop">
  <div class="shell">
    <header class="topbar oak-panel">
      <div class="brand">
        <OwlMascot mood={owlMood} />
        <div>
          <h1>mgmoe · Lamplit Terminal</h1>
          <p class="tagline">MedGemma 2 E4B &amp; 26B MoE Orchestrator · 127.0.0.1 Local Sandbox</p>
        </div>
      </div>

      <div class="top-right">
        <div class="status-strip">
          <span class="status-pill state-{serverStatus?.state ?? 'stopped'}">
            {serverStatus?.model_key ? `${serverStatus.model_key.toUpperCase()} · ` : ''}{(serverStatus?.state ?? 'stopped').toUpperCase()}
          </span>
          {#if liveGpu?.available}
            <span class="telemetry-mini">VRAM {liveGpu.memory_free_mib}M free</span>
          {/if}
          {#if liveRam}
            <span class="telemetry-mini">RAM {(liveRam.available_mib / 1024).toFixed(1)}G free</span>
          {/if}
          {#if serverStatus && serverStatus.state !== 'stopped'}
            <button class="btn-retro danger mini-btn" onclick={handleStop} title="Stop llama-server">
              <img src="/assets/icons/pixelarticons/power.svg" alt="" class="pixel-icon" />
              <span>Extinguish</span>
            </button>
          {/if}
          <button class="btn-retro mini-btn" onclick={toggleSound} title="Toggle retro UI sound effects">
            <img
              src={`/assets/icons/pixelarticons/${soundOn ? 'volume-2.svg' : 'volume-x.svg'}`}
              alt=""
              class="pixel-icon"
            />
            <span>{soundOn ? 'SFX On' : 'SFX Off'}</span>
          </button>
          <button
            class="btn-retro danger mini-btn"
            onclick={handleQuitApp}
            title="Stop AI model and shut down mgmoe"
          >
            <img src="/assets/icons/pixelarticons/close.svg" alt="" class="pixel-icon" />
            <span>Quit</span>
          </button>
        </div>

        <nav class="nav-tabs" aria-label="Primary Views">
          {#each TABS as t}
            <button
              class="btn-retro"
              class:active={tab === t.id}
              onclick={() => switchTab(t.id)}
            >
              <img
                src={`/assets/icons/pixelarticons/${t.icon}`}
                alt=""
                class={tab === t.id ? 'pixel-icon-dark' : 'pixel-icon'}
              />
              <span>{t.label}</span>
            </button>
          {/each}
        </nav>
      </div>
    </header>

    {#if toast}
      <div class="toast">{toast}</div>
    {/if}

    <main class="stage">
      {#if appShutdown}
        <section class="parchment-card" style="padding: 1.5rem; text-align: center;">
          <h2 style="font-family: var(--font-display); margin: 0 0 0.5rem; color: var(--oxblood);">
            Lamplit Terminal Extinguished
          </h2>
          <p style="margin: 0;">
            <code>llama-server</code> has been stopped and GPU/RAM freed. You may close this browser tab.
          </p>
        </section>
      {:else}
        {#key tab}
        <div in:fade={{ duration: 150 }}>
          {#if tab === 'shelf'}
            <LibraryShelf
              {models}
              {plan}
              {geometry}
              {serverStatus}
              bind:selectedModel
              bind:ctxLen
              bind:kvType
              bind:vision
              bind:ncmoeOverride
              {busy}
              onReplan={recomputePlan}
              onStart={handleStart}
              onStop={handleStop}
              onPull={handlePull}
            />
          {:else if tab === 'chat'}
            <ManuscriptChat
              {serverStatus}
              visionEnabled={vision}
              {e4bDownloaded}
              {busy}
              initialHandoff={clinicalHandoff}
              onHandoffConsumed={() => (clinicalHandoff = null)}
              onQuickSummonE4B={quickSummonE4B}
            />
          {:else if tab === 'clinical'}
            <ClinicalStudio
              onHandoff={(detail) => {
                clinicalHandoff = detail;
                tab = 'chat';
              }}
            />
          {:else if tab === 'seance'}
            <SeanceTerminal
              {logs}
              {serverStatus}
              gpu={liveGpu}
              ram={liveRam}
              onOpenChat={() => switchTab('chat')}
            />
          {:else if tab === 'exam'}
            <ExaminationCard {probe} onRefresh={refreshAll} />
          {:else if tab === 'bench'}
            <LedgerBench
              {selectedModel}
              {ctxLen}
              {profiles}
              history={benchHistory}
              onBenchComplete={refreshAll}
            />
          {:else if tab === 'specimen'}
            <SpecimenGallery />
          {:else if tab === 'help'}
            <HelpGuide />
          {/if}
        </div>
        {/key}
      {/if}
    </main>
  </div>
</div>

<style>
  .shell {
    width: 100%;
    max-width: 1320px;
    margin: 0 auto;
    padding: clamp(0.6rem, 1.8vw, 1.25rem);
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }

  .topbar {
    padding: clamp(0.5rem, 1.2vw, 0.72rem) clamp(0.7rem, 1.6vw, 1.05rem);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.7rem;
  }

  .brand {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.85rem;
    min-width: 0;
  }

  .brand h1 {
    margin: 0;
    font-family: var(--font-display);
    font-size: clamp(1.3rem, 2.3vw, 1.75rem);
    color: var(--parchment);
    letter-spacing: 0.03em;
  }

  .tagline {
    margin: 0;
    font-family: var(--font-typewriter);
    font-size: clamp(0.74rem, 1.1vw, 0.82rem);
    color: var(--brass);
  }

  .nav-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
  }

  .top-right {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.55rem;
  }

  .status-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
  }

  .status-pill,
  .telemetry-mini {
    font-family: var(--font-pixel);
    font-size: 0.74rem;
    padding: 0.16rem 0.5rem;
    background: var(--ink-night);
    border: 1px solid var(--brass-dark);
    color: var(--parchment-dim);
  }

  .status-pill.state-ready {
    color: var(--phosphor);
    border-color: var(--sage);
  }

  .status-pill.state-starting {
    color: var(--candle);
    border-color: var(--candle);
  }

  .status-pill.state-error {
    color: #ff9a9a;
    background: var(--oxblood);
  }

  .mini-btn {
    padding: 0.22rem 0.55rem;
    font-size: 0.76rem;
  }

  @media (max-width: 720px) {
    .topbar {
      flex-direction: column;
      align-items: stretch;
    }
    .top-right {
      align-items: stretch;
    }
    .nav-tabs {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    }
    .nav-tabs :global(.btn-retro) {
      justify-content: center;
    }
  }

  .toast {
    padding: 0.65rem 0.9rem;
    background: var(--oxblood);
    border: 2px solid #e69090;
    font-family: var(--font-typewriter);
  }
</style>
