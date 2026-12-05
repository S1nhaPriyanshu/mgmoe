<script>
  import { gsap } from 'gsap';
  import { apiPost } from '../lib/api.js';

  let {
    selectedModel = '26b',
    ctxLen = 16384,
    profiles = {},
    history = [],
    onBenchComplete
  } = $props();

  let running = $state(false);
  let err = $state('');
  let sparkPathEl = $state();

  const latestRun = $derived(history[0] ?? null);
  const trials = $derived(latestRun?.trials ?? []);

  const sparkPoints = $derived.by(() => {
    if (!trials.length) return '';
    const w = 380;
    const h = 76;
    const vals = trials.map((t) => t.tg_tok_s || 0);
    const maxV = Math.max(1, ...vals);
    return vals
      .map((v, i) => {
        const x = trials.length === 1 ? w / 2 : (i / (trials.length - 1)) * (w - 20) + 10;
        const y = h - 10 - (v / maxV) * (h - 22);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  });

  $effect(() => {
    void sparkPoints;
    if (sparkPathEl && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      const len = sparkPathEl.getTotalLength?.() || 400;
      gsap.fromTo(
        sparkPathEl,
        { strokeDasharray: len, strokeDashoffset: len },
        { strokeDashoffset: 0, duration: 0.9, ease: 'power2.out' }
      );
    }
  });

  async function runBench() {
    running = true;
    err = '';
    try {
      await apiPost('/api/bench', { model_key: selectedModel, ctx_len: ctxLen });
      await onBenchComplete?.();
    } catch (e) {
      err = e.message;
    } finally {
      running = false;
    }
  }
</script>

<section class="parchment-card ledger-wrap">
  <div class="ledger-head">
    <div>
      <h2>The Auto-Tune Ledger</h2>
      <span class="sub">Sweeps <code>llama-bench</code> over <code>-ncmoe ± 2</code> &amp; P-core thread counts, guarding against major page faults</span>
    </div>
    <button class="btn-retro" disabled={running} onclick={runBench}>
      <img src="/assets/icons/pixelarticons/chart-line.svg" alt="" class="pixel-icon" />
      <span>{running ? 'Benchmarking...' : `Sweep ${selectedModel}`}</span>
    </button>
  </div>

  <hr class="ornate-rule" />

  {#if err}
    <p class="err">{err}</p>
  {/if}

  {#if Object.keys(profiles).length > 0}
    <div class="profiles-row">
      {#each Object.entries(profiles) as [k, p]}
        <div class="profile-chip">
          <strong>{k}</strong> · -ncmoe {p.ncmoe}, -t {p.threads} → <span>{p.tg_tok_s} tok/s</span>
        </div>
      {/each}
    </div>
  {/if}

  {#if trials.length > 0}
    <div class="spark-box">
      <svg viewBox="0 0 380 80" width="380" height="80" aria-label="Decode speed sparkline">
        <polyline
          bind:this={sparkPathEl}
          fill="none"
          stroke="#7a1f1f"
          stroke-width="2.5"
          stroke-linecap="round"
          stroke-linejoin="round"
          points={sparkPoints}
        />
      </svg>
    </div>

    <div class="table-scroll">
      <table>
        <thead>
          <tr><th>-ncmoe</th><th>Threads</th><th>Prefill (tok/s)</th><th>Decode (tok/s)</th><th>MajFlt</th><th>Status</th></tr>
        </thead>
        <tbody>
          {#each trials as t}
            <tr class:best={latestRun?.best && t.ncmoe === latestRun.best.ncmoe && t.threads === latestRun.best.threads}>
              <td class="mono">{t.ncmoe}</td>
              <td class="mono">{t.threads}</td>
              <td class="mono">{t.pp_tok_s}</td>
              <td class="mono">{t.tg_tok_s}</td>
              <td class="mono">{t.majflt}</td>
              <td class="mono">{t.thrashing ? 'THRASH' : 'CLEAN'}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {:else}
    <p class="empty">No benchmark sweeps recorded yet. Pull a checkpoint first, then run Sweep.</p>
  {/if}
</section>

<style>
  .ledger-wrap {
    padding: clamp(0.95rem, 2.2vw, 1.45rem);
    display: flex;
    flex-direction: column;
    gap: 0.8rem;
  }

  .ledger-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
  }

  h2 {
    margin: 0;
    font-family: var(--font-display);
    color: #241911;
  }

  .sub {
    font-size: 0.92rem;
    color: #4f4030;
  }

  .profiles-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
  }

  .profile-chip {
    font-family: var(--font-typewriter);
    font-size: 0.85rem;
    padding: 0.3rem 0.65rem;
    border: 1px solid var(--brass-dark);
    background: rgba(255, 250, 238, 0.6);
  }

  .spark-box {
    background: rgba(255, 250, 238, 0.55);
    border: 1px solid rgba(59, 42, 32, 0.35);
    padding: 0.4rem;
    width: fit-content;
    max-width: 100%;
  }

  .spark-box svg {
    display: block;
    width: min(380px, 100%);
    height: auto;
  }

  .table-scroll {
    width: 100%;
    overflow-x: auto;
  }

  table {
    width: 100%;
    border-collapse: collapse;
  }

  th,
  td {
    text-align: left;
    padding: 0.42rem 0.5rem;
    border-bottom: 1px solid rgba(59, 42, 32, 0.25);
  }

  tr.best {
    background: rgba(197, 160, 89, 0.25);
    font-weight: 700;
  }

  .mono {
    font-family: var(--font-typewriter);
  }

  .err {
    color: var(--oxblood);
    font-family: var(--font-typewriter);
  }

  .empty {
    font-style: italic;
    color: #4f4030;
  }
</style>
