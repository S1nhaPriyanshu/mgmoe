<script>
  let { logs = [], serverStatus = null, gpu = null, ram = null, onOpenChat } = $props();
  let boxEl;

  $effect(() => {
    void logs.length;
    if (boxEl) {
      boxEl.scrollTop = boxEl.scrollHeight;
    }
  });
</script>

<section class="oak-panel seance-wrap">
  <div class="seance-head">
    <div>
      <h2>The Séance Monitor (llama-server)</h2>
      <span class="subnote">Live loopback telemetry &amp; page-fault thrash guard</span>
    </div>

    <div class="stat-strip">
      <div class="stat-box">
        <span class="lbl">STATE</span>
        <span class="val">{serverStatus?.state ?? 'stopped'}</span>
      </div>
      <div class="stat-box">
        <span class="lbl">DECODE</span>
        <span class="val">{serverStatus?.last_tok_s ? `${serverStatus.last_tok_s} tok/s` : '—'}</span>
      </div>
      <div class="stat-box" class:alert={serverStatus?.thrashing}>
        <span class="lbl">MAJFLT/S</span>
        <span class="val">{serverStatus?.majflt_rate ?? 0}</span>
      </div>
      <div class="stat-box">
        <span class="lbl">VRAM FREE</span>
        <span class="val">{gpu?.memory_free_mib ?? '—'} MiB</span>
      </div>
      <div class="stat-box">
        <span class="lbl">RAM FREE</span>
        <span class="val">{ram ? `${(ram.available_mib / 1024).toFixed(1)} GiB` : '—'}</span>
      </div>
      {#if serverStatus?.state === 'ready'}
        <button class="btn-retro active" type="button" onclick={() => onOpenChat?.()}>
          <img src="/assets/icons/pixelarticons/feather.svg" alt="" class="pixel-icon-dark" />
          <span>Open Chat</span>
        </button>
      {/if}
    </div>
  </div>

  <div
    bind:this={boxEl}
    class="crt-screen crt-log"
    class:crt-power-on={serverStatus?.state === 'starting' || serverStatus?.state === 'ready'}
  >
    {#if logs.length === 0}
      <div class="crt-empty">
        &gt; Terminal dormant. Summon E4B or 26B MoE from The Library Shelf to stream output...
      </div>
    {:else}
      {#each logs as line}
        <div class="crt-line">{line}</div>
      {/each}
    {/if}
  </div>
</section>

<style>
  .seance-wrap {
    padding: 1rem 1.2rem;
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
  }

  .seance-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.8rem;
  }

  h2 {
    margin: 0;
    font-family: var(--font-display);
    color: var(--brass);
  }

  .subnote {
    font-style: italic;
    color: var(--parchment-dim);
    font-size: 0.94rem;
  }

  .stat-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
  }

  .stat-box {
    background: var(--ink-night);
    border: 1px solid var(--brass-dark);
    padding: 0.3rem 0.6rem;
    display: flex;
    flex-direction: column;
  }

  .stat-box.alert {
    border-color: var(--oxblood-bright);
    background: #3d1212;
  }

  .lbl {
    font-family: var(--font-pixel);
    font-size: 0.65rem;
    color: var(--parchment-dim);
  }

  .val {
    font-family: var(--font-crt);
    font-size: 1.15rem;
    color: var(--candle);
  }

  .crt-log {
    height: clamp(260px, 52vh, 460px);
    overflow-y: auto;
    padding: 0.85rem 1rem;
  }

  .crt-line {
    white-space: pre-wrap;
    word-break: break-word;
  }

  .crt-empty {
    opacity: 0.75;
  }
</style>
