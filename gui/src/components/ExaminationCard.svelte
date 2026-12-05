<script>
  let { probe = null, onRefresh } = $props();
</script>

<section class="parchment-card exam-card">
  <div class="card-top">
    <div>
      <span class="stamp">SPECIMEN DOSSIER</span>
      <h2>Workstation Examination</h2>
    </div>
    <button class="btn-retro" onclick={() => onRefresh?.()}>
      <img src="/assets/icons/pixelarticons/reload.svg" alt="" class="pixel-icon" />
      <span>Re-Probe</span>
    </button>
  </div>

  <hr class="ornate-rule" />

  {#if probe}
    <div class="dossier-grid">
      <div class="entry">
        <h4>Graphics Processor</h4>
        <p class="type-val">{probe.gpu.name}</p>
        <p class="sub">
          {probe.gpu.memory_free_mib} MiB free / {probe.gpu.memory_total_mib} MiB total · Driver {probe.gpu.driver_version}
        </p>
      </div>

      <div class="entry">
        <h4>Host Memory</h4>
        <p class="type-val">{(probe.ram.available_mib / 1024).toFixed(2)} GiB free / {(probe.ram.total_mib / 1024).toFixed(2)} GiB total</p>
        <p class="sub">Swap: {probe.ram.swap_free_mib} / {probe.ram.swap_total_mib} MiB</p>
      </div>

      <div class="entry">
        <h4>Processor &amp; P-Cores</h4>
        <p class="type-val">{probe.cpu.model_name}</p>
        <p class="sub">P-core threads pinned via taskset: [{probe.cpu.p_core_cpus.join(', ')}]</p>
      </div>

      <div class="entry">
        <h4>llama.cpp Runtime</h4>
        <p class="type-val">{probe.llama.found ? 'Installed (CUDA Prebuilt)' : 'Not Installed'}</p>
        <p class="sub">
          {probe.llama.devices.join(' · ') || 'No CUDA device string reported'} · {probe.llama.supported_flags.length} flags verified
        </p>
      </div>
    </div>

    <div class="flags-box">
      <h4>Detected Safety &amp; Offload Flags</h4>
      <div class="flag-chips">
        {#each ['--n-cpu-moe', '-ncmoe', '--no-op-offload', '--fit', '--no-mmproj-offload', '-fa', '-ctk', '--jinja'] as flag}
          {@const ok = probe.llama.supported_flags.includes(flag)}
          <span class="chip" class:ok>{ok ? '✓' : '✗'} {flag}</span>
        {/each}
      </div>
    </div>

    <div class="models-box">
      <h4>Local Vault Checkpoints</h4>
      <div class="table-scroll">
        <table>
          <thead>
            <tr><th>Key</th><th>Checkpoint</th><th>Role</th><th>Disk Status</th></tr>
          </thead>
          <tbody>
            {#each probe.models as m}
              <tr>
                <td class="mono">{m.key}</td>
                <td>{m.display_name}</td>
                <td>{m.role}</td>
                <td class="mono">
                  {#if m.downloaded}
                    {m.gguf_size_mib} MiB
                  {:else if m.downloading}
                    Downloading ({(m.partial_mib / 1024).toFixed(2)} GiB)
                  {:else}
                    Not downloaded
                  {/if}
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </div>
  {:else}
    <p class="type-val">Reading machine ledger...</p>
  {/if}
</section>

<style>
  .exam-card {
    padding: clamp(0.95rem, 2.2vw, 1.45rem);
  }

  .card-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.75rem;
  }

  .table-scroll {
    width: 100%;
    overflow-x: auto;
  }

  .stamp {
    font-family: var(--font-pixel);
    font-size: 0.72rem;
    padding: 0.1rem 0.45rem;
    border: 2px solid var(--oxblood);
    color: var(--oxblood);
    letter-spacing: 0.08em;
  }

  h2 {
    margin: 0.35rem 0 0;
    font-family: var(--font-display);
    font-size: 1.75rem;
    color: #241911;
  }

  .dossier-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 1rem;
    margin-top: 0.6rem;
  }

  .entry {
    padding: 0.7rem 0.85rem;
    border: 1px solid rgba(59, 42, 32, 0.35);
    background: rgba(255, 250, 238, 0.42);
  }

  .entry h4,
  .flags-box h4,
  .models-box h4 {
    margin: 0 0 0.25rem;
    font-family: var(--font-display);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 0.85rem;
    color: var(--oxblood);
  }

  .type-val {
    margin: 0;
    font-family: var(--font-typewriter);
    font-size: 0.98rem;
  }

  .sub {
    margin: 0.2rem 0 0;
    font-size: 0.92rem;
    color: #4b3d2d;
  }

  .flags-box,
  .models-box {
    margin-top: 1rem;
  }

  .flag-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
  }

  .chip {
    font-family: var(--font-pixel);
    font-size: 0.78rem;
    padding: 0.18rem 0.5rem;
    border: 1px solid #8a7b66;
    color: #6b5d4d;
  }

  .chip.ok {
    border-color: #2d5528;
    background: rgba(125, 143, 105, 0.22);
    color: #1f3c1b;
  }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.96rem;
  }

  th,
  td {
    text-align: left;
    padding: 0.42rem 0.5rem;
    border-bottom: 1px solid rgba(59, 42, 32, 0.25);
  }

  .mono {
    font-family: var(--font-typewriter);
  }
</style>
