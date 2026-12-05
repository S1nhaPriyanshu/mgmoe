<script>
  import OwlMascot from './OwlMascot.svelte';

  let demoMood = $state('idle');
  let crtOn = $state(true);
  let inkTick = $state(0);

  const SWATCHES = [
    { name: '--ink-night', hex: '#16130f' },
    { name: '--oak', hex: '#2a211a' },
    { name: '--leather', hex: '#3b2a20' },
    { name: '--parchment', hex: '#e9dfc7' },
    { name: '--brass', hex: '#c5a059' },
    { name: '--oxblood', hex: '#7a1f1f' },
    { name: '--sage', hex: '#7d8f69' },
    { name: '--phosphor', hex: '#9cff8a' },
    { name: '--candle', hex: '#ffb347' }
  ];
</script>

<section class="gallery-wrap">
  <div class="oak-panel panel">
    <h2>Lamplit Terminal — Style Specimen</h2>
    <p class="sub">Dark Academia surfaces (70%) paired with Retro Playful motion &amp; feedback (30%).</p>

    <div class="swatches">
      {#each SWATCHES as s}
        <div class="swatch">
          <div class="chip" style="background: {s.hex};"></div>
          <span class="sname">{s.name}</span>
          <span class="shex">{s.hex}</span>
        </div>
      {/each}
    </div>
  </div>

  <div class="pair">
    <div class="oak-panel panel">
      <h3>Librarian Mascot States</h3>
      <OwlMascot mood={demoMood} />
      <div class="btn-row">
        {#each ['sleep', 'idle', 'reading', 'panic'] as m}
          <button class="btn-retro" class:active={demoMood === m} onclick={() => (demoMood = m)}>
            {m}
          </button>
        {/each}
      </div>
    </div>

    <div class="parchment-card panel">
      <h3>Buttons, Typography &amp; Ink Bleed</h3>
      <p class="disp-sample">Cormorant Garamond · Scholar's Folio</p>
      <p class="type-sample">Special Elite · Specimen No. 26B-A4B</p>
      {#key inkTick}
        <p class="ink-reveal">
          Ink settles into parchment grain via SVG fractal turbulence displacement.
        </p>
      {/key}
      <div class="btn-row">
        <button class="btn-retro" onclick={() => (inkTick += 1)}>Replay Ink Bleed</button>
        <button class="btn-wax">Wax Seal CTA</button>
        <button class="btn-retro" onclick={() => (crtOn = !crtOn)}>Toggle CRT</button>
      </div>
    </div>
  </div>

  {#if crtOn}
    <div class="crt-screen crt-power-on crt-demo">
      &gt; VT323 PHOSPHOR READY · PIXELIFY SANS METERS · SCANLINE OVERLAY ACTIVE
    </div>
  {/if}
</section>

<style>
  .gallery-wrap {
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }

  .panel {
    min-width: 0;
    padding: 1.1rem 1.25rem;
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
  }

  h2,
  h3 {
    margin: 0;
    font-family: var(--font-display);
  }

  .oak-panel h2,
  .oak-panel h3 {
    color: var(--brass);
  }

  .sub {
    margin: 0;
    font-style: italic;
    color: var(--parchment-dim);
  }

  .swatches {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(120px, 1fr));
    gap: 0.65rem;
  }

  .swatch {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
    background: var(--ink-night);
    border: 1px solid var(--brass-dark);
    padding: 0.45rem;
  }

  .chip {
    height: 30px;
    border: 1px solid rgba(255, 255, 255, 0.15);
  }

  .sname {
    font-family: var(--font-pixel);
    font-size: 0.74rem;
    color: var(--parchment);
  }

  .shex {
    font-family: var(--font-typewriter);
    font-size: 0.78rem;
    color: var(--parchment-dim);
  }

  .pair {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 1rem;
  }

  @media (max-width: 860px) {
    .pair {
      grid-template-columns: minmax(0, 1fr);
    }
  }

  .btn-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    align-items: center;
  }

  .disp-sample {
    margin: 0;
    font-family: var(--font-display);
    font-size: 1.45rem;
    font-weight: 700;
  }

  .type-sample {
    margin: 0;
    font-family: var(--font-typewriter);
    color: var(--oxblood);
  }

  .crt-demo {
    padding: 0.85rem 1rem;
  }
</style>
