<script>
  import { gsap } from 'gsap';

  let { mood = 'idle', label = '' } = $props();
  let spriteEl;

  const FRAMES = {
    idle: 0,
    sleep: 1,
    reading: 2,
    panic: 3
  };

  const MOOD_CAPTIONS = {
    sleep: 'Slumbering (server off)',
    idle: 'At the desk (server ready)',
    reading: 'Consulting the stacks...',
    panic: 'Thrash alert! Check RAM'
  };

  $effect(() => {
    const idx = FRAMES[mood] ?? 0;
    if (spriteEl && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      gsap.fromTo(
        spriteEl,
        { scaleX: 1.15, scaleY: 0.85 },
        { scaleX: 1, scaleY: 1, duration: 0.28, ease: 'back.out(2.2)' }
      );
    }
    void idx;
  });

  const frameIndex = $derived(FRAMES[mood] ?? 0);
</script>

<div class="owl-wrap" title={MOOD_CAPTIONS[mood] || mood}>
  <div
    bind:this={spriteEl}
    class="owl-sprite"
    style="background-position: -{frameIndex * 92}px 0px;"
    role="img"
    aria-label={MOOD_CAPTIONS[mood] || mood}
  ></div>
  <div class="owl-caption">
    <span class="mood-badge mood-{mood}">{mood.toUpperCase()}</span>
    <span class="caption-text">{label || MOOD_CAPTIONS[mood]}</span>
  </div>
</div>

<style>
  .owl-wrap {
    display: flex;
    align-items: center;
    gap: 0.75rem;
  }

  .owl-sprite {
    width: 92px;
    height: 92px;
    flex-shrink: 0;
    background-image: url('/assets/mascot/owl_sheet.png');
    background-repeat: no-repeat;
    background-size: 368px 92px;
    image-rendering: pixelated;
    /* Soft candle-glow halo so dark outlines stay crisp against #16130f */
    filter: drop-shadow(0 0 6px rgba(255, 179, 71, 0.35));
    transform-origin: bottom center;
  }

  .owl-caption {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
  }

  .mood-badge {
    display: inline-block;
    width: fit-content;
    font-family: var(--font-pixel);
    font-size: 0.72rem;
    padding: 0.1rem 0.45rem;
    border: 1px solid var(--brass);
    background: var(--oak);
    color: var(--brass);
  }

  .mood-badge.mood-reading {
    color: var(--candle);
    border-color: var(--candle);
  }

  .mood-badge.mood-panic {
    background: var(--oxblood);
    color: var(--parchment);
    border-color: #e88;
  }

  .mood-badge.mood-idle {
    color: var(--phosphor);
    border-color: var(--sage);
  }

  .caption-text {
    font-family: var(--font-typewriter);
    font-size: 0.8rem;
    color: var(--parchment-dim);
  }
</style>
