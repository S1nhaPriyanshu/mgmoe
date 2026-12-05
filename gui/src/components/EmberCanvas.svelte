<script>
  import { onMount } from 'svelte';

  let { active = false } = $props();
  let canvasEl = $state();

  onMount(() => {
    const canvas = canvasEl;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let raf = 0;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const particles = Array.from({ length: 24 }, () => ({
      x: Math.random() * window.innerWidth,
      y: Math.random() * window.innerHeight,
      vy: 0.35 + Math.random() * 0.75,
      vx: (Math.random() - 0.5) * 0.35,
      size: 1.5 + Math.random() * 2.2,
      alpha: 0.25 + Math.random() * 0.55
    }));

    function resize() {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    }
    resize();
    window.addEventListener('resize', resize);

    function tick() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (active && !reduced) {
        for (const p of particles) {
          p.y -= p.vy;
          p.x += p.vx + Math.sin(p.y * 0.02) * 0.22;
          if (p.y < -10) {
            p.y = canvas.height + 10;
            p.x = Math.random() * canvas.width;
          }
          ctx.fillStyle = `rgba(255, 179, 71, ${p.alpha})`;
          ctx.fillRect(Math.round(p.x), Math.round(p.y), p.size, p.size);
        }
      }
      raf = requestAnimationFrame(tick);
    }
    raf = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
    };
  });
</script>

<canvas
  bind:this={canvasEl}
  class="ember-layer"
  class:visible={active}
  aria-hidden="true"
></canvas>

<style>
  .ember-layer {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 2;
    opacity: 0;
    transition: opacity 400ms ease;
  }

  .ember-layer.visible {
    opacity: 1;
  }

  @media (prefers-reduced-motion: reduce) {
    .ember-layer {
      display: none;
    }
  }
</style>
