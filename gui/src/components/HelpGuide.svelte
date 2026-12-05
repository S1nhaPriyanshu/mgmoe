<script>
  let search = $state('');

  const MODEL_CARDS = [
    {
      badge: 'DAILY DRIVER · START HERE',
      title: 'E4B (Small & Fast)',
      size: '~5.1 GB + 1 GB vision',
      bestFor: 'Everyday medical Q&A, summarizing notes, reading images, or dictating short audio.',
      why: 'Fits completely inside your 8 GB graphics card, so it replies very fast and never squeezes your laptop memory.'
    },
    {
      badge: '16 GB RAM FALLBACK',
      title: '26B Q3 (Smart & Balanced)',
      size: '~12.9 GB',
      bestFor: 'Harder medical reasoning, multi-step tools, and calculations when your laptop has other apps open.',
      why: 'Uses a slightly lighter file format so the brain layers that spill over into normal laptop memory (RAM) fit more comfortably on a 16 GB machine.'
    },
    {
      badge: 'HEAVY MODE',
      title: '26B MoE (Full 4-bit)',
      size: '~17.0 GB',
      bestFor: 'Maximum accuracy on complex medical cases, skin/pathology images, and multi-step reasoning.',
      why: 'Needs ~10 GB of free laptop memory on top of your graphics card. Close heavy apps like Discord or extra browser tabs before running this one.'
    }
  ];

  const GLOSSARY = [
    {
      term: 'GPU Desk (VRAM)',
      category: 'Hardware',
      plain: 'The ultra-fast memory built into your NVIDIA graphics card (8 GB on your laptop). Whatever fits on this desk runs at top speed.',
      tip: 'Think of it like the open books right on top of your wooden study desk.'
    },
    {
      term: 'Host RAM Stacks',
      category: 'Hardware',
      plain: 'Your laptop’s regular system memory (16 GB total). Bigger AI models do not fit on the 8 GB GPU desk alone, so extra parts sit in RAM.',
      tip: 'It is slower than the GPU desk, but still hundreds of times faster than reading from the hard drive (SSD).'
    },
    {
      term: 'Expert Layers (-ncmoe) & The 30 Books',
      category: 'Library Shelf',
      plain: 'The 26B model is built like a team of 128 specialists organized across 30 chapters (books). Only 8 specialists work on any given word.',
      tip: 'Each golden book is one chapter on your fast GPU. Each dark brown book sits in regular RAM. Click or drag books to shift how many stay on the GPU.'
    },
    {
      term: 'Context (8K – 128K)',
      category: 'Settings',
      plain: 'How much conversation history and attached text the AI can remember at once (1,000 tokens ≈ 750 English words).',
      tip: '16K (~12,000 words) is plenty for most visits and keeps memory lean. Only pick 64K or 128K for very long records.'
    },
    {
      term: 'KV Quant (Q8_0, Q4_0, F16)',
      category: 'Settings',
      plain: 'How tightly the AI compresses its short-term working memory while reading your prompt.',
      tip: 'Leave it on Q8_0 (great balance). Switch to Q4_0 if you ever need extra room on the GPU for very long 128K documents.'
    },
    {
      term: 'Vision mmproj',
      category: 'Settings',
      plain: 'An add-on "eye" module that lets MedGemma look at medical images (X-rays, skin photos, charts).',
      tip: 'Turn it off when you only have text questions—it saves ~1 GB of memory.'
    },
    {
      term: 'RAM Verdict (OK / TIGHT / THRASH RISK)',
      category: 'Safety',
      plain: 'A traffic light telling you whether your laptop has enough free memory to hold the offloaded books without slowing to a crawl.',
      tip: 'THRASH RISK means your laptop would have to re-read the AI from your SSD on every word. Close apps or switch to 26B Q3.'
    },
    {
      term: 'MAJFLT/S (Major Page Faults)',
      category: 'Séance CRT',
      plain: 'Counts how many times per second the AI has to fetch data off the SSD instead of fast memory.',
      tip: 'Zero (0) is ideal. If it climbs above 25/s while generating, the owl panics—switch to E4B or 26B Q3.'
    },
    {
      term: 'Thinking Mode & Marginalia',
      category: 'Manuscript',
      plain: 'Lets MedGemma think step-by-step quietly before answering. Those hidden notes are tucked inside a collapsible "Marginalia" box.',
      tip: 'The app automatically hides old thinking notes on follow-up questions so the AI does not waste memory re-reading its own scratchpad.'
    },
    {
      term: 'Decode Speed (tok/s)',
      category: 'Performance',
      plain: 'How many word-pieces ("tokens") the AI writes per second. Around 15–30 tok/s feels smooth and readable; 60+ is very fast.',
      tip: 'You can measure your laptop’s best speed in the Ledger tab using Sweep.'
    },
    {
      term: 'Owl Librarian Moods',
      category: 'Mascot',
      plain: 'SLEEP = model is off. IDLE = model is loaded and waiting. READING = actively writing an answer. PANIC = memory thrash or server error.',
      tip: 'A quick glance at the top-left owl tells you what the engine is doing without reading logs.'
    },
    {
      term: '127.0.0.1 Local Sandbox',
      category: 'Privacy',
      plain: '127.0.0.1 means "this computer only." Your questions, documents, and medical notes never leave your laptop over the internet.',
      tip: 'Once models finish downloading, you can even turn Wi-Fi off and everything still works.'
    }
  ];

  const filteredGlossary = $derived.by(() => {
    const q = search.trim().toLowerCase();
    if (!q) return GLOSSARY;
    return GLOSSARY.filter(
      (g) =>
        g.term.toLowerCase().includes(q) ||
        g.plain.toLowerCase().includes(q) ||
        g.tip.toLowerCase().includes(q) ||
        g.category.toLowerCase().includes(q)
    );
  });
</script>

<section class="help-layout">
  <!-- Hero Quick Start -->
  <div class="parchment-card intro-card">
    <div class="intro-head">
      <div>
        <span class="stamp">READER'S PRIMER</span>
        <h2>How to Use Lamplit Terminal (No Coding Required)</h2>
      </div>
    </div>
    <hr class="ornate-rule" />
    <p class="lead">
      This app lets you run Google's <strong>MedGemma 2</strong> medical AI privately on your own laptop,
      without sending anything to the cloud. Follow these four steps:
    </p>

    <ol class="steps-grid">
      <li>
        <span class="step-num">1</span>
        <div>
          <strong>Pick a Model</strong>
          <p>Go to <em>Library Shelf</em> and choose <strong>E4B</strong> for everyday speed, or <strong>26B Q3 / 26B MoE</strong> for tougher questions.</p>
        </div>
      </li>
      <li>
        <span class="step-num">2</span>
        <div>
          <strong>Download Once</strong>
          <p>If a model isn't on your laptop yet, click <strong>Pull GGUF</strong> in the right-hand <em>Resource Ledger</em> (each file stays saved in <code>models/</code>).</p>
        </div>
      </li>
      <li>
        <span class="step-num">3</span>
        <div>
          <strong>Summon the Server</strong>
          <p>Press the red wax-seal <strong>Summon Server</strong> button. Wait a few seconds in <em>Séance CRT</em> until the status shows <strong>ready</strong> and the owl wakes up.</p>
        </div>
      </li>
      <li>
        <span class="step-num">4</span>
        <div>
          <strong>Ask Questions</strong>
          <p>Open the <em>Manuscript</em> tab, type your medical question or paste de-identified notes, and press <strong>Inscribe</strong>.</p>
        </div>
      </li>
    </ol>

    <div class="safety-note">
      <strong>Clinical Reminder:</strong> MedGemma 2 is a research &amp; developer tool, not a certified medical device. Always verify clinical facts, doses, and decisions with a qualified clinician.
    </div>
  </div>

  <!-- Which Model Should I Pick? -->
  <div class="oak-panel models-guide">
    <h2>Which Model Should I Pick?</h2>
    <div class="model-cards">
      {#each MODEL_CARDS as c}
        <article class="leather-panel m-card">
          <span class="m-badge">{c.badge}</span>
          <h3>{c.title}</h3>
          <p class="m-size">Download size: {c.size}</p>
          <p><strong>Best for:</strong> {c.bestFor}</p>
          <p class="m-why">{c.why}</p>
        </article>
      {/each}
    </div>
  </div>

  <!-- Plain-English Glossary -->
  <div class="parchment-card glossary-card">
    <div class="glossary-head">
      <div>
        <h2>What Every Term &amp; Button Means</h2>
        <p class="sub">Plain-English explanations of every label, slider, and gauge in the app.</p>
      </div>
      <input
        class="search-box"
        type="search"
        bind:value={search}
        placeholder="Filter terms (e.g. VRAM, ncmoe, owl)..."
        aria-label="Filter help terms"
      />
    </div>

    <hr class="ornate-rule" />

    <div class="glossary-grid">
      {#each filteredGlossary as item}
        <article class="g-item">
          <div class="g-top">
            <h3>{item.term}</h3>
            <span class="g-cat">{item.category}</span>
          </div>
          <p>{item.plain}</p>
          <p class="g-tip"><strong>In short:</strong> {item.tip}</p>
        </article>
      {/each}
      {#if filteredGlossary.length === 0}
        <p class="empty">No matching terms for "{search}".</p>
      {/if}
    </div>
  </div>
</section>

<style>
  .help-layout {
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }

  .intro-card,
  .glossary-card,
  .models-guide {
    padding: clamp(0.95rem, 2.2vw, 1.45rem);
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
    margin: 0.3rem 0 0;
    font-family: var(--font-display);
    font-size: clamp(1.35rem, 2.4vw, 1.75rem);
  }

  .intro-card h2,
  .glossary-card h2 {
    color: #241911;
  }

  .models-guide h2 {
    color: var(--brass);
    margin: 0 0 0.8rem;
  }

  .lead {
    margin: 0.4rem 0 0.9rem;
  }

  .steps-grid {
    list-style: none;
    padding: 0;
    margin: 0;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.85rem;
  }

  .steps-grid li {
    display: flex;
    gap: 0.65rem;
    align-items: flex-start;
    padding: 0.75rem;
    border: 1px solid rgba(59, 42, 32, 0.35);
    background: rgba(255, 250, 238, 0.52);
  }

  .steps-grid p {
    margin: 0.25rem 0 0;
    font-size: 0.95rem;
    color: #3a2e22;
  }

  .step-num {
    flex-shrink: 0;
    width: 28px;
    height: 28px;
    display: grid;
    place-items: center;
    background: var(--oxblood);
    color: var(--parchment);
    font-family: var(--font-pixel);
    font-size: 0.9rem;
    border: 2px solid var(--brass);
  }

  .safety-note {
    margin-top: 0.95rem;
    padding: 0.65rem 0.85rem;
    background: rgba(122, 31, 31, 0.1);
    border-left: 4px solid var(--oxblood);
    font-size: 0.95rem;
  }

  .model-cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: 0.9rem;
  }

  .m-card {
    padding: 0.95rem 1.05rem;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
  }

  .m-card h3 {
    margin: 0.15rem 0 0;
    font-family: var(--font-display);
    font-size: 1.3rem;
    color: var(--parchment);
  }

  .m-card p {
    margin: 0;
    font-size: 0.96rem;
  }

  .m-badge {
    width: fit-content;
    font-family: var(--font-pixel);
    font-size: 0.7rem;
    padding: 0.12rem 0.45rem;
    background: var(--ink-night);
    border: 1px solid var(--brass);
    color: var(--candle);
  }

  .m-size {
    font-family: var(--font-typewriter);
    font-size: 0.84rem !important;
    color: var(--brass);
  }

  .m-why {
    color: var(--parchment-dim);
  }

  .glossary-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 0.75rem;
  }

  .sub {
    margin: 0.2rem 0 0;
    color: #4f4030;
    font-style: italic;
  }

  .search-box {
    min-width: min(290px, 100%);
    flex: 0 1 320px;
    padding: 0.45rem 0.65rem;
    font-family: var(--font-typewriter);
    font-size: 0.9rem;
    background: rgba(255, 252, 245, 0.85);
    color: #1f1913;
    border: 2px solid var(--brass-dark);
  }

  .glossary-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
    gap: 0.85rem;
  }

  .g-item {
    padding: 0.8rem 0.9rem;
    border: 1px solid rgba(59, 42, 32, 0.32);
    background: rgba(255, 250, 238, 0.5);
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
  }

  .g-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
  }

  .g-top h3 {
    margin: 0;
    font-family: var(--font-display);
    font-size: 1.15rem;
    color: var(--oxblood);
  }

  .g-cat {
    flex-shrink: 0;
    font-family: var(--font-pixel);
    font-size: 0.68rem;
    padding: 0.08rem 0.4rem;
    border: 1px solid #8a7b66;
    color: #4f4030;
  }

  .g-item p {
    margin: 0;
    font-size: 0.95rem;
  }

  .g-tip {
    color: #47392b;
    font-size: 0.9rem !important;
    border-top: 1px dashed rgba(59, 42, 32, 0.25);
    padding-top: 0.3rem;
  }

  .empty {
    font-style: italic;
    color: #544637;
  }
</style>
