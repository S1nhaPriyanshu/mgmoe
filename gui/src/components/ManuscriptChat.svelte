<script>
  import { splitThoughts } from '../lib/api.js';
  import { playAlert, playClick, playSeal } from '../lib/sfx.js';

  let {
    serverStatus = null,
    visionEnabled = false,
    e4bDownloaded = false,
    busy = false,
    initialHandoff = null,
    onHandoffConsumed = null,
    onQuickSummonE4B
  } = $props();

  let messages = $state([]);
  let prompt = $state('');
  let attachedImage = $state(null); // { name, dataUrl }

  $effect(() => {
    if (initialHandoff) {
      if (initialHandoff.prompt) prompt = initialHandoff.prompt;
      if (initialHandoff.imageDataUrl) {
        attachedImage = { name: 'clinical-dicom.png', dataUrl: initialHandoff.imageDataUrl };
      }
      onHandoffConsumed?.();
    }
  });
  let enableThinking = $state(true);
  let streaming = $state(false);
  let lastTokS = $state(0);
  let errorMsg = $state('');
  let copiedIdx = $state(-1);
  let dragOver = $state(false);
  let fileInputEl = $state();
  let abortCtrl = null;

  const SAMPLE_PROMPTS = [
    {
      label: 'Synthetic FHIR Summary',
      text: 'Summarize this synthetic patient record into 3 concise clinical bullets and flag any abnormal labs: 64yo, creatinine 1.8 mg/dL, K+ 5.3 mEq/L, HbA1c 8.4%, on lisinopril 20 mg daily and metformin 1000 mg BID.'
    },
    {
      label: 'Clinical Calculation',
      text: 'Calculate the anion gap and corrected sodium for: Na 130 mEq/L, Cl 96 mEq/L, HCO3 14 mEq/L, glucose 460 mg/dL. Show each step clearly.'
    },
    {
      label: 'Radiology Findings',
      text: 'Describe key findings, differential considerations, and recommended follow-up for the attached medical image.'
    }
  ];

  function escapeHtml(str) {
    return str
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#39;');
  }

  /** Lightweight XSS-safe Markdown renderer for clinical replies. */
  function renderMarkdown(md) {
    if (!md) return '';
    let html = escapeHtml(md);
    // Fenced code blocks
    html = html.replace(/```[\w]*\n([\s\S]*?)```/g, (_, code) => `<pre class="md-pre"><code>${code}</code></pre>`);
    // Inline code
    html = html.replace(/`([^`\n]+)`/g, '<code class="md-code">$1</code>');
    // Bold & italic
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
    // Headings
    html = html.replace(/^### (.+)$/gm, '<h4 class="md-h">$1</h4>');
    html = html.replace(/^## (.+)$/gm, '<h3 class="md-h">$1</h3>');
    // Bullet lists
    html = html.replace(/(?:^(?:\*|-)\s+.+(?:\n|$))+/gm, (block) => {
      const items = block
        .trim()
        .split('\n')
        .map((line) => `<li>${line.replace(/^(?:\*|-)\s+/, '')}</li>`)
        .join('');
      return `<ul class="md-ul">${items}</ul>`;
    });
    return html;
  }

  function readImageFile(file) {
    if (!file || !file.type.startsWith('image/')) {
      errorMsg = 'Please attach a valid image file (PNG, JPG, WebP).';
      return;
    }
    errorMsg = '';
    const reader = new FileReader();
    reader.onload = () => {
      attachedImage = { name: file.name, dataUrl: String(reader.result) };
      playClick();
    };
    reader.readAsDataURL(file);
  }

  function handleDrop(e) {
    e.preventDefault();
    dragOver = false;
    const file = e.dataTransfer?.files?.[0];
    if (file) readImageFile(file);
  }

  function clearChat() {
    if (streaming) abortCtrl?.abort();
    messages = [];
    attachedImage = null;
    errorMsg = '';
    lastTokS = 0;
    playClick();
  }

  function stopStreaming() {
    abortCtrl?.abort();
    playClick();
  }

  async function copyMessage(idx, text) {
    try {
      await navigator.clipboard.writeText(text);
      copiedIdx = idx;
      playClick();
      setTimeout(() => {
        if (copiedIdx === idx) copiedIdx = -1;
      }, 1500);
    } catch {
      errorMsg = 'Clipboard permission denied by browser.';
    }
  }

  function handleKeydown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  }

  async function sendPrompt() {
    const text = prompt.trim();
    if ((!text && !attachedImage) || streaming) return;
    if (serverStatus?.state !== 'ready') return;

    errorMsg = '';
    const imgSnapshot = attachedImage;
    prompt = '';
    attachedImage = null;
    playClick();

    // Per MedGemma 2 multimodal ordering: image_url comes BEFORE text.
    const userApiContent = imgSnapshot
      ? [
          { type: 'image_url', image_url: { url: imgSnapshot.dataUrl } },
          { type: 'text', text: text || 'Describe the attached medical image.' }
        ]
      : text;

    const nextHistory = [
      ...messages,
      {
        role: 'user',
        content: text || '(attached image)',
        apiContent: userApiContent,
        image: imgSnapshot
      }
    ];
    messages = [...nextHistory, { role: 'assistant', content: '', raw: '', thought: '' }];
    streaming = true;
    abortCtrl = new AbortController();
    const t0 = performance.now();
    let chunks = 0;

    try {
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: abortCtrl.signal,
        body: JSON.stringify({
          model: serverStatus?.model_key || 'medgemma-2',
          stream: true,
          enable_thinking: enableThinking,
          messages: nextHistory.map((m) => ({
            role: m.role,
            content: m.apiContent ?? m.content
          }))
        })
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || res.statusText);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let rawAcc = '';
      let reasoningAcc = '';
      let reportedTokS = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const body = line.slice(6).trim();
          if (body === '[DONE]') continue;
          try {
            const parsed = JSON.parse(body);
            const deltaObj = parsed?.choices?.[0]?.delta;
            const deltaContent = deltaObj?.content || '';
            const deltaReasoning = deltaObj?.reasoning_content || '';
            if (parsed?.timings?.predicted_per_second) {
              reportedTokS = Number(parsed.timings.predicted_per_second);
            }
            if (deltaContent || deltaReasoning) {
              rawAcc += deltaContent;
              reasoningAcc += deltaReasoning;
              chunks += 1;
              const { visible, thought } = splitThoughts(rawAcc);
              const combinedThought = [reasoningAcc.trim(), thought].filter(Boolean).join('\n\n');
              messages[messages.length - 1] = {
                role: 'assistant',
                content: visible,
                raw: rawAcc,
                thought: combinedThought
              };
            }
          } catch {
            // ignore partial JSON keepalives
          }
        }
      }
      const elapsed = Math.max(0.1, (performance.now() - t0) / 1000);
      lastTokS = Number((reportedTokS ?? chunks / elapsed).toFixed(1));
    } catch (e) {
      if (e.name !== 'AbortError') {
        errorMsg = e.message;
        playAlert();
        if (!messages[messages.length - 1]?.content) {
          messages = messages.slice(0, -1);
        }
      }
    } finally {
      streaming = false;
      abortCtrl = null;
    }
  }
</script>

<section class="parchment-card manuscript-wrap">
  <header class="ms-head">
    <div>
      <h2>The Clinical Manuscript</h2>
      <span class="sub">
        Local loopback OpenAI proxy · strips <code>&lt;|channel&gt;thought</code> blocks from multi-turn history
      </span>
    </div>
    <div class="ms-controls">
      <label class="think-toggle">
        <input type="checkbox" bind:checked={enableThinking} />
        <span>Thinking Mode</span>
      </label>
      <span class="margin-speed">{lastTokS > 0 ? `${lastTokS} tok/s` : '— tok/s'}</span>
      {#if messages.length > 0}
        <button class="btn-retro small" type="button" onclick={clearChat} title="Clear conversation">
          <img src="/assets/icons/pixelarticons/trash.svg" alt="" class="pixel-icon" />
          <span>New Folio</span>
        </button>
      {/if}
    </div>
  </header>

  <hr class="ornate-rule" />

  {#if serverStatus?.state !== 'ready'}
    <div class="dormant-banner">
      <span>
        <strong>Server is asleep.</strong> Summon a model from <em>Library Shelf</em> to start chatting.
      </span>
      {#if e4bDownloaded}
        <button
          class="btn-wax small-seal"
          type="button"
          disabled={busy || serverStatus?.state === 'starting'}
          onclick={() => {
            playSeal();
            onQuickSummonE4B?.();
          }}
        >
          <img src="/assets/icons/pixelarticons/fire.svg" alt="" class="pixel-icon" />
          <span>{busy || serverStatus?.state === 'starting' ? 'Summoning E4B...' : 'Summon E4B Now'}</span>
        </button>
      {/if}
    </div>
  {/if}

  <div class="pages">
    {#if messages.length === 0}
      <div class="empty-ms">
        <p>
          Ask a clinical question, paste de-identified FHIR/lab notes, or drop a medical image below.
          Try a sample prompt:
        </p>
        <div class="sample-chips">
          {#each SAMPLE_PROMPTS as sp}
            <button
              class="sample-chip"
              type="button"
              onclick={() => {
                prompt = sp.text;
                playClick();
              }}
            >
              {sp.label}
            </button>
          {/each}
        </div>
      </div>
    {:else}
      {#each messages as msg, i}
        <article class="entry entry-{msg.role} ink-reveal">
          <div class="entry-head">
            <span class="entry-role">{msg.role === 'user' ? 'INQUIRY' : 'MEDGEMMA 2'}</span>
            {#if msg.role === 'assistant' && msg.content}
              <button
                class="copy-btn"
                type="button"
                onclick={() => copyMessage(i, msg.content)}
                title="Copy answer"
              >
                <img src="/assets/icons/pixelarticons/copy.svg" alt="" class="pixel-icon-dark" />
                <span>{copiedIdx === i ? 'Copied' : 'Copy'}</span>
              </button>
            {/if}
          </div>

          {#if msg.image}
            <img class="msg-thumb" src={msg.image.dataUrl} alt={msg.image.name} />
          {/if}

          {#if msg.thought}
            <details class="marginalia">
              <summary>Marginalia (hidden thought trace)</summary>
              <pre>{msg.thought}</pre>
            </details>
          {/if}
          {#if msg.role === 'assistant'}
            <div class="entry-body">{@html renderMarkdown(msg.content) || (streaming ? '...' : '')}</div>
          {:else}
            <div class="entry-body">{msg.content}</div>
          {/if}
        </article>
      {/each}
    {/if}
  </div>

  {#if attachedImage && !visionEnabled}
    <p class="vision-warn">
      Note: <strong>Vision mmproj</strong> is currently off in Library Shelf. Turn it on and Re-Summon if the server rejects images.
    </p>
  {/if}

  {#if errorMsg}
    <p class="err">{errorMsg}</p>
  {/if}

  <form
    class="composer"
    class:drag-over={dragOver}
    ondragover={(e) => {
      e.preventDefault();
      dragOver = true;
    }}
    ondragleave={() => (dragOver = false)}
    ondrop={handleDrop}
    onsubmit={(e) => {
      e.preventDefault();
      sendPrompt();
    }}
  >
    <input
      bind:this={fileInputEl}
      type="file"
      accept="image/*"
      class="hidden-file"
      onchange={(e) => {
        const f = e.currentTarget.files?.[0];
        if (f) readImageFile(f);
        e.currentTarget.value = '';
      }}
    />

    <div class="composer-main">
      {#if attachedImage}
        <div class="attachment-pill">
          <img src={attachedImage.dataUrl} alt={attachedImage.name} />
          <span>{attachedImage.name}</span>
          <button
            type="button"
            class="remove-img"
            onclick={() => (attachedImage = null)}
            title="Remove image"
          >
            <img src="/assets/icons/pixelarticons/close.svg" alt="Remove" class="pixel-icon" />
          </button>
        </div>
      {/if}
      <textarea
        bind:value={prompt}
        onkeydown={handleKeydown}
        rows="3"
        placeholder={serverStatus?.state === 'ready'
          ? 'Type a question (Enter to send, Shift+Enter for newline) or drop an image...'
          : 'Server is asleep — summon it first.'}
        disabled={streaming}
      ></textarea>
    </div>

    <div class="composer-actions">
      <button
        class="btn-retro"
        type="button"
        onclick={() => fileInputEl?.click()}
        disabled={streaming}
        title="Attach medical image (X-ray, slide, photo)"
      >
        <img src="/assets/icons/pixelarticons/image.svg" alt="" class="pixel-icon" />
        <span>Image</span>
      </button>

      {#if streaming}
        <button class="btn-retro danger" type="button" onclick={stopStreaming}>
          <img src="/assets/icons/pixelarticons/stop.svg" alt="" class="pixel-icon" />
          <span>Stop</span>
        </button>
      {:else}
        <button
          class="btn-retro"
          type="submit"
          disabled={serverStatus?.state !== 'ready' || (!prompt.trim() && !attachedImage)}
        >
          <img src="/assets/icons/pixelarticons/feather.svg" alt="" class="pixel-icon" />
          <span>Inscribe</span>
        </button>
      {/if}
    </div>
  </form>
</section>

<style>
  .manuscript-wrap {
    padding: clamp(0.85rem, 2vw, 1.35rem);
    display: flex;
    flex-direction: column;
    gap: 0.7rem;
    min-height: 440px;
    height: calc(100vh - 185px);
    max-height: 760px;
  }

  .ms-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
  }

  h2 {
    margin: 0;
    font-family: var(--font-display);
    font-size: clamp(1.35rem, 2.3vw, 1.65rem);
    color: #241911;
  }

  .sub {
    font-size: 0.92rem;
    color: #4f4030;
  }

  .ms-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.7rem;
  }

  .think-toggle {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-family: var(--font-typewriter);
    font-size: 0.85rem;
  }

  .margin-speed {
    font-family: var(--font-pixel);
    font-size: 0.85rem;
    padding: 0.2rem 0.5rem;
    border: 1px solid #3b2a20;
    background: rgba(59, 42, 32, 0.12);
  }

  .btn-retro.small {
    padding: 0.3rem 0.65rem;
    font-size: 0.8rem;
  }

  .dormant-banner {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.65rem;
    padding: 0.65rem 0.85rem;
    border: 1px dashed var(--oxblood);
    background: rgba(122, 31, 31, 0.08);
  }

  .small-seal {
    padding: 0.42rem 0.95rem;
    font-size: 0.86rem;
  }

  .pages {
    flex: 1 1 auto;
    min-height: 100px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 0.85rem;
    padding-right: 0.35rem;
  }

  .empty-ms {
    font-style: italic;
    color: #544637;
  }

  .sample-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.6rem;
    font-style: normal;
  }

  .sample-chip {
    font-family: var(--font-pixel);
    font-size: 0.78rem;
    padding: 0.32rem 0.65rem;
    background: rgba(59, 42, 32, 0.12);
    color: #241911;
    border: 1px solid var(--brass-dark);
    cursor: pointer;
  }

  .sample-chip:hover {
    background: rgba(197, 160, 89, 0.3);
  }

  .entry {
    padding: 0.75rem 0.95rem;
    border-left: 3px solid var(--brass-dark);
    background: rgba(255, 252, 244, 0.45);
  }

  .entry-user {
    border-left-color: var(--oxblood);
    background: rgba(235, 223, 198, 0.55);
  }

  .entry-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.25rem;
  }

  .entry-role {
    font-family: var(--font-pixel);
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    color: var(--oxblood);
  }

  .copy-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font-family: var(--font-pixel);
    font-size: 0.72rem;
    padding: 0.12rem 0.42rem;
    border: 1px solid rgba(59, 42, 32, 0.45);
    background: rgba(255, 250, 238, 0.7);
    color: #241911;
    cursor: pointer;
  }

  .msg-thumb {
    max-width: 180px;
    max-height: 140px;
    border: 2px solid var(--brass-dark);
    margin: 0.25rem 0 0.45rem;
    display: block;
  }

  .entry-body {
    white-space: pre-wrap;
  }

  .entry-body :global(.md-ul) {
    margin: 0.35rem 0;
    padding-left: 1.25rem;
    white-space: normal;
  }

  .entry-body :global(.md-h) {
    margin: 0.5rem 0 0.25rem;
    font-family: var(--font-display);
    color: var(--oxblood);
  }

  .entry-body :global(.md-code) {
    font-family: var(--font-typewriter);
    background: rgba(59, 42, 32, 0.12);
    padding: 0.08rem 0.28rem;
  }

  .entry-body :global(.md-pre) {
    background: #16130f;
    color: var(--phosphor);
    padding: 0.55rem 0.7rem;
    overflow-x: auto;
    font-family: var(--font-crt);
  }

  .marginalia {
    margin: 0.35rem 0 0.5rem;
    padding: 0.35rem 0.55rem;
    border: 1px dashed #8a7b66;
    font-size: 0.86rem;
    color: #4a3b2c;
  }

  .marginalia pre {
    white-space: pre-wrap;
    margin: 0.35rem 0 0;
    font-family: var(--font-typewriter);
  }

  .vision-warn {
    margin: 0;
    padding: 0.4rem 0.6rem;
    background: rgba(255, 179, 71, 0.22);
    border-left: 3px solid #a86411;
    font-size: 0.88rem;
  }

  .composer {
    flex-shrink: 0;
    display: flex;
    gap: 0.7rem;
    align-items: flex-end;
    padding: 0.55rem 0.35rem 0.25rem;
    border: 2px dashed transparent;
    border-top: 1px solid rgba(140, 109, 50, 0.45);
  }

  .composer.drag-over {
    border-color: var(--oxblood);
    background: rgba(197, 160, 89, 0.16);
  }

  .hidden-file {
    display: none;
  }

  .composer-main {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
    min-width: 0;
  }

  .attachment-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    width: fit-content;
    padding: 0.25rem 0.45rem;
    background: var(--oak);
    color: var(--parchment);
    border: 1px solid var(--brass);
    font-family: var(--font-typewriter);
    font-size: 0.8rem;
  }

  .attachment-pill img:first-child {
    width: 32px;
    height: 32px;
    object-fit: cover;
    border: 1px solid var(--brass);
  }

  .remove-img {
    background: transparent;
    border: 0;
    padding: 0;
    cursor: pointer;
    display: grid;
    place-items: center;
  }

  textarea {
    width: 100%;
    font-family: var(--font-body);
    font-size: 1rem;
    padding: 0.55rem 0.75rem;
    background: rgba(255, 250, 240, 0.75);
    color: #1f1913;
    border: 2px solid var(--brass-dark);
    resize: vertical;
  }

  .composer-actions {
    display: flex;
    gap: 0.5rem;
    flex-shrink: 0;
  }

  @media (max-width: 640px) {
    .composer {
      flex-direction: column;
      align-items: stretch;
    }
    .composer-actions {
      justify-content: flex-end;
    }
  }

  .err {
    color: var(--oxblood);
    font-family: var(--font-typewriter);
    margin: 0;
  }
</style>
