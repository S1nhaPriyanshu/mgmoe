/** API and WebSocket helpers for the mgmoe FastAPI backend. */

export async function apiGet(path) {
  const res = await fetch(path);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

export async function apiPost(path, body = {}) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

export function wsUrl(path) {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${location.host}${path}`;
}

/** Split `<|channel>thought ... <channel|>` from visible assistant prose. */
export function splitThoughts(text) {
  const thoughts = [];
  let visible = text.replace(/<\|channel>thought\b([\s\S]*?)<channel\|>\s*/g, (_, inner) => {
    if (inner.trim()) thoughts.push(inner.trim());
    return '';
  });
  const openIdx = visible.indexOf('<|channel>thought');
  if (openIdx !== -1) {
    thoughts.push(visible.slice(openIdx + '<|channel>thought'.length).trim());
    visible = visible.slice(0, openIdx);
  }
  return { visible: visible.trimStart(), thought: thoughts.join('\n\n').trim() };
}
