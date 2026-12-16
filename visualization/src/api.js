import { getResponse } from './mock.js';

const USE_MOCK = import.meta.env.VITE_USE_MOCK !== 'false';
const API_URL  = import.meta.env.VITE_API_URL;

// Link zum Original-Scan (nur historische Quellen)
export function scanHref(source) {
  return API_URL && source.scan_url ? `${API_URL}${source.scan_url}` : null;
}

export async function fetchConfig() {
  if (USE_MOCK || !API_URL) return null;
  try {
    const res = await fetch(`${API_URL}/config`);
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

export async function updateConfig(changes) {
  if (USE_MOCK || !API_URL) return;
  try {
    await fetch(`${API_URL}/config`, {
      method:  'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(changes),
    });
  } catch { /* ignore */ }
}

export async function fetchTopics() {
  if (USE_MOCK || !API_URL) return { de: [], en: [] };
  try {
    const res = await fetch(`${API_URL}/topics`);
    if (!res.ok) return { de: [], en: [] };
    return res.json();
  } catch {
    return { de: [], en: [] };
  }
}

export async function* queryStream(question, signal, corpus = 'modern') {
  if (USE_MOCK || !API_URL) {
    const data = getResponse(question);
    for (let i = 0; i < data.answer.length; i += 4) {
      if (signal?.aborted) return;
      yield { type: 'token', content: data.answer.slice(i, i + 4) };
      await new Promise(r => setTimeout(r, 18));
    }
    yield { type: 'done', sources: data.sources, followUps: data.followUps };
    return;
  }

  const res = await fetch(`${API_URL}/query/stream`, {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify({ question, corpus }),
    signal,
  });

  if (!res.ok) {
    const msg = await res.text().catch(() => res.statusText);
    throw new Error(`Backend-Fehler ${res.status}: ${msg}`);
  }

  const reader  = res.body.getReader();
  const decoder = new TextDecoder();
  let   buffer  = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      try { yield JSON.parse(line.slice(6)); } catch { /* skip malformed */ }
    }
  }
  // Flush remaining buffer (backend may omit trailing newline after last event)
  if (buffer.startsWith('data: ')) {
    try { yield JSON.parse(buffer.slice(6)); } catch { /* skip malformed */ }
  }
}
