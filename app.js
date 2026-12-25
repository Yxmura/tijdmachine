import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.bundle.min.mjs';
import { TijdTokenizer } from './tokenizer.js';

const EOS = 1;
const V = 32768;
const MODEL_BYTES = 292277687;
const MODEL_PARTS = ['model/part0.bin', 'model/part1.bin', 'model/part2.bin', 'model/part3.bin', 'model/part4.bin', 'model/part5.bin'];
const MIN_TOKENS = 10;
const DEFAULT_MAX_TOKENS = 96;
const ERAS = [
  [2, '1300–1500', 'Middelnederlands'],
  [3, '1500–1700', 'Vroegnieuwnederlands'],
  [4, '1700–1850', '1700–1850'],
  [5, '1850–1900', '1850–1900'],
  [6, '1900–1950', '1900–1950'],
  [7, '1950–1990', '1950–1990'],
  [8, '1990–2026', 'Modern Nederlands'],
];

const $ = (id) => document.getElementById(id);
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 1)
  : 1;
ort.env.wasm.simd = true;

let era = 4;
let tokenizer = null;
let session = null;
let loading = null;
let busy = false;

for (const [id, label, title] of ERAS) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'era' + (id === era ? ' active' : '');
  b.textContent = label;
  b.title = title;
  b.dataset.era = String(id);
  b.setAttribute('role', 'radio');
  b.setAttribute('aria-checked', String(id === era));
  b.onclick = () => {
    era = id;
    document.body.dataset.era = String(era);
    for (const el of document.querySelectorAll('.era')) {
      const active = Number(el.dataset.era) === id;
      el.classList.toggle('active', active);
      el.setAttribute('aria-checked', String(active));
    }
  };
  $('eras').appendChild(b);
}
document.body.dataset.era = String(era);

async function loadTokenizer() {
  if (tokenizer) return;
  const res = await fetch('./tokenizer.json');
  if (!res.ok) throw new Error('tokenizer.json niet gevonden');
  tokenizer = new TijdTokenizer(await res.json());
}

async function loadModel() {
  if (session) return;
  if (loading) return loading;
  loading = (async () => {
    await loadTokenizer();
    const bytes = new Uint8Array(MODEL_BYTES);
    let offset = 0;
    for (const part of MODEL_PARTS) {
      const res = await fetch('./' + part);
      if (!res.ok) throw new Error(`${part} niet gevonden`);
      const reader = res.body.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        bytes.set(value, offset);
        offset += value.length;
        $('barFill').style.width = `${Math.min(100, (offset / MODEL_BYTES) * 100).toFixed(1)}%`;
        $('status').textContent = `Laden… ${(offset / 1e6).toFixed(0)}/${(MODEL_BYTES / 1e6).toFixed(0)} MB`;
      }
    }
    if (offset !== MODEL_BYTES) throw new Error('bestand onvolledig');
    $('status').textContent = '';
    // WebGPU MatMulNBits is unreliable on iOS/Brave; use WASM for correct output.
    session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    $('barFill').style.width = '100%';
  })();
  try {
    await loading;
  } catch (err) {
    loading = null;
    $('status').textContent = err.message;
    throw err;
  }
}

function causalMask(T) {
  const data = new Float32Array(T * T);
  for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) data[i * T + j] = j <= i ? 0 : -1e9;
  return new ort.Tensor('float32', data, [1, 1, T, T]);
}

function sample(logits, seen, temp, topP, repPen) {
  const p = new Float32Array(logits);
  for (const id of new Set(seen)) {
    const v = p[id];
    p[id] = v > 0 ? v / repPen : v * repPen;
  }
  const inv = 1 / temp;
  let max = -Infinity;
  for (let i = 0; i < V; i++) { p[i] *= inv; if (p[i] > max) max = p[i]; }
  let sum = 0;
  const q = new Float32Array(V);
  for (let i = 0; i < V; i++) { q[i] = Math.exp(p[i] - max); sum += q[i]; }
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => q[b] - q[a]);
  const kept = [];
  let cum = 0;
  for (const id of order) {
    const pr = q[id] / sum;
    kept.push([id, pr]);
    cum += pr;
    if (cum >= topP) break;
  }
  let r = Math.random() * cum;
  for (const [id, pr] of kept) { r -= pr; if (r <= 0) return id; }
  return kept[kept.length - 1][0];
}

const SENTENCE_END = /(?:\p{L}{2,}|\d{2,})(?:\.{2,}|[.!?…])["'”’)\]]*\s*$/u;
const ABBREVIATION = /(?:\b(?:dhr|mevr|mr|dr|prof|jhr|bijv|etc|nr|vs|zgn|ca|ongeveer|sint|jan|feb|mrt|apr|jun|jul|aug|sep|okt|nov|dec)\.)$/i;

function endsSentence(text) {
  const t = text.trimEnd();
  if (!SENTENCE_END.test(t)) return false;
  if (ABBREVIATION.test(t)) return false;
  return true;
}

function lastSentenceEnd(text) {
  const re = /(?:\p{L}{2,}|\d{2,})(?:\.{2,}|[.!?…])["'”’)\]]*/gu;
  let end = -1;
  for (const m of text.matchAll(re)) end = m.index + m[0].length;
  return end;
}

function displayText(promptText, generatedText) {
  return promptText ? promptText + generatedText : generatedText.replace(/^[\s,.;:!?]+/, '');
}

function yieldFrame() {
  return new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
}

async function generate() {
  if (busy) return;
  busy = true;
  const button = $('generate');
  button.disabled = true;
  $('outputCard').classList.remove('show');
  $('output').textContent = '';
  $('status').textContent = '';
  $('barFill').style.width = '0%';
  try {
    await loadModel();
    await loadTokenizer();
    const promptText = $('prompt').value.trim();
    const maxTokens = Math.min(256, Math.max(8, Number($('maxTokens').value) || DEFAULT_MAX_TOKENS));
    const promptIds = [era, ...tokenizer.encode(promptText)];
    const T = promptIds.length;
    $('status').textContent = 'Genereren… 0%';
    await yieldFrame();
    let out = await session.run({
      input_ids: new ort.Tensor('int64', BigInt64Array.from(promptIds.map(BigInt)), [1, T]),
      position_ids: new ort.Tensor('int64', BigInt64Array.from(Array.from({ length: T }, (_, i) => BigInt(i))), [1, T]),
      attention_mask: causalMask(T),
      past_k: new ort.Tensor('float32', new Float32Array(0), [24, 1, 12, 0, 64]),
      past_v: new ort.Tensor('float32', new Float32Array(0), [24, 1, 12, 0, 64]),
    });
    let P = out.present_k.dims[3];
    let logits = out.logits.data;
    let offset = (out.logits.dims[1] - 1) * V;
    const seen = promptIds.slice();
    const generated = [];
    $('outputCard').classList.add('show');
    for (let step = 0; step < maxTokens; step++) {
      const next = sample(logits.subarray(offset, offset + V), seen, 0.75, 0.9, 1.08);
      generated.push(next);
      seen.push(next);
      const text = tokenizer.decode(generated);
      $('output').textContent = displayText(promptText, text);
      const pct = Math.round(((step + 1) / maxTokens) * 100);
      $('barFill').style.width = `${pct}%`;
      $('status').textContent = `Genereren… ${pct}%`;
      if (next === EOS) break;
      if (generated.length >= MIN_TOKENS && endsSentence(text)) break;
      if (P >= 1023) break;
      if (generated.length >= maxTokens) break;
      await yieldFrame();
      out = await session.run({
        input_ids: new ort.Tensor('int64', BigInt64Array.from([BigInt(next)]), [1, 1]),
        position_ids: new ort.Tensor('int64', BigInt64Array.from([BigInt(P)]), [1, 1]),
        attention_mask: new ort.Tensor('float32', new Float32Array(P + 1), [1, 1, 1, P + 1]),
        past_k: out.present_k,
        past_v: out.present_v,
      });
      P = out.present_k.dims[3];
      logits = out.logits.data;
      offset = (out.logits.dims[1] - 1) * V;
    }
    let finalText = tokenizer.decode(generated).trimEnd();
    if (!endsSentence(finalText)) {
      let end = lastSentenceEnd(finalText);
      if (end < 20) {
        const nl = finalText.lastIndexOf('\n');
        if (nl >= 20) end = nl;
      }
      if (end >= 20) {
        finalText = finalText.slice(0, end).trimEnd();
      } else {
        const sp = finalText.lastIndexOf(' ');
        if (sp >= 20) finalText = finalText.slice(0, sp).trimEnd() + '…';
      }
    }
    $('output').textContent = displayText(promptText, finalText);
    $('barFill').style.width = '100%';
    $('status').textContent = '';
  } catch (err) {
    console.error(err);
    $('status').textContent = err.message;
  } finally {
    busy = false;
    button.disabled = false;
  }
}

$('generate').addEventListener('click', generate);
