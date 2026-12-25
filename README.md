# Tijdmachine 195M — browser demo

Static client-side demo for [Tijdmachine 195M](https://huggingface.co/yamura4/tijdmachine-195m). The int8 ONNX model runs locally in the browser with ONNX Runtime Web (WASM backend, multi-threaded when cross-origin isolation is available); no server-side inference.

Live: https://yxmura.github.io/tijdmachine/

- `index.html`, `style.css`, `app.js` — minimal UI with era-based themes, load/generation progress and sentence-boundary stopping
- `coi-serviceworker.js` — enables COOP/COEP headers on GitHub Pages for WASM threads
- `tokenizer.js`, `tokenizer.json` — byte-level BPE tokenizer
- `model/part*.bin` — 292.3 MB int8 ONNX model (weight-only MatMulNBits, block-32 symmetric, fp32 embeddings and tied fp32 output head) split into six chunks (<50 MB each)

Model and demo are for private research evaluation; corpus licences remain with their sources.
