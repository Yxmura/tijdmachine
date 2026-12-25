# Tijdmachine 195M — browser demo

Static client-side demo for [Tijdmachine 195M](https://huggingface.co/yamura4/tijdmachine-195m). The q4 ONNX model runs locally in the browser with ONNX Runtime Web; no server-side inference.

Live: https://yxmura.github.io/tijdmachine/

- `index.html`, `style.css`, `app.js` — minimal UI
- `tokenizer.js`, `tokenizer.json` — byte-level BPE tokenizer
- `model/part*.bin` — 172.6 MB int4 ONNX model (block-16 asymmetric, 4-bit embeddings) split into four chunks (<50 MB each)

Model and demo are for private research evaluation; corpus licences remain with their sources.
