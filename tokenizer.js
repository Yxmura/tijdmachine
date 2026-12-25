// Minimal GPT-2-style byte-level BPE tokenizer for Tijdmachine tokenizer.json
export class TijdTokenizer {
  constructor(json) {
    this.vocab = json.model.vocab;
    this.idToToken = new Map();
    for (const [tok, id] of Object.entries(this.vocab)) this.idToToken.set(id, tok);
    this.ranks = new Map();
    json.model.merges.forEach((m, i) => {
      const pair = Array.isArray(m) ? m : m.split(' ');
      this.ranks.set(pair[0] + '\u0000' + pair[1], i);
    });
    this.byteToUnicode = {};
    const bs = [];
    for (let i = 33; i <= 126; i++) bs.push(i);
    for (let i = 161; i <= 172; i++) bs.push(i);
    for (let i = 174; i <= 255; i++) bs.push(i);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
    }
    this.unicodeToByte = {};
    for (let i = 0; i < bs.length; i++) {
      this.byteToUnicode[bs[i]] = String.fromCharCode(cs[i]);
      this.unicodeToByte[String.fromCharCode(cs[i])] = bs[i];
    }
    this.pat = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
    this.decoder = new TextDecoder('utf-8');
  }
  bpe(piece) {
    let symbols = Array.from(piece);
    while (symbols.length > 1) {
      let bestRank = Infinity, bestPair = null;
      for (let i = 0; i < symbols.length - 1; i++) {
        const r = this.ranks.get(symbols[i] + '\u0000' + symbols[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; bestPair = [symbols[i], symbols[i + 1]]; }
      }
      if (!bestPair) break;
      const out = [];
      for (let i = 0; i < symbols.length; ) {
        if (i < symbols.length - 1 && symbols[i] === bestPair[0] && symbols[i + 1] === bestPair[1]) {
          out.push(symbols[i] + symbols[i + 1]); i += 2;
        } else { out.push(symbols[i]); i += 1; }
      }
      symbols = out;
    }
    return symbols;
  }
  encode(text) {
    const ids = [];
    const pieces = text.match(this.pat) || [];
    for (const piece of pieces) {
      const bytes = new TextEncoder().encode(piece);
      let mapped = '';
      for (const b of bytes) mapped += this.byteToUnicode[b];
      for (const tok of this.bpe(mapped)) {
        const id = this.vocab[tok];
        if (id !== undefined) ids.push(id);
      }
    }
    return ids;
  }
  decode(ids) {
    let mapped = '';
    for (const id of ids) {
      if (id <= 8) continue; // special tokens
      mapped += this.idToToken.get(id) ?? '';
    }
    const bytes = [];
    for (const ch of mapped) {
      const b = this.unicodeToByte[ch];
      if (b !== undefined) bytes.push(b);
    }
    return this.decoder.decode(Uint8Array.from(bytes));
  }
}
