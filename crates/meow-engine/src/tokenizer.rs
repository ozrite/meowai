//! GPT-2 byte-level BPE tokenizer with Qwen3.5 pre-tokenization.

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};

use crate::gguf::{GgufFile, MetaValue};

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    pub tokens: Vec<String>,
    merges: HashMap<String, u32>,
    specials: Vec<(String, u32)>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub pad: Option<u32>,
}

fn bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in 33u8..=126 {
        bs.push(b);
    }
    for b in 161u8..=172 {
        bs.push(b);
    }
    for b in 174u8..=255 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).expect("valid GPT-2 byte codepoint");
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens = gguf
            .meta("tokenizer.ggml.tokens")
            .and_then(MetaValue::as_string_array)
            .ok_or_else(|| anyhow!("GGUF has no tokenizer.ggml.tokens"))?;
        let merges_arr = gguf
            .meta("tokenizer.ggml.merges")
            .and_then(MetaValue::as_string_array)
            .ok_or_else(|| anyhow!("GGUF has no tokenizer.ggml.merges"))?;
        if tokens.is_empty() {
            bail!("empty tokenizer vocabulary");
        }
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            vocab.entry(t.clone()).or_insert(i as u32);
        }
        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, pair) in merges_arr.iter().enumerate() {
            // Merges are "left right" where GPT-2 symbols never contain ASCII space.
            if let Some((a, b)) = pair.split_once(' ') {
                merges.entry(format!("{a} {b}")).or_insert(rank as u32);
            }
        }
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                (t.starts_with("<|") && t.ends_with("|>")) || *t == "<think>" || *t == "</think>"
            })
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let (b2u, u2b) = bytes_to_unicode();
        let find_id = |suffix: &str, arr_key: &str| -> Option<u32> {
            gguf.meta_u64(&format!("tokenizer.ggml.{arr_key}"))
                .and_then(|v| u32::try_from(v).ok())
                .or_else(|| {
                    tokens
                        .iter()
                        .position(|t| t.contains(suffix))
                        .map(|i| i as u32)
                })
        };
        let bos = gguf
            .meta_str("tokenizer.ggml.bos_token")
            .or(Some("<|endoftext|>"))
            .and_then(|s| vocab.get(s).copied());
        let eos = find_id("<|im_end|>", "eos_token_id")
            .or_else(|| find_id("<|endoftext|>", "eos_token_id"));
        let pad = find_id("<|endoftext|>", "pad_token_id");
        Ok(Self {
            vocab,
            tokens,
            merges,
            specials,
            b2u,
            u2b,
            bos,
            eos,
            pad,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    fn byte_encode(&self, s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 8);
        for &b in s.as_bytes() {
            out.push(self.b2u[b as usize]);
        }
        out
    }

    /// Pre-tokenization ported from llama.cpp `unicode_split_qwen35`:
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    fn split_pretokens(text: &str) -> Vec<String> {
        #[derive(Clone, Copy, Default)]
        struct Flags {
            valid: bool,
            letter: bool,
            mark: bool,
            number: bool,
            ws: bool,
        }
        let cpts: Vec<char> = text.chars().collect();
        let flags_at = |pos: usize| -> Flags {
            if pos >= cpts.len() {
                return Flags::default();
            }
            let c = cpts[pos];
            let letter = c.is_alphabetic();
            let mark = !letter && is_combining_mark(c);
            let number = c.is_numeric();
            let ws = c.is_whitespace();
            Flags {
                valid: true,
                letter: letter || mark,
                mark,
                number,
                ws,
            }
        };
        let fold = |c: char| -> char {
            if c == '\u{017F}' {
                's'
            } else {
                c.to_ascii_lowercase()
            }
        };
        let get = |pos: usize| -> Option<char> { cpts.get(pos).copied() };
        let mut out: Vec<String> = Vec::new();
        let mut pos = 0usize;
        let end = cpts.len();
        while pos < end {
            let cpt = cpts[pos];
            let f = flags_at(pos);
            // (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if cpt == '\'' && pos + 1 < end {
                let n1 = fold(cpts[pos + 1]);
                if matches!(n1, 's' | 't' | 'm' | 'd') {
                    out.push(cpts[pos..pos + 2].iter().collect());
                    pos += 2;
                    continue;
                }
                if pos + 2 < end {
                    let n2 = fold(cpts[pos + 2]);
                    if (n1 == 'r' && n2 == 'e')
                        || (n1 == 'v' && n2 == 'e')
                        || (n1 == 'l' && n2 == 'l')
                    {
                        out.push(cpts[pos..pos + 3].iter().collect());
                        pos += 3;
                        continue;
                    }
                }
            }
            // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if !(cpt == '\r' || cpt == '\n' || f.number) {
                let f1 = flags_at(pos + 1);
                if f.letter || f.mark || f1.mark || f1.letter {
                    let start = pos;
                    pos += 1;
                    while flags_at(pos).letter || flags_at(pos).mark {
                        pos += 1;
                    }
                    out.push(cpts[start..pos].iter().collect());
                    continue;
                }
            }
            // \p{N}
            if f.number {
                out.push(cpt.to_string());
                pos += 1;
                continue;
            }
            //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            let f2 = if cpt == ' ' { flags_at(pos + 1) } else { f };
            let is_punct_class = |x: Flags| x.valid && !(x.ws || x.letter || x.mark || x.number);
            if is_punct_class(f2) && (f.valid || cpt == ' ') {
                let start = pos;
                if cpt == ' ' {
                    pos += 1;
                }
                let mut cur = flags_at(pos);
                while is_punct_class(cur) {
                    pos += 1;
                    cur = flags_at(pos);
                }
                while let Some(c2) = get(pos) {
                    if c2 == '\r' || c2 == '\n' {
                        pos += 1;
                    } else {
                        break;
                    }
                }
                out.push(cpts[start..pos].iter().collect());
                continue;
            }
            // whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
            let mut num_ws = 0usize;
            let mut last_end_r_or_n = 0usize;
            loop {
                let fl = flags_at(pos + num_ws);
                if !fl.ws {
                    break;
                }
                let c2 = cpts[pos + num_ws];
                if c2 == '\r' || c2 == '\n' {
                    last_end_r_or_n = pos + num_ws + 1;
                }
                num_ws += 1;
            }
            if last_end_r_or_n > 0 {
                let e = last_end_r_or_n;
                out.push(cpts[pos..e].iter().collect());
                pos = e;
                continue;
            }
            if num_ws > 1 && pos + num_ws < end {
                let e = pos + num_ws - 1;
                out.push(cpts[pos..e].iter().collect());
                pos = e;
                continue;
            }
            if num_ws > 0 {
                let e = pos + num_ws;
                out.push(cpts[pos..e].iter().collect());
                pos = e;
                continue;
            }
            out.push(cpt.to_string());
            pos += 1;
        }
        out
    }

    fn bpe_piece(&self, piece: &str) -> Result<Vec<u32>> {
        let encoded = self.byte_encode(piece);
        let mut symbols: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        if symbols.is_empty() {
            return Ok(Vec::new());
        }
        // If the whole piece is a known token, fast path (still respects merges
        // only if the token exists; vocab contains all merged tokens).
        loop {
            if symbols.len() < 2 {
                break;
            }
            let mut best: Option<(usize, u32)> = None;
            for i in 0..symbols.len() - 1 {
                let key = format!("{} {}", symbols[i], symbols[i + 1]);
                if let Some(&rank) = self.merges.get(&key) {
                    if best.map(|(_, r)| rank < r).unwrap_or(true) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((i, _rank)) = best else {
                break;
            };
            // Merge all occurrences of the selected pair (same rank), matching
            // the standard GPT-2 loop.
            let left = symbols[i].clone();
            let right = symbols[i + 1].clone();
            let mut next: Vec<String> = Vec::with_capacity(symbols.len());
            let mut k = 0usize;
            while k < symbols.len() {
                if k + 1 < symbols.len() && symbols[k] == left && symbols[k + 1] == right {
                    next.push(format!("{left}{right}"));
                    k += 2;
                } else {
                    next.push(symbols[k].clone());
                    k += 1;
                }
            }
            symbols = next;
        }
        let mut ids = Vec::with_capacity(symbols.len());
        for s in symbols {
            if let Some(&id) = self.vocab.get(&s) {
                ids.push(id);
            } else {
                // Byte fallback: every GPT-2 byte has a single-char token.
                let mut ok = true;
                for ch in s.chars() {
                    if let Some(&id) = self.vocab.get(&ch.to_string()) {
                        ids.push(id);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    bail!("tokenizer: no token for merged piece {s:?}");
                }
            }
        }
        Ok(ids)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        for piece in Self::split_pretokens(text) {
            ids.extend(self.bpe_piece(&piece)?);
        }
        Ok(ids)
    }

    /// Encode chat templates: recognized special tokens (`<|im_start|>`,
    /// `<|im_end|>`, `<think>`, ...) become their single vocabulary id; all
    /// other text is encoded normally.
    pub fn encode_with_special(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut plain = String::new();
        let mut i = 0usize;
        let bytes = text.as_bytes();
        while i < text.len() {
            let rest = &text[i..];
            let mut matched = None;
            for (tok, id) in &self.specials {
                if rest.starts_with(tok.as_str()) {
                    matched = Some((tok.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                if !plain.is_empty() {
                    ids.extend(self.encode(&plain)?);
                    plain.clear();
                }
                ids.push(id);
                i += len;
            } else {
                let ch = rest.chars().next().unwrap();
                plain.push(ch);
                i += ch.len_utf8();
            }
        }
        if !plain.is_empty() {
            ids.extend(self.encode(&plain)?);
        }
        let _ = bytes;
        Ok(ids)
    }

    /// Raw UTF-8 bytes for one token (special tokens emit their literal text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        let mut bytes = Vec::new();
        for ch in tok.chars() {
            if let Some(&b) = self.u2b.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else {
                continue;
            };
            for ch in tok.chars() {
                if let Some(&b) = self.u2b.get(&ch) {
                    bytes.push(b);
                } else {
                    // Special/control token: emit its readably as-is.
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }
}

fn is_combining_mark(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0711
            | 0x0730..=0x074A
            | 0x07A6..=0x07B0
            | 0x07EB..=0x07F3
            | 0x0816..=0x0819
            | 0x081B..=0x0823
            | 0x0825..=0x0827
            | 0x0829..=0x082D
            | 0x0859..=0x085B
            | 0x08D3..=0x08E1
            | 0x08E3..=0x0902
            | 0x093A
            | 0x093C
            | 0x0941..=0x0948
            | 0x094D
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0981
            | 0x09BC
            | 0x09C1..=0x09C4
            | 0x09CD
            | 0x09E2..=0x09E3
            | 0x0A01..=0x0A02
            | 0x0A3C
            | 0x0A41..=0x0A42
            | 0x0A47..=0x0A48
            | 0x0A4B..=0x0A4D
            | 0x0A51
            | 0x0A70..=0x0A71
            | 0x0A75
            | 0x0ABC
            | 0x0AC1..=0x0AC5
            | 0x0AC7..=0x0AC8
            | 0x0ACD
            | 0x0AE2..=0x0AE3
            | 0x0B01
            | 0x0B3C
            | 0x0B3F
            | 0x0B41..=0x0B44
            | 0x0B4D
            | 0x0B56
            | 0x0B62..=0x0B63
            | 0x0B82
            | 0x0BC0
            | 0x0BCD
            | 0x0C00
            | 0x0C3E..=0x0C40
            | 0x0C46..=0x0C48
            | 0x0C4A..=0x0C4D
            | 0x0C55..=0x0C56
            | 0x0C62..=0x0C63
            | 0x0C81
            | 0x0CBC
            | 0x0CBF
            | 0x0CC6
            | 0x0CCC..=0x0CCD
            | 0x0CE2..=0x0CE3
            | 0x0D00..=0x0D01
            | 0x0D3B..=0x0D3C
            | 0x0D41..=0x0D44
            | 0x0D4D
            | 0x0D62..=0x0D63
            | 0x0DCA
            | 0x0DD2..=0x0DD4
            | 0x0DD6
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x0EB1
            | 0x0EB4..=0x0EB9
            | 0x0EBB..=0x0EBC
            | 0x0EC8..=0x0ECD
            | 0x0F18..=0x0F19
            | 0x0F35
            | 0x0F37
            | 0x0F39
            | 0x0F71..=0x0F7E
            | 0x0F80..=0x0F84
            | 0x0F86..=0x0F87
            | 0x0F8D..=0x0F97
            | 0x0F99..=0x0FBC
            | 0x0FC6
            | 0x102D..=0x1030
            | 0x1032..=0x1037
            | 0x1039..=0x103A
            | 0x103D..=0x103E
            | 0x1058..=0x1059
            | 0x105E..=0x1060
            | 0x1071..=0x1074
            | 0x1082
            | 0x1085..=0x1086
            | 0x108D
            | 0x109D
            | 0x135D..=0x135F
            | 0x1712..=0x1714
            | 0x1732..=0x1734
            | 0x1752..=0x1753
            | 0x1772..=0x1773
            | 0x17B4..=0x17B5
            | 0x17B7..=0x17BD
            | 0x17C6
            | 0x17C9..=0x17D3
            | 0x17DD
            | 0x180B..=0x180D
            | 0x1885..=0x1886
            | 0x18A9
            | 0x1920..=0x1922
            | 0x1927..=0x1928
            | 0x1932
            | 0x1939..=0x193B
            | 0x1A17..=0x1A18
            | 0x1A1B
            | 0x1A56
            | 0x1A58..=0x1A5E
            | 0x1A60
            | 0x1A62
            | 0x1A65..=0x1A6C
            | 0x1A73..=0x1A7C
            | 0x1A7F
            | 0x1AB0..=0x1AFF
            | 0x1B00..=0x1B03
            | 0x1B34
            | 0x1B36..=0x1B3A
            | 0x1B3C
            | 0x1B42
            | 0x1B6B..=0x1B73
            | 0x1B80..=0x1B81
            | 0x1BA2..=0x1BA5
            | 0x1BA8..=0x1BA9
            | 0x1BAB..=0x1BAD
            | 0x1BE6
            | 0x1BE8..=0x1BE9
            | 0x1BED
            | 0x1BEF..=0x1BF1
            | 0x1C2C..=0x1C33
            | 0x1C36..=0x1C37
            | 0x1CD0..=0x1CD2
            | 0x1CD4..=0x1CE0
            | 0x1CE2..=0x1CE8
            | 0x1CED
            | 0x1CF4
            | 0x1CF8..=0x1CF9
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20F0
            | 0x2CEF..=0x2CF1
            | 0x2D7F
            | 0x2DE0..=0x2DFF
            | 0x302A..=0x302D
            | 0x3099..=0x309A
            | 0xA66F..=0xA672
            | 0xA674..=0xA67D
            | 0xA69E..=0xA69F
            | 0xA6F0..=0xA6F1
            | 0xA802
            | 0xA806
            | 0xA80B
            | 0xA825..=0xA826
            | 0xA8C4..=0xA8C5
            | 0xA8E0..=0xA8F1
            | 0xA926..=0xA92D
            | 0xA947..=0xA951
            | 0xA980..=0xA982
            | 0xA9B3
            | 0xA9B6..=0xA9B9
            | 0xA9BC
            | 0xA9E5
            | 0xAA29..=0xAA2E
            | 0xAA31..=0xAA32
            | 0xAA35..=0xAA36
            | 0xAA43
            | 0xAA4C
            | 0xAA7C
            | 0xAAB0
            | 0xAAB2..=0xAAB4
            | 0xAAB7..=0xAAB8
            | 0xAABE..=0xAABF
            | 0xAAC1
            | 0xAAEC..=0xAAED
            | 0xAAF6
            | 0xABE5
            | 0xABE8
            | 0xABED
            | 0xFB1E
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0x101FD
            | 0x102E0
            | 0x10376..=0x1037A
            | 0x10A01..=0x10A03
            | 0x10A05..=0x10A06
            | 0x10A0C..=0x10A0F
            | 0x10A38..=0x10A3A
            | 0x10A3F
            | 0x10AE5..=0x10AE6
            | 0x11001
            | 0x11038..=0x11046
            | 0x1107F..=0x11081
            | 0x110B3..=0x110B6
            | 0x110B9..=0x110BA
            | 0x11100..=0x11102
            | 0x11127..=0x1112B
            | 0x1112D..=0x11134
            | 0x11173
            | 0x11180..=0x11181
            | 0x111B6..=0x111BE
            | 0x111CA..=0x111CC
            | 0x1122F..=0x11231
            | 0x11234
            | 0x11236..=0x11237
            | 0x1123E
            | 0x112DF
            | 0x112E3..=0x112EA
            | 0x11300..=0x11301
            | 0x1133C
            | 0x11340
            | 0x11366..=0x1136C
            | 0x11370..=0x11374
            | 0x11438..=0x1143F
            | 0x11442..=0x11444
            | 0x11446
            | 0x114B3..=0x114B8
            | 0x114BA
            | 0x114BF..=0x114C0
            | 0x114C2..=0x114C3
            | 0x115B2..=0x115B5
            | 0x115BC..=0x115BD
            | 0x115BF..=0x115C0
            | 0x115DC..=0x115DD
            | 0x11633..=0x1163A
            | 0x1163D
            | 0x1163F..=0x11640
            | 0x116AB
            | 0x116AD
            | 0x116B0..=0x116B5
            | 0x116B7
            | 0x1171D..=0x1171F
            | 0x11722..=0x11725
            | 0x11727..=0x1172B
            | 0x11A01..=0x11A06
            | 0x11A09..=0x11A0A
            | 0x11A33..=0x11A38
            | 0x11A3B..=0x11A3E
            | 0x11A47
            | 0x11A51..=0x11A56
            | 0x11A59..=0x11A5B
            | 0x11A8A..=0x11A96
            | 0x11A98..=0x11A99
            | 0x11C30..=0x11C36
            | 0x11C38..=0x11C3D
            | 0x11C3F
            | 0x11C92..=0x11CA7
            | 0x11CAA..=0x11CB0
            | 0x11CB2..=0x11CB3
            | 0x11CB5..=0x11CB6
            | 0x16AF0..=0x16AF4
            | 0x16B30..=0x16B36
            | 0x1BC9D..=0x1BC9E
            | 0x1D167..=0x1D169
            | 0x1D17B..=0x1D182
            | 0x1D185..=0x1D18B
            | 0x1D1AA..=0x1D1AD
            | 0x1E8D0..=0x1E8D6
            | 0xE0100..=0xE01EF
    )
}
