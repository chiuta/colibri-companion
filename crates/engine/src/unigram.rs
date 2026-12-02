//! SentencePiece-style Unigram tokenizer read from a Hugging Face `tokenizer.json`
//! (XLM-RoBERTa, mT5, ALBERT and relatives).
//!
//! * normalizers: `Precompiled` (the sentencepiece character map, a double-array trie plus a string
//!   pool; looked up per grapheme cluster, then per character, the way the Hugging Face library does),
//!   `Replace` for the shapes real models use (a plain string, ` {2,}`, ` +`, `\s+`), `Prepend`,
//!   `Strip`, `Lowercase` and `Sequence`; NFC/NFKC are not available here and are refused by name;
//! * pre-tokenizer: `Metaspace` (spaces become `▁`, one is put in front, text splits before each `▁`);
//! * model: the best segmentation by summed piece scores (Viterbi); a character with no piece becomes
//!   the unknown token, scored ten below the lowest piece, and runs of unknown tokens are fused.
//!
//! Grapheme clusters are found with a small table of combining marks, not the whole Unicode
//! segmentation algorithm, so exotic sequences may split differently from the reference. Checked
//! against ids produced by the Hugging Face `tokenizers` library for a small trained model.
use serde_json::Value;
use std::collections::HashMap;

const SPACE: char = '\u{2581}';
const UNK_PENALTY: f64 = 10.0;

#[derive(Debug)]
pub enum UnigramError {
    Json(String),
    Unsupported(String),
}
impl std::fmt::Display for UnigramError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UnigramError::Json(s) => write!(f, "tokenizer.json: {s}"),
            UnigramError::Unsupported(s) => write!(f, "tokenizer.json: {s}"),
        }
    }
}
impl std::error::Error for UnigramError {}
fn bad<T>(s: impl Into<String>) -> Result<T, UnigramError> {
    Err(UnigramError::Json(s.into()))
}

// ------------------------------------------------------------------------------ base64

fn b64(s: &str) -> Result<Vec<u8>, UnigramError> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return bad("the character map is not valid base64"),
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

// -------------------------------------------------------------------------- character map

/// The sentencepiece normalisation table: a double-array trie from a character (sequence) to an
/// offset in a pool of NUL-terminated replacement strings.
#[derive(Debug)]
struct Charsmap {
    units: Vec<u32>,
    pool: Vec<u8>,
}

impl Charsmap {
    fn parse(blob: &[u8]) -> Result<Charsmap, UnigramError> {
        if blob.len() < 4 {
            return bad("the character map is too short");
        }
        let n = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
        if !n.is_multiple_of(4) || 4 + n > blob.len() {
            return bad("the character map's trie does not fit its data");
        }
        let units = blob[4..4 + n]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(Charsmap {
            units,
            pool: blob[4 + n..].to_vec(),
        })
    }

    /// The replacement for exactly `key`, if the table has one.
    fn exact(&self, key: &[u8]) -> Option<&str> {
        let u = &self.units;
        let off = |x: u32| (x >> 10) << ((x & (1 << 9)) >> 6);
        let mut pos = 0usize;
        let mut unit = *u.first()?;
        pos ^= off(unit) as usize;
        for &c in key {
            pos ^= c as usize;
            unit = *u.get(pos)?;
            if unit & ((1 << 31) | 0xff) != c as u32 {
                return None;
            }
            pos ^= off(unit) as usize;
        }
        if (unit >> 8) & 1 == 0 {
            return None;
        }
        let value = *u.get(pos)? & ((1 << 31) - 1);
        let tail = self.pool.get(value as usize..)?;
        let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        std::str::from_utf8(&tail[..end]).ok()
    }

    fn normalize(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for g in clusters(text) {
            if g.len() < 6
                && let Some(n) = self.exact(g.as_bytes())
            {
                out.push_str(n);
                continue;
            }
            for (i, c) in g.char_indices() {
                let part = &g[i..i + c.len_utf8()];
                match self.exact(part.as_bytes()) {
                    Some(n) => out.push_str(n),
                    None => out.push_str(part),
                }
            }
        }
        out
    }
}

/// Does `c` attach to the character before it (combining mark, joiner, variation selector, …)?
fn extends(c: char) -> bool {
    let u = c as u32;
    matches!(u,
        0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2
        | 0x05C4..=0x05C5 | 0x05C7 | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670
        | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED
        | 0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963
        | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E
        | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x200C..=0x200D | 0x20D0..=0x20FF
        | 0x302A..=0x302F | 0x3099..=0x309A | 0xFE00..=0xFE0F | 0xFE20..=0xFE2F
        | 0x1F3FB..=0x1F3FF | 0xE0020..=0xE007F | 0xE0100..=0xE01EF)
}

/// Approximate extended grapheme clusters: a base character with the marks that follow it, a
/// joiner with the character after it, CR LF, and pairs of regional indicators.
fn clusters(s: &str) -> Vec<&str> {
    let mut out = vec![];
    let mut start = 0usize;
    let mut prev: Option<char> = None;
    let mut ri_run = 0usize;
    for (i, c) in s.char_indices() {
        let joins = match prev {
            None => false,
            Some(p) => {
                extends(c)
                    || p == '\u{200D}'
                    || (p == '\r' && c == '\n')
                    || ((0x1F1E6..=0x1F1FF).contains(&(c as u32))
                        && (0x1F1E6..=0x1F1FF).contains(&(p as u32))
                        && ri_run % 2 == 1)
            }
        };
        if (0x1F1E6..=0x1F1FF).contains(&(c as u32)) {
            ri_run += 1;
        } else {
            ri_run = 0;
        }
        if !joins && i > start {
            out.push(&s[start..i]);
            start = i;
        }
        prev = Some(c);
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

// -------------------------------------------------------------------------------- normalizers

#[derive(Debug)]
enum Norm {
    Charsmap(Charsmap),
    /// Collapse runs of at least `min` spaces (or any whitespace when `ws`) into one space.
    Squeeze {
        ws: bool,
        min: usize,
    },
    Replace {
        from: String,
        to: String,
    },
    Prepend(String),
    Strip {
        left: bool,
        right: bool,
    },
    Lowercase,
}

fn parse_norm(v: &Value, out: &mut Vec<Norm>) -> Result<(), UnigramError> {
    if v.is_null() {
        return Ok(());
    }
    let ty = v.get("type").and_then(Value::as_str).unwrap_or("");
    match ty {
        "Sequence" => {
            for n in v
                .get("normalizers")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                parse_norm(n, out)?;
            }
        }
        "Precompiled" => {
            let s = v
                .get("precompiled_charsmap")
                .and_then(Value::as_str)
                .ok_or_else(|| UnigramError::Json("Precompiled has no character map".into()))?;
            out.push(Norm::Charsmap(Charsmap::parse(&b64(s)?)?));
        }
        "Replace" => {
            let to = v
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let pat = v.get("pattern").cloned().unwrap_or(Value::Null);
            if let Some(s) = pat.get("String").and_then(Value::as_str) {
                out.push(Norm::Replace {
                    from: s.to_string(),
                    to,
                });
            } else if let Some(r) = pat.get("Regex").and_then(Value::as_str) {
                let (ws, min) = match r {
                    " {2,}" => (false, 2),
                    " +" => (false, 1),
                    "\\s+" | "\\s+?" => (true, 1),
                    "\\s{2,}" => (true, 2),
                    other => {
                        return Err(UnigramError::Unsupported(format!(
                            "the regular expression `{other}` in a Replace normalizer is not supported"
                        )));
                    }
                };
                if to != " " {
                    return Err(UnigramError::Unsupported(
                        "a space-collapsing Replace must produce one space".into(),
                    ));
                }
                out.push(Norm::Squeeze { ws, min });
            } else {
                return bad("a Replace normalizer has no pattern");
            }
        }
        "Prepend" => out.push(Norm::Prepend(
            v.get("prepend")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        )),
        "Strip" => out.push(Norm::Strip {
            left: v.get("strip_left").and_then(Value::as_bool).unwrap_or(true),
            right: v
                .get("strip_right")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        }),
        "Lowercase" => out.push(Norm::Lowercase),
        other => {
            return Err(UnigramError::Unsupported(format!(
                "the normalizer `{other}` is not supported (only Precompiled, Replace, Prepend, Strip, Lowercase)"
            )));
        }
    }
    Ok(())
}

fn squeeze(s: &str, ws: bool, min: usize) -> String {
    let is = |c: char| if ws { c.is_whitespace() } else { c == ' ' };
    let mut out = String::with_capacity(s.len());
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        if is(cs[i]) {
            let mut j = i;
            while j < cs.len() && is(cs[j]) {
                j += 1;
            }
            if j - i >= min {
                out.push(' ');
            } else {
                out.extend(&cs[i..j]);
            }
            i = j;
        } else {
            out.push(cs[i]);
            i += 1;
        }
    }
    out
}

// ------------------------------------------------------------------------------------- model

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prepend {
    Always,
    Never,
}

#[derive(Debug)]
pub struct Unigram {
    pieces: Vec<(String, f32)>,
    index: HashMap<String, u32>,
    max_chars: usize,
    unk: Option<u32>,
    unk_score: f64,
    norms: Vec<Norm>,
    metaspace: Option<(char, Prepend, bool)>,
}

impl Unigram {
    pub fn from_file(path: &std::path::Path) -> Result<Unigram, UnigramError> {
        let s = std::fs::read_to_string(path).map_err(|e| UnigramError::Json(e.to_string()))?;
        Unigram::from_json(&s)
    }

    pub fn from_json(s: &str) -> Result<Unigram, UnigramError> {
        let v: Value = serde_json::from_str(s).map_err(|e| UnigramError::Json(e.to_string()))?;
        let m = v
            .get("model")
            .ok_or_else(|| UnigramError::Json("no model".into()))?;
        if m.get("type").and_then(Value::as_str) != Some("Unigram") {
            return Err(UnigramError::Unsupported(
                "the model is not a Unigram model".into(),
            ));
        }
        if m.get("byte_fallback").and_then(Value::as_bool) == Some(true) {
            return Err(UnigramError::Unsupported(
                "Unigram with byte fallback is not supported".into(),
            ));
        }
        let vocab = m
            .get("vocab")
            .and_then(Value::as_array)
            .ok_or_else(|| UnigramError::Json("the model has no vocabulary".into()))?;
        if vocab.is_empty() || vocab.len() > (1 << 22) {
            return bad("the vocabulary size is out of range");
        }
        let mut pieces = Vec::with_capacity(vocab.len());
        let mut index = HashMap::with_capacity(vocab.len());
        let (mut max_chars, mut min_score) = (1usize, f64::MAX);
        for (i, e) in vocab.iter().enumerate() {
            let a = e.as_array().filter(|a| a.len() == 2);
            let (Some(p), Some(sc)) =
                (a.and_then(|a| a[0].as_str()), a.and_then(|a| a[1].as_f64()))
            else {
                return bad("a vocabulary entry is not [piece, score]");
            };
            max_chars = max_chars.max(p.chars().count());
            min_score = min_score.min(sc);
            index.entry(p.to_string()).or_insert(i as u32);
            pieces.push((p.to_string(), sc as f32));
        }
        let unk = m
            .get("unk_id")
            .and_then(Value::as_u64)
            .map(|u| u as u32)
            .filter(|u| (*u as usize) < pieces.len());
        let mut norms = vec![];
        parse_norm(v.get("normalizer").unwrap_or(&Value::Null), &mut norms)?;
        let pt = v.get("pre_tokenizer").unwrap_or(&Value::Null);
        let metaspace = match pt.get("type").and_then(Value::as_str) {
            None => None,
            Some("Metaspace") => {
                let rep = pt
                    .get("replacement")
                    .and_then(Value::as_str)
                    .and_then(|s| s.chars().next())
                    .unwrap_or(SPACE);
                let scheme = match pt.get("prepend_scheme").and_then(Value::as_str) {
                    Some("never") => Prepend::Never,
                    Some(_) => Prepend::Always,
                    None => {
                        if pt
                            .get("add_prefix_space")
                            .and_then(Value::as_bool)
                            .unwrap_or(true)
                        {
                            Prepend::Always
                        } else {
                            Prepend::Never
                        }
                    }
                };
                let split = pt.get("split").and_then(Value::as_bool).unwrap_or(true);
                Some((rep, scheme, split))
            }
            Some(o) => {
                return Err(UnigramError::Unsupported(format!(
                    "the pre-tokenizer `{o}` is not supported (Metaspace only)"
                )));
            }
        };
        Ok(Unigram {
            pieces,
            index,
            max_chars,
            unk,
            unk_score: min_score - UNK_PENALTY,
            norms,
            metaspace,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }
    pub fn token_to_id(&self, t: &str) -> Option<u32> {
        self.index.get(t).copied()
    }
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(|p| p.0.as_str())
    }

    fn normalize(&self, text: &str) -> String {
        let mut s = text.to_string();
        for n in &self.norms {
            s = match n {
                Norm::Charsmap(c) => c.normalize(&s),
                Norm::Squeeze { ws, min } => squeeze(&s, *ws, *min),
                Norm::Replace { from, to } => {
                    if from.is_empty() {
                        s
                    } else {
                        s.replace(from.as_str(), to)
                    }
                }
                Norm::Prepend(p) => format!("{p}{s}"),
                Norm::Strip { left, right } => {
                    let t = if *left { s.trim_start() } else { s.as_str() };
                    (if *right { t.trim_end() } else { t }).to_string()
                }
                Norm::Lowercase => s.to_lowercase(),
            };
        }
        s
    }

    /// The words the model segments one by one.
    fn words(&self, s: String) -> Vec<String> {
        if s.is_empty() {
            return vec![];
        }
        let Some((rep, scheme, split)) = self.metaspace else {
            return vec![s];
        };
        let mut t: String = s.chars().map(|c| if c == ' ' { rep } else { c }).collect();
        if scheme == Prepend::Always && !t.starts_with(rep) {
            t.insert(0, rep);
        }
        if t.is_empty() {
            return vec![];
        }
        if !split {
            return vec![t];
        }
        // split before every replacement character (the delimiter stays with the word after it)
        let mut out: Vec<String> = vec![];
        let mut cur = String::new();
        for c in t.chars() {
            if c == rep && !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            cur.push(c);
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        out
    }

    /// Best segmentation of one word.
    fn viterbi(&self, word: &str, out: &mut Vec<u32>) {
        let starts: Vec<usize> = word
            .char_indices()
            .map(|(i, _)| i)
            .chain([word.len()])
            .collect();
        let n = starts.len() - 1;
        // best[k] = (score, previous char index, piece id) for the prefix of k characters
        let mut best: Vec<(f64, usize, Option<u32>)> = vec![(f64::NEG_INFINITY, 0, None); n + 1];
        best[0].0 = 0.0;
        for b in 0..n {
            if best[b].0 == f64::NEG_INFINITY {
                continue;
            }
            let mut single = false;
            for len in 1..=self.max_chars.min(n - b) {
                let piece = &word[starts[b]..starts[b + len]];
                if let Some(&id) = self.index.get(piece) {
                    let sc = best[b].0 + self.pieces[id as usize].1 as f64;
                    if sc > best[b + len].0 {
                        best[b + len] = (sc, b, Some(id));
                    }
                    if len == 1 {
                        single = true;
                    }
                }
            }
            if !single {
                let sc = best[b].0 + self.unk_score;
                if sc > best[b + 1].0 {
                    best[b + 1] = (sc, b, self.unk);
                }
            }
        }
        let mut ids = vec![];
        let mut k = n;
        while k > 0 {
            let (_, p, id) = best[k];
            ids.push(id);
            k = p;
        }
        ids.reverse();
        let mut last_unk = false;
        for id in ids {
            match id {
                Some(i) => {
                    let is_unk = Some(i) == self.unk;
                    if !(is_unk && last_unk) {
                        out.push(i);
                    }
                    last_unk = is_unk;
                }
                // no unknown token in the vocabulary: the character is dropped
                None => last_unk = false,
            }
        }
    }

    /// Token ids of `text` (no special tokens added).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        for w in self.words(self.normalize(text)) {
            self.viterbi(&w, &mut out);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clusters_keep_marks_with_their_base() {
        assert_eq!(clusters("e\u{301}x"), vec!["e\u{301}", "x"]);
        assert_eq!(clusters("a\r\nb"), vec!["a", "\r\n", "b"]);
        assert_eq!(clusters("👍🏽!"), vec!["👍🏽", "!"]);
        assert_eq!(clusters(""), Vec::<&str>::new());
    }

    #[test]
    fn squeeze_collapses_runs() {
        assert_eq!(squeeze("a   b  c d", false, 2), "a b c d");
        assert_eq!(squeeze("a \t b", true, 1), "a b");
    }

    #[test]
    fn a_tiny_model_segments_by_score() {
        let j = r#"{"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁",-2.0],["a",-3.0],["b",-3.0],["ab",-1.0],["▁a",-1.5]]},
                    "normalizer":null,"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}}"#;
        let u = Unigram::from_json(j).unwrap();
        // "▁"+"ab" (−3) beats "▁a"+"b" (−4.5)
        assert_eq!(u.encode("ab"), vec![1, 4]);
        assert_eq!(u.encode("a b"), vec![5, 1, 3]);
        assert_eq!(u.encode(""), Vec::<u32>::new());
        // unknown characters fuse into one unknown token
        assert_eq!(u.encode("zz"), vec![1, 0]);
    }

    /// Ids produced by the Hugging Face `tokenizers` library for a small trained Unigram model with
    /// the sentencepiece normalisation map (the XLM-R layout).
    #[test]
    fn matches_the_reference_ids() {
        let u = Unigram::from_json(include_str!("unigram_test_tok.json")).unwrap();
        let mut n = 0;
        for line in include_str!("unigram_test_vectors.jsonl")
            .lines()
            .filter(|l| !l.is_empty())
        {
            let v: Value = serde_json::from_str(line).unwrap();
            let text = v["text"].as_str().unwrap();
            let want: Vec<u32> = v["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(u.encode(text), want, "text {text:?}");
            n += 1;
        }
        assert!(n >= 30);
    }
}
