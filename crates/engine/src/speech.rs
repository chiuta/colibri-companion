//! Speech to text for the server: a Whisper model, its tokenizer and the audio front-end behind one
//! call. WAV input only (the decoder in [`crate::audio`] reads PCM and float WAV); other containers
//! are refused by name. The language is given or, for multilingual models, picked from the first
//! window by the model itself; English-only models take no language token.
//!
//! Written from the published Whisper recipe (prompt `<|startoftranscript|> <|lang|> <|transcribe|>
//! <|notimestamps|>`, greedy decoding). Checked on a small random model for plumbing; **no real
//! Whisper checkpoint has been run**, so the quality of the text is unknown.
use crate::audio::{
    DecodeOptions, MelConfig, MelExtractor, TranscribeOptions, Whisper, WhisperConfig,
    load_audio_16k,
};
use crate::tokenizer::Tokenizer;
use std::path::Path;

/// Whisper's language codes (the tokens `<|en|>`, `<|ro|>`, …).
const LANGS: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su", "yue",
];

/// Longest audio accepted in one request, in seconds.
pub const MAX_SECONDS: usize = 15 * 60;

pub struct Stt {
    whisper: Whisper,
    tok: Tokenizer,
    mel: MelExtractor,
    sot: usize,
    eot: usize,
    transcribe: Option<usize>,
    no_timestamps: Option<usize>,
    langs: Vec<(String, usize)>,
}

impl Stt {
    /// A Hugging Face Whisper folder: `config.json`, `tokenizer.json`, safetensors.
    pub fn open(dir: &Path) -> Result<Stt, String> {
        let text = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("config.json: {e}"))?;
        let cfg = WhisperConfig::from_json(&text).map_err(|e| e.to_string())?;
        let whisper = Whisper::open_dir(dir).map_err(|e| e.to_string())?;
        let tok = Tokenizer::from_file(&dir.join("tokenizer.json"))
            .map_err(|e| format!("tokenizer.json: {e}"))?;
        let mel = MelConfig {
            n_mels: cfg.n_mels,
            // the encoder's positions cover this much audio (30 s for the released models)
            chunk_seconds: cfg.max_source as f32 * 0.02,
            ..MelConfig::default()
        };
        Stt::new(whisper, tok, mel)
    }

    pub fn new(whisper: Whisper, tok: Tokenizer, mel: MelConfig) -> Result<Stt, String> {
        let id = |t: &str| tok.token_to_id(t).map(|i| i as usize);
        let sot =
            id("<|startoftranscript|>").ok_or("the tokenizer has no <|startoftranscript|>")?;
        let eot = id("<|endoftext|>").ok_or("the tokenizer has no <|endoftext|>")?;
        let langs = LANGS
            .iter()
            .filter_map(|l| id(&format!("<|{l}|>")).map(|i| (l.to_string(), i)))
            .collect();
        let (transcribe, no_timestamps) = (id("<|transcribe|>"), id("<|notimestamps|>"));
        let mel = MelExtractor::new(mel).map_err(|e| e.to_string())?;
        Ok(Stt {
            whisper,
            tok,
            mel,
            sot,
            eot,
            transcribe,
            no_timestamps,
            langs,
        })
    }

    /// Does the model speak more than English (so a language token belongs in the prompt)?
    pub fn multilingual(&self) -> bool {
        self.langs.len() > 1
    }

    fn language_token(&self, code: &str) -> Result<usize, String> {
        let c = code.trim().to_ascii_lowercase();
        self.langs
            .iter()
            .find(|(l, _)| *l == c)
            .map(|(_, i)| *i)
            .ok_or_else(|| format!("the model has no language `{code}`"))
    }

    /// The most likely language of the first window, by one decoder step.
    fn detect(&self, audio: &[f32]) -> Result<usize, String> {
        let chunk = self.mel.config().chunk_samples();
        let m = self
            .mel
            .log_mel(&audio[..audio.len().min(chunk)], true)
            .map_err(|e| e.to_string())?;
        let enc = self.whisper.encode(&m).map_err(|e| e.to_string())?;
        let mut cache = self.whisper.start(&enc).map_err(|e| e.to_string())?;
        let logits = self
            .whisper
            .step(&mut cache, &[self.sot])
            .map_err(|e| e.to_string())?;
        self.langs
            .iter()
            .filter(|(_, i)| *i < logits.len())
            .max_by(|a, b| logits[a.1].total_cmp(&logits[b.1]))
            .map(|(_, i)| *i)
            .ok_or_else(|| "no language token fits the model".to_string())
    }

    /// Text of mono audio at the extractor's sample rate (16 kHz for Whisper).
    pub fn transcribe_samples(
        &self,
        audio: &[f32],
        language: Option<&str>,
    ) -> Result<String, String> {
        if audio.is_empty() {
            return Err("the audio is empty".into());
        }
        let rate = self.mel.config().sample_rate as usize;
        if audio.len() > MAX_SECONDS * rate {
            return Err(format!(
                "the audio is longer than {} minutes",
                MAX_SECONDS / 60
            ));
        }
        let mut prompt = vec![self.sot];
        if self.multilingual() {
            prompt.push(match language.filter(|l| !l.trim().is_empty()) {
                Some(l) => self.language_token(l)?,
                None => self.detect(audio)?,
            });
        } else if let Some(l) = language.filter(|l| !l.trim().is_empty())
            && !l.trim().eq_ignore_ascii_case("en")
        {
            return Err("this model only speaks English".into());
        }
        prompt.extend(self.transcribe);
        prompt.extend(self.no_timestamps);
        let mut decode = DecodeOptions::new(prompt, self.eot);
        decode.max_new_tokens = 224
            .min(self.whisper.config().max_target.saturating_sub(8))
            .max(1);
        // other special tokens and timestamps are never part of the text
        decode.suppress = (self.eot + 1..self.whisper.config().vocab).collect();
        decode.suppress_at_start = vec![self.eot];
        let t = self
            .whisper
            .transcribe(audio, &self.mel, &TranscribeOptions { decode, vad: None })
            .map_err(|e| e.to_string())?;
        let ids: Vec<u32> = t.tokens.iter().map(|&i| i as u32).collect();
        Ok(self.tok.decode_with(&ids, true).trim().to_string())
    }

    /// Text of a WAV file (any PCM or float format and sample rate; resampled to 16 kHz).
    pub fn transcribe_wav(&self, bytes: &[u8], language: Option<&str>) -> Result<String, String> {
        if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(
                "only WAV audio is supported (mp3, m4a, ogg and flac are not decoded here)".into(),
            );
        }
        let audio = load_audio_16k(bytes).map_err(|e| e.to_string())?;
        if self.mel.config().sample_rate != 16_000 {
            return Err("this speech model does not use 16 kHz audio".into());
        }
        self.transcribe_samples(&audio, language)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::tests::{sine, tiny_mel_cfg, tiny_model};

    /// Ids 0..=26 are single characters; 27.. are Whisper's specials (a miniature vocabulary).
    fn tiny_tok() -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        for (i, c) in "abcdefghijklmnopqrstuvwxyz".chars().enumerate() {
            vocab.insert(c.to_string(), i.into());
        }
        let names = [
            "<|endoftext|>",
            "<|startoftranscript|>",
            "<|en|>",
            "<|ro|>",
            "<|transcribe|>",
            "<|notimestamps|>",
        ];
        let added: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(i, n)| serde_json::json!({"id": 26 + i, "content": n, "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}))
            .collect();
        serde_json::from_value::<serde_json::Value>(serde_json::json!({
            "added_tokens": added,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        }))
        .map(|v| Tokenizer::from_json(&v.to_string()).unwrap())
        .unwrap()
    }

    fn mel() -> MelConfig {
        tiny_mel_cfg()
    }

    #[test]
    fn a_small_random_model_runs_end_to_end() {
        // the random model's vocabulary is 40 wide; the tokenizer's specials sit at 26..32
        let stt = Stt::new(tiny_model(3), tiny_tok(), mel()).unwrap();
        assert!(stt.multilingual());
        let audio = sine(440.0, 16_000, 0.3, 0.5);
        let a = stt.transcribe_samples(&audio, Some("en")).unwrap();
        let b = stt.transcribe_samples(&audio, Some("en")).unwrap();
        assert_eq!(a, b, "greedy decoding is deterministic");
        // an unknown language is refused, a known one other than the default runs
        assert!(stt.transcribe_samples(&audio, Some("xx")).is_err());
        stt.transcribe_samples(&audio, Some("ro")).unwrap();
        // no language: the model picks one of its own tokens
        stt.transcribe_samples(&audio, None).unwrap();
        assert!(stt.transcribe_samples(&[], None).is_err());
    }

    #[test]
    fn wav_input_is_checked() {
        let stt = Stt::new(tiny_model(4), tiny_tok(), mel()).unwrap();
        assert!(
            stt.transcribe_wav(b"ID3 not a wav at all", None)
                .unwrap_err()
                .contains("WAV")
        );
        let wav = crate::audio::write_wav(
            &crate::audio::Wav {
                sample_rate: 16_000,
                channels: 1,
                samples: sine(300.0, 16_000, 0.2, 0.4),
            },
            crate::audio::SampleFormat::Pcm16,
        )
        .unwrap();
        stt.transcribe_wav(&wav, Some("en")).unwrap();
    }
}
