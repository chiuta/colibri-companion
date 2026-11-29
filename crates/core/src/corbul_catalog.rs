//! Verified, dated catalogue of downloadable models that Companion's own
//! engine (corbul) can run, one or more real repos per architecture family.
//!
//! Rules (same as `light_models`):
//! * Only entries whose figures were read on a primary page (the Hugging Face
//!   repo "files" page or model page) on [`CHECKED`] are in [`CORBUL_MODELS`].
//!   Everything else is in [`UNVERIFIED`] with the reason. Nothing is invented.
//! * `size_bytes` is the decimal figure(s) printed on the page (the page rounds
//!   to 3 significant digits, e.g. "4.97 GB"); `size_printed` quotes it. Where
//!   several shards are printed their printed sizes are added; where only the
//!   folder total is printed that total is used (see `size_printed`).
//! * `params_b` is `Some` only if a number is part of the repo name or printed
//!   on a page; `None` otherwise. It is NOT computed.
//! * Safetensors dtype is usually NOT printed on the files page. Unless
//!   `dtype_printed` is true the `format` is inferred from printed size divided
//!   by parameter count (about 2 bytes per parameter = BF16/F16, about 4 =
//!   F32) and must be re-checked before use.
//! * `third_party` marks repos that are not published by the model's vendor
//!   (quantisers, converters). They are listed when the vendor repo has no
//!   GGUF/safetensors corbul can read, or when a small GGUF is more practical.
//! * RAM tiers reuse the `light_models` rules: need = size_gb + 2.0,
//!   comfortable = size_gb * 1.5 + 2.0, rounded UP to 4 / 8 / 16 / 32 GB;
//!   above 32 GB there is no tier (flagship, see [`ram_need_gb`]).
//! * Nothing here was downloaded or run in corbul. "Corbul supports the
//!   family" is the product's claim; this file only says a real file exists.
//! * [`for_ram`] ordering (larger download that still fits comfortably first)
//!   is a transparent heuristic, not a quality benchmark.

use crate::light_models::tier_for;

/// Date on which the figures below were read.
pub const CHECKED: &str = "2026-11-28";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Chat,
    Embedding,
    Speech,
    Vision,
    Seq2Seq,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Gguf,
    SafetensorsBf16,
    /// Safetensors stored at about 4 bytes per parameter (inferred).
    SafetensorsF32,
    SafetensorsFp8,
    Mxfp4,
    Gptq,
    Awq,
}

#[derive(Clone, Copy, Debug)]
pub struct CorbulModel {
    /// Stable family id, e.g. "gemma4".
    pub family: &'static str,
    pub family_label: &'static str,
    pub kind: Kind,
    pub repo: &'static str,
    /// Exact file names printed on the page (shards listed one by one).
    pub files: &'static [&'static str],
    pub format: Format,
    pub size_bytes: u64,
    /// The figure(s) as printed on the page.
    pub size_printed: &'static str,
    pub params_b: Option<f32>,
    /// Licence exactly as printed, or a statement that the page did not print it.
    pub licence: &'static str,
    /// The page the figures were read on.
    pub source_url: &'static str,
    /// (experts, active experts per token) only when read on a page.
    pub moe: Option<(u32, u32)>,
    /// True only if the page printed the dtype / quantisation tag.
    pub dtype_printed: bool,
    pub third_party: bool,
    pub note_ro: &'static str,
    pub note_en: &'static str,
}

/// A family that has no verified entry, with the reason.
#[derive(Clone, Copy, Debug)]
pub struct Unverified {
    pub family: &'static str,
    pub family_label: &'static str,
    pub repo_tried: &'static str,
    pub reason: &'static str,
}

/// How well a model fits a RAM size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// Fits with room for the context (1.5x size + 2 GB).
    Comfortable,
    /// Weights plus runtime fit (size + 2 GB) but little room for context.
    Tight,
    No,
}

/// Every family id the product claims corbul supports.
pub const REQUIRED_FAMILIES: &[&str] = &[
    "gemma4",
    "gemma3",
    "phi",
    "olmo2",
    "granite",
    "cohere",
    "internlm2",
    "stablelm",
    "starcoder2",
    "exaone",
    "baichuan",
    "minicpm",
    "smollm3",
    "gpt2",
    "gptj",
    "gptneox",
    "falcon",
    "bloom",
    "mpt",
    "dbrx",
    "phi35moe",
    "mixtral",
    "qwen3moe",
    "gptoss",
    "llama4",
    "grok1",
    "hunyuan",
    "ernie45",
    "deepseekv2",
    "deepseekv3",
    "kimik2",
    "minimaxm2",
    "minimaxm1",
    "minimaxtext01",
    "olmoe",
    "arctic",
    "granitemoe",
    "glm45air",
    "t5",
    "flant5",
    "mt5",
    "umt5",
    "bart",
    "mbart",
    "marian",
    "pegasus",
    "opt",
    "zamba",
    "zamba2",
    "mamba",
    "mamba2",
    "falconmamba",
    "rwkv4",
    "rwkv5",
    "rwkv6",
    "rwkv7",
    "jamba",
    "bamba",
    "falconh1",
    "granitemoehybrid",
    "nemotronh",
    "lfm2",
    "bert",
    "vision",
    "whisper",
];

pub const CORBUL_MODELS: &[CorbulModel] = &[
    CorbulModel {
        family: "gemma4",
        family_label: "Gemma 4",
        kind: Kind::Chat,
        repo: "unsloth/gemma-4-12B-it-qat-GGUF",
        files: &["gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"],
        format: Format::Gguf,
        size_bytes: 6_720_000_000,
        size_printed: "6.72 GB",
        params_b: Some(12.0),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: true,
        note_ro: "Gemma 4 12B, cuantizare QAT Q4_K_XL (unsloth). Pentru imagini e nevoie si de mmproj-F16.gguf (175 MB, in acelasi repo); corbul nu serveste inca imagini, deci nu e descarcat.",
        note_en: "Gemma 4 12B, QAT Q4_K_XL quant (unsloth). Image input also needs mmproj-F16.gguf (175 MB, same repo); corbul does not serve images yet, so it is not downloaded.",
    },
    CorbulModel {
        family: "gemma3",
        family_label: "Gemma 3",
        kind: Kind::Chat,
        repo: "unsloth/gemma-3-1b-it-GGUF",
        files: &["gemma-3-1b-it-Q4_K_M.gguf"],
        format: Format::Gguf,
        size_bytes: 806_000_000,
        size_printed: "806 MB",
        params_b: Some(1.0),
        licence: "gemma",
        source_url: "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: true,
        note_ro: "Cel mai mic Gemma 3 (1B instruct); licenta Gemma, nu una permisiva standard.",
        note_en: "Smallest Gemma 3 (1B instruct); Gemma licence, not a standard permissive one.",
    },
    CorbulModel {
        family: "phi",
        family_label: "Phi-3 / Phi-4",
        kind: Kind::Chat,
        repo: "microsoft/Phi-3-mini-4k-instruct-gguf",
        files: &["Phi-3-mini-4k-instruct-q4.gguf"],
        format: Format::Gguf,
        size_bytes: 2_390_000_000,
        size_printed: "2.39 GB",
        params_b: None,
        licence: "mit",
        source_url: "https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: false,
        note_ro: "Phi-3 mini 4k, repo oficial Microsoft (q4). Alt fisier: ...-fp16.gguf, 7.64 GB.",
        note_en: "Phi-3 mini 4k, official Microsoft repo (q4). Other file: ...-fp16.gguf, 7.64 GB.",
    },
    CorbulModel {
        family: "phi",
        family_label: "Phi-3 / Phi-4",
        kind: Kind::Chat,
        repo: "microsoft/phi-4-gguf",
        files: &["phi-4-Q4_K_S.gguf"],
        format: Format::Gguf,
        size_bytes: 8_440_000_000,
        size_printed: "8.44 GB",
        params_b: None,
        licence: "mit",
        source_url: "https://huggingface.co/microsoft/phi-4-gguf/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: false,
        note_ro: "Phi-4, repo oficial Microsoft. Alte fisiere: Q8_0 15.6 GB, bf16 29.3 GB.",
        note_en: "Phi-4, official Microsoft repo. Other files: Q8_0 15.6 GB, bf16 29.3 GB.",
    },
    CorbulModel {
        family: "olmo2",
        family_label: "OLMo 2",
        kind: Kind::Chat,
        repo: "allenai/OLMo-2-0425-1B",
        files: &[
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ],
        format: Format::SafetensorsF32,
        size_bytes: 5_936_000_000,
        size_printed: "4.98 GB + 956 MB",
        params_b: Some(1.0),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/allenai/OLMo-2-0425-1B/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Model de baza (nu instruct). Dimensiunea indica F32 (dedusa, neafisata); daca corbul cere BF16/F16, trebuie convertit.",
        note_en: "Base model (not instruct). Size suggests F32 (inferred, not printed); convert if corbul needs BF16/F16.",
    },
    CorbulModel {
        family: "granite",
        family_label: "Granite",
        kind: Kind::Chat,
        repo: "ibm-granite/granite-3.2-2b-instruct",
        files: &[
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ],
        format: Format::SafetensorsBf16,
        size_bytes: 5_067_100_000,
        size_printed: "5 GB + 67.1 MB (folder 5.07 GB)",
        params_b: Some(2.0),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/ibm-granite/granite-3.2-2b-instruct/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Granite 3.2 2B instruct, repo IBM. Dtype dedus (BF16), nu afisat.",
        note_en: "Granite 3.2 2B instruct, IBM repo. Dtype inferred (BF16), not printed.",
    },
    CorbulModel {
        family: "cohere",
        family_label: "Cohere / Command-R",
        kind: Kind::Chat,
        repo: "DevQuasar/CohereForAI.c4ai-command-r7b-12-2024-GGUF",
        files: &["CohereForAI.c4ai-command-r7b-12-2024.Q4_K_M.gguf"],
        format: Format::Gguf,
        size_bytes: 5_060_000_000,
        size_printed: "5.06 GB",
        params_b: Some(7.0),
        licence: "not printed on the page read",
        source_url: "https://huggingface.co/DevQuasar/CohereForAI.c4ai-command-r7b-12-2024-GGUF/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: true,
        note_ro: "Command R7B. Pagina nu tipareste licenta; conversia MLX BF16 a aceluiasi model (mlx-community) tipareste cc-by-nc-4.0 (necomercial). Verificati inainte de folosire comerciala.",
        note_en: "Command R7B. This page prints no licence; the mlx-community BF16 conversion of the same model prints cc-by-nc-4.0 (non-commercial). Check before commercial use.",
    },
    CorbulModel {
        family: "internlm2",
        family_label: "InternLM2",
        kind: Kind::Chat,
        repo: "internlm/internlm2_5-1_8b-chat",
        files: &[
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ],
        format: Format::SafetensorsBf16,
        size_bytes: 3_780_000_000,
        size_printed: "1.98 GB + 1.8 GB (folder 3.78 GB)",
        params_b: Some(1.8),
        licence: "other",
        source_url: "https://huggingface.co/internlm/internlm2_5-1_8b-chat/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "InternLM 2.5 1.8B chat; licenta tiparita este doar 'other' (a se citi fisierul de licenta).",
        note_en: "InternLM 2.5 1.8B chat; the printed licence is just 'other' (read the licence text).",
    },
    CorbulModel {
        family: "stablelm",
        family_label: "StableLM",
        kind: Kind::Chat,
        repo: "stabilityai/stablelm-2-1_6b",
        files: &["model.safetensors"],
        format: Format::SafetensorsBf16,
        size_bytes: 3_290_000_000,
        size_printed: "3.29 GB",
        params_b: Some(1.6),
        licence: "other",
        source_url: "https://huggingface.co/stabilityai/stablelm-2-1_6b/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Model de baza StableLM 2 1.6B; licenta 'other' (LICENSE.md in repo).",
        note_en: "StableLM 2 1.6B base model; licence 'other' (LICENSE.md in the repo).",
    },
    CorbulModel {
        family: "starcoder2",
        family_label: "StarCoder2",
        kind: Kind::Chat,
        repo: "bigcode/starcoder2-3b",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 12_100_000_000,
        size_printed: "12.1 GB",
        params_b: Some(3.0),
        licence: "bigcode-openrail-m",
        source_url: "https://huggingface.co/bigcode/starcoder2-3b/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Model de cod (completare), nu chat. Dimensiunea indica F32 (dedus).",
        note_en: "Code completion model, not chat. Size suggests F32 (inferred).",
    },
    CorbulModel {
        family: "exaone",
        family_label: "EXAONE",
        kind: Kind::Chat,
        repo: "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct",
        files: &[
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ],
        format: Format::SafetensorsF32,
        size_bytes: 9_630_000_000,
        size_printed: "4.98 GB + 4.65 GB (folder 9.63 GB)",
        params_b: Some(2.4),
        licence: "exaone",
        source_url: "https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Licenta EXAONE proprie (nu standard). Dimensiunea indica F32 (dedus). Exista si un repo GGUF oficial LGAI (neverificat aici).",
        note_en: "Custom EXAONE licence. Size suggests F32 (inferred). An official LGAI GGUF repo also exists (not read here).",
    },
    CorbulModel {
        family: "baichuan",
        family_label: "Baichuan",
        kind: Kind::Chat,
        repo: "second-state/Baichuan2-7B-Chat-GGUF",
        files: &["Baichuan2-7B-Chat-Q4_K_M.gguf"],
        format: Format::Gguf,
        size_bytes: 4_610_000_000,
        size_printed: "4.61 GB",
        params_b: Some(7.0),
        licence: "not printed on the page read",
        source_url: "https://huggingface.co/second-state/Baichuan2-7B-Chat-GGUF/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: true,
        note_ro: "Repo-ul oficial baichuan-inc are doar pytorch_model.bin (15 GB); licenta comunitara Baichuan2 e un PDF in repo-ul oficial.",
        note_en: "The official baichuan-inc repo has only pytorch_model.bin (15 GB); its licence is the Baichuan2 community licence PDF.",
    },
    CorbulModel {
        family: "minicpm",
        family_label: "MiniCPM",
        kind: Kind::Chat,
        repo: "openbmb/MiniCPM4-0.5B",
        files: &["model.safetensors"],
        format: Format::SafetensorsBf16,
        size_bytes: 868_000_000,
        size_printed: "868 MB",
        params_b: Some(0.5),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/openbmb/MiniCPM4-0.5B/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Cel mai mic model din lista; intra in 4 GB. Dtype dedus.",
        note_en: "Smallest model in the list; fits 4 GB. Dtype inferred.",
    },
    CorbulModel {
        family: "smollm3",
        family_label: "SmolLM3",
        kind: Kind::Chat,
        repo: "HuggingFaceTB/SmolLM3-3B",
        files: &[
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ],
        format: Format::SafetensorsBf16,
        size_bytes: 6_150_000_000,
        size_printed: "4.97 GB + 1.18 GB (folder 6.17 GB)",
        params_b: Some(3.0),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "SmolLM3 3B, repo Hugging Face. Dtype dedus (BF16).",
        note_en: "SmolLM3 3B, Hugging Face repo. Dtype inferred (BF16).",
    },
    CorbulModel {
        family: "gpt2",
        family_label: "GPT-2",
        kind: Kind::Chat,
        repo: "openai-community/gpt2",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 548_000_000,
        size_printed: "548 MB",
        params_b: None,
        licence: "not printed on the page read",
        source_url: "https://huggingface.co/gpt2/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "GPT-2 small, doar pentru test (calitate scazuta). Licenta nu e tiparita pe pagina de fisiere.",
        note_en: "GPT-2 small, for testing only (low quality). Licence is not printed on the files page.",
    },
    CorbulModel {
        family: "gptneox",
        family_label: "GPT-NeoX (Pythia)",
        kind: Kind::Chat,
        repo: "EleutherAI/pythia-160m",
        files: &["model.safetensors"],
        format: Format::SafetensorsBf16,
        size_bytes: 375_000_000,
        size_printed: "375 MB",
        params_b: Some(0.16),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/EleutherAI/pythia-160m/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Pythia 160M (arhitectura GPT-NeoX), doar pentru test. Dtype neafisat (probabil F16).",
        note_en: "Pythia 160M (GPT-NeoX architecture), for testing only. Dtype not printed (likely F16).",
    },
    CorbulModel {
        family: "falcon",
        family_label: "Falcon",
        kind: Kind::Chat,
        repo: "martintomov/falcon-7b-instruct-Q8_0-GGUF",
        files: &["falcon-7b-instruct-q8_0.gguf"],
        format: Format::Gguf,
        size_bytes: 7_670_000_000,
        size_printed: "7.67 GB",
        params_b: Some(7.0),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/martintomov/falcon-7b-instruct-Q8_0-GGUF/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: true,
        note_ro: "Conversie comunitara; repo-ul tiiuae/falcon-rw-1b are doar pytorch_model.bin.",
        note_en: "Community conversion; tiiuae/falcon-rw-1b has only pytorch_model.bin.",
    },
    CorbulModel {
        family: "bloom",
        family_label: "BLOOM",
        kind: Kind::Chat,
        repo: "bigscience/bloom-560m",
        files: &["model.safetensors"],
        format: Format::SafetensorsBf16,
        size_bytes: 1_120_000_000,
        size_printed: "1.12 GB",
        params_b: Some(0.56),
        licence: "bigscience-bloom-rail-1.0",
        source_url: "https://huggingface.co/bigscience/bloom-560m/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "BLOOM 560M multilingv; licenta RAIL cu restrictii de utilizare.",
        note_en: "BLOOM 560M multilingual; RAIL licence with use restrictions.",
    },
    CorbulModel {
        family: "dbrx",
        family_label: "DBRX",
        kind: Kind::Chat,
        repo: "dranger003/dbrx-instruct-iMat.GGUF",
        files: &["ggml-dbrx-instruct-16x12b-iq1_s.gguf"],
        format: Format::Gguf,
        size_bytes: 26_900_000_000,
        size_printed: "26.9 GB",
        params_b: Some(132.0),
        licence: "databricks-open-model-license",
        source_url: "https://huggingface.co/dranger003/dbrx-instruct-iMat.GGUF/tree/main",
        moe: Some((16, 4)),
        dtype_printed: true,
        third_party: true,
        note_ro: "Cuantizare extrema IQ1_S (calitate redusa). 132B total / 36B active, 16 experti, 4 activi (cardul alpindale/dbrx-instruct). Fisiere mai mari in acelasi repo.",
        note_en: "Extreme IQ1_S quant (reduced quality). 132B total / 36B active, 16 experts, 4 active (alpindale/dbrx-instruct card). Larger files in the same repo.",
    },
    CorbulModel {
        family: "phi35moe",
        family_label: "Phi-3.5-MoE",
        kind: Kind::Chat,
        repo: "mradermacher/Phi-3.5-MoE-instruct-GGUF",
        files: &["Phi-3.5-MoE-instruct.Q4_K_M.gguf"],
        format: Format::Gguf,
        size_bytes: 25_300_000_000,
        size_printed: "25.3 GB",
        params_b: None,
        licence: "mit",
        source_url: "https://huggingface.co/mradermacher/Phi-3.5-MoE-instruct-GGUF/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: true,
        note_ro: "Numarul de experti nu a fost citit pe aceasta pagina. Alte fisiere: Q2_K 15.3 GB, Q8_0 44.5 GB.",
        note_en: "Expert counts were not read on this page. Other files: Q2_K 15.3 GB, Q8_0 44.5 GB.",
    },
    CorbulModel {
        family: "mixtral",
        family_label: "Mixtral",
        kind: Kind::Chat,
        repo: "TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF",
        files: &["mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf"],
        format: Format::Gguf,
        size_bytes: 26_400_000_000,
        size_printed: "26.4 GB",
        params_b: None,
        licence: "Apache-2.0",
        source_url: "https://huggingface.co/TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: true,
        note_ro: "Alt fisier: Q2_K (mixtral-8x7b-instruct-v0.1.Q2_K.gguf) 15.6 GB.",
        note_en: "Other file: Q2_K (mixtral-8x7b-instruct-v0.1.Q2_K.gguf) 15.6 GB.",
    },
    CorbulModel {
        family: "qwen3moe",
        family_label: "Qwen3-MoE",
        kind: Kind::Chat,
        repo: "unsloth/Qwen3-30B-A3B-GGUF",
        files: &["Qwen3-30B-A3B-Q4_K_M.gguf"],
        format: Format::Gguf,
        size_bytes: 18_600_000_000,
        size_printed: "18.6 GB",
        params_b: Some(30.0),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: true,
        note_ro: "MoE 30B total, ~3B activi (din nume). Alt fisier: Qwen3-30B-A3B-Q8_0.gguf 32.5 GB.",
        note_en: "MoE 30B total, ~3B active (from the name). Other file: Qwen3-30B-A3B-Q8_0.gguf 32.5 GB.",
    },
    CorbulModel {
        family: "gptoss",
        family_label: "gpt-oss",
        kind: Kind::Chat,
        repo: "openai/gpt-oss-20b",
        files: &[
            "model-00000-of-00002.safetensors",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ],
        format: Format::Mxfp4,
        size_bytes: 13_760_000_000,
        size_printed: "4.79 GB + 4.8 GB + 4.17 GB (repo total 41.3 GB incl. original/ and metal/)",
        params_b: Some(20.0),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/openai/gpt-oss-20b/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: false,
        note_ro: "MXFP4 (eticheta afisata pe pagina). Descarcati doar cele 3 fisiere safetensors, nu folderele original/ si metal/.",
        note_en: "MXFP4 (tag printed on the page). Download only the 3 safetensors files, not the original/ and metal/ folders.",
    },
    CorbulModel {
        family: "llama4",
        family_label: "Llama 4 Scout",
        kind: Kind::Chat,
        repo: "unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF",
        files: &[
            "UD-Q4_K_XL/Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL-00001-of-00002.gguf",
            "UD-Q4_K_XL/Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL-00002-of-00002.gguf",
        ],
        format: Format::Gguf,
        size_bytes: 62_000_000_000,
        size_printed: "49.6 GB + 12.4 GB",
        params_b: None,
        licence: "not printed on the page read",
        source_url: "https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF/tree/main/UD-Q4_K_XL",
        moe: None,
        dtype_printed: true,
        third_party: true,
        note_ro: "Flagship: 17B active, 16 experti (din nume), nevoie de ~64 GB RAM. Licenta Llama 4 (meta-llama, repo cu acces conditionat) nu a fost citita.",
        note_en: "Flagship: 17B active, 16 experts (from the name), needs ~64 GB RAM. The Llama 4 licence (gated meta-llama repo) was not read.",
    },
    CorbulModel {
        family: "hunyuan",
        family_label: "Hunyuan-MoE",
        kind: Kind::Chat,
        repo: "tencent/Hunyuan-A13B-Instruct-GPTQ-Int4",
        files: &[
            "model-00001-of-00009.safetensors",
            "model-00002-of-00009.safetensors",
            "model-00003-of-00009.safetensors",
            "model-00004-of-00009.safetensors",
            "model-00005-of-00009.safetensors",
            "model-00006-of-00009.safetensors",
            "model-00007-of-00009.safetensors",
            "model-00008-of-00009.safetensors",
            "model-00009-of-00009.safetensors",
        ],
        format: Format::Gptq,
        size_bytes: 42_700_000_000,
        size_printed: "folder total 42.7 GB (9 shards, 2.69-5 GB each)",
        params_b: None,
        licence: "tencent-hunyuan-a13b",
        source_url: "https://huggingface.co/tencent/Hunyuan-A13B-Instruct-GPTQ-Int4/tree/main",
        moe: None,
        dtype_printed: true,
        third_party: false,
        note_ro: "Flagship GPTQ Int4 (13B active, din nume). Licenta Tencent proprie.",
        note_en: "Flagship GPTQ Int4 (13B active, from the name). Custom Tencent licence.",
    },
    CorbulModel {
        family: "ernie45",
        family_label: "ERNIE 4.5",
        kind: Kind::Chat,
        repo: "bartowski/baidu_ERNIE-4.5-21B-A3B-Thinking-GGUF",
        files: &["baidu_ERNIE-4.5-21B-A3B-Thinking-Q4_K_M.gguf"],
        format: Format::Gguf,
        size_bytes: 13_500_000_000,
        size_printed: "13.50 GB",
        params_b: Some(21.0),
        licence: "not printed on the page read",
        source_url: "https://huggingface.co/bartowski/baidu_ERNIE-4.5-21B-A3B-Thinking-GGUF",
        moe: Some((64, 6)),
        dtype_printed: true,
        third_party: true,
        note_ro: "Varianta 'Thinking'. Expertii (64 text, 6 activi) si Apache-2.0 sunt citite pe cardul baidu/ERNIE-4.5-21B-A3B-PT, nu pe acest repo.",
        note_en: "'Thinking' variant. Experts (64 text, 6 active) and Apache-2.0 were read on the baidu/ERNIE-4.5-21B-A3B-PT card, not on this repo.",
    },
    CorbulModel {
        family: "deepseekv2",
        family_label: "DeepSeek-V2-Lite",
        kind: Kind::Chat,
        repo: "deepseek-ai/DeepSeek-V2-Lite",
        files: &[
            "model-00001-of-000004.safetensors",
            "model-00002-of-000004.safetensors",
            "model-00003-of-000004.safetensors",
            "model-00004-of-000004.safetensors",
        ],
        format: Format::SafetensorsBf16,
        size_bytes: 31_400_000_000,
        size_printed: "8.59 GB x3 + 5.64 GB (folder 31.4 GB)",
        params_b: None,
        licence: "deepseek",
        source_url: "https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Model de baza (nu chat). Licenta 'deepseek' proprie (fisier LICENSE). Dtype dedus (BF16).",
        note_en: "Base model (not chat). Custom 'deepseek' licence (LICENSE file). Dtype inferred (BF16).",
    },
    CorbulModel {
        family: "minimaxm1",
        family_label: "MiniMax-M1",
        kind: Kind::Chat,
        repo: "MiniMaxAI/MiniMax-M1-40k",
        files: &[
            "model-00000-of-00413.safetensors",
            "model-00412-of-00413.safetensors",
        ],
        format: Format::SafetensorsBf16,
        size_bytes: 912_000_000_000,
        size_printed: "folder total 912 GB (413 shards)",
        params_b: None,
        licence: "Apache-2.0",
        source_url: "https://huggingface.co/MiniMaxAI/MiniMax-M1-40k/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Flagship urias (~912 GB). 413 de shard-uri numerotate 00000..00412; aici sunt numite doar primul si ultimul. Nu se potriveste pe un PC obisnuit.",
        note_en: "Huge flagship (~912 GB). 413 shards numbered 00000..00412; only the first and last are named here. Not for an ordinary PC.",
    },
    CorbulModel {
        family: "olmoe",
        family_label: "OLMoE",
        kind: Kind::Chat,
        repo: "allenai/OLMoE-1B-7B-0924",
        files: &[
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ],
        format: Format::SafetensorsBf16,
        size_bytes: 13_800_000_000,
        size_printed: "5 GB + 5 GB + 3.84 GB (folder 13.8 GB)",
        params_b: Some(7.0),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/allenai/OLMoE-1B-7B-0924/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "7B total, ~1B activi (din nume); model de baza. Dtype dedus (BF16).",
        note_en: "7B total, ~1B active (from the name); base model. Dtype inferred (BF16).",
    },
    CorbulModel {
        family: "granitemoe",
        family_label: "GraniteMoE",
        kind: Kind::Chat,
        repo: "ibm-granite/granite-3.0-1b-a400m-instruct",
        files: &["model.safetensors"],
        format: Format::SafetensorsBf16,
        size_bytes: 2_670_000_000,
        size_printed: "2.67 GB",
        params_b: Some(1.0),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-instruct/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "MoE mic (400M activi, din nume). Dtype dedus (BF16).",
        note_en: "Small MoE (400M active, from the name). Dtype inferred (BF16).",
    },
    CorbulModel {
        family: "t5",
        family_label: "T5",
        kind: Kind::Seq2Seq,
        repo: "google-t5/t5-small",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 242_000_000,
        size_printed: "about 242 MB",
        params_b: None,
        licence: "apache-2.0",
        source_url: "https://huggingface.co/t5-small/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Pagina a fost citita prin aliasul 't5-small'. Dimensiunea indica F32 (dedus).",
        note_en: "Page was read through the alias 't5-small'. Size suggests F32 (inferred).",
    },
    CorbulModel {
        family: "flant5",
        family_label: "FLAN-T5",
        kind: Kind::Seq2Seq,
        repo: "google/flan-t5-small",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 308_000_000,
        size_printed: "308 MB",
        params_b: None,
        licence: "apache-2.0",
        source_url: "https://huggingface.co/google/flan-t5-small/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Dimensiunea indica F32 (dedus).",
        note_en: "Size suggests F32 (inferred).",
    },
    CorbulModel {
        family: "bart",
        family_label: "BART",
        kind: Kind::Seq2Seq,
        repo: "facebook/bart-base",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 558_000_000,
        size_printed: "558 MB",
        params_b: None,
        licence: "apache-2.0",
        source_url: "https://huggingface.co/facebook/bart-base/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Dimensiunea indica F32 (dedus).",
        note_en: "Size suggests F32 (inferred).",
    },
    CorbulModel {
        family: "zamba2",
        family_label: "Zamba2",
        kind: Kind::Chat,
        repo: "Zyphra/Zamba2-1.2B-instruct",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 4_860_000_000,
        size_printed: "4.86 GB",
        params_b: Some(1.2),
        licence: "Apache-2.0",
        source_url: "https://huggingface.co/Zyphra/Zamba2-1.2B-instruct/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Hibrid Mamba2 + atentie. Dimensiunea indica F32 (dedus).",
        note_en: "Mamba2 + attention hybrid. Size suggests F32 (inferred).",
    },
    CorbulModel {
        family: "mamba",
        family_label: "Mamba",
        kind: Kind::Chat,
        repo: "state-spaces/mamba-130m-hf",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 517_000_000,
        size_printed: "517 MB",
        params_b: Some(0.13),
        licence: "not printed on the page read",
        source_url: "https://huggingface.co/state-spaces/mamba-130m-hf/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Doar pentru test. Licenta nu e tiparita pe pagina de fisiere. Dimensiunea indica F32 (dedus).",
        note_en: "For testing only. Licence not printed on the files page. Size suggests F32 (inferred).",
    },
    CorbulModel {
        family: "mamba2",
        family_label: "Mamba2",
        kind: Kind::Chat,
        repo: "AntonV/mamba2-130m-hf",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 516_000_000,
        size_printed: "516 MB",
        params_b: Some(0.13),
        licence: "MIT",
        source_url: "https://huggingface.co/AntonV/mamba2-130m-hf/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: true,
        note_ro: "Conversie HF a state-spaces/mamba2-130m (originalul are doar pytorch_model.bin). Dimensiunea indica F32 (dedus).",
        note_en: "HF conversion of state-spaces/mamba2-130m (the original has only pytorch_model.bin). Size suggests F32 (inferred).",
    },
    CorbulModel {
        family: "falconmamba",
        family_label: "FalconMamba",
        kind: Kind::Chat,
        repo: "tiiuae/falcon-mamba-7b",
        files: &[
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ],
        format: Format::SafetensorsBf16,
        size_bytes: 14_500_000_000,
        size_printed: "4.96 + 4.99 + 4.6 GB (folder 14.5 GB)",
        params_b: Some(7.0),
        licence: "falcon-mamba-7b-license",
        source_url: "https://huggingface.co/tiiuae/falcon-mamba-7b/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Licenta TII proprie. Exista si GGUF oficiale (tiiuae/falcon-mamba-7b-Q8_0-GGUF), neinspectate aici.",
        note_en: "Custom TII licence. Official GGUF repos also exist (tiiuae/falcon-mamba-7b-Q8_0-GGUF), not inspected here.",
    },
    CorbulModel {
        family: "rwkv6",
        family_label: "RWKV-6",
        kind: Kind::Chat,
        repo: "fla-hub/rwkv6-1.6B-finch",
        files: &["model.safetensors"],
        format: Format::SafetensorsBf16,
        size_bytes: 3_200_000_000,
        size_printed: "3.2 GB",
        params_b: Some(1.6),
        licence: "not printed on the page read",
        source_url: "https://huggingface.co/fla-hub/rwkv6-1.6B-finch/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: true,
        note_ro: "Conversie fla-hub. Repo-ul oficial RWKV/v6-Finch-3B-HF are doar pytorch_model.bin (6.2 GB). Dtype dedus.",
        note_en: "fla-hub conversion. The official RWKV/v6-Finch-3B-HF repo has only pytorch_model.bin (6.2 GB). Dtype inferred.",
    },
    CorbulModel {
        family: "bamba",
        family_label: "Bamba",
        kind: Kind::Chat,
        repo: "ibm-ai-platform/Bamba-9B-v2",
        files: &["model.safetensors"],
        format: Format::SafetensorsBf16,
        size_bytes: 19_600_000_000,
        size_printed: "19.6 GB",
        params_b: Some(9.0),
        licence: "apache-2.0",
        source_url: "https://huggingface.co/ibm-ai-platform/Bamba-9B-v2/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Hibrid Mamba2 + atentie, un singur fisier de 19.6 GB. Dtype dedus (BF16).",
        note_en: "Mamba2 + attention hybrid, a single 19.6 GB file. Dtype inferred (BF16).",
    },
    CorbulModel {
        family: "granitemoehybrid",
        family_label: "GraniteMoeHybrid (Granite 4 H)",
        kind: Kind::Chat,
        repo: "ibm-granite/granite-4.0-h-1b-base",
        files: &["model.safetensors"],
        format: Format::SafetensorsBf16,
        size_bytes: 2_920_000_000,
        size_printed: "2.92 GB (folder 2.93 GB)",
        params_b: Some(1.0),
        licence: "Apache-2.0",
        source_url: "https://huggingface.co/ibm-granite/granite-4.0-h-1b-base/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Model de baza Granite 4.0 hibrid; numele arhitecturii (GraniteMoeHybrid) nu e tiparit pe pagina de fisiere. granite-4.0-h-tiny nu a putut fi citit.",
        note_en: "Granite 4.0 hybrid base model; the architecture name (GraniteMoeHybrid) is not printed on the files page. granite-4.0-h-tiny could not be read.",
    },
    CorbulModel {
        family: "lfm2",
        family_label: "LFM2",
        kind: Kind::Chat,
        repo: "LiquidAI/LFM2-350M",
        files: &["model.safetensors"],
        format: Format::SafetensorsBf16,
        size_bytes: 709_000_000,
        size_printed: "709 MB (folder 714 MB)",
        params_b: Some(0.35),
        licence: "lfm1.0",
        source_url: "https://huggingface.co/LiquidAI/LFM2-350M/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Licenta LFM (revenue-limited); verificati LICENSE inainte de uz comercial. Dtype dedus.",
        note_en: "LFM licence (revenue-limited); read LICENSE before commercial use. Dtype inferred.",
    },
    CorbulModel {
        family: "bert",
        family_label: "BERT family (embedders)",
        kind: Kind::Embedding,
        repo: "sentence-transformers/all-MiniLM-L6-v2",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 90_900_000,
        size_printed: "90.9 MB",
        params_b: None,
        licence: "Apache-2.0",
        source_url: "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Embedder mic, potrivit pentru RAG. Dimensiunea indica F32 (dedus).",
        note_en: "Small embedder, fine for RAG. Size suggests F32 (inferred).",
    },
    CorbulModel {
        family: "bert",
        family_label: "BERT family (embedders)",
        kind: Kind::Embedding,
        repo: "google-bert/bert-base-uncased",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 440_000_000,
        size_printed: "440 MB",
        params_b: None,
        licence: "apache-2.0",
        source_url: "https://huggingface.co/google-bert/bert-base-uncased/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "BERT de baza (nu e antrenat ca embedder de propozitii).",
        note_en: "Plain BERT (not trained as a sentence embedder).",
    },
    CorbulModel {
        family: "vision",
        family_label: "Vision towers",
        kind: Kind::Vision,
        repo: "google/vit-base-patch16-224",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 346_000_000,
        size_printed: "346 MB",
        params_b: None,
        licence: "Apache-2.0",
        source_url: "https://huggingface.co/google/vit-base-patch16-224/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "ViT de clasificare. Pentru chat cu imagini, turnul de vedere vine de obicei ca mmproj-*.gguf langa modelul GGUF (ex. Gemma 4 mai sus). openai/clip-vit-base-patch32 are doar pytorch_model.bin.",
        note_en: "ViT image classifier. For image chat the vision tower usually ships as an mmproj-*.gguf next to the GGUF model (e.g. Gemma 4 above). openai/clip-vit-base-patch32 has only pytorch_model.bin.",
    },
    CorbulModel {
        family: "whisper",
        family_label: "Whisper (speech)",
        kind: Kind::Speech,
        repo: "openai/whisper-tiny",
        files: &["model.safetensors"],
        format: Format::SafetensorsF32,
        size_bytes: 151_000_000,
        size_printed: "151 MB",
        params_b: None,
        licence: "apache-2.0",
        source_url: "https://huggingface.co/openai/whisper-tiny/tree/main",
        moe: None,
        dtype_printed: false,
        third_party: false,
        note_ro: "Recunoastere vocala, 99 de limbi (pagina). Dimensiunea indica F32 (dedus).",
        note_en: "Speech recognition, 99 languages (page). Size suggests F32 (inferred).",
    },
];

/// Families without a verified entry. `reason` says exactly what was and was
/// not read on [`CHECKED`]; nothing here is a download recommendation.
pub const UNVERIFIED: &[Unverified] = &[
    Unverified {
        family: "gptj",
        family_label: "GPT-J",
        repo_tried: "EleutherAI/gpt-j-6b",
        reason: "main lists only pytorch_model.bin, flax_model.msgpack and tf_model.h5 (24.2 GB each, folder 72.6 GB, apache-2.0); no safetensors, no GGUF. rustformers/gpt-j-ggml is GGML, not GGUF.",
    },
    Unverified {
        family: "mpt",
        family_label: "MPT",
        repo_tried: "mosaicml/mpt-7b",
        reason: "mosaicml/mpt-7b main page not read; the mirror gretelai/mpt-7b lists only pytorch_model-0000N-of-00002.bin (9.94 GB + 3.36 GB, apache-2.0).",
    },
    Unverified {
        family: "grok1",
        family_label: "Grok-1",
        repo_tried: "xai-org/grok-1",
        reason: "main shows a ckpt-0/ folder (JAX checkpoint, folder total 318 GB, apache-2.0), no per-file listing, not safetensors or GGUF.",
    },
    Unverified {
        family: "deepseekv3",
        family_label: "DeepSeek-V3",
        repo_tried: "deepseek-ai/DeepSeek-V3",
        reason: "model card read (671B total / 37B active, tensors BF16 + F8_E4M3 + F32, MIT code + Model Agreement) but the file listing and sizes are not printed on the pages read.",
    },
    Unverified {
        family: "kimik2",
        family_label: "Kimi-K2",
        repo_tried: "moonshotai/Kimi-K2-Instruct",
        reason: "model card read (1T total / 32B active, 384 experts / 8 selected, block-fp8, Modified MIT) but no file sizes printed on the page read.",
    },
    Unverified {
        family: "minimaxm2",
        family_label: "MiniMax-M2",
        repo_tried: "MiniMaxAI/MiniMax-M2",
        reason: "only the docs/ and figures/ sub-folders of the tree were found by search; the weight listing was not read.",
    },
    Unverified {
        family: "minimaxtext01",
        family_label: "MiniMax-Text-01",
        repo_tried: "MiniMaxAI/MiniMax-Text-01",
        reason: "model card read (456B total / 45.9B active, 32 experts top-2, F32 + BF16, Model Agreement licence) but no file sizes printed on the page read.",
    },
    Unverified {
        family: "arctic",
        family_label: "Arctic",
        repo_tried: "Snowflake/snowflake-arctic-instruct",
        reason: "only commit-hash tree pages found; sszymczyk/snowflake-arctic-instruct-GGUF (apache-2.0) shows quant folders (Q2_K .. Q8_0) with no sizes or file names.",
    },
    Unverified {
        family: "glm45air",
        family_label: "GLM-4.5-Air",
        repo_tried: "ggml-org/GLM-4.5-Air-GGUF",
        reason: "model page read (MIT, 106B total / 12B active; Q4_K_M 63.6 GB with the size-to-quant pairing inferred from a scrambled layout; unsloth Q4_K_M 73 GB, UD-Q4_K_XL 67.7 GB) but exact file names were not printed.",
    },
    Unverified {
        family: "mt5",
        family_label: "mT5",
        repo_tried: "google/mt5-small",
        reason: "main lists only pytorch_model.bin (1.2 GB), tf_model.h5 and flax_model.msgpack; no safetensors or GGUF.",
    },
    Unverified {
        family: "umt5",
        family_label: "UMT5",
        repo_tried: "google/umt5-small",
        reason: "main lists only pytorch_model.bin (1.23 GB); no safetensors or GGUF.",
    },
    Unverified {
        family: "mbart",
        family_label: "mBART",
        repo_tried: "facebook/mbart-large-50",
        reason: "main lists only pytorch_model.bin (2.44 GB) and tf_model.h5; no safetensors or GGUF.",
    },
    Unverified {
        family: "marian",
        family_label: "Marian (OPUS-MT)",
        repo_tried: "Helsinki-NLP/opus-mt-en-ROMANCE",
        reason: "main lists only pytorch_model.bin (312 MB), rust_model.ot, tf_model.h5, flax_model.msgpack; no safetensors or GGUF.",
    },
    Unverified {
        family: "pegasus",
        family_label: "Pegasus",
        repo_tried: "google/pegasus-xsum",
        reason: "only pytorch_model.bin (2.28 GB) and TF/Flax files; the page prints no licence.",
    },
    Unverified {
        family: "opt",
        family_label: "OPT",
        repo_tried: "facebook/opt-125m",
        reason: "main lists only pytorch_model.bin (251 MB), tf_model.h5, flax_model.msgpack; licence 'other'; no safetensors or GGUF.",
    },
    Unverified {
        family: "zamba",
        family_label: "Zamba (v1)",
        repo_tried: "Zyphra/Zamba-7B-v1",
        reason: "not read (only Zamba2 was searched; see the zamba2 entry).",
    },
    Unverified {
        family: "rwkv4",
        family_label: "RWKV-4",
        repo_tried: "RWKV/rwkv-4-169m-pile",
        reason: "main lists only pytorch_model.bin (about 677 MB); licence not printed on the page.",
    },
    Unverified {
        family: "rwkv5",
        family_label: "RWKV-5",
        repo_tried: "RWKV/v5-Eagle-7B-HF",
        reason: "main lists only pytorch_model.bin (15 GB, apache-2.0); no safetensors or GGUF.",
    },
    Unverified {
        family: "rwkv7",
        family_label: "RWKV-7",
        repo_tried: "RWKV/RWKV7-1.5B-20260805",
        reason: "model card read (Apache-2.0, BF16, 1,527,668,736 parameters) but the file list and sizes were not shown; the fla-hub/rwkv7-1.5B-world conversion also printed no sizes.",
    },
    Unverified {
        family: "jamba",
        family_label: "Jamba",
        repo_tried: "ai21labs/AI21-Jamba-Mini-1.7",
        reason: "gated repo: the page asks to accept terms and no file listing could be read.",
    },
    Unverified {
        family: "falconh1",
        family_label: "Falcon-H1",
        repo_tried: "ggml-org/Falcon-H1-0.5B-Instruct-Q8_0-GGUF",
        reason: "model page read (Q8_0 556 MB, falcon-llm-license, 0.5B) but the exact .gguf file name was not printed and the tiiuae tree was not found by search.",
    },
    Unverified {
        family: "nemotronh",
        family_label: "Nemotron-H",
        repo_tried: "nvidia/NVIDIA-Nemotron-Nano-9B-v2-FP8",
        reason: "model page read (NVIDIA Open Model License, 9B, tensors F32 + BF16 + F8_E4M3) but no file names or sizes were shown.",
    },
];

impl CorbulModel {
    /// Download size in GB (decimal), as in `light_models`.
    pub fn size_gb(&self) -> f64 {
        self.size_bytes as f64 / 1e9
    }
}

/// Minimum RAM need in GB: size + 2 GB for runtime and OS.
pub fn ram_need_gb(m: &CorbulModel) -> f64 {
    m.size_gb() + 2.0
}

/// Comfortable RAM need in GB: 1.5x size + 2 GB (room for the KV cache).
pub fn ram_comfortable_gb(m: &CorbulModel) -> f64 {
    m.size_gb() * 1.5 + 2.0
}

/// Minimum RAM tier (4/8/16/32), `None` above 32 GB (flagship).
pub fn min_tier(m: &CorbulModel) -> Option<u32> {
    tier_for(ram_need_gb(m))
}

/// Comfortable RAM tier (4/8/16/32), `None` above 32 GB.
pub fn comfortable_tier(m: &CorbulModel) -> Option<u32> {
    tier_for(ram_comfortable_gb(m))
}

/// Fit of `m` on a machine with `ram_gb` of RAM.
pub fn fit(m: &CorbulModel, ram_gb: u32) -> Fit {
    if comfortable_tier(m).is_some_and(|t| t <= ram_gb) {
        Fit::Comfortable
    } else if ram_need_gb(m) <= f64::from(ram_gb) {
        Fit::Tight
    } else {
        Fit::No
    }
}

/// True if no RAM tier up to 32 GB holds even the minimum need.
pub fn is_flagship(m: &CorbulModel) -> bool {
    min_tier(m).is_none()
}

fn by_size_desc(a: &&CorbulModel, b: &&CorbulModel) -> std::cmp::Ordering {
    b.size_bytes
        .cmp(&a.size_bytes)
        .then(a.family.cmp(b.family))
        .then(a.repo.cmp(b.repo))
}

/// Models that fit comfortably in `ram_gb`, larger download first, ties by
/// family then repo. A heuristic, not a quality benchmark.
pub fn for_ram(ram_gb: u32) -> Vec<&'static CorbulModel> {
    let mut v: Vec<&CorbulModel> = CORBUL_MODELS
        .iter()
        .filter(|m| fit(m, ram_gb) == Fit::Comfortable)
        .collect();
    v.sort_by(by_size_desc);
    v
}

/// All verified entries of one family id, larger download first.
pub fn by_family(id: &str) -> Vec<&'static CorbulModel> {
    let mut v: Vec<&CorbulModel> = CORBUL_MODELS.iter().filter(|m| m.family == id).collect();
    v.sort_by(by_size_desc);
    v
}

/// (id, label) of every family with at least one verified entry, in catalogue order.
pub fn families() -> Vec<(&'static str, &'static str)> {
    let mut out: Vec<(&'static str, &'static str)> = Vec::new();
    for m in CORBUL_MODELS {
        if !out.iter().any(|(id, _)| *id == m.family) {
            out.push((m.family, m.family_label));
        }
    }
    out
}

/// The unverified entry of a family id, if any.
pub fn unverified_for(id: &str) -> Option<&'static Unverified> {
    UNVERIFIED.iter().find(|u| u.family == id)
}

/// One recommendation for `family` on `ram_gb`: the largest download that fits
/// comfortably, else the largest that fits tightly, else `None`.
pub fn pick_for(ram_gb: u32, family: &str) -> Option<&'static CorbulModel> {
    let all = by_family(family);
    all.iter()
        .copied()
        .find(|m| fit(m, ram_gb) == Fit::Comfortable)
        .or_else(|| all.iter().copied().find(|m| fit(m, ram_gb) == Fit::Tight))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_are_complete() {
        for m in CORBUL_MODELS {
            assert!(
                !m.family.is_empty() && !m.family_label.is_empty(),
                "{}",
                m.repo
            );
            assert!(m.repo.contains('/'), "{}", m.repo);
            assert!(
                !m.files.is_empty() && m.files.iter().all(|f| !f.is_empty()),
                "{}",
                m.repo
            );
            assert!(m.size_bytes > 0, "{}", m.repo);
            assert!(
                !m.size_printed.is_empty() && !m.licence.is_empty(),
                "{}",
                m.repo
            );
            assert!(
                m.source_url.starts_with("https://huggingface.co/"),
                "{}",
                m.repo
            );
            assert!(!m.note_ro.is_empty() && !m.note_en.is_empty(), "{}", m.repo);
            assert!(m.params_b.is_none_or(|p| p > 0.0), "{}", m.repo);
        }
    }

    #[test]
    fn file_extensions_match_format() {
        for m in CORBUL_MODELS {
            let ext = if m.format == Format::Gguf {
                ".gguf"
            } else {
                ".safetensors"
            };
            assert!(m.files.iter().all(|f| f.ends_with(ext)), "{}", m.repo);
        }
    }

    #[test]
    fn family_and_repo_unique() {
        for (i, a) in CORBUL_MODELS.iter().enumerate() {
            for b in &CORBUL_MODELS[i + 1..] {
                assert!(
                    !(a.family == b.family && a.repo == b.repo),
                    "duplicate {} {}",
                    a.family,
                    a.repo
                );
            }
        }
    }

    #[test]
    fn same_family_has_same_label() {
        for a in CORBUL_MODELS {
            for b in CORBUL_MODELS.iter().filter(|b| b.family == a.family) {
                assert_eq!(a.family_label, b.family_label, "{}", a.family);
            }
        }
    }

    #[test]
    fn unverified_have_reasons_and_do_not_overlap() {
        for u in UNVERIFIED {
            assert!(
                !u.reason.is_empty() && !u.repo_tried.is_empty(),
                "{}",
                u.family
            );
            assert!(
                !CORBUL_MODELS.iter().any(|m| m.family == u.family),
                "{} is both verified and unverified",
                u.family
            );
        }
        for (i, a) in UNVERIFIED.iter().enumerate() {
            assert!(
                UNVERIFIED[i + 1..].iter().all(|b| b.family != a.family),
                "{}",
                a.family
            );
        }
    }

    #[test]
    fn every_required_family_is_listed() {
        for id in REQUIRED_FAMILIES {
            let ok = CORBUL_MODELS.iter().any(|m| m.family == *id)
                || UNVERIFIED.iter().any(|u| u.family == *id);
            assert!(ok, "family {id} is neither verified nor in UNVERIFIED");
        }
    }

    #[test]
    fn no_family_outside_required() {
        for m in CORBUL_MODELS {
            assert!(REQUIRED_FAMILIES.contains(&m.family), "{}", m.family);
        }
        for u in UNVERIFIED {
            assert!(REQUIRED_FAMILIES.contains(&u.family), "{}", u.family);
        }
    }

    #[test]
    fn checked_is_a_date() {
        let b = CHECKED.as_bytes();
        assert_eq!(b.len(), 10);
        assert!(b[4] == b'-' && b[7] == b'-');
    }

    #[test]
    fn for_ram_is_comfortable_and_ordered() {
        for ram in [4u32, 8, 16, 32] {
            let v = for_ram(ram);
            for m in &v {
                assert!(
                    ram_comfortable_gb(m) <= f64::from(ram),
                    "{} on {ram}",
                    m.repo
                );
            }
            for w in v.windows(2) {
                assert!(w[0].size_bytes >= w[1].size_bytes, "ordering on {ram}");
            }
        }
        assert!(for_ram(32).len() > for_ram(8).len());
        assert!(for_ram(8).len() >= for_ram(4).len());
        assert!(!for_ram(4).is_empty());
    }

    #[test]
    fn tiers_follow_light_models_rules() {
        let g = CORBUL_MODELS
            .iter()
            .find(|m| m.family == "minicpm")
            .unwrap();
        // 0.868 GB + 2 = 2.868 -> 4; 0.868 * 1.5 + 2 = 3.302 -> 4.
        assert_eq!(min_tier(g), Some(4));
        assert_eq!(comfortable_tier(g), Some(4));
        let big = CORBUL_MODELS
            .iter()
            .find(|m| m.family == "minimaxm1")
            .unwrap();
        assert!(is_flagship(big));
        assert_eq!(fit(big, 32), Fit::No);
    }

    #[test]
    fn pick_for_and_helpers() {
        assert!(pick_for(4, "minicpm").is_some());
        assert!(pick_for(4, "minimaxm1").is_none());
        assert!(pick_for(32, "unknown-family").is_none());
        let p = pick_for(16, "phi").unwrap();
        assert_eq!(p.family, "phi");
        assert_eq!(fit(p, 16), Fit::Comfortable);
        assert!(by_family("phi").len() >= 2);
        assert!(by_family("phi")[0].size_bytes >= by_family("phi")[1].size_bytes);
        let fams = families();
        assert!(fams.iter().any(|(id, _)| *id == "gemma4"));
        let mut ids: Vec<&str> = fams.iter().map(|(id, _)| *id).collect();
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n);
        assert!(unverified_for("jamba").is_some());
        assert!(unverified_for("gemma4").is_none());
    }
}
