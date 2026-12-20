use crate::{Error, Result, Value};
use std::collections::HashMap;

/// `qwen4exp.*` hyperparameters (docs/qwen4exp-forward.md section 1).
/// Keys in `defaulted` were absent from the GGUF and filled with the spec default.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Hparams {
    /// Total blocks incl. the MTP block (41).
    pub block_count: u32,
    pub nextn_predict_layers: u32,
    pub context_length: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub key_length: u32,
    pub value_length: u32,
    pub rms_eps: f32,
    pub n_rot: u32,
    pub rope_sections: Vec<u32>,
    pub rope_freq_base: f32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_ff_exp: u32,
    pub n_ff_shexp: u32,
    /// Default 0.0 (no extra router scaling) when absent.
    pub expert_weights_scale: f32,
    pub full_attention_interval: u32,
    /// len = block_count; default when absent: `(il + 1) % full_attention_interval != 0`.
    pub recurrent_layers: Vec<bool>,
    pub ssm_conv_kernel: u32,
    pub ssm_state_size: u32,
    pub ssm_group_count: u32,
    pub ssm_time_step_rank: u32,
    pub ssm_inner_size: u32,
    pub hc_count: u32,
    pub hc_low_rank: u32,
    pub indexer_head_count: u32,
    pub indexer_key_length: u32,
    pub indexer_top_k: u32,
    /// len = block_count.
    pub compress_ratios: Vec<u32>,
    pub ple_layers: Vec<u32>,
    pub ple_ngram_size: u32,
    pub ple_heads_per_ngram: u32,
    pub ple_conv_kernel: u32,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    pub ple_head_dim: u32,
    /// len = ple_ngram_size.
    pub ple_layer_multipliers: Vec<u64>,
    /// len = (ple_ngram_size - 1) * ple_heads_per_ngram.
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub defaulted: Vec<&'static str>,
}

struct Src<'a>(&'a HashMap<String, Value>);

impl Src<'_> {
    fn get(&self, k: &str) -> Result<&Value> {
        self.0.get(k).ok_or_else(|| err!("missing required key {k}"))
    }
    fn u32(&self, k: &str) -> Result<u32> {
        self.get(k)?.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| err!("{k}: expected u32"))
    }
    fn f32(&self, k: &str) -> Result<f32> {
        self.get(k)?.as_f32().ok_or_else(|| err!("{k}: expected float"))
    }
    fn arr<T>(&self, k: &str, f: impl Fn(&Value) -> Option<T>) -> Result<Vec<T>> {
        let a = self.get(k)?.as_arr().ok_or_else(|| err!("{k}: expected array"))?;
        a.iter().map(|v| f(v).ok_or_else(|| err!("{k}: bad element {v:?}"))).collect()
    }
    fn u32s(&self, k: &str) -> Result<Vec<u32>> {
        self.arr(k, |v| v.as_u64().and_then(|x| u32::try_from(x).ok()))
    }
    fn u64s(&self, k: &str) -> Result<Vec<u64>> {
        self.arr(k, Value::as_u64)
    }
}

fn len_is<T>(k: &str, v: &[T], want: usize) -> Result<()> {
    if v.len() == want { Ok(()) } else { Err(err!("{k}: length {} != {want}", v.len())) }
}

impl Qwen4Hparams {
    pub fn from_metadata(m: &HashMap<String, Value>) -> Result<Self> {
        let s = Src(m);
        match m.get("general.architecture").and_then(Value::as_str) {
            Some("qwen4exp") => {}
            other => return Err(err!("general.architecture is {other:?}, want \"qwen4exp\"")),
        }
        let mut defaulted = Vec::new();
        let block_count = s.u32("qwen4exp.block_count")?;
        let interval = s.u32("qwen4exp.full_attention_interval")?;
        if interval == 0 {
            return Err(Error("full_attention_interval is 0".into()));
        }
        let recurrent_layers = if m.contains_key("qwen4exp.attention.recurrent_layers") {
            s.arr("qwen4exp.attention.recurrent_layers", |v| if let Value::Bool(b) = v { Some(*b) } else { None })?
        } else {
            defaulted.push("qwen4exp.attention.recurrent_layers");
            (0..block_count).map(|il| (il + 1) % interval != 0).collect()
        };
        let expert_weights_scale = if m.contains_key("qwen4exp.expert_weights_scale") {
            s.f32("qwen4exp.expert_weights_scale")?
        } else {
            defaulted.push("qwen4exp.expert_weights_scale");
            0.0
        };
        let h = Qwen4Hparams {
            block_count,
            nextn_predict_layers: s.u32("qwen4exp.nextn_predict_layers")?,
            context_length: s.u32("qwen4exp.context_length")?,
            n_embd: s.u32("qwen4exp.embedding_length")?,
            n_head: s.u32("qwen4exp.attention.head_count")?,
            n_head_kv: s.u32("qwen4exp.attention.head_count_kv")?,
            key_length: s.u32("qwen4exp.attention.key_length")?,
            value_length: s.u32("qwen4exp.attention.value_length")?,
            rms_eps: s.f32("qwen4exp.attention.layer_norm_rms_epsilon")?,
            n_rot: s.u32("qwen4exp.rope.dimension_count")?,
            rope_sections: s.u32s("qwen4exp.rope.dimension_sections")?,
            rope_freq_base: s.f32("qwen4exp.rope.freq_base")?,
            n_expert: s.u32("qwen4exp.expert_count")?,
            n_expert_used: s.u32("qwen4exp.expert_used_count")?,
            n_ff_exp: s.u32("qwen4exp.expert_feed_forward_length")?,
            n_ff_shexp: s.u32("qwen4exp.expert_shared_feed_forward_length")?,
            expert_weights_scale,
            full_attention_interval: interval,
            recurrent_layers,
            ssm_conv_kernel: s.u32("qwen4exp.ssm.conv_kernel")?,
            ssm_state_size: s.u32("qwen4exp.ssm.state_size")?,
            ssm_group_count: s.u32("qwen4exp.ssm.group_count")?,
            ssm_time_step_rank: s.u32("qwen4exp.ssm.time_step_rank")?,
            ssm_inner_size: s.u32("qwen4exp.ssm.inner_size")?,
            hc_count: s.u32("qwen4exp.hyper_connection.count")?,
            hc_low_rank: s.u32("qwen4exp.hyper_connection.low_rank")?,
            indexer_head_count: s.u32("qwen4exp.attention.indexer.head_count")?,
            indexer_key_length: s.u32("qwen4exp.attention.indexer.key_length")?,
            indexer_top_k: s.u32("qwen4exp.attention.indexer.top_k")?,
            compress_ratios: s.u32s("qwen4exp.attention.compress_ratios")?,
            ple_layers: s.u32s("qwen4exp.ple.layers")?,
            ple_ngram_size: s.u32("qwen4exp.ple.ngram_size")?,
            ple_heads_per_ngram: s.u32("qwen4exp.ple.heads_per_ngram")?,
            ple_conv_kernel: s.u32("qwen4exp.ple.conv_kernel")?,
            ple_eos_token_id: s.u32("qwen4exp.ple.eos_token_id")?,
            ple_image_token_id: s.u32("qwen4exp.ple.image_token_id")?,
            ple_head_dim: s.u32("qwen4exp.embedding_length_per_layer_input")?,
            ple_layer_multipliers: s.u64s("qwen4exp.ple.layer_multipliers")?,
            ple_head_offsets: s.u64s("qwen4exp.ple.head_offsets")?,
            ple_head_vocab_sizes: s.u64s("qwen4exp.ple.head_vocab_sizes")?,
            defaulted,
        };
        let n = h.block_count as usize;
        len_is("recurrent_layers", &h.recurrent_layers, n)?;
        len_is("compress_ratios", &h.compress_ratios, n)?;
        len_is("rope.dimension_sections", &h.rope_sections, 4)?;
        let ple_heads = h.ple_ngram_size.saturating_sub(1) as usize * h.ple_heads_per_ngram as usize;
        len_is("ple.layer_multipliers", &h.ple_layer_multipliers, h.ple_ngram_size as usize)?;
        len_is("ple.head_offsets", &h.ple_head_offsets, ple_heads)?;
        len_is("ple.head_vocab_sizes", &h.ple_head_vocab_sizes, ple_heads)?;
        if let Some(l) = h.ple_layers.iter().find(|&&l| l >= h.block_count) {
            return Err(err!("ple.layers entry {l} >= block_count"));
        }
        Ok(h)
    }

    /// Trunk layers, excluding the MTP block(s) (40).
    pub fn n_layer(&self) -> u32 {
        self.block_count - self.nextn_predict_layers.min(self.block_count)
    }
}

/// Eps das normas depois da atencao e do FFN no Muse Glimmer: fixo no codigo do llama.cpp (`post_norm_eps` do config.json),
/// nao vem no GGUF.
pub const MUSE_POST_NORM_EPS: f32 = 1e-8;

/// `muse-glimmer.*` (Muse Glimmer 1.5, denso). Camadas de janela (`swa_layers[il]`) usam RoPE NeoX com
/// `rope_freq_base_swa`; as globais nao tem RoPE. `defaulted` como em [`Qwen4Hparams`].
#[derive(Debug, Clone, PartialEq)]
pub struct MuseHparams {
    pub block_count: u32,
    pub context_length: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub key_length: u32,
    pub value_length: u32,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    /// Default `rope_freq_base` quando ausente (llama.cpp: `rope.freq_base_swa` opcional).
    pub rope_freq_base_swa: f32,
    pub sliding_window: u32,
    /// len = block_count; default quando ausente: `il % 4 < 3` (llama.cpp `load_swa_pattern(ml, 4)`).
    pub swa_layers: Vec<bool>,
    /// 0 = sem softcap.
    pub final_logit_softcapping: f32,
    pub logit_scale: f32,
    pub defaulted: Vec<&'static str>,
}

fn arch_is(m: &HashMap<String, Value>, want: &str) -> Result<()> {
    match m.get("general.architecture").and_then(Value::as_str) {
        Some(a) if a == want => Ok(()),
        other => Err(err!("general.architecture is {other:?}, want \"{want}\"")),
    }
}

fn bools(s: &Src, k: &str) -> Result<Vec<bool>> {
    s.arr(k, |v| if let Value::Bool(b) = v { Some(*b) } else { None })
}

impl MuseHparams {
    pub fn from_metadata(m: &HashMap<String, Value>) -> Result<Self> {
        arch_is(m, "muse-glimmer")?;
        let s = Src(m);
        let p = |k: &str| format!("muse-glimmer.{k}");
        let mut defaulted = Vec::new();
        let block_count = s.u32(&p("block_count"))?;
        let rope_freq_base = s.f32(&p("rope.freq_base"))?;
        let rope_freq_base_swa = if m.contains_key(&p("rope.freq_base_swa")) {
            s.f32(&p("rope.freq_base_swa"))?
        } else {
            defaulted.push("muse-glimmer.rope.freq_base_swa");
            rope_freq_base
        };
        let swa_layers = if m.contains_key(&p("attention.sliding_window_pattern")) {
            bools(&s, &p("attention.sliding_window_pattern"))?
        } else {
            defaulted.push("muse-glimmer.attention.sliding_window_pattern");
            (0..block_count).map(|il| il % 4 < 3).collect()
        };
        let final_logit_softcapping = if m.contains_key(&p("final_logit_softcapping")) {
            s.f32(&p("final_logit_softcapping"))?
        } else {
            defaulted.push("muse-glimmer.final_logit_softcapping");
            0.0
        };
        let h = MuseHparams {
            block_count,
            context_length: s.u32(&p("context_length"))?,
            n_embd: s.u32(&p("embedding_length"))?,
            n_ff: s.u32(&p("feed_forward_length"))?,
            n_head: s.u32(&p("attention.head_count"))?,
            n_head_kv: s.u32(&p("attention.head_count_kv"))?,
            key_length: s.u32(&p("attention.key_length"))?,
            value_length: s.u32(&p("attention.value_length"))?,
            rms_eps: s.f32(&p("attention.layer_norm_rms_epsilon"))?,
            rope_freq_base,
            rope_freq_base_swa,
            sliding_window: s.u32(&p("attention.sliding_window"))?,
            swa_layers,
            final_logit_softcapping,
            logit_scale: s.f32(&p("logit_scale"))?,
            defaulted,
        };
        len_is("attention.sliding_window_pattern", &h.swa_layers, block_count as usize)?;
        if h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0 {
            return Err(err!("head_count {} not a multiple of head_count_kv {}", h.n_head, h.n_head_kv));
        }
        if h.key_length != h.value_length {
            return Err(err!("key_length {} != value_length {}", h.key_length, h.value_length));
        }
        if h.sliding_window == 0 || h.final_logit_softcapping < 0.0 || !(h.logit_scale > 0.0) {
            return Err(err!("bad sliding_window {} / softcapping {} / logit_scale {}", h.sliding_window, h.final_logit_softcapping, h.logit_scale));
        }
        Ok(h)
    }

    pub fn n_swa(&self) -> usize { self.swa_layers.iter().filter(|&&b| b).count() }
}

/// `dflash.*`: drafter de bloco DFlash2 (GGUF do llama.cpp; o do Muse Glimmer). Le as saidas das camadas do alvo em
/// `target_layers` (convencao do llama.cpp: a entrada da camada il, ou seja a saida da camada il - 1).
#[derive(Debug, Clone, PartialEq)]
pub struct DflashHparams {
    pub block_count: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub key_length: u32,
    pub value_length: u32,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub causal: bool,
    pub block_size: u32,
    pub conv_kernel_size: u32,
    pub conv_group_size: u32,
    pub selector_rank: u32,
    pub selector_top_k: u32,
    pub target_layers: Vec<u32>,
    pub sliding_window: u32,
    /// len = block_count.
    pub swa_layers: Vec<bool>,
}

impl DflashHparams {
    pub fn from_metadata(m: &HashMap<String, Value>) -> Result<Self> {
        arch_is(m, "dflash")?;
        let s = Src(m);
        let p = |k: &str| format!("dflash.{k}");
        let causal = match s.get(&p("attention.causal"))? { Value::Bool(b) => *b, v => return Err(err!("dflash.attention.causal: expected bool, got {v:?}")) };
        let h = DflashHparams {
            block_count: s.u32(&p("block_count"))?,
            n_embd: s.u32(&p("embedding_length"))?,
            n_ff: s.u32(&p("feed_forward_length"))?,
            n_head: s.u32(&p("attention.head_count"))?,
            n_head_kv: s.u32(&p("attention.head_count_kv"))?,
            key_length: s.u32(&p("attention.key_length"))?,
            value_length: s.u32(&p("attention.value_length"))?,
            rms_eps: s.f32(&p("attention.layer_norm_rms_epsilon"))?,
            rope_freq_base: s.f32(&p("rope.freq_base"))?,
            causal,
            block_size: s.u32(&p("block_size"))?,
            conv_kernel_size: s.u32(&p("conv_kernel_size"))?,
            conv_group_size: s.u32(&p("conv_group_size"))?,
            selector_rank: s.u32(&p("selector_rank"))?,
            selector_top_k: s.u32(&p("selector_top_k"))?,
            target_layers: s.u32s(&p("target_layers"))?,
            sliding_window: s.u32(&p("attention.sliding_window"))?,
            swa_layers: bools(&s, &p("attention.sliding_window_pattern"))?,
        };
        len_is("dflash.attention.sliding_window_pattern", &h.swa_layers, h.block_count as usize)?;
        if h.target_layers.is_empty() || h.block_size < 2 || h.selector_top_k == 0 || h.selector_top_k > h.block_size {
            return Err(err!("bad target_layers {:?} / block_size {} / selector_top_k {}", h.target_layers, h.block_size, h.selector_top_k));
        }
        if h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0 || h.key_length != h.value_length {
            return Err(err!("bad heads {}/{} or key/value length {}/{}", h.n_head, h.n_head_kv, h.key_length, h.value_length));
        }
        Ok(h)
    }
}
