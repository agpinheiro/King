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
