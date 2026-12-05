//! F4a: decode rapido sobre os kernels existentes. Pesos re-arrumados (`gemv_fast::repack*`), todos os GEMV pelo
//! `Fast`, experts por `Fast::batch` com os ids do roteador no dispositivo, e o token inteiro gravado uma vez num
//! CUDA graph. O que varia por token (linha do embedding, `ple_embd`, posicao) entra por uma area pinned: o graph
//! tem copias HtoD dela e uma copia DtoH do id escolhido, entao o host so escreve a area, lanca o graph e sincroniza.
use super::*;
use crate::gemv_fast::{self as ff, Fast};
use qr_cuda::{Graph, PinnedBuf};
use std::borrow::Cow;
use std::cell::RefCell;
use std::time::Instant;

/// Matriz repacked: `rows x cols` (ou `n` experts de `rows x cols` consecutivos).
struct FMat { buf: DevBuf, ty: GgmlType, rows: usize, cols: usize }
struct FHc { norm: DevBuf, down: FMat, up: FMat }
enum FMixer {
    Gdn { qkvz: FMat, ba: FMat, out: FMat, w: GdnWeights },
    /// `qkv` = attn_q ; attn_k ; attn_v empilhados (mesmo tipo e x): saida `[q|gate 8192][k 512][v 512]`.
    Attn { qkv: FMat, o: FMat, qn: DevBuf, kn: DevBuf },
}
struct FLayer {
    hc: [FHc; 2], mixer: FMixer, router: FMat, sh_gu: FMat, sh_down: FMat, sh_gate_inp: DevBuf,
    /// gate;up por expert (1024 linhas, saida `[gate 512 | up 512]`) e down.
    exp_gu: FMat, exp_down: FMat,
}

// Area pinned: [r: 8192 f32][ple_embd: 2048 f32][pos: u32][id: i32]
const OFF_EMB: usize = R_LEN * 4;
const OFF_POS: usize = OFF_EMB + 2048 * 4;
const OFF_TOK: usize = OFF_POS + 4;
const STAGE_BYTES: usize = OFF_TOK + 4;
const QKV_ROWS: usize = 8192 + 512 + 512;

pub(super) struct FastW {
    fast: Fast, layers: Vec<FLayer>, head_hc: FHc, head_out: FMat,
    stage: PinnedBuf, graph: RefCell<Option<Graph>>, use_graph: bool,
}

type Hook<'a> = &'a mut dyn FnMut(usize, &Stream, &DevBuf) -> Res<()>;

impl<'g> Model<'g> {
    // ------------------------------------------------------------ carga

    /// Uma matriz (ou varias empilhadas, mesmo tipo e `cols`) lida do GGUF, repacked e enviada.
    fn fmat(&self, names: &[&str]) -> Res<FMat> {
        let ts = names.iter().map(|n| self.g.tensor(n).ok_or(format!("{n} ausente"))).collect::<Res<Vec<_>>>()?;
        let ty = ty_from_gguf(ts[0].info.ty).ok_or(format!("{}: tipo sem GEMV", names[0]))?;
        let cols = ts[0].info.shape[0] as usize;
        let mut rows = 0;
        for (t, n) in ts.iter().zip(names) {
            if t.info.ty != ts[0].info.ty || t.info.shape.len() != 2 || t.info.shape[0] as usize != cols { return Err(format!("{n}: nao empilha com {}", names[0])); }
            rows += t.info.shape[1] as usize;
        }
        let src: Cow<[u8]> = if ts.len() == 1 { Cow::Borrowed(ts[0].data) } else { Cow::Owned(ts.iter().flat_map(|t| t.data.iter().copied()).collect()) };
        let packed = ff::repack(ty, &src, rows, cols).map_err(|m| format!("{}: {m}", names[0]))?;
        Ok(FMat { buf: upload(&self.s, &packed).map_err(e)?, ty, rows, cols })
    }

    /// gate;up (por expert, empilhados) e down de todos os experts de uma camada.
    fn fexperts(&self, il: usize) -> Res<(FMat, FMat)> {
        let t = |n: &str| { let n = format!("blk.{il}.{n}.weight"); self.g.tensor(&n).ok_or(format!("{n} ausente")) };
        let (g, u, d) = (t("ffn_gate_exps")?, t("ffn_up_exps")?, t("ffn_down_exps")?);
        let (gty, dty) = (ty_from_gguf(g.info.ty).ok_or("gate_exps: tipo")?, ty_from_gguf(d.info.ty).ok_or("down_exps: tipo")?);
        if g.info.ty != u.info.ty || g.info.shape != u.info.shape { return Err(format!("blk.{il}: gate/up_exps diferentes")); }
        let (cols, rows, n) = (g.info.shape[0] as usize, g.info.shape[1] as usize, g.info.shape[2] as usize);
        if d.info.shape != [rows as u64, cols as u64, n as u64] { return Err(format!("blk.{il}: down_exps {:?}", d.info.shape)); }
        let gu = ff::repack_gate_up(gty, g.data, u.data, n, rows, cols)?;
        let dn = ff::repack_many(dty, d.data, n, cols, rows)?;
        Ok((FMat { buf: upload(&self.s, &gu).map_err(e)?, ty: gty, rows: 2 * rows, cols },
            FMat { buf: upload(&self.s, &dn).map_err(e)?, ty: dty, rows: cols, cols: rows }))
    }

    fn fhc(&self, il: usize, side: &str) -> Res<FHc> {
        Ok(FHc {
            norm: self.f32t(&format!("blk.{il}.hc_{side}_norm.weight"), R_LEN)?,
            down: self.fmat(&[&format!("blk.{il}.hc_{side}_down_inject.weight")])?,
            up: self.fmat(&[&format!("blk.{il}.hc_{side}_up.weight")])?,
        })
    }

    fn load_flayer(&self, il: usize) -> Res<FLayer> {
        let n = |t: &str| format!("blk.{il}.{t}.weight");
        let mixer = if self.hp.recurrent_layers[il] {
            FMixer::Gdn {
                qkvz: self.fmat(&[&n("attn_qkv_gate")])?, ba: self.fmat(&[&n("ssm_beta_alpha")])?,
                out: self.fmat(&[&n("ssm_out")])?, w: GdnWeights::load(&self.s, self.g, il)?,
            }
        } else {
            let qkv = self.fmat(&[&n("attn_q"), &n("attn_k"), &n("attn_v")])?;
            if qkv.rows != QKV_ROWS { return Err(format!("blk.{il}: q;k;v com {} linhas", qkv.rows)); }
            FMixer::Attn { qkv, o: self.fmat(&[&n("attn_output")])?, qn: self.f32t(&n("attn_q_norm"), HEAD_DIM)?, kn: self.f32t(&n("attn_k_norm"), HEAD_DIM)? }
        };
        let (exp_gu, exp_down) = self.fexperts(il)?;
        Ok(FLayer {
            hc: [self.fhc(il, "attn")?, self.fhc(il, "ffn")?], mixer, router: self.fmat(&[&n("ffn_gate_inp")])?,
            sh_gu: self.fmat(&[&n("ffn_gate_shexp"), &n("ffn_up_shexp")])?, sh_down: self.fmat(&[&n("ffn_down_shexp")])?,
            sh_gate_inp: self.f32t(&n("ffn_gate_inp_shexp"), N_EMBD)?, exp_gu, exp_down,
        })
    }

    pub(super) fn load_fast(&self) -> Res<FastW> {
        let layers = (0..N_LAYER).map(|il| self.load_flayer(il)).collect::<Res<Vec<_>>>()?;
        let head_hc = FHc { norm: self.f32t("output_hc_norm.weight", R_LEN)?, down: self.fmat(&["output_hc_down.weight"])?, up: self.fmat(&["output_hc_up.weight"])? };
        let head_out = self.fmat(&["output.weight"])?;
        if head_out.cols != N_EMBD || head_out.rows != self.b.logits.bytes / 4 { return Err(format!("output.weight {}x{}", head_out.rows, head_out.cols)); }
        Ok(FastW {
            fast: Fast::new().map_err(e)?, layers, head_hc, head_out, stage: PinnedBuf::new(STAGE_BYTES).map_err(e)?,
            graph: RefCell::new(None), use_graph: !std::env::var("QR_NO_GRAPH").is_ok_and(|v| v == "1"),
        })
    }

    // ------------------------------------------------------------ forward (so enfileira; nada le o dispositivo)

    fn fmm(&self, fw: &FastW, m: &FMat, x: u64, y: u64) -> Res<()> {
        fw.fast.gemv(&self.s, m.ty, m.buf.ptr, x, y, m.rows, m.cols).map_err(e)
    }

    fn fhc_mix(&self, fw: &FastW, hc: &FHc, head: bool) -> Res<()> {
        let (s, b) = (&self.s, &self.b);
        self.hcm.hc_norm(s, &b.r, &hc.norm, &b.xn).map_err(e)?;
        self.fmm(fw, &hc.down, b.xn.ptr, b.li.ptr)?;
        self.hcm.hc_split(s, &b.li, &b.lo, &b.inj).map_err(e)?;
        self.fmm(fw, &hc.up, b.lo.ptr, b.gate.ptr)?;
        self.hcm.hc_pre(s, &b.xn, &b.gate, if head { &b.c } else { &b.a }).map_err(e)
    }

    fn flayer(&self, fw: &FastW, il: usize) -> Res<()> {
        let (s, b, lw) = (&self.s, &self.b, &fw.layers[il]);
        self.fhc_mix(fw, &lw.hc[0], false)?;
        match &lw.mixer {
            FMixer::Gdn { qkvz, ba, out, w } => {
                self.fmm(fw, qkvz, b.a.ptr, b.qkvz.ptr)?;
                self.fmm(fw, ba, b.a.ptr, b.ba.ptr)?;
                gdn_decode(&self.gdn_k, s, w, self.gdn[il].as_ref().unwrap(), &b.gscr, &b.qkvz, &b.ba, &b.gy).map_err(e)?;
                self.fmm(fw, out, b.gy.ptr, b.y.ptr)?;
            }
            FMixer::Attn { qkv, o, qn, kn } => {
                let kv = self.kv[il].as_ref().unwrap();
                self.fmm(fw, qkv, b.a.ptr, b.qkv.ptr)?;
                let (q, k, v) = (b.qkv.ptr, b.qkv.ptr + 8192 * 4, b.qkv.ptr + 8704 * 4);
                self.attn.prep_ptrs(s, q, k, v, qn, kn, 0, b.pos.ptr, kv, &b.prep).map_err(e)?;
                self.attn.decode_ptrs(s, b.prep.q_rope.ptr, q, kv, 1, b.pos.ptr, b.pregate.ptr, b.gated.ptr).map_err(e)?;
                self.fmm(fw, o, b.gated.ptr, b.y.ptr)?;
            }
        }
        self.hcm.hc_post(s, &b.y, &b.r, &b.inj, &b.r).map_err(e)?;

        self.fhc_mix(fw, &lw.hc[1], false)?;
        self.fmm(fw, &lw.router, b.a.ptr, b.logits_r.ptr)?;
        self.hcm.moe_route(s, &b.logits_r, &b.ids, &b.wts).map_err(e)?;
        let (g, d) = (&lw.exp_gu, &lw.exp_down);
        fw.fast.batch(s, g.ty, g.buf.ptr, b.ids.ptr, N_USED, b.a.ptr, 0, b.gu.ptr, g.rows, g.cols).map_err(e)?;
        self.hcm.swiglu_gu(s, b.gu.ptr, b.sw.ptr, N_FF, N_USED).map_err(e)?;
        fw.fast.batch(s, d.ty, d.buf.ptr, b.ids.ptr, N_USED, b.sw.ptr, N_FF, b.ed.ptr, d.rows, d.cols).map_err(e)?;
        self.fmm(fw, &lw.sh_gu, b.a.ptr, b.sgu.ptr)?;
        self.hcm.swiglu_gu(s, b.sgu.ptr, b.ssw.ptr, N_FF, 1).map_err(e)?;
        self.fmm(fw, &lw.sh_down, b.ssw.ptr, b.sh.ptr)?;
        self.hcm.dot(s, &lw.sh_gate_inp, &b.a, &b.sgate, N_EMBD).map_err(e)?;
        self.hcm.moe_out(s, &b.ed, &b.wts, &b.sh, &b.sgate, &b.moe, &b.ffn).map_err(e)?;
        self.hcm.hc_post(s, &b.ffn, &b.r, &b.inj, &b.r).map_err(e)
    }

    /// HC final -> output.weight -> argmax -> id na area pinned.
    fn fhead(&self, fw: &FastW) -> Res<()> {
        let (s, b) = (&self.s, &self.b);
        self.fhc_mix(fw, &fw.head_hc, true)?;
        self.fmm(fw, &fw.head_out, b.c.ptr, b.logits.ptr)?;
        let (mut x, mut n, mut o) = (b.logits.ptr, (b.logits.bytes / 4) as i32, b.tok.ptr);
        // SAFETY: argmax_f32(const float*, int, int*).
        unsafe { s.launch(self.argmax, Launch { grid: (1, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(n), arg!(o)]).map_err(e)?; }
        // SAFETY: area pinned com STAGE_BYTES; OFF_TOK alinhado a 4.
        let id = unsafe { std::slice::from_raw_parts_mut(fw.stage.as_ptr().add(OFF_TOK).cast::<i32>(), 1) };
        s.copy_dtoh(id, &b.tok).map_err(e)
    }

    /// O token inteiro: copias da area pinned, camadas (PLE antes da `ple_il`), cabeca.
    fn fenqueue(&self, fw: &FastW, mut hook: Option<Hook>) -> Res<()> {
        let (s, b) = (&self.s, &self.b);
        // SAFETY: area pinned com STAGE_BYTES; offsets alinhados a 4.
        unsafe {
            let p = fw.stage.as_ptr();
            s.copy_htod(&b.r, std::slice::from_raw_parts(p.cast::<f32>(), R_LEN)).map_err(e)?;
            s.copy_htod(&self.ple.emb, std::slice::from_raw_parts(p.add(OFF_EMB).cast::<f32>(), 2048)).map_err(e)?;
            s.copy_htod(&b.pos, std::slice::from_raw_parts(p.add(OFF_POS).cast::<u32>(), 1)).map_err(e)?;
        }
        for il in 0..N_LAYER {
            if il == self.ple_il { self.ple.step_dev(s, &b.r)?; }
            self.flayer(fw, il)?;
            if let Some(h) = hook.as_mut() { h(il, s, &b.r)?; }
        }
        self.fhead(fw)
    }

    /// Um passo no caminho rapido. Sem `hook` e com graph ligado: 1o token direto (carrega os modulos), depois captura
    /// uma vez e so relanca. Com `hook`: sempre direto, chamando-o depois de cada camada.
    pub(super) fn decode_fast(&mut self, tok: u32, hook: Option<Hook>) -> Res<u32> {
        let t0 = Instant::now();
        let pos = self.tokens.len();
        let cap = crate::attn::MAX_CELLS.min(self.kv.iter().flatten().next().map_or(usize::MAX, |k| k.max_ctx));
        if pos >= cap { return Err(format!("posicao {pos}: o cache/kernel de atencao cobre {cap} celulas")); }
        let (emb, init) = (self.ple_embd(tok)?, self.te.hc_init(tok)?);
        self.tokens.push(tok);
        let fw = self.fast.as_ref().unwrap();
        // SAFETY: area pinned com STAGE_BYTES; a anterior ja foi lida (sync a cada token).
        unsafe {
            let p = fw.stage.as_ptr();
            std::ptr::copy_nonoverlapping(init.as_ptr(), p.cast::<f32>(), R_LEN);
            std::ptr::copy_nonoverlapping(emb.as_ptr(), p.add(OFF_EMB).cast::<f32>(), 2048);
            p.add(OFF_POS).cast::<u32>().write(pos as u32);
        }
        let t1 = Instant::now();
        if hook.is_none() && fw.use_graph {
            if fw.graph.borrow().is_none() {
                self.fenqueue(fw, None)?;
                self.s.sync().map_err(e)?;
                self.s.begin_capture().map_err(e)?;
                let r = self.fenqueue(fw, None);
                let g = self.s.end_capture().map_err(e);
                r?;
                *fw.graph.borrow_mut() = Some(g?);
            } else {
                fw.graph.borrow().as_ref().unwrap().launch(&self.s).map_err(e)?;
            }
        } else {
            self.fenqueue(fw, hook)?;
        }
        let t2 = Instant::now();
        self.s.sync().map_err(e)?;
        let t3 = Instant::now();
        let mut tm = self.timing.get();
        tm.prep += (t1 - t0).as_secs_f64(); tm.launch += (t2 - t1).as_secs_f64(); tm.wait += (t3 - t2).as_secs_f64(); tm.tokens += 1;
        self.timing.set(tm);
        // SAFETY: idem; o DtoH terminou no sync.
        Ok(unsafe { fw.stage.as_ptr().add(OFF_TOK).cast::<i32>().read() } as u32)
    }
}

/// Bytes que um token precisa ler/escrever na GPU, por grupo (do GGUF e dos estados, nao de uma tabela):
/// pesos realmente lidos (8 de 256 experts; indexer, `token_embd` e a tabela PLE nao entram), estado GDN lido e
/// escrito, historico da conv do PLE, e o KV f16 das camadas de atencao ate a posicao `pos` (inclusive).
pub fn token_bytes(g: &Gguf, pos: usize) -> Res<Vec<(&'static str, u64)>> {
    let hp = g.hparams().map_err(e)?;
    let mut acc: Vec<(&'static str, u64)> = ["GDN denso (qkv_gate, ssm_out, beta_alpha, conv)", "experts roteados (8 de 256)", "output", "hyper-connections",
        "atencao q/k/v/o", "shared expert", "roteador (F32)", "PLE (key/value/conv/norms)", "pequenos (norms, ssm_a, dt)", "estado GDN (r+w)", "KV f16 (lido)"]
        .iter().map(|&n| (n, 0)).collect();
    for t in g.tensors() {
        let nb = t.nbytes.unwrap_or(0);
        let (blk, rest) = match t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
            Some((i, rest)) => (i.parse::<usize>().ok(), rest),
            None => (None, t.name.as_str()),
        };
        if blk.is_some_and(|i| i >= N_LAYER) { continue; } // camada de MTP
        let (grp, bytes) = match rest {
            r if r.ends_with("_exps.weight") => (1, nb * N_USED as u64 / N_EXPERT as u64),
            "attn_qkv_gate.weight" | "ssm_out.weight" | "ssm_beta_alpha.weight" | "ssm_conv1d.weight" => (0, nb),
            "output.weight" => (2, nb),
            r if r.starts_with("hc_") || r.starts_with("output_hc") => (3, nb),
            "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight" => (4, nb),
            r if r.contains("shexp") => (5, nb),
            "ffn_gate_inp.weight" => (6, nb),
            r if r.starts_with("ple_") => (7, nb),
            "ssm_a" | "ssm_dt.bias" | "ssm_norm.weight" | "attn_q_norm.weight" | "attn_k_norm.weight" => (8, nb),
            _ => continue, // indexer (nao roda abaixo de ~2k), token_embd e per_layer_token_embd (CPU), nextn
        };
        acc[grp].1 += bytes;
    }
    let n_gdn = hp.recurrent_layers[..N_LAYER].iter().filter(|&&r| r).count() as u64;
    acc[7].1 += 2 * 9 * (R_LEN as u64) * 4; // historico da conv do PLE: lido e escrito
    acc[9].1 = n_gdn * 2 * ((S_LEN + CONV_STATE_LEN) as u64) * 4;
    acc[10].1 = (N_LAYER as u64 - n_gdn) * (pos as u64 + 1) * 2 * (N_KV * HEAD_DIM) as u64 * 2;
    Ok(acc)
}
