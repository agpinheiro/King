//! O que o drafter pede do alvo: a linha do `token_embd` da ancora e a cabeca (top-16 + logits crus de ate 8 linhas).
//!
//! `LocalTarget` e a implementacao propria do drafter: linhas do `token_embd` Q5_K desquantizadas no host e uma copia
//! das linhas do `output.weight` Q6_K na GPU (`kernels/dflash_tmphead.cu`), em dois modos:
//! - **cheia** (`new`): o vocabulario inteiro, 405 MiB; o top-16 exato. Referencia (teste de GPU, `dflash_run`).
//! - **lista curta** (`from_env`, o padrao do laco especulativo): so as linhas da lista estatica (`shortlist.bin`, as mais
//!   frequentes num corpus de codigo e prosa pt/en) mais as dos tokens que ja apareceram no contexto (`add_hot`). O
//!   top-16 e o da lista: igual ao da cabeca cheia sempre que os 16 estao nela. O rascunho e so uma proposta (o alvo
//!   verifica), entao um token fora da lista custa no maximo aquele rascunho.
//! A triagem da cabeca do alvo (`forward/fast/s6/head.rs`) nao serve aqui: ela le os planos de 4 bits do vocabulario
//! inteiro (290 MB, ~0,35 ms), mais que a lista curta inteira (docs/dflash2-aceitacao.md, secao 12).
use super::weights::{par_rows, repack_q6k, repack_q6k_row, Q6_ROW};
use super::{ck, Res, DM, TOPK};
use king_cuda::{arg, cubin, DevBuf, Function, Launch, Module, PinnedBuf, Stream};
use king_gguf::Gguf;

/// O lado do alvo que o drafter usa. Tudo no stream do chamador, sem sincronizar.
pub trait TargetSide {
    /// Linha `tok` do `token_embd`, f32 [2048], em `dst` (ponteiro de dispositivo).
    fn embed_row(&mut self, s: &Stream, tok: u32, dst: u64) -> Res<()>;
    /// Cabeca do alvo nas `n` (<= 8) linhas de `x` (f32 [n][2048], ja normalizadas pelo drafter): `ids` i32 [n][16] e
    /// `logits` f32 [n][16], os 16 maiores logits crus em ordem decrescente (empate: menor id primeiro).
    fn head_top16(&mut self, s: &Stream, x: u64, n: usize, ids: u64, logits: u64) -> Res<()>;
}

/// Lista estatica embutida: bitmap [vocab] (bit i do byte i / 8 = token i na lista), `tools/dflash/shortlist.py`.
const SHORTLIST: &[u8] = include_bytes!("shortlist.bin");
/// Linhas fixadas no host para subir as linhas quentes de uma vez.
const STAGE: usize = 1024;

/// Cabeca e embedding locais a partir do GGUF do alvo.
pub struct LocalTarget {
    g: Gguf,
    vocab: usize,
    /// linhas Q6_K re-arrumadas: [cap][Q6_ROW]; as `rows` primeiras valem
    head: DevBuf,
    /// id do token de cada linha, i32 [cap] (None = cheia, linha = id)
    map: Option<DevBuf>,
    rows: usize,
    nstatic: usize,
    cap: usize,
    /// token -> esta na cabeca (so na lista curta)
    inl: Vec<bool>,
    /// ids das linhas quentes (rows - nstatic), para esvaziar quando enchem
    hot: Vec<u32>,
    /// area fixada das linhas quentes: [STAGE][Q6_ROW] + ids i32 [STAGE]; `staged` usadas neste `add_hot`
    stage: Option<PinnedBuf>,
    staged: usize,
    lg: DevBuf,
    pv: DevBuf,
    pi: DevBuf,
    row: PinnedBuf,
    _m: Module,
    fh: Vec<Function>,
    fa: Function,
    fb: Function,
}

/// Blocos do kernel persistente da cabeca: 2 por SM na 3090 (82 SMs; 256 threads x ~128 registradores). So afeta a
/// velocidade: cada bloco anda pelos ladrilhos de 32 linhas em passos de HEAD_GRID.
const HEAD_GRID: u32 = 164;
/// Grupos do top-16 em duas passadas: no maximo G_MAX (o passo 2 junta G x 16 <= 4096), cada um com ate 1024 linhas.
const G_MAX: usize = 256;
fn groups(rows: usize) -> usize { rows.div_ceil(1024).clamp(32, G_MAX) }

impl LocalTarget {
    /// A cabeca cheia: o `output.weight` inteiro re-arrumado.
    pub fn new(gguf: &str, s: &Stream) -> Res<Self> { Self::build(gguf, s, None, 0) }

    /// A cabeca do laco especulativo, por ambiente: `KING_DFLASH2_HEAD=full` = cheia; senao a lista curta (a embutida, ou o
    /// bitmap do arquivo `KING_DFLASH2_LIST`) com `KING_DFLASH2_HOT` linhas quentes (padrao 8192; 0 desliga).
    pub fn from_env(gguf: &str, s: &Stream) -> Res<Self> {
        if std::env::var("KING_DFLASH2_HEAD").is_ok_and(|v| v == "full") { return Self::new(gguf, s); }
        let bm = match std::env::var("KING_DFLASH2_LIST") {
            Ok(p) if !p.is_empty() => std::fs::read(&p).map_err(|e| format!("KING_DFLASH2_LIST={p}: {e}"))?,
            _ => SHORTLIST.to_vec(),
        };
        let hot = std::env::var("KING_DFLASH2_HOT").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);
        let ids: Vec<u32> = (0..bm.len() * 8).filter(|&i| bm[i / 8] >> (i % 8) & 1 == 1).map(|i| i as u32).collect();
        Self::with_list(gguf, s, &ids, hot)
    }

    /// A lista curta com os ids `list` (sem repeticao) e `hot` linhas a mais para os tokens do contexto.
    pub fn with_list(gguf: &str, s: &Stream, list: &[u32], hot: usize) -> Res<Self> { Self::build(gguf, s, Some(list), hot) }

    /// `list`: ids da lista estatica ou None = cheia; `hot`: linhas a mais para os tokens do contexto.
    fn build(gguf: &str, s: &Stream, list: Option<&[u32]>, hot: usize) -> Res<Self> {
        let g = Gguf::open(gguf).map_err(|e| format!("{gguf}: {e:?}"))?;
        let te = g.info("token_embd.weight").ok_or("token_embd ausente")?;
        if te.ty != king_gguf::GgmlType::Q5K || te.shape[0] != DM as u64 { return Err("token_embd: esperava Q5_K [2048]".into()); }
        let vocab = te.shape[1] as usize;
        let t = g.tensor("output.weight").ok_or("output.weight ausente")?;
        if t.info.ty != king_gguf::GgmlType::Q6K || t.info.shape != [DM as u64, vocab as u64] { return Err("output.weight: esperava Q6_K [2048, vocab]".into()); }
        let (rp, nstatic, cap, map, inl, stage) = match list {
            None => (repack_q6k(t.data, vocab), vocab, vocab, None, vec![], None),
            Some(ids) => {
                if ids.iter().any(|&i| i as usize >= vocab) { return Err("lista curta: id fora do vocabulario".into()); }
                let rp = par_rows(ids.len(), Q6_ROW, |r, o: &mut [u8]| {
                    let i = ids[r] as usize;
                    repack_q6k_row(&t.data[i * 1680..(i + 1) * 1680], o)
                });
                let cap = (ids.len() + hot).min(vocab);
                let map = DevBuf::new(cap * 4).map_err(ck)?;
                let mi: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
                s.copy_htod_raw(map.ptr, &mi).map_err(ck)?;
                let mut inl = vec![false; vocab];
                for &i in ids { inl[i as usize] = true; }
                let stage = if cap > ids.len() { Some(PinnedBuf::new(STAGE * (Q6_ROW + 4)).map_err(ck)?) } else { None };
                (rp, ids.len(), cap, Some(map), inl, stage)
            }
        };
        let head = DevBuf::new(cap * Q6_ROW).map_err(ck)?;
        s.copy_htod_raw(head.ptr, &rp).map_err(ck)?;
        s.sync().map_err(ck)?;
        drop(rp);
        let m = Module::load(cubin::DFLASH_TMPHEAD).map_err(ck)?;
        let mut fh = Vec::new();
        for n in 1..=7 {
            let f = m.function(&format!("tmp_head_n{n}")).map_err(ck)?;
            f.set_max_dynamic_smem((n * DM * 4) as u32).map_err(ck)?;
            fh.push(f);
        }
        let (fa, fb) = (m.function("tmp_topk_a").map_err(ck)?, m.function("tmp_topk_b").map_err(ck)?);
        Ok(Self {
            vocab,
            head,
            map,
            rows: nstatic,
            nstatic,
            cap,
            inl,
            hot: Vec::new(),
            stage,
            staged: 0,
            lg: DevBuf::new(7 * cap * 4).map_err(ck)?,
            pv: DevBuf::new(7 * G_MAX * TOPK * 4).map_err(ck)?,
            pi: DevBuf::new(7 * G_MAX * TOPK * 4).map_err(ck)?,
            row: PinnedBuf::new(DM * 4).map_err(ck)?,
            _m: m,
            fh,
            fa,
            fb,
            g,
        })
    }

    pub fn vocab(&self) -> usize { self.vocab }
    /// Linhas na cabeca agora (vocab na cheia; estaticas + quentes na lista curta) e as estaticas.
    pub fn rows(&self) -> (usize, usize) { (self.rows, self.nstatic) }
    /// Bytes na GPU (linhas re-arrumadas + ids + logits + parciais do top-k).
    pub fn vram(&self) -> usize { self.head.bytes + self.map.as_ref().map_or(0, |b| b.bytes) + self.lg.bytes + self.pv.bytes + self.pi.bytes }

    /// A linha do embedding no host (f32), desquantizada do Q5_K.
    pub fn embed_host(&self, tok: u32) -> Res<Vec<f32>> {
        let t = self.g.tensor("token_embd.weight").ok_or("token_embd ausente")?;
        let rb = 1408;
        let src = t.data.get(tok as usize * rb..(tok as usize + 1) * rb).ok_or("token fora do vocabulario")?;
        let mut v = vec![0f32; DM];
        king_quant::dequant_row(king_quant::GgmlType::Q5K, src, &mut v).map_err(|e| format!("{e:?}"))?;
        Ok(v)
    }

    /// Poe na cabeca os tokens de `toks` que nao estao nela (lista curta; na cheia nao faz nada). As copias saem da area
    /// fixada, assincronas no stream: o chamador sincroniza (o `propose` faz isso) antes do proximo `add_hot`. Quando as
    /// linhas quentes enchem, elas sao esvaziadas e recomecam pelos tokens deste `toks`.
    pub fn add_hot(&mut self, s: &Stream, toks: &[u32]) -> Res<()> {
        if self.stage.is_none() { return Ok(()); }
        self.staged = 0;
        let mut new: Vec<u32> = Vec::new();
        for &t in toks {
            let t = t as usize;
            if t < self.vocab && !self.inl[t] {
                self.inl[t] = true;
                new.push(t as u32);
            }
        }
        // linhas quentes cheias: esvazia (os tokens de agora entram de novo, os mais recentes primeiro ficam)
        if self.rows + new.len() > self.cap {
            for &h in &self.hot { self.inl[h as usize] = false; }
            self.hot.clear();
            self.rows = self.nstatic;
            let room = self.cap - self.nstatic;
            if new.len() > room {
                for &h in &new[..new.len() - room] { self.inl[h as usize] = false; }
                new.drain(..new.len() - room);
            }
        }
        let data = self.g.tensor("output.weight").ok_or("output.weight ausente")?.data;
        for ch in new.chunks(STAGE) {
            if self.staged + ch.len() > STAGE { s.sync().map_err(ck)?; self.staged = 0; }
            let st = self.stage.as_mut().unwrap();
            let base = self.staged;
            let rp = if ch.len() >= 64 {
                par_rows(ch.len(), Q6_ROW, |r, o: &mut [u8]| { let i = ch[r] as usize; repack_q6k_row(&data[i * 1680..(i + 1) * 1680], o) })
            } else {
                let mut v = vec![0u8; ch.len() * Q6_ROW];
                for (r, o) in v.chunks_mut(Q6_ROW).enumerate() { let i = ch[r] as usize; repack_q6k_row(&data[i * 1680..(i + 1) * 1680], o); }
                v
            };
            let sl = st.as_mut_slice();
            sl[base * Q6_ROW..(base + ch.len()) * Q6_ROW].copy_from_slice(&rp);
            let mo = STAGE * Q6_ROW + base * 4;
            for (r, &id) in ch.iter().enumerate() { sl[mo + 4 * r..mo + 4 * r + 4].copy_from_slice(&(id as i32).to_le_bytes()); }
            let sl = st.as_slice();
            s.copy_htod_raw(self.head.ptr + (self.rows * Q6_ROW) as u64, &sl[base * Q6_ROW..(base + ch.len()) * Q6_ROW]).map_err(ck)?;
            s.copy_htod_raw(self.map.as_ref().unwrap().ptr + (self.rows * 4) as u64, &sl[mo..mo + 4 * ch.len()]).map_err(ck)?;
            self.staged += ch.len();
            self.rows += ch.len();
            self.hot.extend_from_slice(ch);
        }
        Ok(())
    }
}

impl TargetSide for LocalTarget {
    fn embed_row(&mut self, s: &Stream, tok: u32, dst: u64) -> Res<()> {
        // a copia sai da memoria fixada (DMA de verdade); o Dflash sincroniza no fim de cada propose, antes do reuso
        let v = self.embed_host(tok)?;
        let row = unsafe { std::slice::from_raw_parts_mut(self.row.as_ptr() as *mut f32, DM) };
        row.copy_from_slice(&v);
        s.copy_htod_raw(dst, row).map_err(ck)
    }

    fn head_top16(&mut self, s: &Stream, x: u64, n: usize, ids: u64, logits: u64) -> Res<()> {
        assert!((1..=7).contains(&n), "cabeca do drafter: 1..7 linhas");
        let g = groups(self.rows);
        let (mut w, mut xx, mut y, mut rows) = (self.head.ptr, x, self.lg.ptr, self.rows as i32);
        let (mut pv, mut pi, mut v, mut ids, mut lo, mut gg) = (self.pv.ptr, self.pi.ptr, self.rows as i32, ids, logits, g as i32);
        let mut map = self.map.as_ref().map_or(0u64, |b| b.ptr);
        unsafe {
            s.launch(self.fh[n - 1], Launch { grid: (HEAD_GRID.min(self.rows.div_ceil(32) as u32), 1, 1), block: (256, 1, 1), smem: (n * DM * 4) as u32 },
                     &mut [arg!(w), arg!(xx), arg!(y), arg!(rows)]).map_err(ck)?;
            s.launch(self.fa, Launch { grid: (g as u32, n as u32, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(y), arg!(pv), arg!(pi), arg!(v), arg!(map)]).map_err(ck)?;
            s.launch(self.fb, Launch { grid: (n as u32, 1, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(pv), arg!(pi), arg!(ids), arg!(lo), arg!(gg)]).map_err(ck)?;
        }
        Ok(())
    }
}

/// Bytes de uma linha Q6_K re-arrumada (para contas de VRAM).
pub const HEAD_ROW_BYTES: usize = Q6_ROW;
