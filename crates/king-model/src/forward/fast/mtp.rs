//! F6a: cabeca MTP (blk.40, `graph_mtp` do llama.cpp) sobre os kernels rapidos. Um passo MTP na posicao P junta o
//! `h_nextn` do tronco da posicao P-1 com o token x_P e preve o token de P+1 (forward.md secao 6). O KV proprio do
//! MTP (`kv[40]`) e escrito na celula P; sem GDN, sem PLE; o indexer nao roda (como no tronco, abaixo de ~2k).
use super::*;

pub(super) struct Mtp {
    eh: FMat, hnorm: DevBuf, enorm: Vec<f32>, head: FHc,
    /// `[4][eh_in 4096]` = (en | hn_s) por stream; `h` = h_nextn da propria cabeca; `hin` = h vindo do host; `tok` = argmax.
    cat: DevBuf, h: DevBuf, hin: DevBuf, tok: DevBuf,
}

/// De onde vem o `h` de um passo MTP.
pub enum HSrc<'a> { Trunk, Chain, Host(&'a [f32]), /// ponteiro de dispositivo (R_LEN f32), p.ex. `hnv` da verificacao
    Dev(u64) }

impl<'g> Model<'g> {
    /// Carrega blk.40 (repacked, como as outras camadas) e `nextn.*`; ~0,6 GiB de VRAM e o KV do MTP.
    pub fn enable_mtp(&mut self) -> Res<()> {
        if self.fast.is_none() { return Err("MTP so no caminho rapido".into()); }
        let layer = self.load_flayer(N_LAYER)?;
        let nx = |n: &str| format!("blk.{N_LAYER}.nextn.{n}.weight");
        let head = FHc {
            norm: self.f32t(&nx("hc_head_norm"), R_LEN)?, down: self.fmat(&[&nx("hc_head_down")])?, up: self.fmat(&[&nx("hc_head_up")])?, fused: false,
        };
        let eh = self.fmat(&[&nx("eh_proj")])?;
        if eh.rows != N_EMBD || eh.cols != 2 * N_EMBD || head.down.rows != 256 { return Err("nextn: formas inesperadas".into()); }
        let t = self.g.tensor(&nx("enorm")).ok_or("enorm ausente")?;
        let enorm: Vec<f32> = t.data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        if enorm.len() != N_EMBD { return Err("enorm: tamanho".into()); }
        let mtp = Mtp { eh, hnorm: self.f32t(&nx("hnorm"), R_LEN)?, enorm, head, cat: f32buf(4 * 2 * N_EMBD)?, h: f32buf(R_LEN)?, hin: f32buf(R_LEN)?, tok: f32buf(1)? };
        self.kv[N_LAYER] = Some(KvCache::new(self.max_ctx, KvType::from_env()?).map_err(e)?);
        let fw = self.fast.as_mut().unwrap();
        fw.layers.push(layer);
        fw.mtp = Some(mtp);
        self.s.sync().map_err(e)
    }

    /// `h_nextn` do ultimo `decode` do tronco (8192 f32).
    pub fn hn_host(&self) -> Res<Vec<f32>> { crate::download(&self.s, &self.hn, R_LEN).map_err(e) }

    /// Um passo MTP: (h, x_tok) na posicao `pos` -> escreve o KV do MTP na celula `pos` e devolve o argmax (token de
    /// `pos+1`). `Chain` usa o `h_nextn` do passo MTP anterior.
    pub fn mtp_step(&self, h: HSrc, tok: u32, pos: usize) -> Res<u32> { self.mtp_run(h, tok, pos, true) }

    /// `head = false`: so escreve o KV do MTP (e `h` da cadeia), sem cabeca nem sincronizacao; devolve 0.
    pub fn mtp_run(&self, h: HSrc, tok: u32, pos: usize, head: bool) -> Res<u32> {
        let fw = self.fast.as_ref().ok_or("sem caminho rapido")?;
        let mt = fw.mtp.as_ref().ok_or("MTP desligado (enable_mtp)")?;
        if pos >= self.max_ctx { return Err(format!("posicao MTP {pos} >= ctx")); }
        let (s, b) = (&self.s, &self.b);
        let hp = match h {
            HSrc::Trunk => self.hn.ptr, HSrc::Chain => mt.h.ptr, HSrc::Dev(p) => p,
            HSrc::Host(v) => { s.copy_htod(&mt.hin, v).map_err(e)?; mt.hin.ptr }
        };
        // en = rms_norm(embd[x]) * enorm (host: 2048 f32); hn_s = rms_norm_s(h) * hnorm_s (GPU)
        let mut en = self.te.embed(tok)?;
        let ss: f64 = en.iter().map(|&v| v as f64 * v as f64).sum();
        let k = 1.0 / ((ss / N_EMBD as f64) as f32 + RMS_EPS_F).sqrt();
        for (v, w) in en.iter_mut().zip(&mt.enorm) { *v *= k * w; }
        self.hcm.hc_norm_ptr(s, hp, mt.hnorm.ptr, b.xn.ptr).map_err(e)?;
        for st in 0..HC {
            let cat = mt.cat.ptr + (st * 2 * N_EMBD * 4) as u64;
            s.copy_htod_raw(cat, &en).map_err(e)?;
            s.copy_dtod_raw(cat + (N_EMBD * 4) as u64, b.xn.ptr + (st * N_EMBD * 4) as u64, N_EMBD * 4).map_err(e)?;
            self.fmm(fw, &mt.eh, cat, b.r.ptr + (st * N_EMBD * 4) as u64)?;
        }
        let l = &fw.layers[N_LAYER];
        self.hcm.hc_norm_ptr(s, b.r.ptr, l.hc[0].norm.ptr, b.xn.ptr).map_err(e)?;
        s.copy_htod(&b.pos, &[pos as u32]).map_err(e)?;
        self.flayer(fw, N_LAYER)?;
        s.copy_dtod_raw(mt.h.ptr, b.r.ptr, R_LEN * 4).map_err(e)?;
        if !head { return Ok(0); }
        self.fhc_mix(fw, &mt.head, true, false, &[])?;
        self.fmm(fw, &fw.head_out, b.c.ptr, b.logits.ptr)?;
        let (mut x, mut n, mut o) = (b.logits.ptr, (b.logits.bytes / 4) as i32, mt.tok.ptr);
        // SAFETY: argmax_f32(const float*, int, int*).
        unsafe { s.launch(self.argmax, Launch { grid: (1, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(n), arg!(o)]).map_err(e)?; }
        let mut id = [0i32; 1];
        s.copy_dtoh(&mut id, &mt.tok).map_err(e)?;
        s.sync().map_err(e)?;
        Ok(id[0] as u32)
    }
}

const RMS_EPS_F: f32 = crate::hc_moe::RMS_EPS;
