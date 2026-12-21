//! `mm_few` (mul_mat_q_few) contra o `mm` (mmq de 128 linhas) nas formas do Muse Glimmer, GB/s sobre os bytes do peso.
//! `cargo run --release -p king-model --example mmq_few_bench [ncols...] [-- filtro]` (padrao: 16 colunas).
//!
//! Cada laco cronometrado percorre N copias distintas da matriz (>= 256 MiB: 40x o L2) e o buffer total fica <= 640 MiB (a
//! regra do server do usuario no ar); a cabeca de 757 MB usa metade das linhas. Pesos: bytes aleatorios com escala half finita.
//! "lote": o down em 3 fatias de K (3 matrizes de 6656 colunas numa launch).
use king_cuda::{DevBuf, Device, Event, Stream};
use king_model::gemv_fast::{l16_on, packed_len, repack, repack_l16};
use king_model::mmq::{self, Mmq};
use king_model::upload;
use king_quant::GgmlType;

const TARGET: usize = 256 << 20;
const LIMIT: usize = 640 << 20;

fn rand_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s as u8 }).collect()
}

fn time(s: &Stream, mut f: impl FnMut()) -> f64 {
    let (a, b) = (Event::new().unwrap(), Event::new().unwrap());
    f(); s.sync().unwrap();
    let mut v = Vec::new();
    for _ in 0..9 {
        s.record(&a).unwrap(); f(); s.record(&b).unwrap(); b.sync().unwrap();
        v.push(b.elapsed_ms(&a).unwrap() as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[4]
}

/// Escala half finita no inicio de cada bloco do GGUF (e no d do Q6_K) para o peso nao virar NaN.
fn fix_scales(ty: GgmlType, v: &mut [u8]) {
    let (bs, hs): (usize, &[usize]) = match ty {
        GgmlType::Q4K => (144, &[0, 2]), GgmlType::Q5K => (176, &[0, 2]), GgmlType::Q6K => (210, &[208]),
        GgmlType::IQ3S => (110, &[0]), _ => (136, &[0]),
    };
    for b in v.chunks_mut(bs) { for &o in hs { b[o..o + 2].copy_from_slice(&0x1C80u16.to_le_bytes()); } }
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let filter = args.iter().position(|a| a == "--").map(|i| { let f = args[i + 1..].join(" "); args.truncate(i); f }).unwrap_or_default();
    let ncs: Vec<usize> = if args.is_empty() { vec![16] } else { args.iter().map(|a| a.parse().unwrap()).collect() };
    let d = Device::new().unwrap();
    let nsm = d.attr(king_cuda::ATTR_SM_COUNT).unwrap() as usize;
    let s = Stream::new().unwrap();
    let mut mq = Mmq::new(nsm).unwrap();
    mq.lay16 = l16_on();
    // (nome, tipo, linhas, K, matrizes por launch)
    let shapes: [(&str, GgmlType, usize, usize, usize); 9] = [
        ("Q4_K gate+up 39936x6656", GgmlType::Q4K, 39936, 6656, 1),
        ("Q4_K o 6656x4096", GgmlType::Q4K, 6656, 4096, 1),
        ("Q4_K cabeca 101024x6656 (meia)", GgmlType::Q4K, 101024, 6656, 1),
        ("Q4_K down 6656x(3x6656) lote", GgmlType::Q4K, 6656, 6656, 3),
        ("Q5_K 4608x6656", GgmlType::Q5K, 4608, 6656, 1),
        ("IQ3_S 6656x6656", GgmlType::IQ3S, 6656, 6656, 1),
        ("Q6_K 6656x6656", GgmlType::Q6K, 6656, 6656, 1),
        ("Q6_K 4608x6656", GgmlType::Q6K, 4608, 6656, 1),
        ("IQ4_XS 6656x6656", GgmlType::IQ4XS, 6656, 6656, 1),
    ];
    println!("{:<34} {:>4} {:>9} {:>9} {:>8} {:>8} {:>6}", "forma", "nc", "mm ms", "few ms", "mm GB/s", "few GB/s", "x");
    for (name, ty, rows, cols, nmat) in shapes {
        if !filter.is_empty() && !name.contains(&filter) { continue; }
        let gguf = ty.row_bytes(cols) * rows * nmat; // bytes de pesos por chamada
        let mb = packed_len(ty, rows, cols);
        let n = TARGET.div_ceil(mb * nmat).max(1);
        assert!(n * mb * nmat <= LIMIT, "{name}: {} MiB passa do limite", n * mb * nmat >> 20);
        let mut host = rand_bytes(ty.row_bytes(cols) * rows, 7);
        fix_scales(ty, &mut host);
        let one = if mq.lay16 && rows % 16 == 0 { repack_l16(ty, &host, rows, cols) } else { repack(ty, &host, rows, cols) }.unwrap();
        let all: Vec<u8> = (0..n * nmat).flat_map(|_| one.iter().copied()).collect();
        let w = upload(&s, &all).unwrap();
        drop((all, host, one));
        for &nc in &ncs {
            let x: Vec<f32> = rand_bytes(nc * cols * 4, 11).chunks(4).map(|b| b[0] as f32 / 128.0 - 1.0).collect();
            let xb = upload(&s, &x).unwrap();
            let y = DevBuf::new(nmat * mmq::y_bytes(cols, nc)).unwrap();
            let yf = DevBuf::new(nmat * mmq::few_y_bytes(cols, nc)).unwrap();
            let dst = DevBuf::new(nmat * nc * rows * 4).unwrap();
            let tmp = DevBuf::new(8 * nc * rows * 4).unwrap();
            for z in 0..nmat {
                mq.quant(&s, ty, xb.ptr, cols, cols, nc, nc, y.ptr + (z * mmq::y_bytes(cols, nc)) as u64, None, 0).unwrap();
                if mmq::few_supported(ty) { mq.quant_few(&s, ty, xb.ptr, cols, cols, nc, yf.ptr + (z * mmq::few_y_bytes(cols, nc)) as u64, 0).unwrap(); }
            }
            s.sync().unwrap();
            let t_mm = time(&s, || for i in 0..n {
                let wi = w.ptr + (i * mb * nmat) as u64;
                if nmat > 1 { mq.mm_batch(&s, ty, wi, mb, nmat, rows, cols, y.ptr, nc, dst.ptr, rows).unwrap(); }
                else { mq.mm(&s, ty, wi, rows, cols, y.ptr, nc, dst.ptr, rows, 0, (tmp.ptr, 8 * nc * rows)).unwrap(); }
            }) / n as f64;
            let t_few = time(&s, || for i in 0..n {
                mq.mm_few_batch(&s, ty, w.ptr + (i * mb * nmat) as u64, mb, nmat, rows, cols, yf.ptr, nc, dst.ptr, rows).unwrap();
            }) / n as f64;
            let gb = |t: f64| gguf as f64 / (t * 1e-3) / 1e9;
            println!("{name:<34} {nc:>4} {t_mm:>9.3} {t_few:>9.3} {:>8.0} {:>8.0} {:>6.2}", gb(t_mm), gb(t_few), t_mm / t_few);
        }
    }
}
