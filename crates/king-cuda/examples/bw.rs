use king_cuda::*;

fn main() -> Result<()> {
    let dev = Device::new()?;
    let (free, _) = dev.mem_info()?;
    println!("{} free {} MiB", dev.name()?, free >> 20);
    let total = 640usize << 20;
    assert!(free > total + (1400 << 20), "not enough free VRAM for a safe run");
    let peak = 2.0 * dev.attr(ATTR_MEM_CLOCK_KHZ)? as f64 * 1e3 * (dev.attr(ATTR_BUS_WIDTH)? / 8) as f64 / 1e9;
    let m = Module::load(cubin::READ_BW)?;
    let f = m.function("read_bw")?;
    let buf = DevBuf::new(total)?;
    let sink = DevBuf::new(4)?;
    let s = Stream::new()?;
    s.memset(&buf, 1)?;
    let (a, b) = (Event::new()?, Event::new()?);
    let (mut p, mut sp, mut vec) = (buf.ptr, sink.ptr, (total / 16) as u64);
    let mut best = 0f64;
    for (threads, grid) in [(256u32, 2560u32), (512, 2560), (1024, 2560), (256, 5120), (512, 1312), (1024, 656)] {
        let cfg = Launch { grid: (grid, 1, 1), block: (threads, 1, 1), smem: 0 };
        let mut run = || unsafe { s.launch(f, cfg, &mut [arg!(p), arg!(vec), arg!(sp)]) };
        run()?;
        s.sync()?;
        let mut ms = f32::MAX;
        for _ in 0..10 {
            // 20 back-to-back launches per timing: amortizes the ~25 us launch/event latency
            s.record(&a)?;
            for _ in 0..20 { run()?; }
            s.record(&b)?;
            b.sync()?;
            ms = ms.min(b.elapsed_ms(&a)? / 20.0);
        }
        let gbs = total as f64 / (ms as f64 * 1e-3) / 1e9;
        println!("grid {grid:5} threads {threads:4}: {:.3} ms  {gbs:.1} GB/s", ms);
        best = best.max(gbs);
    }
    println!("best {best:.1} GB/s = {:.1}% of 884 GB/s ({:.1}% of nominal {peak:.0})", best / 884.0 * 100.0, best / peak * 100.0);
    Ok(())
}
