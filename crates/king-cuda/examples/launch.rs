use king_cuda::*;
use std::time::Instant;

fn main() -> Result<()> {
    let _dev = Device::new()?;
    let m = Module::load(cubin::VEC_ADD)?;
    let f = m.function("nop")?;
    let s = Stream::new()?;
    let cfg = Launch { grid: (1, 1, 1), block: (32, 1, 1), smem: 0 };
    let launch = || unsafe { s.launch(f, cfg, &mut []) };
    for _ in 0..50 { launch()?; }
    s.sync()?;

    // 400 back-to-back launches: host-side enqueue cost, then total through completion.
    for round in 0..3 {
        let t = Instant::now();
        for _ in 0..400 { launch()?; }
        let enq = t.elapsed();
        s.sync()?;
        let all = t.elapsed();
        println!("round {round}: 400 launches enqueue {:.2} us/launch, to completion {:.2} us/launch",
                 enq.as_secs_f64() * 1e6 / 400.0, all.as_secs_f64() * 1e6 / 400.0);
    }

    // single launch + event + wait
    let e = Event::new()?;
    let mut v: Vec<f64> = (0..200).map(|_| {
        let t = Instant::now();
        launch().unwrap();
        s.record(&e).unwrap();
        e.sync().unwrap();
        t.elapsed().as_secs_f64() * 1e6
    }).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("1 launch + event + sync: min {:.2} us, median {:.2} us (200 samples)", v[0], v[100]);
    Ok(())
}
