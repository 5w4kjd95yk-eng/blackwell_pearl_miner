//! Offline full-engine timing, including nonce preparation, graph launches and readback.
use crate::{cuda::Device, engine::Engine, kernels::Candidate, nvml::Guard, protocol::Profile};
use anyhow::{ensure, Result};
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn interrupted(_: libc::c_int) { STOP.store(true, Ordering::SeqCst); }

pub struct Args {
    pub device: i32,
    pub profile: Profile,
    pub seconds: f64,
    pub warmup_seconds: f64,
    pub depth: usize,
    pub max_temp: u32,
    pub power_limit: Option<f64>,
    pub candidate: Option<Candidate>,
}

pub fn run(args: Args) -> Result<()> {
    let Args { device, profile, seconds, warmup_seconds, depth, max_temp, power_limit, candidate } = args;
    ensure!(seconds.is_finite() && seconds > 0.0, "benchmark --seconds must be positive and finite");
    ensure!(warmup_seconds.is_finite() && warmup_seconds >= 0.0, "benchmark warmup must be finite and nonnegative");
    STOP.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(libc::SIGINT, interrupted as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, interrupted as *const () as libc::sighandler_t);
    }
    let _device = Device::open(device)?;
    let info = _device.info()?;
    ensure!(info.capability == (12, 0), "benchmark requires compute capability 12.0");
    let guard = Guard::start(&info.pci_bus_id, power_limit, max_temp)?;
    let mut job = crate::test_job(profile)?;
    // A zero hit bound removes CPU proof work while retaining the full production GPU path.
    job.bound = [0; 32];
    let mut engine = Engine::new(profile, depth, 64)?;
    if let Some(candidate) = candidate { engine.use_candidate(candidate)?; }
    engine.set_job(&job, 0)?;
    println!("{}", json!({"event":"benchmark_start", "gpu":info.name,"k":profile.k,"variant":profile.variant(),
        "kernel_variant":if candidate.is_some() { "external" } else { crate::kernels::VARIANTS[crate::kernels::selected()].0 },
        "warmup_seconds":warmup_seconds,"measurement_seconds":seconds,"depth":depth,"kernel_library":crate::kernels::library_hash()}));
    let mut total_rounds = 0u64;
    let mut total_work = 0.0;
    let start = Instant::now();
    let mut measured_start = None;
    let mut measured_rounds = 0u64;
    let mut measured_work = 0.0;
    let mut measured_cpu_start = None;
    let mut last_report = Instant::now();
    // Drain warmup before timing so no warmup work is credited to the measured interval.
    for (phase, duration) in [("warmup", warmup_seconds), ("measure", seconds)] {
        if STOP.load(Ordering::SeqCst) { break; }
        if duration == 0.0 { continue; }
        let phase_start = Instant::now();
        if phase == "measure" { measured_start = Some(phase_start); measured_cpu_start = Some(crate::platform::cpu_seconds()); }
        let mut pending = std::collections::VecDeque::new();
        for slot in 0..depth { engine.launch(slot)?; pending.push_back(slot); }
        while let Some(slot) = pending.pop_front() {
            guard.check()?;
            if STOP.load(Ordering::SeqCst) { engine.stop(true); }
            // WSL may spin in CUDA event synchronization despite BLOCKING_SYNC.
            // Match the production producer's bounded polling so CPU heat/power
            // does not change the GPU operating point during offline measurements.
            while !engine.ready(slot)? {
                guard.check()?;
                if STOP.load(Ordering::SeqCst) { engine.stop(true); }
                std::thread::sleep(Duration::from_millis(2));
            }
            let snap = engine.collect(slot)?;
            ensure!(snap.overflow == 0 && snap.groups.is_empty(), "zero-bound benchmark unexpectedly reported hits");
            let work = profile.macs_per_round() * snap.done;
            total_rounds += 1; total_work += work;
            if phase == "measure" { measured_rounds += 1; measured_work += work; }
            if last_report.elapsed() >= Duration::from_secs(5) {
                println!("{}", json!({"event":"benchmark_progress","phase":phase,"seconds":start.elapsed().as_secs_f64(),
                    "rounds":total_rounds,"TMAC_wall_s":total_work/start.elapsed().as_secs_f64()/1e12}));
                last_report = Instant::now();
            }
            if !STOP.load(Ordering::SeqCst) && phase_start.elapsed().as_secs_f64() < duration {
                engine.launch(slot)?; pending.push_back(slot);
            }
        }
    }
    let elapsed = measured_start.map(|s| s.elapsed().as_secs_f64()).unwrap_or(0.0);
    guard.check()?;
    println!("{}",json!({"event":"benchmark_complete","seconds":elapsed,"warmup_seconds":warmup_seconds,
        "rounds":measured_rounds,"TMAC_wall_s":if elapsed>0.0 {measured_work/elapsed/1e12} else {0.0},
        "cpu_percent_one_core":measured_cpu_start.map(|s| (crate::platform::cpu_seconds()-s)/elapsed.max(1e-9)*100.0),
        "interrupted":STOP.load(Ordering::SeqCst),"includes_preparation_and_readback":true,"pool":false}));
    Ok(())
}
