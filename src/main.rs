//! PearlHash pool miner for NVIDIA Blackwell GPUs (compute capability 12.0).
mod console;
mod candidate_check;
mod benchmark;
mod cuda;
mod engine;
mod fp8test;
mod kernels;
mod miner;
mod nvml;
mod platform;
mod pool;
#[cfg(target_os = "linux")]
mod priority;
#[cfg(not(target_os = "linux"))]
#[path = "priority_stub.rs"]
mod priority;
mod proof;
mod protocol;
mod state;
mod tune;
mod workers;

use anyhow::{bail, ensure, Result};
use clap::Parser;
use protocol::{Kernel, MiningJob, PoolJob, Profile};
use std::path::PathBuf;
use zk_pow::api::proof::IncompleteBlockHeader;

#[derive(Parser)]
#[command(name = "bpm", version, about = "PearlHash pool miner for NVIDIA Blackwell GPUs (compute capability 12.0)")]
struct Cli {
    /// Offline full-round throughput measurement (requires --seconds)
    #[arg(long, conflicts_with_all = ["self_test", "test_fp8", "tune_only", "tune", "pool", "tune_candidate", "validate_candidate"])]
    benchmark: bool,
    /// Warm-up excluded from offline benchmark measurements
    #[arg(long, default_value_t = 120.0, requires = "benchmark")]
    benchmark_warmup_seconds: f64,
    /// Full external kernel interface to benchmark
    #[arg(long, hide = true, requires = "benchmark", conflicts_with = "kernel_variant")]
    benchmark_library: Option<PathBuf>,
    /// Validate an external kernel across keys, K values, chunks, stops, overflow and proofs
    #[arg(long, hide = true, conflicts_with_all = ["self_test", "test_fp8", "tune_candidate", "pool"])]
    validate_candidate: Option<PathBuf>,
    /// Pearl Stratum endpoint: HOST:PORT, stratum+tcp://HOST:PORT or stratum+ssl://HOST:PORT (TLS).
    /// Repeat (or separate with commas) for failover pools; the first is the primary
    #[arg(long, value_delimiter = ',')]
    pool: Vec<String>,
    /// Payout address or pool account
    #[arg(long)]
    wallet: Option<String>,
    #[arg(long, default_value = "worker")]
    worker: String,
    /// Run time limit in seconds (0 = unlimited)
    #[arg(long, default_value_t = 0.0)]
    seconds: f64,
    /// Kernel: 780 (default) or 448
    #[arg(long)]
    variant: Option<u32>,
    /// Common dimension K (kernel 780: 8192/16384/32768/65536; kernel 448: 4096)
    #[arg(long)]
    k: Option<usize>,
    /// Maximum hits collected per round
    #[arg(long, default_value_t = 64)]
    hit_capacity: usize,
    /// Stop after this many accepted shares (0 = never)
    #[arg(long, default_value_t = 0)]
    stop_after_shares: u64,
    /// Print events as JSON lines instead of the human-readable display
    #[arg(long)]
    json: bool,
    /// Rounds in flight on the GPU
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u8).range(2..=4))]
    depth: u8,
    /// Capacity of the proof and submit queues
    #[arg(long, default_value_t = 64)]
    queue_size: usize,
    /// Maximum unacknowledged pool submissions
    #[arg(long, default_value_t = 4)]
    max_inflight: usize,
    /// Script or binary with GPU priority (e.g. an inference server that stays in VRAM): while a
    /// process running it, or started by it, computes on the GPU, mining pauses. Repeatable.
    #[arg(long, value_name = "PATH")]
    priority: Vec<PathBuf>,
    /// Yield the GPU to every other process that computes on it (no --priority needed)
    #[arg(long)]
    background: bool,
    /// Quiet time of the priority programs before mining resumes
    #[arg(long, default_value_t = 10.0, value_name = "SECONDS")]
    priority_resume_delay: f64,
    /// SM utilisation of a priority process that counts as GPU use
    #[arg(long, default_value_t = 5, value_name = "PERCENT")]
    priority_util: u32,
    /// Round-time increase that, together with CPU activity of a priority process, counts as GPU use
    #[arg(long, default_value_t = 20.0, value_name = "PERCENT")]
    priority_slowdown: f64,
    /// Stop mining unless NVML reports exactly this power limit (W); not checked by default
    #[arg(long, value_name = "WATTS")]
    power_limit: Option<f64>,
    /// Stop mining at this GPU temperature (°C)
    #[arg(long, default_value_t = 85)]
    max_temp: u32,
    /// CUDA device ordinal
    #[arg(long, default_value_t = 0)]
    device: i32,
    /// JSONL event log (default: logs/bpm-<time>.jsonl in the working directory)
    #[arg(long)]
    log: Option<PathBuf>,
    /// Seconds between pool reconnect attempts
    #[arg(long, default_value_t = 5)]
    reconnect_seconds: u64,
    /// Reconnect when the pool sends nothing for this many seconds (dead connection)
    #[arg(long, default_value_t = 300)]
    pool_timeout: u64,
    /// On a failover pool, return to the primary after this many minutes (0 = stay)
    #[arg(long, default_value_t = 10)]
    failback_minutes: u64,
    /// Offline self-test: mine a fixed job and verify proofs with the official verifier
    #[arg(long)]
    self_test: bool,
    /// Compare today's PearlHash (INT7, kernel 780) with the coming FP8 hard fork (PIP-3, kernel f780) and print
    /// preliminary hashrates (absolute and relative); offline, no pool
    #[arg(long)]
    test_fp8: bool,
    /// Total run time of --test-fp8 (both algorithms, all rounds)
    #[arg(long, default_value_t = 300.0, value_name = "SECONDS")]
    test_fp8_seconds: f64,
    /// Time all kernel variants on this GPU, mine with the fastest and store the result
    #[arg(long, alias = "retune")]
    tune: bool,
    /// Ignore a stored tuning result and use the default kernel variant
    #[arg(long, conflicts_with_all = ["tune", "kernel_variant"])]
    no_tune: bool,
    /// Use this kernel variant (name from kernels/variants.txt) without tuning
    #[arg(long, value_name = "NAME", conflicts_with = "tune")]
    kernel_variant: Option<String>,
    /// Measuring time of the kernel tuning
    #[arg(long, default_value_t = 40.0, value_name = "SECONDS")]
    tune_seconds: f64,
    /// Run the kernel tuning (or show its stored result; with --tune always measure) and exit
    #[arg(long)]
    tune_only: bool,
    /// Compare candidate kernel libraries (tools/tune-wizard.py) with the built-in default, print JSON and exit
    #[arg(long, value_name = "LIB", hide = true)]
    tune_candidate: Vec<PathBuf>,
}

/// Self-test job: fixed header, block target (frequent hits at these dimensions).
fn test_job(profile: Profile) -> Result<MiningJob> {
    let nbits = 0x1c00ffff;
    let header = IncompleteBlockHeader { version: 0, prev_block: [0; 32], merkle_root: std::array::from_fn(|i| i as u8), timestamp: 1792738800, nbits };
    let raw = primitive_types::U256::from(nbits & 0x7fffff) << (8 * ((nbits >> 24) - 3));
    MiningJob::new(PoolJob { job_id: "self-test".into(), header: header.to_bytes().to_vec(), raw_target: raw, cert_version: 3 }, profile)
}

fn self_test(device: i32) -> Result<()> {
    self_test_proofs(device)?;
    // Every compiled variant of kernel 780 must report exactly the default's hits.
    let support = kernels::get()?;
    let profile = Profile::new(Kernel::K780, 16384)?;
    let m = tune::measure(profile, &support.k780_variants, 0.0, 3, 3, &|| false, &mut |_, _| {})?;
    let bad: Vec<&str> = (0..m.valid.len()).filter(|&i| !m.valid[i]).map(|i| kernels::VARIANTS[i].0).collect();
    ensure!(bad.is_empty(), "kernel 780 variants with wrong results: {}", bad.join(", "));
    println!("kernel 780: {} variants agree with the default ({} hits compared)", m.valid.len(), m.hits);
    println!("self-test passed");
    Ok(())
}

fn self_test_proofs(device: i32) -> Result<()> {
    let dev = cuda::Device::open(device)?;
    let info = dev.info()?;
    ensure!(info.capability == (12, 0), "the kernels are built for compute capability 12.0 (found {} with {}.{})", info.name, info.capability.0, info.capability.1);
    println!("{} ({} SMs, {} MiB)", info.name, info.sms, info.total >> 20);
    for p in [Profile::new(Kernel::K780, 65536)?, Profile::new(Kernel::K780, 16384)?, Profile::new(Kernel::K448, 4096)?] {
        let job = test_job(p)?;
        let mut e = engine::Engine::new(p, 2, 4096)?;
        let (heap, root_b) = e.set_job(&job, 0)?;
        let cache = proof::ProofCache::new(p, heap, job.key, root_b)?;
        let mut verified = 0;
        for _ in 0..2 {
            e.launch(0)?;
            let s = e.collect(0)?;
            for &g in s.groups.iter().take(3) {
                proof::verify(&job, &cache.proof(g, &s.signal, &s.root_a)?)?;
                verified += 1;
            }
        }
        ensure!(verified > 0, "kernel {} K={} produced no hits", p.variant(), p.k);
        println!("kernel {} K={}: {verified} proofs verified", p.variant(), p.k);
        if p.kernel == Kernel::K780 {
            chunk_test(p, &job)?;
        }
    }
    Ok(())
}

/// Kernel 780 in chunks of 1 and 7 waves finds exactly the hits of one launch per round (same nonce),
/// and a stop request ends a round early with a subset of them.
fn chunk_test(p: Profile, job: &MiningJob) -> Result<()> {
    let round = |waves: usize, stop_after: Option<u32>| -> Result<(Vec<u32>, f64)> {
        let mut e = engine::Engine::with_chunks(p, 2, 65536, waves)?;
        e.set_job(job, 7)?;
        let start = e.progress();
        e.launch(0)?;
        if let Some(n) = stop_after {
            while e.progress().wrapping_sub(start) < n && !e.ready(0)? {
                std::thread::yield_now();
            }
            e.stop(true);
        }
        let s = e.collect(0)?;
        e.stop(false);
        let mut g = s.groups;
        g.sort_unstable();
        Ok((g, s.done))
    };
    let (whole, d0) = round(0, None)?;
    for waves in [1, 7] {
        let (g, d) = round(waves, None)?;
        ensure!(g == whole && d == 1.0 && d0 == 1.0, "K={}: {waves}-wave chunks differ from one launch ({} vs {} hits, done {d})", p.k, g.len(), whole.len());
    }
    let (part, d) = round(7, Some(2))?;
    ensure!(d > 0.0 && d < 1.0 && part.iter().all(|x| whole.binary_search(x).is_ok()), "K={}: stopped round wrong (done {d})", p.k);
    println!("kernel 780 K={}: chunked rounds agree ({} hits); stop after 2 chunks ran {:.1} % of the round", p.k, whole.len(), d * 100.0);
    Ok(())
}

/// --tune-candidate: candidate libraries against the default variant (interleaved), JSON on stdout.
/// With --tune-seconds 0 every kernel runs twice (warm-up and one round), for ncu.
fn tune_candidates(device: i32, k: usize, libs: &[PathBuf], seconds: f64) -> Result<()> {
    let _dev = cuda::Device::open(device)?;
    let support = kernels::get()?;
    let mut fns = vec![support.k780_variants[0]];
    for lib in libs {
        fns.push(kernels::load_candidate(lib)?);
    }
    let profile = Profile::new(Kernel::K780, k)?;
    let (min_rounds, max_rounds) = if seconds <= 0.0 { (1, 1) } else { (3, 100_000) };
    let m = tune::measure(profile, &fns, seconds, min_rounds, max_rounds, &|| false, &mut |_, _| {})?;
    let mut names = vec![kernels::VARIANTS[0].0.to_string()];
    names.extend(libs.iter().map(|l| l.display().to_string()));
    let s = m.scores(&names);
    println!("{}", serde_json::json!({"k": k, "rounds": m.rounds, "hits": m.hits, "default": kernels::VARIANTS[0].0, "default_ms": s[0].ms,
        "candidates": s[1..].iter().map(|c| serde_json::json!({"lib": c.name, "valid": c.valid, "ms": c.ms, "relative": c.relative, "error": c.error})).collect::<Vec<_>>()}));
    Ok(())
}

/// --tune-only: tuning (or the stored result), then exit.
fn tune_only(device: i32, k: usize, opts: &tune::Options) -> Result<()> {
    let dev = cuda::Device::open(device)?;
    let info = dev.info()?;
    ensure!(info.capability == (12, 0), "the kernels are built for compute capability 12.0 (found {})", info.name);
    let limit = nvml::Nvml::open(&info.pci_bus_id).and_then(|n| n.power_limit_w()).ok();
    let profile = Profile::new(Kernel::K780, k)?;
    tune::choose(&info.name, profile, limit, opts, false, &|| false, &|event, row| {
        let mut row = row;
        row["event"] = serde_json::json!(event);
        row["time"] = serde_json::json!(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0));
        println!("{}", console::format_event(&row));
    })?;
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.test_fp8 {
        return fp8test::run(cli.device, cli.test_fp8_seconds);
    }
    if cli.self_test {
        return self_test(cli.device);
    }
    if !cli.tune_candidate.is_empty() {
        return tune_candidates(cli.device, cli.k.unwrap_or(16384), &cli.tune_candidate, cli.tune_seconds);
    }
    if let Some(path) = &cli.validate_candidate {
        ensure!(cli.variant.unwrap_or(780) == 780, "candidate validation requires kernel 780");
        return candidate_check::run(cli.device, path, cli.max_temp, cli.power_limit);
    }
    let tune_opts = tune::Options {
        tune: cli.tune,
        if_missing: cli.tune_only,
        disabled: cli.no_tune,
        force: cli.kernel_variant.clone(),
        seconds: cli.tune_seconds,
        progress: !cli.json && std::io::IsTerminal::is_terminal(&std::io::stderr()),
    };
    ensure!(cli.tune_seconds >= 0.0, "--tune-seconds must not be negative");
    let kernel = match cli.variant {
        None | Some(780) => Kernel::K780,
        Some(448) => Kernel::K448,
        Some(v) => bail!("unsupported --variant {v} (780 or 448)"),
    };
    let default_profile = cli.variant.is_none() && cli.k.is_none();
    // Kernel 780 hands the GPU over within one chunk of a round, so the long K suits priority programs too.
    let k = cli.k.unwrap_or(match kernel {
        Kernel::K448 => 4096,
        Kernel::K780 => 65536,
    });
    let profile = Profile::new(kernel, k)?;
    if cli.benchmark {
        ensure!(cli.seconds.is_finite() && cli.seconds > 0.0, "--benchmark requires a finite positive --seconds");
        ensure!(cli.benchmark_warmup_seconds.is_finite() && cli.benchmark_warmup_seconds >= 0.0, "benchmark warm-up must be finite and nonnegative");
        if let Some(name) = &cli.kernel_variant {
            let index = kernels::VARIANTS.iter().position(|(n, _)| *n == name).ok_or_else(|| anyhow::anyhow!("unknown --kernel-variant {name}"))?;
            kernels::select(index);
        }
        let candidate = cli.benchmark_library.as_deref().map(kernels::load_full_candidate).transpose()?;
        return benchmark::run(benchmark::Args {
            device: cli.device, profile, seconds: cli.seconds,
            warmup_seconds: cli.benchmark_warmup_seconds, depth: cli.depth as usize,
            max_temp: cli.max_temp, power_limit: cli.power_limit, candidate,
        });
    }
    if cli.tune_only {
        ensure!(kernel == Kernel::K780, "kernel tuning applies to kernel 780");
        return tune_only(cli.device, k, &tune_opts);
    }
    ensure!(!cli.pool.is_empty(), "--pool HOST:PORT is required (or use --self-test)");
    let pools = cli.pool.iter().map(|p| pool::Endpoint::parse(p.trim())).collect::<Result<Vec<_>>>()?;
    ensure!(cli.pool_timeout >= 30, "--pool-timeout must be at least 30 seconds");
    let Some(wallet) = cli.wallet else { bail!("--wallet is required") };
    ensure!((1.0..=1000.0).contains(&cli.priority_slowdown), "--priority-slowdown must be 1..1000 percent");
    ensure!(cli.hit_capacity >= 1 && (1..=1024).contains(&cli.queue_size) && (1..=16).contains(&cli.max_inflight), "invalid --hit-capacity, --queue-size or --max-inflight");
    let log_path = cli.log.unwrap_or_else(|| PathBuf::from(format!("logs/bpm-{}.jsonl", stamp())));
    let code = miner::run(miner::MineArgs {
        pools,
        pool_timeout: cli.pool_timeout,
        failback_minutes: cli.failback_minutes,
        wallet,
        worker: cli.worker,
        seconds: cli.seconds,
        profile,
        default_profile,
        hit_capacity: cli.hit_capacity,
        stop_after: cli.stop_after_shares,
        json: cli.json,
        depth: cli.depth as usize,
        queue_size: cli.queue_size,
        max_inflight: cli.max_inflight,
        priority: cli.priority,
        background: cli.background,
        priority_resume_delay: cli.priority_resume_delay,
        priority_util: cli.priority_util,
        priority_slowdown: cli.priority_slowdown,
        power_limit: cli.power_limit,
        max_temp: cli.max_temp,
        device: cli.device,
        log_path,
        nonce_start: None,
        reconnect_seconds: cli.reconnect_seconds,
        tune: tune_opts,
    })?;
    std::process::exit(code);
}

fn stamp() -> String {
    let [y, mo, d, h, mi, s] = platform::local_time(platform::now_unix());
    format!("{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}")
}
