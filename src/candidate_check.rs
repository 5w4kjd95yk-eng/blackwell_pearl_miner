//! Offline differential checks for external whole-round and production chunk interfaces.
use crate::engine::{Engine, Snapshot};
use crate::kernels::{self, Candidate};
use crate::protocol::{Kernel, MiningJob, Profile};
use anyhow::{ensure, Result};
use std::path::Path;

fn job(profile: Profile, seed: u32) -> Result<MiningJob> {
    let base = crate::test_job(profile)?;
    let mut header = base.header.clone();
    header.timestamp = header.timestamp.wrapping_add(seed);
    let mut pool = base.pool;
    pool.header = header.to_bytes().to_vec();
    MiningJob::new(pool, profile)
}

fn setup(job: &MiningJob, waves: usize, capacity: usize, candidate: Option<Candidate>, nonce: u64) -> Result<(Engine, crate::proof::ProofCache)> {
    let mut engine = Engine::with_chunks(job.profile, 2, capacity, waves)?;
    if let Some(c) = candidate {
        engine.use_candidate(c)?;
    }
    let (heap, root_b) = engine.set_job(job, nonce)?;
    let cache = crate::proof::ProofCache::new(job.profile, heap, job.key, root_b)?;
    Ok((engine, cache))
}

fn collect(engine: &mut Engine) -> Result<Snapshot> {
    engine.launch(0)?;
    while !engine.ready(0)? { std::thread::sleep(std::time::Duration::from_millis(2)); }
    engine.collect(0)
}

fn same(a: &Snapshot, b: &Snapshot) -> Result<()> {
    let mut ag = a.groups.clone();
    let mut bg = b.groups.clone();
    ag.sort_unstable();
    bg.sort_unstable();
    ensure!(a.overflow == 0 && b.overflow == 0, "unexpected overflow during hit equivalence check");
    ensure!(ag == bg && a.signal == b.signal && a.root_a == b.root_a && a.done == b.done, "candidate snapshot differs from baseline");
    Ok(())
}

pub fn run(device: i32, path: &Path, max_temp: u32, power_limit: Option<f64>) -> Result<()> {
    let dev = crate::cuda::Device::open(device)?;
    let info = dev.info()?;
    let guard = crate::nvml::Guard::start(&info.pci_bus_id, power_limit, max_temp)?;
    let telemetry = crate::nvml::Nvml::open(&info.pci_bus_id)?;
    let candidate = kernels::load_full_candidate(path)?;
    let kernel = Kernel::K780;
    let reference_kernel = None;
    let baseline = kernels::get()?.k780_variants[0];
    let mut proofs = 0;
    let mut lanes = std::collections::BTreeSet::new();
    let mut row_bands = std::collections::BTreeSet::new();
    let mut col_bands = std::collections::BTreeSet::new();
    for k in [8192, 16384, 32768, 65536] {
        let profile = Profile::new(kernel, k)?;
        for seed in [0, 17, 313] {
            // Differential checks are not performance measurements. Separate jobs thermally
            // so repeated proof reconstruction and overflow stress cannot mask correctness.
            let cooling = std::time::Instant::now();
            if telemetry.temperature_c()? > 70 {
                println!("{}", serde_json::json!({"event":"candidate_cooldown","k":k,"seed":seed}));
                while telemetry.temperature_c()? > 65 {
                    guard.check()?;
                    ensure!(cooling.elapsed().as_secs() < 120, "GPU did not cool within two minutes");
                    std::thread::sleep(std::time::Duration::from_secs(1));
                }
            }
            let job = job(profile, seed)?;
            let nonce = 7 + seed as u64 * 101;
            let (mut reference, _) = setup(&job, 0, 65536, reference_kernel, nonce)?;
            let expected = collect(&mut reference)?;
            ensure!(!expected.groups.is_empty(), "validation job has no hits");
            // Whole-round ABI must match the already prepared production operands.
            let (_, rc, ri) = reference.time_k780(baseline)?;
            let (_, cc, ci) = reference.time_k780(candidate.launch)?;
            let mut graph_ids = expected.groups.clone();
            graph_ids.sort_unstable();
            ensure!(rc as usize == graph_ids.len() && ri == graph_ids, "whole-round and chunked results differ");
            ensure!(rc == cc && ri == ci, "K={k} seed={seed}: whole-round candidate differs");
            for waves in [0, 1, 7, 16] {
                guard.check()?;
                let (mut engine, cache) = setup(&job, waves, 65536, Some(candidate), nonce)?;
                let got = collect(&mut engine)?;
                same(&expected, &got)?;
                for &group in got.groups.iter().take(if waves == 0 { usize::MAX } else { 1 }) {
                    crate::proof::verify(&job, &cache.proof(group, &got.signal, &got.root_a)?)?;
                    proofs += 1;
                    lanes.insert(group % 32);
                    let (rows, cols) = profile.indices(group);
                    row_bands.insert(rows[0] / 8192);
                    col_bands.insert(cols[0] / 8192);
                }
                // A second nonce exercises reused graphs and regenerated A-side factors.
                let next_reference = collect(&mut reference)?;
                let next_candidate = collect(&mut engine)?;
                same(&next_reference, &next_candidate)?;
                if waves == 0 {
                    for &group in &next_candidate.groups {
                        crate::proof::verify(&job, &cache.proof(group, &next_candidate.signal, &next_candidate.root_a)?)?;
                        proofs += 1;
                        lanes.insert(group % 32);
                        let (rows, cols) = profile.indices(group);
                        row_bands.insert(rows[0] / 8192);
                        col_bands.insert(cols[0] / 8192);
                    }
                }
                // Reset reference for the next chunk geometry.
                reference.set_job(&job, nonce)?;
                let reset = collect(&mut reference)?;
                same(&expected, &reset)?;
            }
            // Stop after an observed chunk boundary; remaining hits must be a baseline subset.
            let (mut stopped, _) = setup(&job, 1, 65536, Some(candidate), nonce)?;
            let start = stopped.progress();
            stopped.launch(0)?;
            while stopped.progress().wrapping_sub(start) < 2 && !stopped.ready(0)? {
                std::thread::yield_now();
            }
            stopped.stop(true);
            let partial = stopped.collect(0)?;
            ensure!(partial.done > 0.0 && partial.done < 1.0, "early stop did not interrupt the round");
            ensure!(partial.overflow == 0 && partial.groups.iter().all(|g| expected.groups.contains(g)), "stopped hits differ");
            stopped.stop(false);
            println!("{}", serde_json::json!({"event":"candidate_check", "k":k,"seed":seed,"hits":expected.groups.len(),"stop_fraction":partial.done}));
        }
        // Every group qualifies: overflow count must account for all sampled groups, with safe bounded writes.
        let mut easy = job(profile, 91)?;
        easy.bound = [255; 32];
        for kernel in [reference_kernel, Some(candidate)] {
            let (mut engine, _) = setup(&easy, 7, 1, kernel, 5)?;
            let got = collect(&mut engine)?;
            let expected_count = (profile.tiles() * 256) as u32;
            ensure!(got.groups.len() == 1 && got.overflow == expected_count - 1 && got.groups[0] < profile.groups(), "K={k}: invalid overflow accounting");
        }
    }
    // A saturated target independently checks every sampled group exactly once.
    let profile = Profile::new(Kernel::K780, 8192)?;
    let mut easy = job(profile, 91)?;
    easy.bound = [255; 32];
    let count = profile.tiles() * 256;
    let (mut engine, _) = setup(&easy, 16, count, Some(candidate), 5)?;
    let got = collect(&mut engine)?;
    ensure!(got.overflow == 0 && got.groups.len() == count, "exhaustive candidate group count differs");
    let mut ids = got.groups;
    ids.sort_unstable();
    ensure!(ids.into_iter().eq(0..count as u32), "exhaustive candidate group IDs differ from the sampling geometry");
    ensure!(lanes.len() == 32 && row_bands.len() == 4 && col_bands.len() == 4, "official proofs did not cover all lanes and spatial bands");
    guard.check()?;
    println!("{}", serde_json::json!({"event":"candidate_check_complete", "library":path,"verified_proofs":proofs,"verified_lanes":lanes.len(),"row_bands":row_bands.len(),"column_bands":col_bands.len()}));
    Ok(())
}
