//! GPU engine: per-job preparation, one captured CUDA graph per ring slot, packed
//! result readback. One round:
//!   advance nonce -> Merkle root of A -> commitment -> noise(A) -> pack/prepare A
//!   -> zero hit count -> mining kernel -> copy nonce signal + root_A -> D2H.
//! Kernel 780 runs a round as consecutive chunks of whole SM waves. Before each chunk a one-thread
//! mark kernel copies the host stop request to the device; a stopped chunk returns at once, so
//! `stop(true)` ends the rounds in flight within one chunk. Hits of completed chunks stay valid.
use crate::cuda::{DevBuf, Event, Graph, HostBuf, MappedWords, Stream};
use crate::kernels::{K780Fn, Kernels};
use crate::protocol::{Kernel, MiningJob, Profile, M, N, RANK};
use anyhow::{ensure, Result};
use std::ffi::c_void;

/// Kernel inputs. Kernel 780 reads only packed rank-128 factors: A is the constant 64
/// signal except its last row's 64-byte nonce and B is constant, so one K-byte row of each
/// suffices (the kernels address row m-1 through a shifted base pointer).
enum Operands {
    Lean { a_row: DevBuf, b_row: DevBuf, ia: DevBuf, ib: DevBuf, packed_a: DevBuf, packed_b: DevBuf, packed_ia: DevBuf, packed_ib: DevBuf },
    Dense { a: DevBuf, b: DevBuf, an: DevBuf, bn: DevBuf, pairs_a: DevBuf, pairs_b: DevBuf },
}

struct Slot {
    graph: Option<Graph>,
    result: DevBuf,
    host: HostBuf,
    event: Event,
    pending: bool,
    sequence: u64,
}

pub struct Snapshot {
    pub sequence: u64,
    /// Share of the round's tiles that ran (1.0 unless stopped early).
    pub done: f64,
    pub groups: Vec<u32>,
    pub overflow: u32,
    pub signal: [u8; 64],
    pub root_a: [u8; 32],
}

pub struct Engine {
    pub profile: Profile,
    pub capacity: usize,
    support: &'static Kernels,
    candidate: Option<crate::kernels::Candidate>,
    stream: Stream,
    ops: Operands,
    key: DevBuf,
    target: DevBuf,
    root_a: DevBuf,
    root_b: DevBuf,
    key_a: DevBuf,
    key_b: DevBuf,
    nonce: DevBuf,
    tree: DevBuf,
    /// Host-mapped words: 0 = stop request, 1 = chunks started (progress).
    ctl: MappedWords,
    dstop: DevBuf,
    /// Tile ranges of the chunks of one round (kernel 780).
    chunks: Vec<(i32, i32)>,
    eal: DevBuf,
    ear: DevBuf,
    ebl: DevBuf,
    ebr: DevBuf,
    slots: Vec<Slot>,
    sequence: u64,
    cert: i32,
}

fn rc(code: i32, what: &str) -> Result<()> {
    crate::cuda::check_kernel(code, what)
}

impl Engine {
    pub fn new(profile: Profile, depth: usize, capacity: usize) -> Result<Self> {
        Self::with_chunks(profile, depth, capacity, chunk_waves())
    }

    /// `waves` whole SM waves per chunk (0: one chunk per round).
    pub fn with_chunks(profile: Profile, depth: usize, capacity: usize, waves: usize) -> Result<Self> {
        ensure!((2..=4).contains(&depth) && capacity >= 1, "ring depth 2..4 and positive hit capacity required");
        let k = profile.k;
        let tiles = profile.tiles() as i32;
        let per = if waves == 0 { tiles } else { (crate::cuda::current_sms()? as i32 * waves as i32).min(tiles) };
        let chunks = (0..tiles).step_by(per as usize).map(|t| (t, (t + per).min(tiles))).collect();
        let support = crate::kernels::get()?;
        let ops = match profile.kernel {
            Kernel::K780 => Operands::Lean {
                    a_row: DevBuf::filled(k, 64)?,
                    b_row: DevBuf::filled(k, 64)?,
                    ia: DevBuf::new(2 * k * 4)?,
                    ib: DevBuf::new(2 * k * 4)?,
                    packed_a: DevBuf::new(M * RANK)?,
                    packed_b: DevBuf::new(N * RANK)?,
                    packed_ia: DevBuf::new(k * 4)?,
                    packed_ib: DevBuf::new(k * 4)?,
                },
            Kernel::K448 => Operands::Dense {
                    a: DevBuf::filled(M * k, 64)?,
                    b: DevBuf::filled(N * k, 64)?,
                    an: DevBuf::new(M * k)?,
                    bn: DevBuf::new(N * k)?,
                    pairs_a: DevBuf::new(k * 2)?,
                    pairs_b: DevBuf::new(k * 2)?,
                },
        };
        // count, tiles, hit ids, then nonce signal (64) and root_A (32).
        let result_bytes = (capacity + 2) * 4 + 96;
        let slots = (0..depth)
            .map(|_| Ok(Slot { graph: None, result: DevBuf::new(result_bytes)?, host: HostBuf::new(result_bytes)?, event: Event::new()?, pending: false, sequence: 0 }))
            .collect::<Result<Vec<_>>>()?;
        Ok(Engine {
            profile,
            capacity,
            support,
            candidate: None,
            stream: Stream::new()?,
            ops,
            key: DevBuf::new(32)?,
            target: DevBuf::new(32)?,
            root_a: DevBuf::new(32)?,
            root_b: DevBuf::new(32)?,
            key_a: DevBuf::new(32)?,
            key_b: DevBuf::new(32)?,
            nonce: DevBuf::new(8)?,
            tree: DevBuf::new(crate::proof::ProofCache::heap_bytes(&profile))?,
            ctl: MappedWords::new(2)?,
            dstop: DevBuf::filled(4, 0)?,
            chunks,
            eal: DevBuf::new(M * RANK)?,
            ear: DevBuf::new(k * RANK)?,
            ebl: DevBuf::new(k * RANK)?,
            ebr: DevBuf::new(N * RANK)?,
            slots,
            sequence: 0,
            cert: 3,
        })
    }

    /// Select an external kernel before capturing a job. The library stays loaded process-wide.
    pub fn use_candidate(&mut self, candidate: crate::kernels::Candidate) -> Result<()> {
        ensure!(self.profile.kernel == Kernel::K780, "candidate requires kernel 780");
        ensure!(candidate.profile == self.profile.variant(), "candidate profile {} differs from requested {}", candidate.profile, self.profile.variant());
        ensure!(self.slots.iter().all(|s| s.graph.is_none() && !s.pending), "select candidate before set_job");
        self.candidate = Some(candidate);
        Ok(())
    }

    fn s(&self) -> *mut c_void {
        self.stream.raw()
    }

    /// Base address such that row m-1 of A lands on the stored row (lean) or the dense A.
    fn a_ptr(&self) -> *mut c_void {
        match &self.ops {
            Operands::Lean { a_row, .. } => (a_row.ptr - ((M - 1) * self.profile.k) as u64) as *mut c_void,
            Operands::Dense { a, .. } => a.p(),
        }
    }
    fn b_ptr(&self) -> *mut c_void {
        match &self.ops {
            Operands::Lean { b_row, .. } => (b_row.ptr - ((N - 1) * self.profile.k) as u64) as *mut c_void,
            Operands::Dense { b, .. } => b.p(),
        }
    }
    fn signal_ptr(&self) -> u64 {
        match &self.ops {
            Operands::Lean { a_row, .. } => a_row.ptr,
            Operands::Dense { a, .. } => a.ptr + ((M - 1) * self.profile.k) as u64,
        }
    }

    /// One round's A-side preparation (and B-side once per job when `with_b`).
    fn prepare(&self, with_b: bool) -> Result<()> {
        let (s, k, sp) = (self.s(), self.profile.k as i32, self.support);
        unsafe {
            rc((sp.advance_nonce)(self.a_ptr(), self.nonce.p(), k, s), "advance_nonce")?;
            rc((sp.merkle_root)(self.a_ptr(), self.key.p(), self.tree.p(), self.root_a.p(), k, s), "merkle_root(A)")?;
            if with_b {
                // Constant B: its root is the cached constant tree with a constant nonce leaf.
                rc((sp.merkle_root)(self.b_ptr(), self.key.p(), self.tree.p(), self.root_b.p(), k, s), "merkle_root(B)")?;
            }
            rc((sp.commit)(self.root_a.p(), self.root_b.p(), self.key.p(), self.key_a.p(), self.key_b.p(), self.cert, M as i32, N as i32, s), "commit")?;
            let which = if with_b { 3 } else { 1 };
            rc((sp.noise)(self.eal.p(), self.ear.p(), self.ebl.p(), self.ebr.p(), self.key_a.p(), self.key_b.p(), M as i32, N as i32, k, which, s), "noise")?;
            match &self.ops {
                Operands::Lean { ia, ib, packed_a, packed_b, packed_ia, packed_ib, .. } => {
                    rc((sp.build_indices)(self.ear.p(), ia.p(), packed_ia.p(), k, s), "build_indices(A)")?;
                    rc((sp.pack_basis)(self.eal.p(), packed_a.p(), s), "pack_basis(A)")?;
                    if with_b {
                        rc((sp.build_indices)(self.ebl.p(), ib.p(), packed_ib.p(), k, s), "build_indices(B)")?;
                        rc((sp.pack_basis)(self.ebr.p(), packed_b.p(), s), "pack_basis(B)")?;
                    }
                }
                Operands::Dense { a, b, an, bn, pairs_a, pairs_b } => {
                    rc((sp.prepare_packed)(a.p(), self.eal.p(), self.ear.p(), pairs_a.p(), an.p(), k, 0, s), "prepare(A)")?;
                    if with_b {
                        rc((sp.prepare_packed)(b.p(), self.ebr.p(), self.ebl.p(), pairs_b.p(), bn.p(), k, 1, s), "prepare(B)")?;
                    }
                }
            }
        }
        Ok(())
    }

    fn mine(&self, slot: &Slot) -> Result<()> {
        let (s, k) = (self.s(), self.profile.k as i32);
        let count = slot.result.p();
        let tiles = (slot.result.ptr + 4) as *mut c_void;
        let ids = (slot.result.ptr + 8) as *mut c_void;
        self.stream.memset(slot.result.ptr, 0, 8)?;
        let sp = self.support;
        unsafe {
            match &self.ops {
                Operands::Lean { packed_a, packed_b, packed_ia, packed_ib, .. } => {
                    let pairs = self.candidate.map(|c| c.pairs).unwrap_or_else(|| sp.k780_pairs());
                    let chunk = self.candidate.map(|c| c.chunk).unwrap_or_else(|| sp.k780_chunk());
                    rc(pairs(packed_ia.p(), packed_ib.p(), k, s), "kernel 780 pairs")?;
                    for &(t0, t1) in &self.chunks {
                        rc((sp.mark)(self.ctl.p(0), self.dstop.p(), tiles, self.ctl.p(1), t1 - t0, s), "chunk mark")?;
                        rc(
                            chunk(packed_a.p(), packed_b.p(), M as i32, N as i32, k, self.key_a.p(), self.target.p(), count, ids,
                                self.capacity as i32, self.dstop.p(), t0, t1, s),
                            "kernel 780",
                        )?;
                    }
                }
                Operands::Dense { an, bn, .. } => rc(
                    (sp.k448)(an.p(), bn.p(), self.key_a.p(), self.target.p(), count, ids, self.capacity as i32, s),
                    "kernel 448",
                )?,
            }
        }
        let meta = slot.result.ptr + (self.capacity as u64 + 2) * 4;
        self.stream.copy_d2d(meta, self.signal_ptr(), 64)?;
        self.stream.copy_d2d(meta + 64, self.root_a.ptr, 32)
    }

    /// Prepare a job: Merkle cache, B factors, one setup round (consumes nonce `start`),
    /// then capture one graph per slot. Returns the Merkle heap and root_B for proofs.
    pub fn set_job(&mut self, job: &MiningJob, start_nonce: u64) -> Result<(Vec<u8>, [u8; 32])> {
        ensure!(self.slots.iter().all(|s| !s.pending), "set_job with rounds in flight");
        ensure!(job.profile.kernel == self.profile.kernel && job.profile.k == self.profile.k, "job profile differs from engine");
        self.stream.sync()?;
        for s in &mut self.slots {
            s.graph = None;
        }
        self.cert = job.pool.cert_version as i32;
        self.key.upload(&job.key)?;
        self.target.upload(&job.bound)?;
        self.nonce.upload(&start_nonce.to_le_bytes())?;
        unsafe { rc((self.support.merkle_init)(self.key.p(), self.tree.p(), self.profile.k as i32, self.s()), "merkle_init")? };
        self.prepare(true)?;
        self.stream.sync()?;
        for i in 0..self.slots.len() {
            self.stream.begin_capture()?;
            let captured = self.prepare(false).and_then(|_| self.mine(&self.slots[i]));
            let graph = self.stream.end_capture();
            captured?;
            self.slots[i].graph = Some(graph?);
        }
        let mut heap = vec![0u8; self.tree.bytes];
        self.tree.download(&mut heap)?;
        let mut root_b = [0u8; 32];
        self.root_b.download(&mut root_b)?;
        Ok((heap, root_b))
    }

    /// Kernel tuning: one launch of kernel 780 variant `f` on the operands of the last round
    /// (nothing advances, so repeated calls see the same input). Requires no round in flight.
    /// Returns (kernel milliseconds, hit count, sorted hit ids).
    pub fn time_k780(&self, f: K780Fn) -> Result<(f32, u32, Vec<u32>)> {
        let Operands::Lean { packed_a, packed_b, packed_ia, packed_ib, .. } = &self.ops else {
            anyhow::bail!("kernel timing needs kernel 780");
        };
        ensure!(self.slots.iter().all(|s| !s.pending), "kernel timing with rounds in flight");
        let (s, k) = (self.s(), self.profile.k as i32);
        let slot = &self.slots[0];
        let (start, end) = (Event::timed()?, Event::timed()?);
        self.stream.memset(slot.result.ptr, 0, 8)?;
        start.record(&self.stream)?;
        unsafe {
            rc(
                f(packed_a.p(), packed_b.p(), packed_ia.p(), packed_ib.p(), M as i32, N as i32, k, self.key_a.p(), self.target.p(),
                    slot.result.p(), (slot.result.ptr + 8) as *mut c_void, self.capacity as i32, s),
                "kernel 780 (timing)",
            )?;
        }
        end.record(&self.stream)?;
        self.stream.copy_d2h(slot.host.ptr, slot.result.ptr, (self.capacity + 2) * 4)?;
        // Avoid a CPU busy wait on WSL drivers; CUDA events still measure only GPU work.
        while !end.done()? { std::thread::sleep(std::time::Duration::from_millis(1)); }
        self.stream.sync()?;
        let ms = end.since(&start)?;
        let raw = slot.host.slice();
        let count = u32::from_le_bytes(raw[..4].try_into().unwrap());
        let n = (count as usize).min(self.capacity);
        let mut ids: Vec<u32> = (0..n).map(|j| u32::from_le_bytes(raw[8 + 4 * j..12 + 4 * j].try_into().unwrap())).collect();
        ids.sort_unstable();
        Ok((ms, count, ids))
    }

    pub fn depth(&self) -> usize {
        self.slots.len()
    }

    /// Stop request for the rounds in flight (kernel 780): every chunk not yet started returns at once.
    /// Clear it only with no round in flight.
    pub fn stop(&self, on: bool) {
        self.ctl.set(0, on as u32);
    }
    pub fn stopped(&self) -> bool {
        self.ctl.get(0) != 0
    }
    /// Chunks started so far (monotonic; kernel 780).
    pub fn progress(&self) -> u32 {
        self.ctl.get(1)
    }
    /// Chunks per round (1 for kernel 448).
    pub fn chunks(&self) -> usize {
        match self.ops {
            Operands::Lean { .. } => self.chunks.len(),
            Operands::Dense { .. } => 1,
        }
    }
    /// True when round `i` has finished (non-blocking).
    pub fn ready(&self, i: usize) -> Result<bool> {
        let slot = &self.slots[i];
        ensure!(slot.pending, "GPU slot {i} empty");
        slot.event.done()
    }

    pub fn launch(&mut self, i: usize) -> Result<()> {
        let bytes = self.slots[i].result.bytes;
        let slot = &self.slots[i];
        ensure!(!slot.pending, "GPU slot {i} occupied");
        slot.graph.as_ref().expect("captured graph").launch(&self.stream)?;
        self.stream.copy_d2h(slot.host.ptr, slot.result.ptr, bytes)?;
        slot.event.record(&self.stream)?;
        let seq = self.sequence;
        self.sequence += 1;
        let slot = &mut self.slots[i];
        slot.pending = true;
        slot.sequence = seq;
        Ok(())
    }

    pub fn collect(&mut self, i: usize) -> Result<Snapshot> {
        let cap = self.capacity;
        let round_tiles = match self.ops {
            Operands::Lean { .. } => Some(self.profile.tiles() as f64),
            Operands::Dense { .. } => None,
        };
        let slot = &mut self.slots[i];
        ensure!(slot.pending, "GPU slot {i} empty");
        slot.event.sync()?;
        slot.pending = false;
        let raw = slot.host.slice();
        let count = u32::from_le_bytes(raw[..4].try_into().unwrap());
        let tiles = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let n = (count as usize).min(cap);
        let groups = (0..n).map(|j| u32::from_le_bytes(raw[8 + 4 * j..12 + 4 * j].try_into().unwrap())).collect();
        let meta = &raw[(cap + 2) * 4..];
        let done = round_tiles.map(|t| tiles as f64 / t).unwrap_or(1.0);
        Ok(Snapshot {
            sequence: slot.sequence,
            done,
            groups,
            overflow: count.saturating_sub(cap as u32),
            signal: meta[..64].try_into().unwrap(),
            root_a: meta[64..96].try_into().unwrap(),
        })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.stream.sync();
    }
}

/// Whole SM waves per chunk of kernel 780 (BPM_CHUNK_WAVES, default 16; 0 = one chunk per round).
fn chunk_waves() -> usize {
    std::env::var("BPM_CHUNK_WAVES").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
}
