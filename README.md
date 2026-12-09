# blackwell_pearl_miner (bpm)

PearlHash pool miner for NVIDIA Blackwell GPUs with compute capability 12.0 (sm_120).
The host program is written in Rust; the mining kernels are CUDA C++.

Every share is checked with the official Pearl verifier (`zk-pow`) before it is submitted.

## Quickstart (Kryptex pool)

```bash
git clone --recursive https://github.com/pushsoftnow/blackwell_pearl_miner.git
cd blackwell_pearl_miner
cargo build --release
./target/release/bpm --pool stratum+ssl://prl-eu.kryptex.network:8048 --wallet YOUR_KRYPTEX_ID --worker rig1
```

This connects with TLS (port 8048); plain TCP is `prl-eu.kryptex.network:7048`. Replace `YOUR_KRYPTEX_ID` with your Kryptex account ID (it starts with `krx`) and `rig1` with
any worker name. Add `--background` if the GPU is shared with other programs (games, LLM
servers): mining then pauses whenever another process computes on the GPU. Add `--tune` once to time
the kernel variants on your GPU (about 40 seconds, [Kernel tuning](#kernel-tuning)).

No Kryptex account yet? Sign up here: **[kryptex.com](https://www.kryptex.com/?ref=973ba14d)**

> **Disclaimer:** This is a referral link. Using it is optional and has no impact on your
> mining: hashrate, shares and the miner itself are exactly the same with or without it, and
> your payouts are not reduced — Kryptex pays the referral bonus out of its own share.
> blackwell_pearl_miner is completely free and open source — there is **no dev fee**; 100 % of
> your hashrate goes to the pool and wallet you configure.

## Quickstart: FP8 hard fork impact test

Pearl plans a hard fork (PIP-3, certificate v4) that switches mining from INT7 to FP8
arithmetic. `--test-fp8` shows what that means for your GPU: it checks the FP8 kernel bit for bit
against a reference job, then runs today's algorithm and the FP8 algorithm in alternating rounds
and prints a side-by-side comparison (hashrate, efficiency, power, clock, temperature). It runs
offline, needs no pool or wallet and takes about 5 minutes. Stop the miner and other GPU
programs first.

The test is built into the normal miner binary: there is no separate build or download. When
it finishes, it prints the command to start mining with the same binary right away.

Linux:

```bash
git clone --recursive https://github.com/pushsoftnow/blackwell_pearl_miner.git
cd blackwell_pearl_miner
cargo build --release
./target/release/bpm --test-fp8
# then mine with the same binary:
./target/release/bpm --pool prl-eu.kryptex.network:7048 --wallet YOUR_KRYPTEX_ID --worker rig1
```

Windows (PowerShell, after installing the tools listed under [Windows](#windows)):

```powershell
git clone --recursive https://github.com/pushsoftnow/blackwell_pearl_miner.git
cd blackwell_pearl_miner
cargo build --release
.\target\release\bpm.exe --test-fp8
# then mine with the same binary:
.\target\release\bpm.exe --pool prl-eu.kryptex.network:7048 --wallet YOUR_KRYPTEX_ID --worker rig1
```

If you already have a checkout, update it with `git pull` and `git submodule update --init --recursive`
and rebuild. `--test-fp8-seconds N` changes the total test time (default 300). The result
depends on the power limit, so run it at the limit you mine with.

Example (RTX PRO 4500 Blackwell, 150 W):

```
 RESULT  NVIDIA RTX PRO 4500 Blackwell  @ 150 W power limit
------------------------------------------------------------------------------------------
                         TODAY (INT7, v3)    AFTER FORK (FP8, v4)          CHANGE
 Hashrate                      176.5 TH/s              146.1 TH/s         -17.2 %
 Efficiency                    1.177 TH/J              0.974 TH/J         -17.2 %
 Power draw                       150.0 W                 150.0 W
 SM clock                        2196 MHz                1803 MHz         -17.9 %
 GPU temperature                    75 °C                   74 °C
```

The results are **preliminary**: PIP-3 is not final and has no mainnet fork height yet, and
the FP8 kernel is experimental (verified against the reference, but not yet mined end to end;
no pool accepts FP8 shares yet). Please share your results (GPU, power limit, output) in a
GitHub issue.

### Short FP8 optimization experiments

FP8 now uses the SM120 block-scaled MMA instruction with scales exactly equal to one.
The E4M3 operands, FP32 accumulation order and lottery epilogue are preserved. The old
instruction remains available at build time with `F780_MX=0` for differential checks.
This changes the experimental FP8 path; normal INT7 pool mining uses its existing kernels.

[`tools/fp8-experiments.py`](tools/fp8-experiments.py) builds isolated candidates, checks
all embedded reference tickets and compares full digests and hit sets on additional jobs.
It also checks persistent grids, multiple K values, different keys and hit-buffer overflow.
Python 3 (standard library), nvcc and an SM120 GPU are required. Linux/WSL is supported.

```bash
python3 tools/fp8-experiments.py build --name baseline --define MX=0
python3 tools/fp8-experiments.py build --name optimized --define MX=1
python3 tools/fp8-experiments.py verify --candidate target/fp8-experiments/optimized.so --output target/fp8-experiments/optimized.verify.json
python3 tools/fp8-experiments.py bench --candidate target/fp8-experiments/optimized.so --verified target/fp8-experiments/optimized.verify.json --seconds 24 --output target/fp8-experiments/optimized.bench.json
```

Each benchmark includes a short GPU warm-up and interleaves baseline/candidate windows.
The default is 20 seconds; `--seconds` accepts 5–27, reserving time within a 30-second
session for draining and telemetry. Compilation, correctness checks and input preparation
are separate. Benchmarks use deterministic non-repeating finite E4M3 inputs at
1600×10496×16384, and report wall-clock TMAC/s, CUDA event timings, telemetry and build hashes.
They exclude operand preparation, proofs and pool traffic. Temperature protection defaults
to 85 °C. Verification JSON must match both benchmarked library binaries.

Candidate build knobs are `MX`, `BN` (128 or 256), `NS` (pipeline stages), `DB` (register
double buffering) and `SWZ` (row-block grouping; 0 means row-major traversal). Keep `MX=0`
explicit when comparing another idea with the old arithmetic path. `--grid-mult 2` on
`bench` tests two persistent blocks per SM. Every build saves its compiler resource report;
benchmark metadata also records the device's L2 size and CUDA occupancy estimate.

## Requirements

* Linux x86_64, or Windows 10/11 x86_64 ([Windows](#windows), new and not yet tested on real hardware)
* NVIDIA GPU with compute capability 12.0 and at least 2 GiB of free memory
* NVIDIA driver with CUDA 12.8 support or newer (provides `libcuda.so.1`/`nvcuda.dll` and NVML)
* CUDA Toolkit 12.8 or newer with `nvcc` (build only), and a host compiler supported by it
* Rust stable toolchain (`cargo`)

Tested on Ubuntu 24.04 with an RTX PRO 4500 Blackwell, driver 620.70, CUDA 13.4 and Rust 1.98.
Other compute capability 12.0 GPUs are expected to work but have not been tested.

## Build

```bash
git clone --recursive https://github.com/pushsoftnow/blackwell_pearl_miner.git
cd blackwell_pearl_miner
cargo build --release
```

If the repository was cloned without `--recursive`, run `git submodule update --init --recursive`.
The CUDA Toolkit is taken from `$CUDA_HOME` (or `$CUDA_PATH`, default `/usr/local/cuda`);
`$NVCC` overrides the compiler. The kernels are compiled into a library that is embedded in the
binary, so `target/release/bpm` (Windows: `bpm.exe`) is the only file needed at run time.

### Windows

Windows support is new: it builds and runs the same code as on Linux, but has not been
tested on real Windows hardware yet. Reports (working or not) are very welcome as a GitHub issue.

Install, in this order:

1. NVIDIA driver (recent Game Ready/Studio driver)
2. [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
   with "Desktop development with C++" (needed by Rust and by nvcc; use a version your CUDA
   Toolkit supports)
3. [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 12.8 or newer (sets `CUDA_PATH`)
4. [Rust](https://rustup.rs) (default MSVC toolchain) and [Git](https://git-scm.com/download/win)

Then, in a new PowerShell window:

```powershell
git clone --recursive https://github.com/pushsoftnow/blackwell_pearl_miner.git
cd blackwell_pearl_miner
cargo build --release
.\target\release\bpm.exe --self-test
.\target\release\bpm.exe --pool prl-eu.kryptex.network:7048 --wallet YOUR_KRYPTEX_ID --worker rig1
```

Differences to Linux:

* The kernel library is a DLL embedded in `bpm.exe`; at start it is written to `%TEMP%\bpm`.
  The tuning result is stored in `%LOCALAPPDATA%\bpm\tune.json`.
* `--background` pauses only on NVML's per-process GPU utilisation (no CPU-time signal);
  whether the driver reports it under Windows is not verified yet. `--priority PATH` is Linux-only.
* `--power-limit` only checks the limit. Set limits and clocks yourself (as administrator
  with `nvidia-smi -pl`, or with a tool such as MSI Afterburner).
* The tuning wizard (`tools/tune-wizard.py`) is Linux-only for now; `--tune` works.
* Alternatively, the Linux build runs in WSL2 with the Windows NVIDIA driver.

## Usage

```bash
./target/release/bpm --self-test
./target/release/bpm --pool HOST:PORT --wallet ADDRESS_OR_ACCOUNT --worker NAME
```

`--self-test` mines a fixed job offline, verifies the resulting proofs for every kernel profile
and checks that every kernel 780 variant reports exactly the default variant's hits, and that
rounds split into chunks (see below) report the same hits as rounds in one launch.

| Option | Meaning |
|---|---|
| `--pool URL` | Pearl Stratum endpoint: `HOST:PORT`, `stratum+tcp://HOST:PORT` or `stratum+ssl://HOST:PORT` (TLS). Repeat for failover pools |
| `--wallet`, `--worker` | Credentials sent to the pool |
| `--seconds N` | Stop after N seconds (default: unlimited) |
| `--device N` | CUDA device ordinal (default 0) |
| `--variant 780\|448`, `--k K` | Kernel profile (default: kernel 780 with K = 65536) |
| `--power-limit W` | Stop unless the GPU power limit equals W (not checked by default) |
| `--max-temp C` | Stop at this GPU temperature (default 85 °C) |
| `--log PATH` | JSONL event log (default `logs/bpm-<time>.jsonl`) |
| `--json` | Print events as JSON lines |
| `--priority PATH` | Yield the GPU to a program, see below |
| `--background` | Yield the GPU to every other program that computes on it |
| `--tune`, `--no-tune` | Time the kernel variants and keep the fastest / ignore a stored tuning result, see below |
| `--kernel-variant NAME` | Use this kernel variant without tuning |
| `--tune-only` | Run the kernel tuning (or show its stored result) and exit |

`--help` lists all options. Stop the miner with Ctrl+C; it stops the rounds in flight (kernel 780:
after the running chunk) and waits for outstanding pool acknowledgements. A second Ctrl+C exits immediately.

### Pool connection and unattended operation

* **TLS:** `stratum+ssl://` encrypts the connection and checks the pool's certificate against the
  Mozilla root store (built in, no OpenSSL needed). Without TLS, anyone on the network path could
  read or change the traffic, for example swap the wallet in the login.
* **Failover:** give `--pool` several times (or comma-separated). The first pool is the primary. If a
  connection fails, the miner moves on to the next pool and returns to the primary after
  `--failback-minutes` (default 10, `0` = stay). Wallet and worker are the same for all pools, and
  every pool must support gzip proofs if the first one does (Kryptex does).
* **Dead connections:** TCP keepalive detects a silently dropped connection within about a minute (Windows: about two).
  In addition the miner reconnects when the pool sends nothing for `--pool-timeout` seconds
  (default 300; Pearl pools send a new job about every 50 s). Every resolved address of a pool
  (IPv4 and IPv6) is tried in turn. `client.reconnect` from the pool is honoured for the same pool;
  redirects to other hosts are ignored.
* **Restart after errors:** the miner exits on fatal errors (driver or CUDA error, a share that fails
  the built-in verifier, too high temperature). For 24/7 operation run it under a supervisor.

  Linux (systemd), `/etc/systemd/system/bpm.service`:

  ```ini
  [Unit]
  Description=bpm PearlHash miner
  After=network-online.target
  Wants=network-online.target

  [Service]
  User=YOUR_USER
  WorkingDirectory=/home/YOUR_USER/blackwell_pearl_miner
  ExecStart=/home/YOUR_USER/blackwell_pearl_miner/target/release/bpm --pool stratum+ssl://prl-eu.kryptex.network:8048 --pool prl-eu.kryptex.network:7048 --wallet YOUR_KRYPTEX_ID --worker rig1
  Restart=always
  RestartSec=30

  [Install]
  WantedBy=multi-user.target
  ```

  Then `sudo systemctl daemon-reload && sudo systemctl enable --now bpm` and `journalctl -u bpm -f`.

  Windows, `mine.cmd` next to the binary:

  ```bat
  @echo off
  :loop
  bpm.exe --pool stratum+ssl://prl-eu.kryptex.network:8048 --pool prl-eu.kryptex.network:7048 --wallet YOUR_KRYPTEX_ID --worker rig1
  timeout /t 30
  goto loop
  ```

### Kernel profiles

* **Kernel 780** (default) works on packed rank-128 noise factors and needs about 0.5 GiB of GPU
  memory. It uses K = 65536. Long-K proofs are only accepted by pools that negotiate gzip-compressed proofs.
  A round runs as about 20 consecutive launches (chunks) of 16 waves of CTAs, one per SM. Before
  each chunk a one-thread kernel reads a stop flag from mapped host memory; when it is set, the
  remaining chunks return at once. The miner sets it when a new block makes the round stale, a
  priority program needs the GPU, or on shutdown, so a round ends within one chunk (about 20 ms)
  instead of up to 0.4 s. Hits of the chunks that ran stay valid. The chunks cost about 0.05 %
  throughput; `BPM_CHUNK_WAVES=N` sets the chunk size (0: one launch per round).
  Each round, the K columns inside every 128-column block are reordered to avoid shared-memory bank conflicts
  in the operand rebuild (bit-identical results, about +1 % at a fixed power limit).
* **Kernel 448** works on dense prepared operands with K = 4096 and needs about 0.8 GiB. If the
  pool does not negotiate gzip proofs, the miner switches to this profile automatically.

### Kernel tuning

Kernel 780 is compiled in several variants, listed in [`kernels/variants.txt`](kernels/variants.txt):
different placements of the operand loads and stores in the inner loop and different ptxas
optimisation levels. Which one is fastest depends on the GPU, the CUDA toolkit that built the
miner and the power limit. By default the miner uses the first variant (`u6`, measured best on
an RTX PRO 4500 Blackwell). Started with `--tune`, it checks every variant against the default
(identical hits on a fixed job), times them on your GPU for about 40 seconds, interleaved in
random order, and mines with the fastest. Another variant replaces the default only if it is
faster by more than twice its measuring error and by at least 0.05 %.

Kernel 780 includes a `look3` variant that keeps one fewer pair-index value live in the
inner loop. Use `--tune` to compare it with the other variants on your GPU, or select it
with `--kernel-variant look3`. The original `u6` variant remains available.

The result is stored in `~/.cache/bpm/tune.json` (Windows: `%LOCALAPPDATA%\bpm\tune.json`) per
GPU model, driver, build, K and power limit and reused on later starts without `--tune` as
long as these stay the same; otherwise the default is used again. `--tune` measures again, `--no-tune` ignores a stored result,
`--kernel-variant NAME` picks a variant and `--tune-only` only runs the tuning (or shows the
stored result) and exits. With `--priority` or `--background` the tuning is skipped while
another process computes on the GPU. `--self-test` checks all variants as well.

#### Tuning wizard (optional)

[`tools/tune-wizard.py`](tools/tune-wizard.py) searches for new variants on your GPU (Linux,
Python 3, standard library only):

```bash
python3 tools/tune-wizard.py
```

It asks for the GPU, the search size (quick about 4 minutes, normal about 8, thorough about 30),
the measuring method (kernel time at your power limit, or SM cycles with Nsight Compute `ncu`),
the power limit for the search, and whether other processes on the GPU may be paused (SIGSTOP,
continued with SIGCONT at the end). It first measures the baselines (all listed variants and
ptxas `-O0` to `-O3` plus nvcc's default), then compiles and measures new placements around the
best ones, checks every candidate for identical results and finally confirms the five best in
a 60-second run. A progress bar shows the state. Root is only needed to change the power limit,
to pause other users' processes or for `ncu` without profiling permission; run it with `sudo`
in that case (builds and the miner then run as your user).

At the end the wizard writes a report to `tuning/results/`, offers to add a faster variant to
your `kernels/variants.txt` and rebuild, and prints a prefilled GitHub issue link. **Please
submit your result**, also when nothing faster was found: results for other GPUs, CUDA versions
and power limits go into the variant list, so every user's miner can pick them in its own tuning.
The report contains only GPU model, driver, CUDA version, power limit and the measured variants.

### Sharing the GPU (`--priority`)

`--priority PATH` (repeatable) names a script or binary that has precedence on the GPU, for
example an inference server that keeps its model in GPU memory. While a process running that
file, or started by it, computes on the GPU, the miner pauses; it resumes after
`--priority-resume-delay` seconds without GPU activity (default 10).

GPU activity is detected when the miner's own rounds (kernel 780: the chunks of a round) slow down by more than
`--priority-slowdown` percent (default 20) while a priority process is using CPU time, or when
NVML reports at least `--priority-util` percent SM utilisation (default 5) for a priority
process. CPU load alone never pauses mining. No special privileges are required; processes of
other users are matched by their command line.

On detection the miner stops its rounds in flight after the running chunk, so the GPU is free
about 0.1 s after the priority program starts computing (measured with an LLM server on an
RTX PRO 4500 Blackwell; it was about 0.35 s when the rounds ran to the end).

`--background` applies the same rules to every other process with a GPU context, without
naming it: the miner runs only while nobody else computes on the GPU. Processes that merely
hold GPU memory (an idle inference server, a desktop) do not pause mining. The three
`--priority-*` options tune this mode as well.

### Offline throughput benchmark

Measure complete GPU rounds, including preparation and readback, without a pool:

```bash
./target/release/bpm --benchmark --seconds 600 --benchmark-warmup-seconds 120 --k 65536
./target/release/bpm --benchmark --seconds 600 --kernel-variant look3
```

The warm-up is excluded from the final JSON `TMAC_wall_s` result. The benchmark uses a
fixed job with a zero hit bound, so it measures the GPU engine without CPU proof or network
work. Temperature protection remains active; Ctrl+C stops and drains the rounds in flight.
It ignores the tuning cache: select a built-in variant explicitly for comparisons.

## Tests

```bash
cargo test --release
./target/release/bpm --self-test
```

## License

ISC, see [LICENSE](LICENSE). Third-party components and their licenses are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This software is provided as is, without warranty. Mining puts sustained load on the GPU;
monitor temperature and power.
