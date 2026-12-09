#!/usr/bin/env python3
"""Build, verify and compare offline FP8 kernels; each benchmark is <=30 seconds.

Uses only Python's standard library, nvcc, and the CUDA driver. No pool required.
Run `python3 tools/fp8-experiments.py --help` for commands.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'target/fp8-experiments'
P, I, U = C.c_void_p, C.c_int, C.c_uint


def build(args):
    OUT.mkdir(parents=True, exist_ok=True)
    cuda = Path(os.environ.get('CUDA_HOME', os.environ.get('CUDA_PATH', '/usr/local/cuda')))
    dest = OUT / (args.name + '.so')
    cmd = [os.environ.get('NVCC', str(cuda / 'bin/nvcc')), '-shared', '-Xcompiler=-fPIC',
           '-O3', '-std=c++20', '-gencode=arch=compute_120a,code=sm_120a',
           '--ptxas-options=-O3,-v', str(ROOT / 'kernels/f780.cu'), '-o', str(dest)]
    for define in args.define:
        key, value = define.split('=', 1)
        if key not in ('NS', 'DB', 'SWZ', 'BN', 'MX') or not value.lstrip('-').isdigit():
            raise ValueError('expected NS/DB/SWZ/BN/MX=integer')
        cmd.append('-DF780_' + define)
    result = subprocess.run(cmd, text=True, capture_output=True)
    print(result.stdout + result.stderr)
    result.check_returncode()
    meta = dict(command=cmd, source_sha256=hashlib.sha256((ROOT / 'kernels/f780.cu').read_bytes()).hexdigest(),
                compiler_output=result.stdout + result.stderr)
    dest.with_suffix('.build.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(dest)


class GPU:
    def __init__(self, device):
        self.lib = C.CDLL('libcuda.so.1')
        self.allocations = []
        signatures = {
            'cuInit': [U], 'cuDeviceGet': [C.POINTER(I), I],
            'cuDevicePrimaryCtxRetain': [C.POINTER(P), I], 'cuCtxSetCurrent': [P],
            'cuDeviceGetAttribute': [C.POINTER(I), I, I],
            'cuDeviceGetName': [P, I, I], 'cuDriverGetVersion': [C.POINTER(I)],
            'cuMemAlloc_v2': [C.POINTER(C.c_uint64), C.c_size_t],
            'cuMemFree_v2': [C.c_uint64],
            'cuMemcpyHtoD_v2': [C.c_uint64, P, C.c_size_t],
            'cuMemcpyDtoH_v2': [P, C.c_uint64, C.c_size_t],
            'cuMemsetD8_v2': [C.c_uint64, C.c_ubyte, C.c_size_t],
            'cuStreamCreate': [C.POINTER(P), U], 'cuStreamSynchronize': [P],
            'cuEventCreate': [C.POINTER(P), U], 'cuEventRecord': [P, P],
            'cuEventSynchronize': [P], 'cuEventElapsedTime': [C.POINTER(C.c_float), P, P],
            'cuEventDestroy_v2': [P], 'cuStreamDestroy_v2': [P],
        }
        for name, types in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = types, I
        self.call('cuInit', 0)
        dev = I()
        self.call('cuDeviceGet', C.byref(dev), device)
        self.device = dev.value
        ctx = P()
        self.call('cuDevicePrimaryCtxRetain', C.byref(ctx), self.device)
        self.call('cuCtxSetCurrent', ctx)
        self.stream, self.start, self.end = P(), P(), P()
        self.call('cuStreamCreate', C.byref(self.stream), 0)
        self.call('cuEventCreate', C.byref(self.start), 0)
        self.call('cuEventCreate', C.byref(self.end), 0)

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f'{name}: CUDA driver error {rc}')

    def attr(self, field):
        value = I()
        self.call('cuDeviceGetAttribute', C.byref(value), field, self.device)
        return value.value

    def info(self):
        name, driver = C.create_string_buffer(256), I()
        self.call('cuDeviceGetName', name, len(name), self.device)
        self.call('cuDriverGetVersion', C.byref(driver))
        return dict(name=name.value.decode(), sms=self.attr(16), l2_bytes=self.attr(38), driver=driver.value)

    def alloc(self, size, data=None):
        ptr = C.c_uint64()
        self.call('cuMemAlloc_v2', C.byref(ptr), size)
        self.allocations.append(ptr.value)
        if data is not None:
            self.call('cuMemcpyHtoD_v2', ptr.value, data, size)
        return ptr.value

    def download(self, ptr, size):
        data = C.create_string_buffer(size)
        self.call('cuMemcpyDtoH_v2', data, ptr, size)
        return data.raw

    def sync(self):
        self.call('cuStreamSynchronize', self.stream)

    def clear(self):
        self.sync()
        for ptr in self.allocations:
            self.call('cuMemFree_v2', ptr)
        self.allocations.clear()

    def close(self):
        self.clear()
        for event in (self.start, self.end):
            self.call('cuEventDestroy_v2', event)
        self.call('cuStreamDestroy_v2', self.stream)


class Kernel:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.lib = C.CDLL(str(self.path), mode=C.RTLD_LOCAL)
        self.launch = self.lib.pm_f780_launch
        self.launch.argtypes = [P, P, I, I, I, P, P, P, P, I, P, I, P, P]
        self.launch.restype = I
        self.pack = self.lib.pm_f780_pack
        self.pack.argtypes, self.pack.restype = [P, P, I, I, I, P], I
        self.lib.pm_f780_config.argtypes = [I]
        self.config = [self.lib.pm_f780_config(i) for i in range(6)]

    def describe(self):
        meta = self.path.with_suffix('.build.json')
        return dict(path=str(self.path), config=self.config,
                    registers_per_thread=self.lib.pm_f780_config(6),
                    max_active_blocks_per_sm=self.lib.pm_f780_config(7),
                    build=json.loads(meta.read_text()) if meta.exists() else None)


def check(rc):
    if rc:
        raise RuntimeError(f'CUDA runtime error {rc}')


class Job:
    def __init__(self, gpu, kernel, a, b, key, m, n, k, bound=0, cap=4096, digests=False, grid=0):
        self.gpu, self.kernel = gpu, kernel
        self.m, self.n, self.k, self.cap, self.grid = m, n, k, cap, grid
        self.tiles = (m // 16) * (n // 32)
        self.bound = bound
        self.a, self.b = gpu.alloc(len(a)), gpu.alloc(len(b))
        for data, dst, rows, is_b in ((a, self.a, m, 0), (b, self.b, n, 1)):
            raw = gpu.alloc(len(data), data)
            check(kernel.pack(raw, dst, rows, k, is_b, gpu.stream))
        self.key = gpu.alloc(32, key)
        self.target = gpu.alloc(32, bound.to_bytes(32, 'little'))
        self.result = gpu.alloc(4 + 4 * cap + 16)
        self.digests = gpu.alloc(self.tiles * 32) if digests else 0
        gpu.sync()

    def run(self):
        gpu = self.gpu
        t0 = time.perf_counter()
        gpu.call('cuMemsetD8_v2', self.result, 0xA5, 4 + 4 * self.cap + 16)
        gpu.call('cuMemsetD8_v2', self.result, 0, 4)
        gpu.call('cuEventRecord', gpu.start, gpu.stream)
        check(self.kernel.launch(self.a, self.b, self.m, self.n, self.k, self.key, self.target,
                                 self.result, self.result + 4, self.cap, self.digests,
                                 self.grid, gpu.stream, None))
        gpu.call('cuEventRecord', gpu.end, gpu.stream)
        gpu.call('cuEventSynchronize', gpu.end)
        wall = time.perf_counter() - t0
        elapsed = C.c_float()
        gpu.call('cuEventElapsedTime', C.byref(elapsed), gpu.start, gpu.end)
        return wall, elapsed.value / 1000

    def verify(self, expected=None):
        self.run()
        gpu = self.gpu
        digest = gpu.download(self.digests, self.tiles * 32)
        if expected is not None and digest != expected:
            bad = sum(digest[t:t+32] != expected[t:t+32] for t in range(0, len(digest), 32))
            raise AssertionError(f'{self.kernel.path.name}: {bad}/{self.tiles} digests differ')
        expected_hits = set()
        for tile in range(self.tiles):
            if int.from_bytes(digest[tile*32:(tile+1)*32], 'little') <= self.bound:
                row, col = divmod(tile, self.n // 32)
                expected_hits.add((row << 16) | col)
        result = gpu.download(self.result, 4 + 4 * self.cap + 16)
        count = int.from_bytes(result[:4], 'little')
        if count != len(expected_hits):
            raise AssertionError(f'hit count {count}, expected {len(expected_hits)}')
        hits = [int.from_bytes(result[4+4*i:8+4*i], 'little') for i in range(min(count, self.cap))]
        if len(set(hits)) != len(hits) or not set(hits) <= expected_hits:
            raise AssertionError('duplicate or invalid hit identity')
        if count <= self.cap:
            if set(hits) != expected_hits:
                raise AssertionError('missing hit identities')
        if result[-16:] != bytes([0xA5]) * 16:
            raise AssertionError('hit buffer overrun')
        return digest


def operands(m, n, k, seed=20261208):
    rng = random.Random(seed)
    # Signed finite E4M3 codes with varied exponents; no NaNs or infinities.
    table = bytes((v & 0x80) | ((v & 0x7f) % 0x7f) for v in range(256))
    return rng.randbytes(m*k).translate(table), rng.randbytes(n*k).translate(table)


def verify(gpu, base, candidate):
    ref = ROOT / 'testdata/fp8'
    a, b, key, expected = [(ref / name).read_bytes() for name in ('a.bin', 'b.bin', 'jkey.bin', 'tickets.bin')]
    for kernel in (base, candidate):
        Job(gpu, kernel, a, b, key, 160, 256, 1024, bound=(1 << 251)-1,
            digests=True).verify(expected)
        gpu.clear()
    cases = []
    for k in (1024, 8192, 16384):
        a, b = operands(320, 512, k, seed=k)
        key = random.Random(k).randbytes(32)
        for bound, cap in ((0, 4096), ((1 << 251)-1, 4096),
                           ((1 << 256)-1, 3), ((1 << 256)-1, 0)):
            expected = Job(gpu, base, a, b, key, 320, 512, k, bound=bound, cap=cap, digests=True).verify()
            gpu.clear()
            # Small persistent grids exercise multiple tiles and barrier parity reuse;
            # full-size grids also check the two-block-per-SM experiment.
            for grid in (1, gpu.attr(16), 2 * gpu.attr(16)):
                Job(gpu, candidate, a, b, key, 320, 512, k, bound=bound, cap=cap,
                    digests=True, grid=grid).verify(expected)
                gpu.clear()
            cases.append(dict(k=k, bound=str(bound), capacity=cap, grids=[1, gpu.attr(16), 2 * gpu.attr(16)]))
    return dict(reference_tickets=80, differential_tickets_per_case=320, cases=cases)


def telemetry(stop, rows, phase, device, max_temp):
    while not stop.is_set():
        try:
            result = subprocess.run(['nvidia-smi', f'--id={device}',
                '--query-gpu=power.draw,clocks.sm,temperature.gpu', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=2)
            vals = []
            for value in result.stdout.strip().split(','):
                try:
                    vals.append(float(value.strip()))
                except ValueError:
                    vals.append(None)
            if len(vals) == 3:
                rows.append(dict(phase=phase[0], power_w=vals[0], clock_mhz=vals[1], temp_c=vals[2]))
                if vals[2] is not None and vals[2] >= max_temp:
                    stop.set()
        except (OSError, subprocess.TimeoutExpired):
            pass
        stop.wait(0.5)


def benchmark(gpu, base, candidate, args):
    # Preparation is deliberately outside the benchmark deadline.
    m, n, k = 1600, 10496, 16384
    a, b = operands(m, n, k)
    input_hash = hashlib.sha256(a + b).hexdigest()
    key = (ROOT / 'testdata/fp8/jkey.bin').read_bytes()
    jobs = [Job(gpu, kernel, a, b, key, m, n, k,
                grid=gpu.attr(16) * mult) for kernel, mult in ((base, 1), (candidate, args.grid_mult))]
    del a, b
    samples, tele, phase = [], [], ['warmup']
    stop = threading.Event()
    sampler = threading.Thread(target=telemetry, args=(stop, tele, phase, args.device, args.max_temp), daemon=True)
    sampler.start()
    t0 = time.perf_counter()
    # Reserve time for draining and telemetry shutdown; batches are one launch each.
    deadline = t0 + args.seconds - 1.0
    try:
        warm_end = t0 + min(2.0, args.seconds / 5)
        while time.perf_counter() < warm_end:
            for job in jobs:
                if stop.is_set():
                    raise RuntimeError('temperature limit reached')
                job.run()
        segment = (deadline - time.perf_counter()) / 8
        for index, which in enumerate((0, 1, 1, 0, 0, 1, 1, 0)):
            phase[0] = ('baseline', 'candidate')[which]
            end = min(deadline, warm_end + (index + 1) * segment)
            kernel_time, launches = 0.0, 0
            interval_start = time.perf_counter()
            while time.perf_counter() < end - 0.15:
                if stop.is_set():
                    raise RuntimeError('temperature limit reached')
                _, kt = jobs[which].run()
                kernel_time += kt
                launches += 1
            wall = time.perf_counter() - interval_start
            if launches:
                macs = m*n*k*launches
                samples.append(dict(which=phase[0], launches=launches, wall_s=wall,
                                    kernel_s=kernel_time, tmac_s=macs/wall/1e12,
                                    kernel_tmac_s=macs/kernel_time/1e12))
    finally:
        stop.set()
        sampler.join(timeout=2.1)
    elapsed = time.perf_counter() - t0
    rates = {name: [s['tmac_s'] for s in samples if s['which'] == name] for name in ('baseline', 'candidate')}
    medians = {name: statistics.median(values) for name, values in rates.items()}
    ratios = [c / b for c, b in zip(rates['candidate'], rates['baseline'])]
    return dict(elapsed_s=elapsed, requested_seconds=args.seconds, shape=[m, n, k],
                candidate_grid_mult=args.grid_mult, operands='deterministic non-repeating finite E4M3',
                input_sha256=input_hash,
                median_tmac_s=medians, speedup_pct=100*(medians['candidate']/medians['baseline']-1),
                paired_speedup_pct=[100*(r-1) for r in ratios], samples=samples, telemetry=tele)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    compile_parser = sub.add_parser('build', help='compile an isolated candidate shared library')
    compile_parser.add_argument('--name', required=True)
    compile_parser.add_argument('--define', action='append', default=[])
    for command in ('verify', 'bench'):
        p = sub.add_parser(command)
        p.add_argument('--baseline', type=Path, default=OUT / 'baseline.so')
        p.add_argument('--candidate', type=Path, required=True)
        p.add_argument('--device', type=int, default=0)
        p.add_argument('--output', type=Path)
        if command == 'bench':
            p.add_argument('--seconds', type=float, default=20)
            p.add_argument('--grid-mult', type=int, choices=(1, 2), default=1)
            p.add_argument('--max-temp', type=float, default=85)
            p.add_argument('--verified', type=Path, required=True, help='successful verification JSON for this exact candidate build')
    args = parser.parse_args()
    if args.command == 'build':
        build(args)
        return
    gpu = GPU(args.device)
    try:
        base, candidate = Kernel(args.baseline), Kernel(args.candidate)
        report = dict(device=gpu.info(), baseline=base.describe(), candidate=candidate.describe(),
                      harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      candidate_sha256=hashlib.sha256(candidate.path.read_bytes()).hexdigest(),
                      baseline_sha256=hashlib.sha256(base.path.read_bytes()).hexdigest())
        if args.command == 'verify':
            report['verification'] = verify(gpu, base, candidate)
        else:
            if not 5 <= args.seconds <= 27:
                parser.error('--seconds must be between 5 and 27 (reserves time within the 30-second cap)')
            verified = json.loads(args.verified.read_text())
            if verified.get('device') != report['device']:
                parser.error('verification does not match this device and driver')
            for field in ('candidate_sha256', 'baseline_sha256'):
                if verified.get(field) != report[field] or 'verification' not in verified:
                    parser.error('verification does not match these kernel binaries')
            report['benchmark'] = benchmark(gpu, base, candidate, args)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k: v for k, v in report.items() if k not in ('baseline', 'candidate')}, indent=2))
    finally:
        gpu.close()


if __name__ == '__main__':
    main()
