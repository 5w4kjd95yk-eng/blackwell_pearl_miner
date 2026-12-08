//! Read-only NVML (libnvidia-ml.so.1 or nvml.dll, shipped with the driver): telemetry guard,
//! GPU process list and per-process SM utilisation.
use anyhow::{bail, Result};
use std::collections::{HashMap, HashSet};
use crate::platform::{self, Lib};
use std::ffi::{c_void, CString};
use std::os::raw::{c_int, c_uint};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

const NOT_FOUND: c_int = 6;
const INSUFFICIENT_SIZE: c_int = 7;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ProcessInfo {
    pid: c_uint,
    used_gpu_memory: u64,
    gpu_instance_id: c_uint,
    compute_instance_id: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UtilSample {
    pid: c_uint,
    time_stamp: u64,
    sm_util: c_uint,
    mem_util: c_uint,
    enc_util: c_uint,
    dec_util: c_uint,
}

type Dev = *mut c_void;

pub struct Nvml {
    _lib: Lib,
    dev: Dev,
    temperature: unsafe extern "C" fn(Dev, c_uint, *mut c_uint) -> c_int,
    power_limit: unsafe extern "C" fn(Dev, *mut c_uint) -> c_int,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    compute: unsafe extern "C" fn(Dev, *mut c_uint, *mut ProcessInfo) -> c_int,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    graphics: unsafe extern "C" fn(Dev, *mut c_uint, *mut ProcessInfo) -> c_int,
    utilization: unsafe extern "C" fn(Dev, *mut UtilSample, *mut c_uint, u64) -> c_int,
    shutdown: unsafe extern "C" fn() -> c_int,
    last_timestamp: u64,
    power_usage: Option<unsafe extern "C" fn(Dev, *mut c_uint) -> c_int>,
    clock_info: Option<unsafe extern "C" fn(Dev, c_uint, *mut c_uint) -> c_int>,
}
unsafe impl Send for Nvml {}

fn check(rc: c_int, what: &str) -> Result<()> {
    if rc != 0 {
        bail!("NVML {what} failed: status {rc}");
    }
    Ok(())
}

impl Nvml {
    /// Device by PCI bus id (as reported by CUDA), so CUDA and NVML numbering may differ.
    pub fn open(pci_bus_id: &str) -> Result<Self> {
        unsafe {
            let lib = Lib::open(platform::NVML).map_err(|e| anyhow::anyhow!("NVML is unavailable: {e}"))?;
            let sym = |n: &str| -> Result<*mut c_void> { lib.sym::<*mut c_void>(n) };
            let init: unsafe extern "C" fn() -> c_int = std::mem::transmute(sym("nvmlInit_v2")?);
            check(init(), "init")?;
            let handle: unsafe extern "C" fn(*const std::os::raw::c_char, *mut Dev) -> c_int = std::mem::transmute(sym("nvmlDeviceGetHandleByPciBusId_v2")?);
            let mut dev = std::ptr::null_mut();
            let bus = CString::new(pci_bus_id)?;
            check(handle(bus.as_ptr(), &mut dev), "device handle")?;
            let mut n = Nvml {
                dev,
                temperature: std::mem::transmute(sym("nvmlDeviceGetTemperature")?),
                power_limit: std::mem::transmute(sym("nvmlDeviceGetPowerManagementLimit")?),
                compute: std::mem::transmute(sym("nvmlDeviceGetComputeRunningProcesses_v3")?),
                graphics: std::mem::transmute(sym("nvmlDeviceGetGraphicsRunningProcesses_v3")?),
                utilization: std::mem::transmute(sym("nvmlDeviceGetProcessUtilization")?),
                shutdown: std::mem::transmute(sym("nvmlShutdown")?),
                last_timestamp: 0,
                power_usage: sym("nvmlDeviceGetPowerUsage").ok().map(|p| std::mem::transmute(p)),
                clock_info: sym("nvmlDeviceGetClockInfo").ok().map(|p| std::mem::transmute(p)),
                _lib: lib,
            };
            n.active()?; // consume samples older than the start
            Ok(n)
        }
    }

    pub fn temperature_c(&self) -> Result<u32> {
        let mut v = 0;
        check(unsafe { (self.temperature)(self.dev, 0, &mut v) }, "temperature")?;
        Ok(v)
    }
    pub fn power_limit_w(&self) -> Result<f64> {
        let mut v = 0;
        check(unsafe { (self.power_limit)(self.dev, &mut v) }, "power limit")?;
        Ok(v as f64 / 1000.0)
    }
    /// Current board power draw in W (--test-fp8).
    pub fn power_w(&self) -> Option<f64> {
        let f = self.power_usage?;
        let mut v = 0;
        (unsafe { f(self.dev, &mut v) } == 0).then_some(v as f64 / 1000.0)
    }
    /// Current SM clock in MHz (--test-fp8).
    pub fn sm_clock_mhz(&self) -> Option<f64> {
        let f = self.clock_info?;
        let mut v = 0;
        (unsafe { f(self.dev, 1, &mut v) } == 0).then_some(v as f64)
    }
    /// PIDs with a context on the GPU (compute and graphics).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn pids(&self) -> Result<HashSet<u32>> {
        let mut found = HashSet::new();
        for f in [self.compute, self.graphics] {
            let mut size = 64usize;
            loop {
                let mut rows = vec![ProcessInfo::default(); size];
                let mut count = size as c_uint;
                let rc = unsafe { f(self.dev, &mut count, rows.as_mut_ptr()) };
                if rc == INSUFFICIENT_SIZE {
                    size = (size * 2).max(count as usize + 8);
                    continue;
                }
                check(rc, "process list")?;
                found.extend(rows[..count as usize].iter().map(|r| r.pid));
                break;
            }
        }
        Ok(found)
    }

    /// {pid: max SM utilisation %} over the samples since the previous call.
    pub fn active(&mut self) -> Result<HashMap<u32, u32>> {
        let mut size: c_uint = 0;
        let rc = unsafe { (self.utilization)(self.dev, std::ptr::null_mut(), &mut size, self.last_timestamp) };
        if rc == NOT_FOUND {
            return Ok(HashMap::new());
        }
        if rc != 0 && rc != INSUFFICIENT_SIZE {
            check(rc, "process utilization")?;
        }
        let mut rows = vec![UtilSample::default(); size as usize + 16];
        let mut n = rows.len() as c_uint;
        let rc = unsafe { (self.utilization)(self.dev, rows.as_mut_ptr(), &mut n, self.last_timestamp) };
        if rc == NOT_FOUND {
            return Ok(HashMap::new());
        }
        check(rc, "process utilization")?;
        let mut found = HashMap::new();
        for r in &rows[..n as usize] {
            let e = found.entry(r.pid).or_insert(0);
            *e = (*e).max(r.sm_util);
            self.last_timestamp = self.last_timestamp.max(r.time_stamp);
        }
        Ok(found)
    }
}

/// Driver version string from NVML (e.g. "595.99"), without a device handle.
pub fn driver_version() -> Option<String> {
    let lib = Lib::open(platform::NVML).ok()?;
    unsafe {
        let init: unsafe extern "C" fn() -> c_int = lib.sym("nvmlInit_v2").ok()?;
        let get: unsafe extern "C" fn(*mut std::os::raw::c_char, c_uint) -> c_int = lib.sym("nvmlSystemGetDriverVersion").ok()?;
        let shutdown: unsafe extern "C" fn() -> c_int = lib.sym("nvmlShutdown").ok()?;
        if init() != 0 {
            return None;
        }
        let mut buf = [0 as std::os::raw::c_char; 96];
        let rc = get(buf.as_mut_ptr(), buf.len() as c_uint);
        shutdown();
        (rc == 0).then(|| std::ffi::CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned())
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        unsafe {
            (self.shutdown)();
        }
    }
}

fn check_limits(t: u32, max_temp_c: u32, power_limit_w: Option<f64>, read_power_limit: impl FnOnce() -> Result<f64>) -> Result<()> {
    if t >= max_temp_c {
        bail!("mining stopped: GPU temperature {t} °C (limit {max_temp_c} °C)");
    }
    // Some GPUs (including laptops) cannot report the adjustable power limit.
    // Only require that telemetry when the user explicitly requests the check.
    if let Some(required) = power_limit_w {
        let p = read_power_limit()?;
        if (p - required).abs() > 0.5 {
            bail!("mining stopped: power limit {p} W, required {required} W");
        }
    }
    Ok(())
}

/// Telemetry guard: stops mining at `max_temp_c` or, if requested, at a power limit other than the required one.
pub struct Guard {
    stop: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
    handle: Option<JoinHandle<()>>,
}

impl Guard {
    pub fn start(pci_bus_id: &str, power_limit_w: Option<f64>, max_temp_c: u32) -> Result<Self> {
        let nvml = Nvml::open(pci_bus_id)?;
        let sample = move |n: &Nvml| -> Result<()> {
            check_limits(n.temperature_c()?, max_temp_c, power_limit_w, || n.power_limit_w())
        };
        sample(&nvml)?;
        let stop = Arc::new(AtomicBool::new(false));
        let error = Arc::new(Mutex::new(None));
        let (s, e) = (stop.clone(), error.clone());
        let handle = std::thread::Builder::new().name("pearl-telemetry".into()).spawn(move || {
            while !s.load(Ordering::SeqCst) {
                for _ in 0..100 {
                    if s.load(Ordering::SeqCst) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                if let Err(err) = sample(&nvml) {
                    *e.lock().unwrap() = Some(format!("{err:#}"));
                    return;
                }
            }
        })?;
        Ok(Guard { stop, error, handle: Some(handle) })
    }
    pub fn check(&self) -> Result<()> {
        if let Some(e) = &*self.error.lock().unwrap() {
            bail!("{e}");
        }
        Ok(())
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_limit_is_not_queried_unless_requested() {
        check_limits(50, 85, None, || panic!("unexpected power-limit query")).unwrap();
    }

    #[test]
    fn temperature_guard_still_stops_at_limit() {
        let err = check_limits(85, 85, None, || panic!("unexpected power-limit query")).unwrap_err();
        assert!(err.to_string().contains("GPU temperature 85"));
    }

    #[test]
    fn explicit_power_limit_still_requires_readable_matching_limit() {
        check_limits(50, 85, Some(95.0), || Ok(95.0)).unwrap();
        let err = check_limits(50, 85, Some(80.0), || Ok(95.0)).unwrap_err();
        assert!(err.to_string().contains("power limit 95 W, required 80 W"));
        let err = check_limits(50, 85, Some(95.0), || bail!("NVML power limit failed: status 3")).unwrap_err();
        assert!(err.to_string().contains("NVML power limit failed: status 3"));
    }
}
