//! Device bring-up, guarded errors and capability validation.
use cubecl::prelude::*;
use std::mem::{size_of, size_of_val};

use crate::kernels;
use crate::transfer::{self, read_failed};
#[cfg(feature = "wgpu")]
use crate::GpuRuntime;

/// What can go wrong bringing up or running a GPU backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum GpuError {
    /// The fused kernel requires working subgroup operations.
    #[error(
        "GPU KLT requires working power-of-two subgroups of at least 16 lanes; the subgroup probe failed, use the CPU lane"
    )]
    SubgroupRoundTrip,
    /// A device read came back with the wrong number of bytes.
    #[error("reading {what} returned {actual} bytes, expected {expected}")]
    ShortRead {
        /// Which buffer.
        what: &'static str,
        /// Bytes returned.
        actual: usize,
        /// Bytes the geometry needs.
        expected: usize,
    },
    /// A device read failed outright, rather than returning the wrong length.
    #[error("reading {what} from the device failed")]
    DeviceReadFailed {
        /// Which buffer.
        what: &'static str,
    },
    /// A GPU stage panicked instead of returning an error.
    #[error(
        "the GPU {what} failed on the device; the log carries the runtime's own \
         message"
    )]
    DeviceLost {
        /// Which stage was running.
        what: &'static str,
    },
    /// The runtime cannot store an element width the kernels bind.
    #[error(
        "this runtime does not store {width}-bit elements: a device copy of a \
         known pattern came back with {wrong} of {count} elements wrong"
    )]
    StorageRoundTrip {
        /// Element width in bits.
        width: usize,
        /// Elements that came back changed.
        wrong: usize,
        /// Elements copied.
        count: usize,
    },
    /// No wgpu adapter for the backend this build runs on.
    #[error(
        "wgpu found no {backend} adapter on this host: install a {backend} driver, \
         or select a different graphics backend"
    )]
    NoAdapter {
        /// The graphics backend cubecl-wgpu would have used.
        backend: &'static str,
    },
    /// Constructing the CubeCL client panicked.
    #[error(
        "building the wgpu client panicked; the log carries the runtime's own \
         message"
    )]
    ClientPanicked,
}

/// Construct the default wgpu client after a fallible adapter probe.
///
/// Select a device with `CUBECL_WGPU_DEFAULT_DEVICE` before the first call.
/// Client creation panics are retried once before caching the final result.
/// Initialization and its result are cached for the process, including failures.
/// Panic messages remain visible.
///
/// # Errors
/// Returns [`GpuError::NoAdapter`] or [`GpuError::ClientPanicked`].
#[cfg(feature = "wgpu")]
pub fn gpu_client() -> Result<cubecl::prelude::ComputeClient<GpuRuntime>, GpuError> {
    static CLIENT: std::sync::OnceLock<Result<ComputeClient<GpuRuntime>, GpuError>> =
        std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            initialize_client(|| {
                probe_availability()?;
                Ok(wgpu_client())
            })
        })
        .clone()
}

// Device creation can fail transiently (Vulkan ERROR_INITIALIZATION_FAILED).
// Keep the unwind boundary inside the retry, and cache only the final result.
#[cfg(any(feature = "wgpu", test))]
fn initialize_client<T>(mut create: impl FnMut() -> Result<T, GpuError>) -> Result<T, GpuError> {
    let first = guarded(GpuError::ClientPanicked, &mut create);
    if matches!(first, Err(GpuError::ClientPanicked)) {
        eprintln!("wgpu device/client creation panicked; retrying once after 200 ms (the runtime reason is logged above)");
        std::thread::sleep(std::time::Duration::from_millis(200));
        guarded(GpuError::ClientPanicked, create)
    } else {
        first
    }
}

/// Portable compute backend name.
#[cfg(feature = "wgpu")]
pub const BACKEND_NAME: &str = "wgpu";

/// Cached adapter description populated by the initial wgpu adapter probe.
#[cfg(feature = "wgpu")]
static ADAPTER_NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// True when the probed wgpu adapter runs on Apple Metal.
#[cfg(feature = "wgpu")]
static ADAPTER_IS_METAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Adapter name and graphics backend discovered by the process's default wgpu probe, if any.
#[cfg(feature = "wgpu")]
pub fn default_adapter_name() -> Option<&'static str> {
    ADAPTER_NAME.get().map(String::as_str)
}

/// True when the active graphics backend compiles shaders through Apple Metal (MSL/AIR).
/// Metal's shader compiler bloats cold JIT and alters FMA contraction under unrolled pair
/// sampling in the fused KLT kernel, so KLT selects its compact single-tap loop on Metal.
pub(crate) fn is_metal_backend() -> bool {
    #[cfg(feature = "wgpu")]
    if let Some(&metal) = ADAPTER_IS_METAL.get() {
        return metal;
    }
    cfg!(target_vendor = "apple")
}

/// Probe the same graphics backend and power preference used by CubeCL.
#[cfg(feature = "wgpu")]
fn probe_availability() -> Result<(), GpuError> {
    #[cfg(test)]
    PROBE_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    use cubecl_wgpu::GraphicsApi;

    let backend: wgpu::Backend = cubecl_wgpu::AutoGraphicsApi::backend();
    let instance: wgpu::Instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: backend.into(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let request = instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    });
    match cubecl::future::block_on(request) {
        Ok(adapter) => {
            let info = adapter.get_info();
            let _ = ADAPTER_IS_METAL.set(info.backend == wgpu::Backend::Metal);
            let _ = ADAPTER_NAME.set(format!("{} ({})", info.name, info.backend.to_str()));
            Ok(())
        }
        Err(error) => {
            log::warn!("wgpu found no {backend} adapter: {error}");
            Err(GpuError::NoAdapter {
                backend: backend.to_str(),
            })
        }
    }
}

/// Run a fallible operation, converting an unwind into the supplied typed error.
///
/// # Errors
/// Returns the operation error or `fault` if the operation panics.
pub fn guarded<T, E: From<GpuError>>(
    fault: GpuError,
    stage: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(stage));
    match outcome {
        Ok(result) => result,
        Err(payload) => {
            let reason: &str = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("no message");
            log::warn!("{fault}: the runtime's own message was: {reason}");
            Err(fault.into())
        }
    }
}

/// Capability probes (storage or subgroup) run by this process so far.
static CAPABILITY_PROBES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many capability probes ([`probe_storage`], [`probe_subgroups`]) this
/// process has run. Lets a caller prove that repeated construction on a
/// validated device runs no new probes.
pub fn capability_probes_run() -> usize {
    CAPABILITY_PROBES.load(std::sync::atomic::Ordering::SeqCst)
}

/// Proof that a device passed the storage and subgroup probes that the
/// kernels need. Only [`validate_device`] and [`default_capabilities`] make
/// one, so a plan given one does not probe the device again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceCapabilities {
    subgroup_width: usize,
}

impl DeviceCapabilities {
    /// The subgroup width the probe measured (a power of two, at least 16).
    pub fn subgroup_width(&self) -> usize {
        self.subgroup_width
    }
}

/// Run the storage and subgroup probes on `client`.
///
/// Use this for a client you built yourself; for the process's default
/// client use the cached [`default_capabilities`].
///
/// # Errors
/// The first probe failure.
pub fn validate_device<R: Runtime>(
    client: &ComputeClient<R>,
) -> Result<DeviceCapabilities, GpuError> {
    probe_storage(client)?;
    Ok(DeviceCapabilities {
        subgroup_width: probe_subgroups(client)?,
    })
}

/// Validate the process's default client ([`gpu_client`]) once.
///
/// The one owner of capability validation for the default device: the first
/// call builds the client and runs [`validate_device`] under exclusive access;
/// every later call, success or failure, returns the cached result. Backend
/// selection and plan construction both read it.
///
/// # Errors
/// [`GpuError::NoAdapter`], [`GpuError::ClientPanicked`], or the probe failure.
#[cfg(feature = "wgpu")]
pub fn default_capabilities() -> Result<DeviceCapabilities, GpuError> {
    static CAPABILITIES: std::sync::OnceLock<Result<DeviceCapabilities, GpuError>> =
        std::sync::OnceLock::new();
    *CAPABILITIES.get_or_init(|| {
        let client = gpu_client()?;
        transfer::execute_exclusive(&client, "capability validation", || {
            validate_device(&client)
        })
    })
}

/// Copy known u8, u16, u32 and f32 patterns on the device to verify storage support.
///
/// # Errors
/// Returns a typed read, storage mismatch or device panic error.
pub fn probe_storage<R: cubecl::prelude::Runtime>(
    client: &cubecl::prelude::ComputeClient<R>,
) -> Result<(), GpuError> {
    CAPABILITY_PROBES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    use cubecl::prelude::CubeElement;

    fn enqueue<N, R>(
        client: &cubecl::prelude::ComputeClient<R>,
        pattern: &[N],
    ) -> cubecl::server::Handle
    where
        N: cubecl::prelude::Numeric + CubeElement + PartialEq + Copy,
        R: cubecl::prelude::Runtime,
    {
        let count: usize = pattern.len();
        let expected: usize = size_of_val(pattern);
        let source: cubecl::server::Handle = transfer::upload_inner(client, N::as_bytes(pattern));
        let target: cubecl::server::Handle = client.empty(expected);
        kernels::launch_probe::<N, R>(client, (&source, count), (&target, count), count);
        target
    }

    fn verify<N>(bytes: &[u8], pattern: &[N]) -> Result<(), GpuError>
    where
        N: cubecl::prelude::Numeric + CubeElement + PartialEq + Copy,
    {
        let count: usize = pattern.len();
        let width: usize = size_of::<N>() * 8;
        let expected: usize = size_of_val(pattern);
        if bytes.len() != expected {
            return Err(GpuError::ShortRead {
                what: "the storage probe",
                actual: bytes.len(),
                expected,
            });
        }
        let wrong: usize = N::from_bytes(bytes)
            .iter()
            .zip(pattern.iter())
            .filter(|(got, want)| got != want)
            .count();
        if wrong == 0 {
            Ok(())
        } else {
            Err(GpuError::StorageRoundTrip {
                width,
                wrong,
                count,
            })
        }
    }

    guarded(
        GpuError::DeviceLost {
            what: "the storage probe",
        },
        || {
            #[cfg(test)]
            crate::fault::fire("storage probe");

            const COUNT: usize = 256;
            // Patterns whose every byte differs from its neighbours, so a
            // truncation, a widening or a packing slip all show up rather than
            // cancelling.
            let bytes: Vec<u8> = (0..COUNT)
                .map(|i| (i as u8).wrapping_mul(7).wrapping_add(1))
                .collect();
            let shorts: Vec<u16> = (0..COUNT)
                .map(|i| (i as u16).wrapping_mul(1_237).wrapping_add(9))
                .collect();
            let words: Vec<u32> = (0..COUNT)
                .map(|i| (i as u32).wrapping_mul(2_654_435_761) ^ 0x5a5a)
                .collect();
            let floats: Vec<f32> = (0..COUNT).map(|i| (i as f32) * 0.5 - 3.25).collect();
            // Batch all four widths into one readback so startup pays one GPU sync instead of four.
            let handles = vec![
                enqueue::<u8, R>(client, &bytes),
                enqueue::<u16, R>(client, &shorts),
                enqueue::<u32, R>(client, &words),
                enqueue::<f32, R>(client, &floats),
            ];
            let reads = transfer::read_inner(client, handles, "the storage probe", || Ok(()))?;
            verify::<u8>(&reads[0], &bytes)?;
            verify::<u16>(&reads[1], &shorts)?;
            verify::<u32>(&reads[2], &words)?;
            verify::<f32>(&reads[3], &floats)?;
            Ok(())
        },
    )
}

/// A [`cubecl_wgpu::WgpuRuntime`] client on the default device.
///
/// Uses Vulkan on Linux and Metal on macOS. Select
/// the adapter with `CUBECL_WGPU_DEFAULT_DEVICE`; `WGPU_BACKEND` and
/// `WGPU_ADAPTER_NAME` are ignored by cubecl-wgpu.
///
/// Private because it is unprobed and unguarded, and
/// [`gpu_client`] is the only public way to a client.
#[cfg(feature = "wgpu")]
fn wgpu_client() -> cubecl::prelude::ComputeClient<cubecl_wgpu::WgpuRuntime> {
    use cubecl::prelude::Runtime;
    // `init_setup` creates the device and registers the single WgpuServer for
    // `device`; calling `init_device` on the same setup would spin up a second
    // redundant server and polling thread.
    let device = cubecl_wgpu::WgpuDevice::default();
    let _setup = cubecl_wgpu::init_setup::<cubecl_wgpu::AutoGraphicsApi>(
        &device,
        cubecl_wgpu::RuntimeOptions::default(),
    );
    cubecl_wgpu::WgpuRuntime::client(&device)
}

#[cube(launch)]
fn subgroup_probe(out: &mut [u32]) {
    let lane = UNIT_POS_PLANE;
    let base = ABSOLUTE_POS * 5usize;
    out[base] = PLANE_DIM;
    out[base + 1usize] = plane_sum(lane + 1u32);
    out[base + 2usize] = plane_broadcast(lane, 3u32);
    out[base + 3usize] = plane_shuffle_xor(lane, 7u32);
    out[base + 4usize] = plane_shuffle(lane, (lane / 8u32) * 8u32 + 2u32);
}

/// Verify the operations and group width used by fused KLT on the actual device.
///
/// # Errors
/// Returns [`GpuError::SubgroupRoundTrip`] if any operation or width is unsupported.
pub fn probe_subgroups<R: Runtime>(client: &ComputeClient<R>) -> Result<usize, GpuError> {
    CAPABILITY_PROBES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    guarded(GpuError::SubgroupRoundTrip, || {
        if !client
            .features()
            .plane
            .contains(cubecl::ir::features::Plane::Ops)
            || client.properties().hardware.plane_size_min < 16
        {
            return Err(GpuError::SubgroupRoundTrip);
        }
        let units = client.properties().hardware.plane_size_max.max(64);
        let output = client.empty(units as usize * 5 * size_of::<u32>());

        // SAFETY: The probe launches `units` threads and allocates five u32 outputs
        // per unit.
        unsafe {
            subgroup_probe::launch::<R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(units),
                BufferArg::from_raw_parts(output.clone(), units as usize * 5),
            );
        }
        let bytes = client.read_one(output).map_err(|error| {
            read_failed("the subgroup probe", &error);
            GpuError::SubgroupRoundTrip
        })?;

        let values = u32::from_bytes(&bytes);
        if values.len() != units as usize * 5 {
            return Err(GpuError::SubgroupRoundTrip);
        }
        for (index, value) in values.as_chunks::<5>().0.iter().enumerate() {
            let size = value[0];
            if size < 16 || !size.is_power_of_two() {
                return Err(GpuError::SubgroupRoundTrip);
            }
            let lane = index as u32 % size;
            if *value != [size, size * (size + 1) / 2, 3, lane ^ 7, lane / 8 * 8 + 2] {
                return Err(GpuError::SubgroupRoundTrip);
            }
        }
        Ok(values[0] as usize)
    })
}

#[cfg(all(test, feature = "wgpu"))]
static PROBE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn client_startup_retries_a_panic_once() {
        let mut attempts = 0;
        let result = initialize_client(|| {
            attempts += 1;
            if attempts == 1 {
                panic!("Failed to create Vulkan device: ERROR_INITIALIZATION_FAILED");
            }
            Ok(7)
        });
        assert_eq!(result, Ok(7));
        assert_eq!(attempts, 2);
    }

    #[test]
    fn client_startup_stops_after_two_failures_and_does_not_retry_no_adapter() {
        let mut attempts = 0;
        let result: Result<(), GpuError> = initialize_client(|| {
            attempts += 1;
            panic!("device creation failed");
        });
        assert_eq!(result, Err(GpuError::ClientPanicked));
        assert_eq!(attempts, 2);
        attempts = 0;
        let absent = GpuError::NoAdapter { backend: "Vulkan" };
        let result: Result<(), GpuError> = initialize_client(|| {
            attempts += 1;
            Err(absent)
        });
        assert_eq!(result, Err(absent));
        assert_eq!(attempts, 1);
    }
    #[cfg(feature = "wgpu")]
    #[test]
    fn client_initialization_probes_once_per_process() {
        gpu_client().unwrap();
        gpu_client().unwrap();
        assert_eq!(PROBE_COUNT.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
    #[test]
    fn panic_and_error_are_preserved_as_typed_failures() {
        let fault = GpuError::DeviceLost {
            what: "test operation",
        };
        assert_eq!(
            guarded::<(), GpuError>(fault, || panic!("lost device")),
            Err(fault)
        );
        let read = GpuError::DeviceReadFailed { what: "test read" };
        assert_eq!(guarded::<(), GpuError>(fault, || Err(read)), Err(read));
        assert_eq!(guarded::<u32, GpuError>(fault, || Ok(7)), Ok(7));
    }
    #[cfg(feature = "wgpu")]
    #[test]
    fn a_panic_in_the_public_storage_probe_is_a_typed_error() {
        let client = gpu_client().unwrap();
        crate::fault::arm("storage probe");
        assert_eq!(
            probe_storage(&client),
            Err(GpuError::DeviceLost {
                what: "the storage probe"
            })
        );
        probe_storage(&client).unwrap();
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn actual_device_subgroups_pass_the_contract() {
        assert!(probe_subgroups(&gpu_client().unwrap()).unwrap() >= 16);
    }
}
