//! Opening and dropping GPU contexts from many threads at once.
//!
//! Regression test for the lavapipe SIGSEGV of stress run 49050271846: the Vulkan loader unloads
//! drivers that reported no devices inside `vkEnumeratePhysicalDevices`, while another thread is in
//! `vkGetDeviceProcAddr` creating a device. `GpuContext::open` serialises that setup and shares one
//! instance per process (see `SETUP_LOCK` in `src/device.rs`). This test gives the loop and CI more
//! chances to hit the race: 8 threads open a device together, run a job and drop it, for several
//! rounds. It may never crash on a given machine; a crash is the failure.
//!
//! Skipped, loudly, when no adapter opens, unless `YM_REQUIRE_GPU=1`.

mod common;

use std::sync::{Arc, Barrier};

use ym_gpu::device::{Gpu, GpuConfig, gpu_required_by_env};
use ym_gpu::queue::{JobSpec, Priority};

const THREADS: usize = 8;
const ROUNDS: usize = 6;

#[test]
fn contexts_open_from_many_threads_at_once() {
    for round in 0..ROUNDS {
        let barrier = Arc::new(Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    Gpu::start(GpuConfig::default()).map(|gpu| {
                        let name = gpu
                            .run(JobSpec::new(Priority::Viewport), |ctx, _| {
                                Ok(ctx.info().name.clone())
                            })
                            .expect("job");
                        assert!(!name.is_empty());
                    })
                })
            })
            .collect();
        let mut opened = 0;
        for h in handles {
            match h.join().expect("a thread panicked") {
                Ok(()) => opened += 1,
                Err(e) => {
                    if gpu_required_by_env() {
                        panic!("YM_REQUIRE_GPU is set but no GPU adapter could be opened: {e}");
                    }
                }
            }
        }
        if opened == 0 {
            common::skip_notice(
                "no GPU adapter (set WGPU_BACKEND=vulkan and install mesa-vulkan-drivers)",
            );
            return;
        }
        assert_eq!(opened, THREADS, "round {round}: every open must succeed");
    }
}
