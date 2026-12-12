//! Learned-model runtime: loads the shipped weights and runs them on tiles, the crop student of
//! Auto crop ([`crop_net`]), the bokeh map network of lens character ([`bokeh_net`]) and SAM 2.1 small
//! for Object masks ([`sam2`]), Depth Anything V2-Small for Depth masks ([`depth`]), the MediaPipe face networks for skin retouching ([`mediapipe`])
//! EoMT small, the scene segmenter of Reference Grade ([`eomt`]), MoGe-2 ViT-S normal, the surface model of Relight ([`normal`]),
//! and Big-LaMa, the fill model of Object Removal ([`inpaint`]).
//!
//! Backends sit behind one `TileModel` trait (burn on the shared wgpu device, or ONNX Runtime;
//! chosen by the M0 benchmark), with a CPU fallback.
//!
//! Specs: `docs/07-ml-models.md` (models, architecture, runtime, parity and versioning, gates).

#![warn(missing_docs)]

pub mod backends;
pub mod bokeh_net;
pub mod cpu_runtime;
pub mod crop_net;
pub mod depth;
pub mod eomt;
pub mod inpaint;
pub mod mediapipe;
pub mod model;
pub mod normal;
pub mod sam2;
pub mod scene;
pub mod tiles;
