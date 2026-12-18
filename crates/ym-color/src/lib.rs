//! Colour pipeline maths: the CPU reference for every colour stage.
//!
//! Pure maths with no GPU dependency: LogC3/LogC4, AWG3/AWG4, ARRI's CCT matrices, the sensor map,
//! white balance, CDL, cube LUTs, the cine rendering (the display transform), the illuminant estimator and the camera
//! default rendering of the Before view. Colour maths runs in f64 here; the WGSL kernels in `ym-gpu` are
//! checked against these functions.
//!
//! Specs: `docs/02-colour-pipeline.md` (stages C1 to C13, constants and tests) and
//! `docs/08-looks.md` (look application).

#![warn(missing_docs)]

pub mod alf;
pub mod arri;
pub mod blur;
pub mod camera_default;
pub mod cdl;
pub mod chain;
pub mod consts;
pub mod cube;
pub mod curve;
pub mod deltae;
pub mod display;
pub mod dng_matrix;
pub mod encode;
pub mod exposure;
pub mod gamut;
pub mod grade;
pub mod grade_check;
pub mod icc;
pub mod illum;
pub mod letterbox;
pub mod logc;
pub mod look;
pub mod lut;
pub mod mask;
pub mod mask_depth;
pub mod mask_element;
pub mod mask_raster;
pub mod measure;
pub mod plan;
pub mod reduce;
pub mod relight;
pub mod relight_face;
pub mod relight_occlusion;
pub mod relight_scene;
pub mod relight_surface;
pub mod removal;
pub mod schedule;
pub mod sensor_map;
pub mod spectral;
pub mod spots;
pub mod tone;
pub mod uniform;
pub mod warp;
pub mod wb;
