//! Which way a DNG goes into the pipeline (`docs/38-dng-input.md` sections 3 and 4.3).
//!
//! A DNG takes the **Sony route** (the registry's profile of the body, as its ARW would) when it is
//! a Sony photo whose mosaic the camera recorded, and the **matrix route** (the colour tags of the
//! file) for every other DNG, our own export and a Sony file the converter demosaiced.
//!
//! This is the one place that decides. `DN-06` built the Sony side; the matrix side is `DN-07`'s,
//! and until it lands a DNG that is not on the Sony route is refused with the typed "not yet"
//! refusal (`ym_raw::error::DngRefusal::NotYet`), the sentence of `docs/38` section 6.6.

use ym_raw::dng::sony::takes_sony_route;
use ym_raw::error::{DngRefusal, RawError};
use ym_raw::metadata::RawMetadata;

/// The route of a DNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DngRoute {
    /// The registry's profile of the body: a Sony photo with the camera's mosaic.
    Sony,
    /// The colour tags of the file.
    Matrix,
}

/// The route of `meta`'s file: `None` for an ARW (not a DNG).
#[must_use]
pub fn route_of(meta: &RawMetadata) -> Option<DngRoute> {
    let info = meta.dng.as_deref()?;
    Some(if takes_sony_route(info) {
        DngRoute::Sony
    } else {
        DngRoute::Matrix
    })
}

/// Says whether `meta`'s file can be developed: an ARW, or a DNG on the Sony route. A DNG on the
/// matrix route is [`DngRefusal::NotYet`] until `DN-07` builds that route.
///
/// # Errors
///
/// [`RawError::Dng`] with [`DngRefusal::NotYet`] for a DNG on the matrix route.
pub fn check(meta: &RawMetadata) -> Result<(), RawError> {
    match route_of(meta) {
        None | Some(DngRoute::Sony) => Ok(()),
        Some(DngRoute::Matrix) => Err(RawError::Dng(DngRefusal::NotYet {
            what: "the matrix route for a DNG that is not a Sony photo's mosaic (DN-07)".to_owned(),
        })),
    }
}

/// [`check`], passing `meta` through.
///
/// # Errors
///
/// As [`check`].
pub fn require_built(meta: RawMetadata) -> Result<RawMetadata, RawError> {
    check(&meta)?;
    Ok(meta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_arw_has_no_route_and_passes() {
        let arw =
            ym_raw::testgen::ArwBuilder::new("ILCE-7M3", 64, 48).build(&vec![600u16; 64 * 48]);
        let meta = ym_raw::metadata::probe_bytes(&arw).expect("probe");
        assert_eq!(route_of(&meta), None);
        assert!(require_built(meta).is_ok());
    }
}
