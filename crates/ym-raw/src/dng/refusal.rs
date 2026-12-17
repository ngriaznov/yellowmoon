//! Small constructors for the refusals of `docs/38-dng-input.md` section 6.6.

use crate::error::{DngRefusal, RawError};

/// A damaged DNG: a length or offset beyond the file, a stream that does not decode, a truncated
/// strip, an inconsistent colour filter pattern. `detail` is for the log.
pub fn damaged(detail: impl Into<String>) -> RawError {
    RawError::Dng(DngRefusal::Damaged {
        detail: detail.into(),
    })
}

/// A kind of DNG that a later task of milestone DN reads. `what` is for the log.
pub fn not_yet(what: impl Into<String>) -> RawError {
    RawError::Dng(DngRefusal::NotYet { what: what.into() })
}

/// A refusal without detail.
pub fn refuse(refusal: DngRefusal) -> RawError {
    RawError::Dng(refusal)
}
