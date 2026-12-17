//! The one list of raw file extensions Yellowmoon opens (`docs/38` section 11).
//!
//! The folder walk of the session, the CLI inputs, `ym info`, the settings keys of `ym render` and the open dialog of the app all ask
//! here. A name is a supported raw when its extension is `arw` or `dng`, in any case. Being accepted at an entry point does not mean
//! the file decodes: the decoder says that, and its error kind stays `not_arw` on the wire for compatibility.

use std::path::Path;

/// The supported raw extensions, lower case, without the dot.
pub const RAW_EXTENSIONS: [&str; 2] = ["arw", "dng"];

/// Whether `ext` (without the dot, any case) is a supported raw extension.
pub fn is_raw_extension(ext: &str) -> bool {
    RAW_EXTENSIONS.iter().any(|e| ext.eq_ignore_ascii_case(e))
}

/// Whether `path` ends in a supported raw extension, in any case.
pub fn is_raw_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(is_raw_extension)
}

/// Whether a settings key or file name (`DSC00001.ARW`, `a.dng`) ends in a supported raw extension, in any case.
pub fn is_raw_name(name: &str) -> bool {
    is_raw_path(Path::new(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arw_and_dng_in_any_case_are_raw() {
        for name in ["a.ARW", "a.arw", "a.Dng", "A.DNG", "/x/y/z.dng"] {
            assert!(is_raw_path(Path::new(name)), "{name}");
            assert!(is_raw_name(name), "{name}");
        }
    }

    #[test]
    fn other_names_are_not() {
        for name in [
            "a.jpg",
            "a.ymalbum",
            "a",
            "a.",
            ".arw.txt",
            "a.dngx",
            "dng",
            "a.sr2",
            "a.arw.bak",
            ".arw",
        ] {
            assert!(!is_raw_path(Path::new(name)), "{name}");
            assert!(!is_raw_name(name), "{name}");
        }
    }
}
