//! The white scale of a RAF from its own tag 0xF00C (`docs/39-fuji-raf.md` section 3), tested where the truth
//! is known: on the three bodies with published curves the scale for their own profile must be 1, 1, 1.
//! The tag values are those of public CC0 files of the three bodies.

mod common;

use common::store;
use ym_profiles::file_white::{FileWhites, white_scale};

const MEASURED: [(&str, [u32; 8]); 3] = [
    ("fujifilm-x-t3", [302, 367, 823, 17, 302, 619, 482, 21]),
    ("fujifilm-x-t4", [302, 375, 878, 17, 302, 632, 506, 21]),
    ("fujifilm-gfx-100", [302, 336, 842, 17, 302, 587, 494, 21]),
];

#[test]
fn the_measured_bodies_come_out_at_one() {
    for (id, tag) in MEASURED {
        let p = store().profile_by_name(id).unwrap();
        let whites = FileWhites::from_tag(&tag).unwrap();
        let got = white_scale(&whites, p).unwrap();
        eprintln!(
            "{id}: daylight {:.3?}, tungsten {:.3?}, apart {:.1} %",
            got.scale,
            got.tungsten,
            100.0 * got.disagreement()
        );
        for k in [0, 2] {
            assert!((got.scale[k] - 1.0).abs() < 0.02, "{id}: {got:?}");
            assert!((got.tungsten[k] - 1.0).abs() < 0.05, "{id}: {got:?}");
        }
        assert_eq!(got.scale[1], 1.0);
        // Read as D65, the name EXIF gives code 21, the own scale would be 8 to 11 % off.
        let d65 = p.locus.rgb_at(6504.0);
        assert!((d65[0] / whites.daylight[0] - 1.0).abs() > 0.06, "{id}");
    }
}

#[test]
fn a_green_of_256_reads_the_same_way() {
    let a = FileWhites::from_tag(&[302, 367, 823, 17, 302, 619, 482, 21]).unwrap();
    let b = FileWhites::from_tag(&[604, 734, 1646, 17, 604, 1238, 964, 21]).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.daylight, [302.0 / 619.0, 1.0, 302.0 / 482.0]);
}

#[test]
fn anything_else_in_the_tag_is_refused() {
    let good = [302, 367, 823, 17, 302, 619, 482, 21];
    assert!(FileWhites::from_tag(&good[..7]).is_none());
    assert!(FileWhites::from_tag(&[good.as_slice(), &[0]].concat()).is_none());
    assert!(FileWhites::from_tag(&[302, 367, 823, 21, 302, 619, 482, 17]).is_none());
    for zero in [0, 1, 2, 4, 5, 6] {
        let mut bad = good;
        bad[zero] = 0;
        assert!(FileWhites::from_tag(&bad).is_none(), "{zero}");
    }
    // A scale no sensor can have is not used.
    let p = store().profile_by_name("fujifilm-x-t3").unwrap();
    let wild = FileWhites::from_tag(&[302, u32::MAX, 823, 17, 302, u32::MAX, 482, 21]).unwrap();
    assert!(white_scale(&wild, p).is_none());
}
