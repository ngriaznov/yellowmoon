//! The XYZ-to-camera matrices of the Fujifilm profiles (`docs/39-fuji-raf.md` section 3, the mosaic path),
//! against an independent computation: colour-science's own observer and illuminants and a null-space
//! solution of the same constrained least squares, at lights between and on the table's entries. The
//! reference file is made by the script named in its note.

mod common;

use common::{read_json, repo_root, store};
use ym_profiles::profile::ProfileId;

#[test]
fn the_matrices_match_an_independent_fit() {
    let reference =
        read_json(&repo_root().join("crates/ym-profiles/tests/data/xyz_to_camera_reference.json"));
    let cases = reference["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 21);
    let s = store();
    let mut worst = [0.0_f64; 2]; // on an entry, between entries
    for case in cases {
        let id = ProfileId::new(case["profile"].as_str().unwrap()).unwrap();
        let mired = case["mired"].as_f64().unwrap();
        let ours = s.xyz_to_camera(&id, mired).unwrap();
        let on_grid = (mired % 20.0).abs() < 1e-9;
        for (r, row) in ours.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                let d = (v - case["m"][r][c].as_f64().unwrap()).abs();
                let w = &mut worst[usize::from(!on_grid)];
                *w = w.max(d);
            }
        }
    }
    eprintln!(
        "xyz_to_camera against the independent fit: on an entry {:.2e}, between entries {:.2e}",
        worst[0], worst[1]
    );
    assert!(worst[0] <= 1e-6, "{:e}", worst[0]);
    assert!(worst[1] <= 2e-3, "{:e}", worst[1]);
}

#[test]
fn the_white_of_the_light_is_exact_and_the_ends_clamp() {
    let s = store();
    let id = ProfileId::new("fujifilm-x-t3").unwrap();
    // D65 white (PRIOR_WHITE of the demosaic) through the matrix of daylight 6500 K is the locus white.
    let m = s.xyz_to_camera(&id, 1e6 / 6504.0).unwrap();
    let white = [0.95047, 1.0, 1.08883];
    let cam: [f64; 3] = std::array::from_fn(|r| (0..3).map(|c| m[r][c] * white[c]).sum());
    let locus = s.profile(&id).unwrap().locus.rgb_at(6504.0);
    for k in [0, 2] {
        assert!(
            (cam[k] / cam[1] / locus[k] - 1.0).abs() < 0.01,
            "{cam:?} {locus:?}"
        );
    }
    assert_eq!(s.xyz_to_camera(&id, 1.0), s.xyz_to_camera(&id, 40.0));
    assert_eq!(
        s.xyz_to_camera(&id, f64::INFINITY),
        s.xyz_to_camera(&id, 500.0)
    );
    assert_eq!(s.xyz_to_camera(&id, f64::NAN), None);
    let sony = ProfileId::new("sony-ilce-7rm4").unwrap();
    assert_eq!(s.xyz_to_camera(&sony, 200.0), None);
}
