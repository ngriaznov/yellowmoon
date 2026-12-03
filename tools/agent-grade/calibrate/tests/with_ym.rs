//! The scene through the real `ym`: skipped (with a note) when no `ym` binary has been built.

use agent_calibrate::lab::mean_lab;
use agent_calibrate::probe::Probe;
use agent_calibrate::scene;
use golden::ymrun::find_ym;

#[test]
fn the_scene_develops_to_a_neutral_and_to_skin() {
    let Ok(ym) = find_ym(None) else {
        eprintln!("skipped: no ym binary (cargo build -p ym-cli, or set YM_BIN)");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let mut probe = Probe::new(Some(&ym), dir.path()).unwrap();
    let picture = probe.render(&[]).unwrap();
    let at = |i: usize| mean_lab(&picture.data, picture.width, scene::region(i));
    // The neutral patch is neutral and mid-light; the greys of the ramp rise.
    let n = at(scene::NEUTRAL);
    assert!(n.chroma() < 1.0 && (40.0..80.0).contains(&n.l), "{n:?}");
    let ramp: Vec<f64> = (18..24).map(|i| at(i).l).collect();
    assert!(ramp.windows(2).all(|w| w[0] < w[1]), "{ramp:?}");
    // Skin is warm: orange hue, moderate chroma.
    for i in scene::SKIN {
        let s = at(i);
        assert!(
            (30.0..70.0).contains(&s.hue()) && (15.0..45.0).contains(&s.chroma()),
            "{s:?}"
        );
    }
    // The same input gives the same picture.
    assert_eq!(picture, probe.render(&[]).unwrap());
}
