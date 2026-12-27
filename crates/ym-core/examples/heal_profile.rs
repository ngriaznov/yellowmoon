//! Where the time of a Heal goes, on real raws (`docs/37` section 10 and 15). Each gesture runs through the removal worker, as in the
//! app, and prints the wall time (the 150 ms debounce taken off), the CPU time, the windows read, the pixels the raw chain made and a
//! digest of every analysis (equal digests are equal fields, masks and tone grids). The raws are never in the repository.
//!
//! `YELLOWMOON_DATA=$PWD/data cargo run -p ym-core --release --example heal_profile -- [--only=spot,near] <raw>...`
use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use ym_color::mask_raster::Area;
use ym_core::pipeline::{PhotoSource, Renderer};
use ym_core::session::{OpenOptions, Session, SessionEnv};
use ym_core::settings::DevelopSettings;
use ym_gpu::queue::CancelToken;

fn develop(path: &Path) -> (Session, PhotoSource) {
    let data = std::env::var_os("YELLOWMOON_DATA").expect("YELLOWMOON_DATA");
    let env = SessionEnv::load(Path::new(&data)).expect("data folder");
    let session = Session::new(env);
    let out = session.open(&[path.to_path_buf()], OpenOptions::default());
    assert!(session.wait_idle(Duration::from_secs(300)));
    let src = PhotoSource::from_session(&session, out.added[0]).expect("source");
    (session, src)
}

fn with(src: &PhotoSource, selections: &[Value]) -> PhotoSource {
    let removals: Vec<_> = selections
        .iter()
        .enumerate()
        .map(|(i, s)| json!({ "id": i + 1, "method": "heal", "select": s }))
        .collect();
    let doc = json!({ "nodes": { "items": [ { "id": 1 },
        { "id": 2, "kind": "removal", "pos": [2.0, 0.0], "removals": removals } ],
        "links": [
            { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
            { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
            { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } } ] } });
    src.with_settings(
        serde_json::from_value::<DevelopSettings>(doc)
            .expect("a document")
            .validated()
            .expect("a valid graph")
            .0,
    )
}

/// Seconds of CPU this process has used (Linux; 0 elsewhere).
fn cpu_s() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let fields: Vec<&str> = stat
        .rsplit_once(')')
        .map_or("", |(_, r)| r)
        .split_whitespace()
        .collect();
    let ticks = |i: usize| {
        fields
            .get(i)
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    (ticks(11) + ticks(12)) / 100.0
}

fn fnv(h: &mut u64, s: &str) {
    for b in s.bytes() {
        *h = (*h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
}

fn step(r: &Renderer, src: &PhotoSource, label: &str, selections: &[Value]) {
    let with = with(src, selections);
    let id = src.id;
    let (reads, px, groups, cpu) = (
        r.removal_window_reads(id),
        r.removal_window_pixels(id),
        r.removal_group_reads(id),
        cpu_s(),
    );
    eprintln!("PROF step {label}");
    let t = Instant::now();
    r.removal_prepare(&with);
    while r.removal_worker_alive(id) {
        std::thread::sleep(Duration::from_millis(2));
    }
    let wall = (t.elapsed().as_secs_f64() - 0.15).max(0.0);
    let cpu = cpu_s() - cpu;
    let reads = r.removal_window_reads(id) - reads;
    let px = r.removal_window_pixels(id) - px;
    let groups = r.removal_group_reads(id) - groups;
    let set = r.removals_export(&with, &CancelToken::new()).expect("set");
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    let mut made = 0;
    for v in &set.views {
        if let Some(a) = &v.analysis {
            made += 1;
            for p in &a.pieces {
                fnv(&mut digest, &format!("{:?}", p.analysis));
            }
        }
    }
    println!(
        "{label:<22} wall {wall:6.3} s  cpu {cpu:6.2} s  reads {reads}  MP {:7.2}  chains {groups}  made {made}/{}  digest {digest:016x}",
        px as f64 / 1e6,
        set.views.len()
    );
}

/// How long the node thumbnails of the photo take with 0, 3 and 10 finished removals (`--only=thumbs`): the job that holds the
/// foreground worker while it runs.
fn thumbs(src: &PhotoSource) {
    let cancel = CancelToken::new();
    for n in [0_u32, 3, 10] {
        let spots: Vec<_> = (0..n)
            .map(|i| {
                let (col, row) = (f64::from(i % 5), f64::from(i / 5));
                spot(0.45 + 0.012 * col, 0.45 + 0.018 * row, 0.004)
            })
            .collect();
        let with = with(src, &spots);
        let r = Renderer::neutral_only().expect("render thread");
        r.navigate(with.id);
        r.removal_prepare(&with);
        while r.removal_worker_alive(with.id) {
            std::thread::sleep(Duration::from_millis(5));
        }
        for pass in ["first", "again after Edge"] {
            // Another Edge leaves the analyses as they are and makes the thumbnails anew.
            let mut edited = with.settings.clone();
            if pass != "first"
                && let Some(node) = edited.nodes.removal_mut(2)
            {
                node.removals.iter_mut().for_each(|r| r.edge = 60.0);
            }
            let (t, cpu) = (Instant::now(), cpu_s());
            r.node_thumbnails(&with.with_settings(edited), &cancel)
                .expect("thumbnails");
            println!(
                "thumbnails, {n:>2} removals, {pass:<16} wall {:6.3} s  cpu {:6.2} s",
                t.elapsed().as_secs_f64(),
                cpu_s() - cpu
            );
        }
    }
}

/// A digest of the bits of a few windows of the analysis picture (`--only=windows`): equal digests between two builds are the
/// same pixels.
fn windows(src: &PhotoSource) {
    let r = Renderer::neutral_only().expect("render thread");
    let cancel = CancelToken::new();
    let (w, h) = r.final_size(src, &cancel).expect("size");
    for (x, y) in [(w / 2 - 300, h / 2 - 300), (37, 11), (w - 700, h - 650)] {
        let area = Area {
            x: x as i64,
            y: y as i64,
            w: 640,
            h: 600,
        };
        let (picture, guide) = r.removal_window(src, area, &cancel).expect("window");
        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        for v in picture.data().iter().flatten().chain(&guide) {
            fnv(&mut digest, &format!("{:016x}", v.to_bits()));
        }
        println!("window {x},{y} digest {digest:016x}");
    }
}

fn spot(x: f64, y: f64, radius: f64) -> Value {
    json!({ "kind": "spot", "center": [x, y], "radius": radius })
}

fn main() {
    let mut only: Option<Vec<String>> = None;
    let mut files = Vec::new();
    for a in std::env::args().skip(1) {
        match a.strip_prefix("--only=") {
            Some(o) => only = Some(o.split(',').map(str::to_owned).collect()),
            None => files.push(a),
        }
    }
    let wants = |n: &str| only.as_ref().is_none_or(|o| o.iter().any(|x| x == n));
    for path in files {
        let (_session, src) = develop(Path::new(&path));
        println!("== {path}  threads {}", rayon::current_num_threads());
        if wants("thumbs") && only.is_some() {
            thumbs(&src);
            continue;
        }
        if wants("windows") && only.is_some() {
            windows(&src);
            continue;
        }
        let fresh = || {
            let r = Renderer::neutral_only().expect("render thread");
            r.navigate(src.id);
            r
        };
        let brush = |y: f64| {
            json!({ "kind": "brush", "strokes": [
                { "size": 0.005, "hardness": 1.0, "erase": false, "points": [[0.3, y], [0.7, y]] } ] })
        };
        for (name, cold, warm) in [
            ("spot", spot(0.5, 0.45, 0.004), spot(0.52, 0.46, 0.004)),
            ("mole", spot(0.5, 0.45, 0.012), spot(0.54, 0.47, 0.012)),
            ("stroke", brush(0.5), brush(0.53)),
        ] {
            if !wants(name) {
                continue;
            }
            let r = fresh();
            step(
                &r,
                &src,
                &format!("{name} cold"),
                std::slice::from_ref(&cold),
            );
            step(&r, &src, &format!("{name} warm (2nd)"), &[cold, warm]);
        }
        for (name, step_x, step_y, x0, y0) in [
            ("near", 0.012, 0.018, 0.45, 0.45),
            ("far", 0.17, 0.5, 0.15, 0.25),
        ] {
            if !wants(name) {
                continue;
            }
            let r = fresh();
            let mut list = Vec::new();
            let t = Instant::now();
            for i in 0..10 {
                let (col, row) = ((i % 5) as f64, (i / 5) as f64);
                list.push(spot(x0 + step_x * col, y0 + step_y * row, 0.004));
                step(&r, &src, &format!("{name} {}", i + 1), &list);
            }
            println!("{name} total {:.2} s", t.elapsed().as_secs_f64() - 1.5);
        }
    }
}
