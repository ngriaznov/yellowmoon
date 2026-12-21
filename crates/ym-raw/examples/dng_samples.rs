//! Debug: writes every stored sample of a DNG (all samples per pixel, even for a mosaic) as little-endian u16 next to
//! a text description. `dng_samples FILE OUT_PREFIX`.
use ym_raw::dng::{self, DngPixels, RawLayout};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut info = dng::probe(&a[1]).expect("probe");
    let cfa = info.layout.cfa().cloned();
    if cfa.is_some() {
        let n = info.samples_per_pixel as u8;
        info.layout = RawLayout::Linear {
            planes: n,
            plane_colors: vec![dng::PlaneColor::Gray; n as usize],
        };
    }
    let src = ym_raw::tiff::FileSource::open(std::path::Path::new(&a[1])).expect("open");
    let px = dng::decode_pixels(&src, &info).expect("decode");
    let DngPixels::U16(d) = px else {
        panic!("not u16")
    };
    let bytes: Vec<u8> = d.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(format!("{}.u16", a[2]), bytes).expect("write");
    let desc = format!(
        "{} {} {}\ncfa {:?}\nblack {:?}\nwhite {:?}\nscale {:?}\n",
        info.width,
        info.height,
        info.samples_per_pixel,
        cfa.map(|c| (
            c.rows,
            c.cols,
            c.plane_of,
            c.plane_colors
                .iter()
                .map(|p| format!("{p:?}"))
                .collect::<Vec<_>>()
        )),
        info.levels.black,
        info.levels.white,
        info.default_scale
    );
    std::fs::write(format!("{}.txt", a[2]), desc).expect("write");
}
