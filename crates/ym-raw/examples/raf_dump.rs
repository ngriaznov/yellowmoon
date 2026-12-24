//! Prints what the RAF reader says about a file as JSON and, when the strip can be decoded, writes
//! the samples as little-endian `u16` (for `tools/oracle/raf_compare.py`).
//!
//! ```text
//! cargo run -p ym-raw --release --example raf_dump -- FILE.RAF OUT.bin
//! ```

use std::process::ExitCode;

use ym_raw::decode::decode;
use ym_raw::metadata::probe;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [file, out] = &args[..] else {
        eprintln!("usage: raf_dump FILE.RAF OUT.bin");
        return ExitCode::from(2);
    };
    let meta = match probe(file) {
        Ok(meta) => meta,
        Err(error) => {
            println!("{}", serde_json::json!({ "error": error.to_string() }));
            return ExitCode::FAILURE;
        }
    };
    let decoded = decode(file).map(|image| {
        image.data.as_u16().map(|plane| {
            let bytes: Vec<u8> = plane.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(out, bytes).expect("write the samples");
        })
    });
    println!(
        "{}",
        serde_json::json!({
            "raf": meta.raf,
            "black": meta.black,
            "white": meta.white,
            "wb_as_shot": meta.wb_as_shot,
            "orientation": meta.orientation,
            "model": meta.model,
            "make": meta.make,
            "iso": meta.iso,
            "lens": meta.lens_model,
            "decoded": decoded.is_ok(),
            "decode_error": decoded.err().map(|e| e.to_string()),
        })
    );
    ExitCode::SUCCESS
}
