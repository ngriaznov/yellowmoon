# env.sh: sourced by the shell tools (not by your shell). Variables: RG_WORK (required: your local work folder), YM (the ym binary, default ym on PATH), YELLOWMOON_DATA (your own setting, passed through).
#   K     the toolkit folder (the parent of tools/), found from this file; read-only.
#   RG_WORK  the local work folder: raws.txt (lines "<pair> <path to the raw file>"), refs/, base/<pair>-base.jpg, optional pairs.md, the run folders, examples.json, calibration renders.
#   YM    the renderer. Build it with `cargo build --release -p ym-cli` (binary target/release/ym in the repository) and give its path; default is `ym` on PATH.
#   YELLOWMOON_DATA  the Object and Depth masks need the SAM 2.1 and Depth Anything weights there; set it yourself, the tools only pass it through.
#   RUN   a name for one agent's run (default "run"); outputs go to $RG_WORK/$RUN/<pair>/, so two runs (sonnet, haiku, ...) never clash.
#         Give it as the environment variable (RUN=sonnet tools/render.sh ...) or the last argument of render.sh / mask.sh.
K=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -n "$RG_WORK" ] || { echo "RG_WORK is not set: set it to your local work folder (raws.txt, refs/, base/ and the run folders)." >&2; exit 2; }
[ -d "$RG_WORK" ] || { echo "RG_WORK is not a folder: $RG_WORK" >&2; exit 2; }
RG_WORK=${RG_WORK%/}
YM=${YM:-ym}
command -v "$YM" > /dev/null || { echo "YM is not an executable: $YM (build it with: cargo build --release -p ym-cli; the binary is target/release/ym)" >&2; exit 2; }
RUN=${RUN:-run}
raw_of() {
  [ -f "$RG_WORK/raws.txt" ] || { echo "$RG_WORK/raws.txt not found" >&2; return 0; }
  grep "^$1 " "$RG_WORK/raws.txt" | cut -d' ' -f2
}
