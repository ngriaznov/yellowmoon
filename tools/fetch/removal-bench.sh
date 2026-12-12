#!/usr/bin/env bash
# The licence-clean data and the two inpainting models of the Object Removal fill bench (OR-02, docs/37 section 9.1), into
# testdata/removal-bench/ (git-ignored), every file checked against a SHA-256 pin. Evaluation only: nothing is committed, cached
# in CI, bundled or shipped, and Python never runs in the app or `ym`.
#
#   tools/fetch/removal-bench.sh            the photos and instance masks of the seed list
#   tools/fetch/removal-bench.sh models     the authors' code and weights of MI-GAN 512 and Big-LaMa (needs git, and gdown for MI-GAN's Google Drive file)
#   tools/fetch/removal-bench.sh --verify   check what is on disk against the pins; download nothing
#   tools/fetch/removal-bench.sh --help     this text
#
# DATA. Open Images V7 validation split: every image is listed CC BY 2.0 in validation-images-with-rotation.csv (Google disclaims
# the licence status, so the author and landing page of each image are kept in tools/eval/removal/removal-bench-images.tsv);
# the instance masks are CC BY 4.0. The photos come from the Open Images S3 mirror, the masks from the zips on storage.googleapis.com.
# The seed list (tools/eval/removal/removal-bench-composites.tsv) names ids only. Recorded in docs/validation-data.md.
# MODELS. MI-GAN (Picsart AI Research, MIT code, LICENSE-WEIGHTS MIT) and LaMa (advimman/lama, Apache-2.0 code; the Big-LaMa weights
# on Hugging Face smartywu/big-lama, card says apache-2.0). Both were trained on Places data (docs/37 section 3.6.2): bench use only.
#
# YM_TESTDATA=/path moves testdata/. Exit codes: 0 ok, 1 a download or a file failed its check, 2 usage, 127 a required tool is missing.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
testdata="${YM_TESTDATA:-$root/testdata}"
dest="$testdata/removal-bench"
seeds="$root/tools/eval/removal"
s3="https://s3.amazonaws.com/open-images-dataset/validation"
gcs="https://storage.googleapis.com/openimages"
mode="data"
verify=0
for arg in "$@"; do
  case "$arg" in
    data|models) mode="$arg" ;;
    --verify) verify=1 ;;
    -h|--help) sed -n '2,19p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "removal-bench.sh: unknown argument $arg" >&2; exit 2 ;;
  esac
done

need() { command -v "$1" >/dev/null 2>&1 || { echo "removal-bench.sh: $1 is required" >&2; exit 127; }; }
sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
fail() { echo "removal-bench.sh: $*" >&2; exit 1; }

# fetch URL DEST PIN: download unless DEST already matches PIN; refuse (and keep nothing) when the hash is wrong
fetch() {
  local url="$1" out="$2" pin="$3"
  if [ -f "$out" ] && [ "$(sha256_of "$out")" = "$pin" ]; then return 0; fi
  [ "$verify" = 1 ] && fail "$out is missing or does not match its pin"
  mkdir -p "$(dirname "$out")"
  curl -fsL --retry 4 --retry-delay 3 -o "$out.part" "$url" || { rm -f "$out.part"; fail "could not download $url"; }
  local got; got="$(sha256_of "$out.part")"
  if [ "$got" != "$pin" ]; then rm -f "$out.part"; fail "$url has SHA-256 $got, the pin is $pin; nothing was kept"; fi
  mv "$out.part" "$out"
}

if [ "$mode" = "data" ]; then
  need curl
  # metadata (the licence, author and landing page of every image come from these)
  while IFS=$'\t' read -r rel pin; do
    fetch "$gcs/$rel" "$dest/meta/$(basename "$rel")" "$pin"
  done < "$seeds/removal-bench-meta.tsv"
  # photos: background and object images
  n=0
  while IFS=$'\t' read -r id _role sha _rest; do
    [ "$id" = "image_id" ] && continue
    fetch "$s3/$id.jpg" "$dest/images/$id.jpg" "$sha"
    n=$((n + 1))
  done < "$seeds/removal-bench-images.tsv"
  echo "removal-bench.sh: $n photos match their pins"
  # instance masks: the zips holding the masks of the seed list, then only those masks
  need unzip
  while IFS=$'\t' read -r zipname pin; do
    letter="${zipname#validation-masks-}"; letter="${letter%.zip}"
    list="$(awk -F'\t' -v l="$letter" 'NR>1 && substr($5,1,1)==l {print $5}' "$seeds/removal-bench-composites.tsv" | sort -u)"
    [ -z "$list" ] && continue
    fetch "$gcs/v5/validation-masks/$zipname" "$dest/masks-zips/$zipname" "$pin"
    # shellcheck disable=SC2086
    unzip -q -o -j "$dest/masks-zips/$zipname" $list -d "$dest/masks"
  done < "$seeds/removal-bench-masks.tsv"
  echo "removal-bench.sh: masks unpacked into $dest/masks"
else
  need git; need curl; need unzip
  models="$dest/models"
  mkdir -p "$models"
  clone() { # name url commit
    if [ ! -d "$models/$1/.git" ]; then [ "$verify" = 1 ] && fail "$1 is missing"; git clone -q "$2" "$models/$1"; fi
    git -C "$models/$1" checkout -q "$3" || fail "$1 has no commit $3"
  }
  clone MI-GAN https://github.com/Picsart-AI-Research/MI-GAN.git 2b793c5ece43f4253e32d4afc257120a5deed6f5
  clone lama https://github.com/advimman/lama.git 786f5936b27fb3dacd2b1ad799e4de968ea697e7
  zipf="$models/big-lama.zip"
  fetch "https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip" "$zipf" f1b358ca24093b93a106183b98a3dea6e8ed09f3b43ea7251eb2c81e7b4575f6
  [ -f "$models/big-lama/models/best.ckpt" ] || unzip -q -o "$zipf" -d "$models"
  migan="$models/migan_512_places2.pt"
  pin=1d6087eee0aac8923ad2606be5d8caeb4824d3e4de331995e420c74e124a466a
  if [ ! -f "$migan" ] || [ "$(sha256_of "$migan")" != "$pin" ]; then
    [ "$verify" = 1 ] && fail "$migan is missing or does not match its pin"
    need gdown # pip install gdown (bench only); the authors' weights are in their Google Drive folder
    gdown -q "https://drive.google.com/uc?id=1D_YCuCgo20S2256sqpedsmENNm2WMtVY" -O "$migan.part"
    [ "$(sha256_of "$migan.part")" = "$pin" ] || { rm -f "$migan.part"; fail "migan_512_places2.pt does not match its pin"; }
    mv "$migan.part" "$migan"
  fi
  echo "removal-bench.sh: models match their pins"
fi
