#!/usr/bin/env bash
# Installs Adobe DNG Converter on a macOS runner from Adobe's own download host. Test-time tool only (docs/38 s13, docs/14).
#   install-converter.sh [VERSION]       VERSION is the one in the installer name (DNGConverter_<VERSION>.dmg); default 19_0
# DNG_CONVERTER_DIAGNOSTICS=1 also prints the installer's licence files and the option words of the build (dng-convert.yml sets it).
# Shared by `.github/workflows/dng-convert.yml` and `tools/dng-convert/ci-files.sh`.
set -euxo pipefail
version="${1:-19_0}"
dmg="${RUNNER_TEMP:-/tmp}/dngconv.dmg"
curl -sSL --retry 4 --retry-delay 10 -o "$dmg" "https://download.adobe.com/pub/adobe/dng/mac/DNGConverter_${version}.dmg"
ls -l "$dmg"
hdiutil attach "$dmg" -nobrowse -mountpoint /Volumes/dngconv
pkg=$(find /Volumes/dngconv -maxdepth 2 -name "*.pkg" | head -1)
if [ -n "$pkg" ]; then
  sudo installer -pkg "$pkg" -target / -verbose
else
  app=$(find /Volumes/dngconv -maxdepth 2 -name "*.app" | head -1)
  sudo cp -R "$app" /Applications/
fi
if [ -n "${DNG_CONVERTER_DIAGNOSTICS:-}" ]; then
  find /Volumes/dngconv -maxdepth 3 | head -50
  # What licence text does the package carry? (printed for the record; nothing is kept)
  pkgutil --expand "$pkg" /tmp/pkgx || true
  find /tmp/pkgx -maxdepth 4 \( -iname '*licen*' -o -iname '*eula*' -o -iname 'readme*' -o -iname 'Resources' \) | head -20 || true
  find "/Applications/Adobe DNG Converter.app/Contents" -maxdepth 3 \( -iname '*licen*' -o -iname '*eula*' -o -iname '*.txt' \) | head -20 || true
fi
hdiutil detach /Volumes/dngconv || true
app="/Applications/Adobe DNG Converter.app/Contents/MacOS/Adobe DNG Converter"
ls -l "$app"
defaults read "/Applications/Adobe DNG Converter.app/Contents/Info" CFBundleShortVersionString || true
if [ -n "${DNG_CONVERTER_DIAGNOSTICS:-}" ]; then
  # Which option words does this build know? (documented ones plus whatever newer builds added)
  strings -a "$app" | grep -E '^-(c|u|l|e|x|d|o|fl|p[0-9]|lossy|side|count|cr[0-9.]+|dng[0-9.]+|jxl|[a-z]+)$' | sort -u | head -80 || true
  strings -a "$app" | grep -iE 'jpeg ?xl|jxl|dng ?1\.7|1\.7\.' | sort -u | head -30 || true
fi
