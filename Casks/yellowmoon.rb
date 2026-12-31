cask "yellowmoon" do
  version "0.4.2"
  sha256 "b83158bacf91e1fcd9a5e2bac0a0c6dcf8c05f1b6d5aafda2412f7aca8e04dd0"

  url "https://github.com/ngriaznov/yellowmoon/releases/download/v#{version}/Yellowmoon_#{version}_universal.dmg"
  name "Yellowmoon"
  desc "Cinema colour for raw files"
  homepage "https://github.com/ngriaznov/yellowmoon"

  livecheck do
    url :url
    strategy :github_latest
  end

  auto_updates true
  depends_on macos: ">= :sonoma"

  app "Yellowmoon.app"
  binary "#{appdir}/Yellowmoon.app/Contents/MacOS/ym"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-doctor.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-film-list.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-film.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-grade.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-info.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-lenses-list.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-lenses.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-looks-bake.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-looks-default.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-looks-import.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-looks-list.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-looks-verify.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-looks.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-presets-export.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-presets-import.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-presets-list.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-presets-remove.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-presets-save.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-presets.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-render.1"
  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym.1"

  zap trash: [
    "~/Library/Application Support/app.yellowmoon",
    "~/Library/Caches/app.yellowmoon",
    "~/Library/Preferences/app.yellowmoon.plist",
    "~/Library/Saved Application State/app.yellowmoon.savedState",
    "~/Library/WebKit/app.yellowmoon",
  ]

  # Yellowmoon ships without an Apple Developer ID (Mykyta, 2026-10-15; docs/16, README "Allow Yellowmoon to open").
  caveats <<~EOS
    Yellowmoon is not signed with an Apple Developer ID. If macOS refuses to open it,
    run once:
      xattr -dr com.apple.quarantine /Applications/Yellowmoon.app
    or allow it in System Settings > Privacy & Security > Open Anyway.
  EOS
end
