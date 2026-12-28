# Problems, answers and privacy

## Opening

**macOS says it cannot check Yellowmoon.** This is normal the first time. See [the first time you open it](install.md#the-first-time-you-open-it).

**This isn't a raw file Yellowmoon can open. It opens ARW, DNG and RAF files.** Choose the raw file, not the JPEG beside it.

**This file is empty.** or **This file is incomplete: it ends before its picture does.** or **This file is damaged.** Copy it from the card again, or skip it.

**Yellowmoon can't find this file any more.** It was moved or renamed, or its drive was disconnected. Connect the drive and open it again.

**macOS didn't let Yellowmoon open this file** or **can't read the folder.** Open **System Settings › Privacy & Security** and allow access (**Files and Folders**, or **Full Disk Access**). Then try again.

**Pixel-shift ARQ files aren't supported.** Open the single ARW frames.

**ARW 6.0 compressed files from the A7 V and A7R VI aren't supported yet.** Use Lossless files from these cameras.

**This Fujifilm camera's raw files are not supported.** See [Fujifilm cameras](opening-photos.md#fujifilm-cameras).

## Colour and looks

**The colours look off.** Look at **RAW › Camera**. A **stand-in** profile means an estimate. Set the white balance with **Pick white** (W).

**File missing or changed. Import again.** A look file has moved. Import it again.

**This package has only display renderings.** You downloaded one of ARRI's display LUT packages. Get a Look Library package instead.

## Speed and memory

**Rendering on the CPU**, or a note that the graphics card stopped working: the picture is still correct, only slower. Quit and open Yellowmoon again; if it persists, report it.

**Your Mac is short of memory, so Yellowmoon paused background work.** Close other apps.

**There is not enough memory to render this photo at full size.** Close other apps, or export a smaller size.

## Saving and exporting

**Yellowmoon can't reach** a folder or drive: check that the drive is connected, then export again.

**Couldn't save** a preset, album or your preferences: check that you may save in that folder and that the disk has free space.

**An export is running.** Choose **Keep exporting**, or **Stop export and close**.

**The DNG looks dark in another program.** See [the DNG export](export.md#the-dng-export).

## Automatic grading

**Claude Code** or **Antigravity** says **Not signed in** or **Update needed**: sign in, or update the program, in Terminal. Until then, Default Auto is used. If Reference Grade cannot be added, choose one of the two in **Preferences › Auto grading**.

## Updates

**Yellowmoon couldn't check for updates.** Check your internet connection and try again. You can also download the newest version from [the releases page](https://github.com/ngriaznov/yellowmoon/releases).

## Still stuck

Choose **Help › Report a Problem…**. It opens a form on GitHub and offers to copy the report of `ym doctor`, which has no photos and no file names. Do not attach private photos unless you want them to be public.

## Privacy

Yellowmoon has no telemetry, no analytics and no crash reports. It does not upload your photos. The models it uses for masks, removal, faces and noise come with the app and run on your Mac.

The network is used only in these cases:

| When | Who connects | What for |
|---|---|---|
| Update checks and downloads | Yellowmoon | Reading the newest version and downloading it from GitHub. You can turn the automatic checks off. |
| You click a link or **Report a Problem…** | Your web browser | ARRI's look page, GitHub. |
| You chose **Claude Code** for Auto grading or Reference Grade | Claude Code | Small copies of photos and instructions, with your sign-in. |
| You chose **Antigravity** | Antigravity | The same, to Google, which may keep and review them unless you opt out. |
| You install with Homebrew | Homebrew | Downloading the app. |

**Apple Intelligence** runs on your Mac and sends nothing. **Default Auto** sends nothing.

Claude Code and Antigravity are separate programs with their own rules about what they keep. Read them before you send photos of other people.

To see whether Claude Code and Antigravity are installed and signed in, Yellowmoon runs them briefly, for example when you open Preferences or run `ym doctor`. No photos are sent for that. Once you choose one for Auto grading, it is used for each photo you open, until you choose Default Auto again.

Exported pictures carry camera data, your settings and, unless you turn it off, the GPS position. See [What is written into the file](export.md#what-is-written-into-the-file).
