# Install, first run and updates

## Which Macs work

- macOS 14 or later.
- Apple silicon or Intel. Among Intel Macs, that means the ones macOS 14 runs on. Apple keeps [the list of Macs that run macOS 14](https://support.apple.com/en-us/105113). It includes most models from 2018 onwards and the 2017 iMac Pro.
- The automatic grading by **Apple Intelligence** needs more: Apple silicon, macOS 27, and Apple Intelligence switched on. Everything else works without it.

## Install

Choose one way.

**From the download page.** Get the `.dmg` from [the releases page on GitHub](https://github.com/ngriaznov/yellowmoon/releases), open it and drag Yellowmoon to Applications.

**With Homebrew**, a program that installs software from Terminal:

```sh
brew tap ngriaznov/yellowmoon https://github.com/ngriaznov/yellowmoon
brew install --cask yellowmoon
```

## The first time you open it

Yellowmoon is not checked by Apple, so macOS warns you the first time.

On macOS 15 or later:

1. Open Yellowmoon. When the warning appears, click **Done**.
2. Open **System Settings › Privacy & Security**, scroll to **Security**, and click **Open Anyway**.
3. Confirm. If macOS asks again, choose **Open Anyway**.

On macOS 14, Control-click Yellowmoon in Applications, choose **Open**, then **Open**.

If you are comfortable with Terminal, this does the same:

```sh
xattr -dr com.apple.quarantine /Applications/Yellowmoon.app
```

## Updates

Yellowmoon looks for a new version shortly after it starts and then every hour. It downloads it in the background. When it is ready, **Update ready** appears at the top right. Press it to restart into the new version. If you are exporting, the restart waits until the export has finished.

To look now, choose **Yellowmoon › Check for Updates…**. To stop the automatic checks, turn off **Check for updates automatically** in Preferences (⌘,).

## Looks from ARRI

Yellowmoon comes with two looks, **Neutral** and **Signature**. Signature is the default at the start.

Yellowmoon also imports ARRI Look Library files. ARRI publishes them for free. Yellowmoon cannot include them, so you download them from ARRI and the app does the rest.

1. Choose **Looks › Import ARRI Looks…**, or press **Import →** on the start screen.
2. **Choose** the packages you want. The LogC4 Look Library is already ticked. The older LogC3 packages are one click further.

   ![The look import wizard at step 1, choosing which packages to import](../images/guide/import-looks.png)

3. **Get the files.** Press the button that opens ARRI's page and download there. Turn on **Watch my Downloads folder** and Yellowmoon notices the zip when it arrives (macOS asks for permission). You can also drop the zip or folder onto the window, or use **Choose file…**.
4. **Recognise.** Yellowmoon shows what it found. If a file is not what you chose, it says so.
5. **Import**, then **Finish**. Pick the default look, and move the zip to the Trash or keep it.

The import copies only the look files. ARRI's display LUT packages are not imported, because Yellowmoon makes its own display picture. Importing the same package twice adds nothing twice.

## Your own look files

Choose **Looks › Import LUTs and look files…**. It takes `.cube` files (a LUT is a table that changes colours) and ARRI look files (`.alf4`, `.alf4c`, `.aml`).

For a `.cube` file Yellowmoon may ask **What does this LUT expect as input?** The answers are LogC4, LogC3 and LogC3 · Rec.709. If you are not sure, choose LogC4; most new LUTs expect it. Imported files appear under **Your LUTs** on the Look tab.

If a look file is moved or changed, the app says **File missing or changed. Import again.**
