# Model card: `inpaint`, the fill model of the Object Removal node (Big-LaMa)

**2026-12-12 (OR-10).** The weights file is `big_lama.f16.safetensors` (102,753,884 bytes, SHA-256 in `SHA256SUMS`), converted by `training/inpaint/export.py` from the authors' checkpoint `big-lama` (`smartywu/big-lama` on Hugging Face, the model of `github.com/advimman/lama`). It is **the authors' model, not ours**: we did not train, fine-tune or prune it, and we change only the precision, the container and one algebraic step (every BatchNorm is folded into the convolution before it, which gives the same function at inference). It will run in `ym_ml::inpaint` (OR-11: our own pure-Rust CPU code, `docs/37-object-removal.md` §3.6, `docs/07`) when a Fill removal needs content for its hole. **The runtime is `ym_ml::inpaint` (OR-11, 2026-12-12); the Fill node that calls it is OR-12.** This folder is OR-10 (weights, conversion, oracle fixtures, release, licence).

**The weights are not in git.** They are too big. `tools/fetch/inpaint.sh` downloads them from the Yellowmoon release `models-big-lama-1` (a prerelease that is never the "latest" release) and checks the SHA-256 in `SHA256SUMS`. The app and `ym` never download anything (`AGENTS.md` rule 7). The model card, `SHA256SUMS` and the licence notices are committed. The SHA-256 in `SHA256SUMS` is that of the file `export.py` makes, which is byte-identical on every run (the `inpaint` job of `models.yml` refuses to publish a file with another hash). The build does not fetch them yet: bundling is a task of OR-11 and OR-12 (`docs/37` §15).

## Purpose

For a picture with a hole the model writes **plausible content for the hole**: it continues the surroundings, including lines that run through the hole. The Object Removal node's **Fill** method (`docs/37` §3.6) cuts a 512 × 512 crop round the hole, gives it to the network and takes its picture as the hole's coarse content; the photo's own texture and grain go on top, and a tone correction carries the grade (`docs/37` §4). The model sees only crops of about 512 px, never a whole 24 to 61 MP photo. It runs on demand, in the analysis worker, and its result is kept in memory (`docs/37` §3.1).

## What we run

The generator of LaMa ("Resolution-robust Large Mask Inpainting with Fourier Convolutions", R. Suvorov, E. Logacheva, A. Mashikhin, A. Remizova, A. Ashukha, A. Silvestrov, N. Kong, H. Goka, K. Park, V. Lempitsky, WACV 2022, arXiv:2109.07161), in its "Big LaMa" configuration (`configs/training/big-lama.yaml` of the authors' repository): a ResNet generator whose 18 residual blocks are Fast Fourier Convolutions (FFC), with 75 % of the 512 channels in the global (spectral) branch. **Only the generator is used**; the discriminator, the perceptual-loss network (ResNet-50 "resnet_pl", used for the training loss only) and the optimiser state in the checkpoint are not.

| | |
|---|---|
| Input | 4 channels, 512 × 512, NCHW: the RGB of the crop in [0, 1] with the hole's pixels set to 0, and the mask (1 = hole) |
| Output | 3 channels, 512 × 512, sigmoid, in [0, 1]; the caller keeps the known pixels |
| Layers | a 7 × 7 convolution (64 channels), three stride-2 convolutions (128, 256, then 128 local + 384 global), **18 FFC residual blocks** (two FFC units each; each unit: local 3 × 3 convolutions, a global branch with a 1 × 1 convolution, an `rfft2`, a 1 × 1 convolution on the interleaved real and imaginary channels, an `irfft2` and a 1 × 1 convolution), three transposed convolutions back to 64 channels, a 7 × 7 head. Reflection padding throughout, ReLU, no gates, no local Fourier unit (`enable_lfu: False`) |
| Spectral size for a 512 crop | 64 × 64 (the map after three halvings), so the FFT is a power of two: our radix-2 FFT (`ym-color/src/illum/fft.rs`) covers it |
| Parameters | 51,057,027 in the generator with its BatchNorm statistics; **50,934,851** after the fold (378 tensors) |
| Cost | the notes estimate 6 to 8 s at 512² on four cores (an estimate from FLOPs; the bench measured the authors' code in `docs/STATUS.md`, OR-02) |

**The architecture is in the file's header** (key `architecture`, one line of JSON; the scheme: block count, channel split, the interleaved layout of the Fourier unit, padding, activations, the input layout, 512 × 512, every tensor's name and shape) so that a Rust loader can rebuild the graph without the authors' code. `training/inpaint/folded.py` has the same graph in PyTorch (`forward`), written from that description alone.

## The conversion (`training/inpaint/export.py`)

1. The authors' `big-lama.zip` (381,428,720 bytes, SHA-256 `f1b358ca24093b93a106183b98a3dea6e8ed09f3b43ea7251eb2c81e7b4575f6`) from `https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip` (repository revision `05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9`, last modified 2023-05-09); its `big-lama/models/best.ckpt` (410,046,389 bytes, SHA-256 `fccb7adffd53ec0974ee5503c3731c2c2f1e7e07856fd9228cdcc0b46fd5d423`) is a PyTorch Lightning pickle, unpickled only after both hashes match.
2. The generator is built with the authors' code at commit `786f5936b27fb3dacd2b1ad799e4de968ea697e7` of `github.com/advimman/lama` and loaded strictly.
3. **Every BatchNorm is folded** into its convolution in f64 (inference mode, eps 1e-5), then rounded to f32. Where a BatchNorm follows the sum of two convolutions (an FFC unit's local output, `l2l + g2l`; its global output, `l2g + spectral`), the scale is applied to each addend's last linear map and the shift is the bias of one of them (`folded.py` explains this). The fold changes the function by at most **3.3 × 10⁻⁶** (synthetic picture) to **6 × 10⁻⁵** (photos) on outputs in [0, 1].
4. **Precision.** Tensors are stored as **F16**, except the first three layers (`init`, `down.0`, `down.1`) and every bias, which stay **F32** (421,763 of 50.9 M parameters, +0.8 MB). *Why:* with everything in F16 the output differed from the authors' f32 model by up to 0.18 (46 steps of 8 bits) on a photo, because the rounding of the 7 × 7 input convolution and of the first downsampling is amplified by the 18 blocks; with those layers in F32 it is up to 0.0023 (0.6 of an 8-bit step) with an RMS of about 5 × 10⁻⁵. A loader reads each tensor's dtype and computes in f32.
5. The file is written by our own writer (the library's orders the header's keys differently from process to process), so the bytes are the same on every run.

**Numbers** (`export_report.json` and the fixtures' `report.json`, OR-10, 2026-12-12; the release's run repeats them): folded f32 against the authors' f32 model, largest absolute difference 3.3 × 10⁻⁶ on a synthetic picture; shipped weights (F16 and F32 as above) against the authors' f32 model, largest 3.3 × 10⁻⁴ on the synthetic picture, and on the six photos of the oracle (release run 48978281376) between 5.5 × 10⁻⁴ and 2.9 × 10⁻³ (0.14 to 0.75 of an 8-bit step; RMS at most 5.6 × 10⁻⁵), the folded f32 graph within 1.2 × 10⁻⁴ of the authors' output. The two assets of the release `models-big-lama-1` are `big_lama.f16.safetensors` (SHA-256 `2154bf288efb2a8019748899b8cc979e8be890e880541ef3936eb772986fa520`) and `big-lama-oracle-fixtures-1.tar.zst` (96,096,772 bytes, SHA-256 `fb2e63cfd1e30fe3d942fd6ee85762aa9e033eb4d97ee266aa5dc86c4b112024`).

## Source and licence

| | |
|---|---|
| Model | LaMa, Big LaMa configuration; authors: Suvorov, Logacheva, Mashikhin, Remizova, Ashukha, Silvestrov, Kong, Goka, Park, Lempitsky (Samsung AI Center Moscow and Skolkovo Institute of Science and Technology); arXiv:2109.07161 |
| Code | `https://github.com/advimman/lama`, Apache License 2.0; the `LICENSE` file ends with the standard appendix "Copyright [2021] Samsung Research" |
| Weights | the Hugging Face repository `smartywu/big-lama` (a community mirror of the authors' file; its README credits the authors and links the original repository) with the front matter `license: apache-2.0`; the authors' own repository states no separate licence for the weights, so the Apache-2.0 of the repository is read to cover them. Read on 2026-12-12 (OR-10): the repository at the pinned commit, the mirror's README and API |
| Used by us | the generator only, converted as above; the authors' code is a **test oracle and conversion script** (`training/inpaint/`), never a dependency of a shipped crate or run by the app or `ym` |
| Not used | MI-GAN (declined by the owner, `docs/37` §11 question 6), and every model that is non-commercial or has no licence: MAT, DeepFill v2, FcF, Co-Mod-GAN, ZITS, FLUX Fill and the diffusion inpainters |
| Notice | `NOTICE` item 17 carries the Apache-2.0 notice; this folder carries it too |

Notice (Apache-2.0, section 4): this product includes the Big-LaMa weights from LaMa, Copyright 2021 Samsung Research (R. Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions", arXiv:2109.07161), from `https://github.com/advimman/lama`, licensed under the Apache License, Version 2.0 (`https://www.apache.org/licenses/LICENSE-2.0`). The weights are the authors' checkpoint with its BatchNorm layers folded into the convolutions and stored as f16 and f32 safetensors (the changes: precision, container and the fold); they were not trained or fine-tuned further.

## The licence decision (the owner, 2026-12-12) and the authors' words on the data

**The decision.** The owner accepted the weights on 2026-12-12 (`docs/37` §3.6.2 and §11 question 5: "All recommended answers are fine, go ahead"), **as MoGe-2's were accepted on 2026-12-08** and on the same grounds as Depth Anything V2-Small and SAM 2.1: the weights are Apache-2.0 by their card and their repository, the licensor's grant is judged, and the data behind it are not used or redistributed by us. The image terms of the training data could not be confirmed at the source. A written answer from the authors is optional and is not a gate.

**What the authors say about the training data** (we use none of it; we have downloaded none of it):

- The paper (arXiv:2109.07161, read on 2026-12-12), section 3.4 "Teaser model: Big LaMa": "Big LaMa-Fourier differs from LaMa-Fourier in three aspects: the depth of the generator; the training dataset; and the size of the batch. It has 18 residual blocks, all based on FFC, resulting in 51M parameters. **The model was trained on a subset of 4.5M images from Places-Challenge dataset [66].** Just as our standard base model, the Big LaMa was trained only on low-resolution 256 × 256 crops of approximately 512 × 512 images. ... It was trained on eight NVidia V100 GPUs for approximately 240 hours." Reference [66] is B. Zhou et al., "Places: A 10 million image database for scene recognition".
- The authors' README: "The best model (Places2, Places Challenge)" with the download of `big-lama.zip`, and "Places365-Challenge: Train(476GB) from High-resolution images (to train Big-Lama)"; the training configuration shipped in the zip (`config.yaml`) reads its images from a private folder of the authors' (`inpainting_data_root_large`), so the exact subset is not published.
- The Places365 README (not re-read here; quoted in `docs/37` §3.6.2) says its pretrained models "can be used under the Creative Common License (Attribution CC BY)" and that "The copyright of all the images belongs to the image owners".

**What we have not checked:** the terms of the Places data at their source (`places2.csail.mit.edu` could not be opened; a search result calls them academic research and education, which we did not read at the source). **Yellowmoon has not downloaded, used or redistributed any image of the Places datasets**; this product contains no training data. The model card of the checkpoint is the authors' to keep correct.

## Fixtures

The oracle fixtures (`big-lama-oracle-fixtures-1.tar.zst`, a second asset of the release, never committed) hold the authors' outputs on six public photos (CC0 or public domain, listed with their SHA-256 in `training/inpaint/oracle_photos.json`) with hand-drawn holes, and the activations of one photo at six places (after the downsampling, inside a Fourier unit, after blocks 0, 8 and 17, after the first upsampling, before the head). The format is documented at the top of `training/inpaint/oracle.py`. Fetch them with `tools/fetch/inpaint.sh --fixtures` into `testdata/inpaint/oracle-1/`.
