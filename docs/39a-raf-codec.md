# 39a · The compressed RAF stream

This is the description of Fujifilm's compressed raw data, lossless and lossy, that `ym_raw::raf` is written from (`docs/39-fuji-raf.md` section 2.2, step 1). It is meant to be complete: an engineer who has seen no other decoder should be able to produce every sample exactly. If something here is missing or unclear, ask, and this text is corrected.

All arithmetic is in integers. "Division" of non-negative integers rounds down. `x >> n` is used only on non-negative values.

## 0. Provenance

- **Read to understand the format:** the prose record `crates/raw/docs/raf-compression.md` of github.com/storytold/craft-libs (MIT or Apache-2.0); Fabian's post "How does lossless compression in Fuji RAF files work?" (capnfabs.net/posts/fuji-raf-compression-algorithm/); and, for the exact numbers the prose does not give, the file `src/decoders/fuji_compressed.cpp` of LibRaw (LGPL-2.1 or CDDL-1.0).
- **What was taken:** facts of the format only. No code, pseudo-code, names, comments or order of presentation. The terms below (block, band, track, slot, pass, cell, fine quantizer, the compass names of the neighbors) are ours.
- **Checked against:** this text was compared sample for sample with LibRaw 0.22.2 (through `rawpy`, as a black box) on two whole blocks of each of 16 CC0 files of raw.pixls.us (X-Trans lossless and lossy at 14 bits; Bayer RGGB lossless and lossy at 14 bits and lossy at 16 bits): 32 blocks, no differences.
- **LibRaw and rawler are test oracles only** (`tools/oracle`, CI). No shipped crate depends on them, and the decoder is not derived from their source.

## 1. Words used here

| Word | Meaning |
|---|---|
| mosaic | the sensor array, `height` rows by `width` columns, one sample per place |
| `bits` | sample depth: 12, 14 or 16 |
| `M` | largest sample value, `2^bits - 1` |
| block | a vertical stripe of the mosaic, 768 columns wide, coded as its own stream |
| band | 6 consecutive mosaic rows. Each block is coded band by band, top to bottom |
| track | a one-dimensional row of samples of one colour, built by the coder for one band |
| slot | an index into a track, `0 .. N-1` |
| `N` | slots in a track: **512 for X-Trans, 384 for Bayer** |
| pass | one of the six steps of a band; each pass codes two tracks together |
| `q` | quantizer value of a band (0 to 255); 0 means lossless |
| cell | one pair of running statistics `(sum, count)` |

## 2. Where the stream is, and the header

The stream is the strip of the CFA block: it starts at (CFA block offset) + (value of private tag 0xF007) and has the length of tag 0xF008 (`docs/39` section 2). Every offset in this document is from the start of the stream. Every multi-byte integer in the stream is **big-endian**. The container's compression mode (byte 108 of the RAF) is 2 (lossless) or 3 (lossy); it is what says the strip is compressed. Do not guess it from the first bytes: uncompressed data can begin with the same two bytes.

The header is 16 bytes.

| Offset | Size | Field | Valid | Check against the container |
|---|---|---|---|---|
| 0 | 2 | signature | `0x49 0x53` | |
| 2 | 1 | lossless flag | 1 lossless, 0 lossy | mode 2 needs 1, mode 3 needs 0 |
| 3 | 1 | sensor | 16 X-Trans, 0 Bayer | must agree with the CFA tag (0x0131 present, or a Bayer pattern) |
| 4 | 1 | bits | 12, 14 or 16 | equals tag 0xF003 |
| 5 | 2 | height | `6 <= height <= 16386`, a multiple of 6 | equals tag 0xF002 |
| 7 | 2 | padded width | `blocks * 768` | |
| 9 | 2 | width | `768 <= width <= 16896`, a multiple of 24; `0 <= padded width - width < 768` | equals tag 0xF001 |
| 11 | 2 | block width | 768, no other value | |
| 13 | 1 | blocks | `1 ..= 16`, equals `padded width / 768` | |
| 14 | 2 | bands | equals `height / 6` (so `1 ..= 2731`) | |

Example, a 40 MP X-Trans lossless file: `49 53 01 10 0e 14 4c 21 00 1e c0 03 00 0b 03 62` is lossless, X-Trans, 14 bits, height 5196, padded width 8448, width 7872, block width 768, 11 blocks, 866 bands.

The upper limits on height and width are limits for safety, taken from what the known cameras need.

## 3. Tables, and where the first block begins

1. **Block sizes**, at offset 16: `blocks` values of 4 bytes, the length in bytes of each block's stream. The table is padded to a multiple of 16 bytes: it occupies `T1 = round_up(4 * blocks, 16)` bytes.
2. **Quantizers, lossy files only**, at offset `16 + T1`: one run of bytes per block, in block order. Each run is `Lq = round_up(bands, 16)` bytes long. Byte `j` of run `i` is `q` for band `j` of block `i`; bytes past `bands` are padding. The table occupies `T2 = blocks * Lq` bytes. Lossless files have no such table (`T2 = 0`), and `q = 0` everywhere.
3. **Block streams**, back to back with no padding between them, the first at `16 + T1 + T2`. Block `i` begins after the sizes of blocks `0 .. i-1`.

Every block stream must lie inside the strip. A block's stream may end with bytes that no sample uses: camera files pad each one to a multiple of 16 bytes (do not require it).

## 4. Geometry

Block `i` covers mosaic columns `768*i ..`. All blocks but the last are 768 columns wide; the last covers `width - 768*(blocks-1)` columns. **All blocks are coded at the full 768 columns**: the last block is decoded completely (the decoder's state depends on every sample), and columns past `width` are then thrown away.

Band `b` covers mosaic rows `6b .. 6b+5`.

The blocks are independent: each has its own bit stream, tracks and statistics. They can be decoded in parallel.

### 4.1 Tracks

In each band the coder works on twelve tracks of `N` slots: three red `r0 r1 r2`, six green `g0 g1 g2 g3 g4 g5`, three blue `b0 b1 b2`.

Each colour also has two **history tracks**, the last two tracks of that colour from the band above. In order from oldest to newest, the tracks of a colour therefore form one sequence:

| Colour | Sequence (history first) |
|---|---|
| red | `hr1 hr2`, `r0 r1 r2` |
| green | `hg4 hg5`, `g0 g1 g2 g3 g4 g5` |
| blue | `hb1 hb2`, `b0 b1 b2` |

The **previous** track of any track is the one before it in its sequence, and the **second previous** is the one before that. So the previous track of `r0` is `hr2` and its second previous is `hr1`; the previous track of `r1` is `r0` and its second previous is `hr2`.

At the end of a band, the last two tracks of each colour become the history of the next band: `hr1, hr2 := r1, r2`; `hg4, hg5 := g4, g5`; `hb1, hb2 := b1, b2`. Nothing else is carried from the tracks. **For the first band of a block, all history tracks are all zeros.**

### 4.2 Edges

A track has two virtual slots, `-1` and `N`, that are read as neighbors and are never coded. For a track `T` with previous track `U`:

`T[-1] = U[0]` and `T[N] = U[N-1]`.

`U` is always complete by the time `T` is worked on (section 5), so these are its final values: set them just before the pass that works on `T`, not at the start of the band.

The only virtual slots ever read are those of the track being decoded and of its previous track. For `r0`, `g0` and `b0` the previous track is a history track, and its virtual slots are the ones it had as a band track, taken from the history track before it: `hr2[-1] = hr1[0]` and `hr2[N] = hr1[N-1]`, and the same for `hg5` (from `hg4`) and `hb2` (from `hb1`). In the first band these are all zero.

There is no special rule at the top of the block: the zero history does that work. There is no special rule at block borders: a block never reads another block.

### 4.3 X-Trans: from tracks to the mosaic

The mosaic colour at `(row, col)` is entry `35 - ((row mod 6) * 6 + col mod 6)` of the 36 bytes of tag 0x0131, with 0 red, 1 green, 2 blue. For each row `r` of the band (0 to 5) and each column `x` of the block (0 to 767):

- the colour `c` is the colour at mosaic place `(6b + r, 768i + x)`;
- the track is `g<r>` for green, `r<r div 2>` for red, `b<r div 2>` for blue;
- the slot is `2 * (x div 3)` if `x mod 3 == 0`, and `2 * (x div 3) + 1` if `x mod 3` is 1 or 2.

The mosaic sample is the value of that track at that slot.

Every compressed X-Trans file seen has this arrangement in the top-left 6x6 places (rows from top): `GGRGGB`, `GGBGGR`, `BRGRBG`, `GGBGGR`, `GGRGGB`, `RBGBRG`. With it, no two mosaic places use the same slot of a track, no mosaic place uses an interpolated slot (section 5), and every coded slot belongs to exactly one mosaic place: the slots no place uses are exactly the interpolated ones. An encoder can therefore gather a mosaic by the same rule. Of the 36 shifts of the pattern, this also holds for one other arrangement (`GBGGRG`, `GRGGBG`, `BGBRGR`, `GRGGBG`, `GBGGRG`, `RGRBGB`) and for no third one.

### 4.4 Bayer: from tracks to the mosaic

For row `r` of the band and column `x` of the block, with `c` the colour there (both greens of the pattern are "green"): the track is `g<r>` for green, `r<r div 2>` for red, `b<r div 2>` for blue, and the slot is `x div 2`. Every slot of every track is coded and used. The rule works for any 2x2 Bayer pattern.

## 5. Order of decoding

The bands of a block are decoded in order, and all their bits follow each other in the block's one stream with no alignment between bands, passes or samples.

A band is six passes. Each pass works on a first track `A` and a second track `B`, and uses one of three **statistics sets** (section 8):

| Pass | A | B | Set |
|---|---|---|---|
| 0 | `r0` | `g0` | 0 |
| 1 | `g1` | `b0` | 1 |
| 2 | `r1` | `g2` | 2 |
| 3 | `g3` | `b1` | 0 |
| 4 | `r2` | `g4` | 1 |
| 5 | `g5` | `b2` | 2 |

The order of the passes and the pairs are the same for X-Trans and Bayer.

Within a pass, the even slots run ahead of the odd ones. The pass is a sequence of `N/2 + 4` steps, numbered `s = 0, 1, ...`. In step `s`:

1. if `2s < N`: do even slot `2s` of `A`, then even slot `2s` of `B`;
2. if `s >= 4`: do odd slot `2s - 7` of `A`, then odd slot `2s - 7` of `B`.

So even slots 0, 2, 4, 6 and 8 of both tracks are done before odd slot 1; from then on the order is `A[even p], B[even p], A[p-7], B[p-7]`; the last four steps have odd slots only (`N-7`, `N-5`, `N-3`, `N-1`).

"Do" a slot means either **decode** it (read bits, sections 6 to 8) or **interpolate** it (no bits, section 6.3). Odd slots are always decoded. Bayer even slots are always decoded. X-Trans even slots:

| Track | Even slot `p` is interpolated when | otherwise |
|---|---|---|
| `r0` | always | |
| `g0` | never | decoded |
| `g1` | never | decoded |
| `b0` | always | |
| `r1` | `p mod 4 == 0` | decoded (`p mod 4 == 2`) |
| `g2` | always | |
| `g3` | never | decoded |
| `b1` | `p mod 4 == 2` | decoded (`p mod 4 == 0`) |
| `r2` | `p mod 4 == 2` | decoded (`p mod 4 == 0`) |
| `g4` | never | decoded |
| `g5` | always | |
| `b2` | `p mod 4 == 0` | decoded (`p mod 4 == 2`) |

## 6. Predictors

The neighbors of slot `p` of track `T` are named as follows, with `U` the previous track and `V` the second previous:

| Name | Sample |
|---|---|
| W | `T[p-1]` |
| E | `T[p+1]` |
| NW | `U[p-1]` |
| N | `U[p]` |
| NE | `U[p+1]` |
| NN | `V[p]` |

`p-1` and `p+1` may be the virtual slots of section 4.2. All neighbors have their value by the time they are read.

### 6.1 Even slots

Uses NW, N, NE, NN (never W or E). Let `dW = |NW - N|`, `dU = |NN - N|`, `dE = |NE - N|`.

- if `dW > dU` and `dW > dE`: `S = NN + NE + 2*N`
- else if `dE > dW` and `dE > dU`: `S = NN + NW + 2*N`
- else: `S = NE + NW + 2*N`

The comparisons are strict. The prediction is `P = S >> 2`.

### 6.2 Odd slots

Uses W, E, NW, N, NE.

- if (`N > NW` and `N > NE`) or (`N < NW` and `N < NE`): `P = (W + E + 2*N) >> 2`
- else: `P = (W + E) >> 1`

(At odd slot `N-1`, E is the virtual slot `T[N]`.)

### 6.3 Interpolated slots

The value is the even prediction `P` of section 6.1. No bits are read, no correction is added, no statistics change.

## 7. Contexts and quantizers

A quantizer is a number `q >= 0`. It fixes everything in this section.

| Quantity | Value |
|---|---|
| step | `2q + 1` |
| range `R` | `(M + 2q) div (2q + 1) + 1` |
| code bits `B` | the smallest `B` with `2^B >= R` |
| unary limit `L` | `4 * bits - B - 1` |
| thresholds | `T1 = 3q + 18`, `T2 = 5q + 67`, `T3 = 7q + 276` |
| initial sum | `max(2, (R + 32) div 64)` |

The thresholds do not depend on the bit depth (with `bits >= 12` and `q <= 255` they are always below `M`, so no clamping is ever needed).

| bits | q | R | B | L | initial sum |
|---|---|---|---|---|---|
| 12 | 0 | 4096 | 12 | 35 | 64 |
| 14 | 0 | 16384 | 14 | 41 | 256 |
| 16 | 0 | 65536 | 16 | 47 | 1024 |
| 14 | 1 | 5462 | 13 | 42 | 85 |
| 14 | 2 | 3278 | 12 | 43 | 51 |
| 14 | 4 | 1822 | 11 | 44 | 28 |

### 7.1 Level of a difference

For a difference `d` between two neighbors, under quantizer `q`:

| `|d|` | level |
|---|---|
| `<= q` | 0 |
| `q < |d| < T1` | 1 |
| `T1 <= |d| < T2` | 2 |
| `T2 <= |d| < T3` | 3 |
| `>= T3` | 4 |

The level has the sign of `d`.

### 7.2 Which quantizer a sample uses (lossy only matters)

Each decoded sample has an **activity** `D`:

- even slot: `D = |NN - N| + |NW - N|`
- odd slot: `D = |N - NW| + |NW - W|`

With `q` the quantizer of the band (from the table of section 3), the sample uses:

| Condition, tested in order | Quantizer used | Statistics table |
|---|---|---|
| `q >= 1` and `D <= 5` | 0 | fine 0 |
| `q >= 2` and `D == 6` | 1 | fine 1 |
| `q >= 3` and `D == 7` | 2 | fine 2 |
| otherwise | `q` | main |

So smooth places are coded more finely than the rest of the band. When `q = 0` (every lossless file, and any lossy band with `q = 0`) only the main table is used, with quantizer 0.

Call the chosen quantizer `u`. Its step, range, `B`, `L` and thresholds are used for everything below: the context, the code and the reconstruction.

### 7.3 Context

Form two levels `a` and `b` with `u`'s thresholds:

| Slot | a | b |
|---|---|---|
| even | level of `N - NN` | level of `NW - N` |
| odd | level of `N - NW` | level of `NW - W` |

The signed context is `k = 9a + b` in the main table and `k = 3a + b` in a fine table. The cell is number `|k|`, and `k` also gives the direction of the correction (section 9).

The main table has **41 cells** (`|9a + b| <= 40`). Each fine table has **5 cells**: a fine table is only used when `D <= 7`, where `|a|, |b| <= 1`, so `|3a + b| <= 4`.

## 8. Statistics

Each of the three statistics sets holds two independent groups, one for even slots and one for odd slots. Each group holds a main table (41 cells) and three fine tables (fine 0, 1, 2; 5 cells each). That is all the adaptive state: the two tracks of a pass use the same set.

| When | What is set to `(initial sum, 1)` |
|---|---|
| start of a block | every cell of every set: main cells with the initial sum of the first band's `q`, fine table `u` with the initial sum of quantizer `u` |
| start of a band whose `q` differs from the `q` of the band above (lossy) | every main cell of every set, with the initial sum of the new `q` |

Fine tables are **never** reset inside a block. In a lossless file nothing is reset inside a block. Statistics carry over from band to band otherwise.

## 9. Decoding one sample

### 9.1 Bits

The block stream is read bit by bit, **most significant bit of each byte first**. A multi-bit number is read most significant bit first. Reading 0 bits gives 0.

### 9.2 The code

1. **Unary prefix.** Count the 0 bits up to the next 1 bit, and consume that 1 too. Call the count `z`.
2. If `z < L`: take the cell `(sum, count)` and let `n` be the smallest `n` in `0 ..= 15` with `count * 2^n >= sum` (15 if there is none). Read `n` bits as `low`. The code is `c = z * 2^n + low`.
3. Otherwise (**escape**): read `B` bits as `x`. The code is `c = x + 1`.

`c` must satisfy `c < R`; if not, the data is damaged.

The camera writes the escape as exactly `L` zeros and a one (no longer prefix was seen in any file). A decoder takes the escape for any `z >= L`.

### 9.3 Sign

`e = c div 2` if `c` is even, `e = -((c + 1) div 2)` if `c` is odd. So codes 0, 1, 2, 3, 4 mean 0, -1, 1, -2, 2.

### 9.4 Update of the cell

In this order, after `n` has been taken from the old values:

1. `sum := sum + |e|`
2. if `count == 64`: `sum := sum >> 1`, `count := count >> 1`
3. `count := count + 1`

### 9.5 The sample

1. `v = P + e * step` if the signed context `k >= 0`, `v = P - e * step` if `k < 0`.
2. Wrap, once: if `v < -u`, add `R * step`; else if `v > M + u`, subtract `R * step`.
3. Clamp to `0 ..= M`.

The clamped `v` is the value of the slot, both for later predictions and for the mosaic.

## 10. Lossy, in one place

- The container mode is 3 and the header's flag is 0.
- There is a quantizer per block and band (section 3). It sets step, range, `B`, `L`, thresholds and initial sum (section 7).
- Smooth samples use the finer quantizers 0, 1 and 2 (section 7.2), with their own small tables that live through the whole block (section 8).
- When `q` changes from one band to the next, only the main tables are reset. Tracks, history and fine tables stay.
- The reconstruction is `P +- e * step` (section 9.5). There is no other scaling: the decoded mosaic is already in the sensor's units, with the file's black level and white.

## 11. 12, 14 and 16 bits

Only `M` changes, and with it `R`, `B`, `L` and the initial sums (section 7). Track lengths, thresholds, the halving point 64, the limit 15 of `n` and all the rules are the same. (Camera files have been checked at 14 and 16 bits, lossless and lossy; the 16-bit lossless ones are GFX 100 and GFX100 II files, checked with the decoder written from this text, 0 differences against LibRaw. No compressed 12-bit file has been checked: it follows from the rules and needs a test file.)

## 12. What a robust decoder must check

Each failure is an error (`Corrupt`), never a panic, and no allocation is sized from an unchecked field.

- The strip lies inside the file and holds at least the 16-byte header.
- Every header field, as in section 2, and its agreement with the container.
- The size table and the quantizer table fit inside the strip.
- `16 + T1 + T2 + sum of block sizes <= strip length`, computed without overflow (each size is up to `2^32 - 1`).
- The CFA is one that section 4 can gather: an X-Trans table that is one of the two arrangements of section 4.3, or a 2x2 Bayer pattern.
- A read past the end of a block's stream is an error. So a unary prefix cannot run on: it ends at a 1 bit or at the end of the block. A faster bit reader that looks ahead may see zeros past the end, but using them is an error.
- Every code satisfies `c < R`.
- A context index is inside its table (it is, by construction).
- Every `q` from 0 to 255 is legal. All sums stay small: `sum` is below `2^31` for any input, since `|e| <= 2^15` and a cell is halved every 64 samples.

## 13. Worked example

This is a synthetic start of a block: **X-Trans, 14 bits, lossless**, first band, pass 0 (`A = r0`, `B = g0`, set 0). `M = 16383`, `R = 16384`, `B = 14`, `L = 41`, initial sum 256. History tracks are all zeros.

The block stream begins with these 13 bytes:

```
01 d0 7d 87 bc 7e 47 c6 1e 88 10 8d c0
```

As bits, split by sample:

| # | Slot | Bits |
|---|---|---|
| 1 | `g0[0]` | `0000000 1 11010000` |
| 2 | `g0[2]` | `0 1 1111011000` |
| 3 | `g0[4]` | `0 1 1110111100` |
| 4 | `g0[6]` | `0 1 1111100100` |
| 5 | `g0[8]` | `0 1 1111000110` |
| 6 | `r0[1]` | `000 1 11101000` |
| 7 | `g0[1]` | `1 00000010` |
| 8 | `g0[10]` | `000 1 0001101110` |

(In each row: the `z` zeros, the closing 1, then the `n` low bits. The last 5 bits of byte 13 are not used by these samples.)

**Steps 0 to 3** (`s = 0..3`): each does the even slot of `r0` (interpolated: everything above is zero, so 0, no bits) and then the even slot of `g0` (decoded). **Step 4** does `r0[8]`, `g0[8]`, then the first odd slots `r0[1]`, `g0[1]`. **Step 5** does `r0[10]` (interpolated, 0), `g0[10]`, then `r0[3]`, `g0[3]`.

The even samples of `g0` have N = NW = NE = NN = 0: all differences are zero, so `S = 0`, `P = 0`, `a = b = 0`, `k = 0`, cell 0 of the even group.

| Slot | cell before | n | z, low | c | e | cell after | value |
|---|---|---|---|---|---|---|---|
| `g0[0]` | (256, 1) | 8 | 7, 208 | 2000 | +1000 | (1256, 2) | 1000 |
| `g0[2]` | (1256, 2) | 10 | 1, 984 | 2008 | +1004 | (2260, 3) | 1004 |
| `g0[4]` | (2260, 3) | 10 | 1, 956 | 1980 | +990 | (3250, 4) | 990 |
| `g0[6]` | (3250, 4) | 10 | 1, 996 | 2020 | +1010 | (4260, 5) | 1010 |
| `g0[8]` | (4260, 5) | 10 | 1, 966 | 1990 | +995 | (5255, 6) | 995 |

**`r0[1]`**, odd: W = `r0[0]` = 0, E = `r0[2]` = 0, NW = N = NE = 0. N is neither above nor below both, so `P = 0`. `a = level(0)`, `b = level(NW - W = 0)`, `k = 0`, cell 0 of the odd group: (256, 1), `n = 8`, `z = 3`, low = 232, `c = 1000`, `e = +500`, value **500**. The cell becomes (756, 2).

**`g0[1]`**, odd: W = `g0[0]` = 1000, E = `g0[2]` = 1004, N = NW = NE = 0. `P = (1000 + 1004) >> 1 = 1002`. `a = level(N - NW = 0) = 0`, `b = level(NW - W = -1000) = -4`, so `k = -4`: cell 4 of the odd group, still (256, 1). `n = 8`, `z = 0`, low = 2, `c = 2`, `e = +1`. `k < 0`, so `v = 1002 - 1 =` **1001**. The cell becomes (257, 2).

**`g0[10]`**, even (after the two odd samples): the even cell 0 is (5255, 6): `6 * 2^9 = 3072 < 5255 <= 6 * 2^10`, so `n = 10`; `z = 3`, low = 110, `c = 3182`, `e = +1591`, value **1591**.

**Wrap.** A sample with `P = 3`, `k >= 0` and `e = -7` gives `v = -4`, which is below `-u = 0`, so `v = -4 + 16384 = 16380`.

**Escape.** Let the first sample of the file above, `g0[0]`, be 9000 instead. A difference is coded in the range `-8192 ..= 8191` (all that `c < R` allows), the wrap of section 9.5 making up the rest: `e = 9000 - 16384 = -7384`, so `c = 14767`. With `n = 8` the prefix would be `14767 >> 8 = 57` zeros, which is not below `L = 41`, so it is coded as an escape: 41 zeros, a one, then `c - 1 = 14766` in 14 bits (`11100110101110`). The 56 bits are the bytes `00 00 00 00 00 79 ae`. Decoding: `z = 41`, `x = 14766`, `c = 14767`, `e = -7384`, `v = -7384`, wrapped to 9000. The cell becomes (7640, 2).

**Lossy start.** In a 14-bit lossy block with `q = 4` in band 0, the first sample, `g0[0]`, has `D = 0`, so it uses quantizer 0 and fine table 0 (`R = 16384`, `L = 41`, cell (256, 1)), not the main quantizer. A sample with `D = 40` in that band uses step 9, `R = 1822`, `B = 11`, `L = 44`, thresholds 30, 87, 304 and, at first, the cell (28, 1).
