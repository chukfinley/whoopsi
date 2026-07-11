# GBDT_MODEL — the ~8.4 KB float decision-tree forest in Amazfit/Zepp firmware

Firmware: Amazfit GTS2 `NEWTON_W_4.4.1.1.fw` (flash base 0x08000000, ARM Cortex-M Thumb-2 LE).
Cross-check: GTR2 `LISBON_W_6.4.1.1.fw`. Date: 2026-06-19 (session 3).

## TL;DR VERDICT
This GBDT forest is the **`alg_activity_recognition` model — it is NOT the sleep stager.**
Report this clearly so no effort is wasted treating it as sleep. Evidence: the name string
`alg_activity_recognition_init` (@0x082df461) sits **immediately before** the forest, whose first
tree begins at **0x082df6b8**, and the trees run **contiguously and without any break across
0x082e0000** (the address the prior pass guessed as the start was just mid-forest). The model is
byte-identical between GTS2 and GTR2 → a stable, shared, factory-trained model.

## Location & size (corrected from prior pass)
| item | value |
|---|---|
| name string `alg_activity_recognition_init` | 0x082df461 |
| preprocessing header (per-feature standardisation) | 0x082df480 .. 0x082df6b8 |
| **forest first tree root** | **0x082df6b8** |
| forest end | 0x082e1770 |
| forest size | 8376 bytes = **69 trees × 120 bytes** |
| (prior pass "0x082e0000 start, 50 trees") | WRONG cut — that was tree #28 onward of this same forest |

GTR2: identical forest at flash 0x082e143c (sha256 of the 8376-byte blob matches GTS2 exactly).

## Node record format (8 bytes, fully self-describing)
```
struct node { float32 fval; uint32 desc; }   // 8 bytes, record index = heap_id - 1
  leaf  : desc == 0x000000FF              -> fval = additive leaf value
  split : desc = (right<<16)|(left<<8)|feat
          fval = threshold
          left,right = 1-based heap node ids within the 15-node tree
```
Per tree: heap ids 1..7 = the 7 split nodes (records 0..6), heap ids 8..15 = the 8 leaves
(records 7..14). Standard heap layout, root first. Verified across all 69 trees: every split's
children resolve, every tree is exactly depth-3 (7 splits + 8 leaves).

## Traversal (exact) — see decomp_gbdt_apply.c
```
id = 1                                  // root
while node[id-1].desc != 0x000000FF:    // until leaf
    feat_i = desc & 0xFF
    id = (feature[feat_i] < threshold) ? left : right
return leaf.fval
score = sum over all 69 trees           // log-odds-style; multiclass = per-class tree groups -> argmax
```
Firmware idiom for the compare is the VFP `VCMP feat,thr` + branch-if-less seen throughout the
`alg_*` functions; left = "< threshold".

## Why the apply FUNCTION itself is not pinned (honest)
The whole `alg_*` model `.rodata` block (name table + this forest + the science_sleep int16 +
the SpO2 float weights) has **zero materialised address references** in the entire 4 MB image —
confirmed three independent ways this session (byte-exhaustive LE-word scan for any pointer into
0x082df461..0x082e1770 → 0 real 4-aligned hits; Ghidra ReferenceManager → none; MOVW/MOVT pair
decode → none). The block is walked by the generic registrar (`alg_register for %s failed!`
@0x080b82e2 / `alg_init` / per-name index arrays) using a link-time **section base** that is never
emitted as a standalone constant. The three "inbound pointers" the prior pass flagged
(0x08389b40, 0x083985a4 → 0x082e0170; 0x081bfa88 → 0x082e082d) were re-examined and are
**coincidental 4-byte alignments inside unrelated data/jump tables** (0x081bfa88 is a dense table
of 0x08xx halfwords; 0x08389b40/0x083985a4 are literal pools of a small 0x32-byte copy routine
FUN_08389abe/FUN_08398522 that does not consume the word as a forest pointer). So the literal
apply cannot be reached by xref — but it does not need to be: the nodes carry their own feature
indices and child links, so the traversal above is exact and portable.

## Model statistics (parsed from raw bytes; full tree list in gbdt_model.json)
- **69 trees**, depth 3, 15 nodes each (7 splits + 8 leaves), 552 leaves total.
- **41 distinct features used**, indices **0 .. 40** (a 41-feature input vector).
- Leaf values range **-2.296 .. +2.879** (additive log-odds increments).
- Multiclass signature: the **first ~7 trees carry strong negative means (-1.1 .. -1.8)** = class
  bias rounds; remaining trees are near-zero refinement rounds → softmax / one-vs-rest forest.
- Most-used features (idx:count): 30:54, 3:44, 29:25, 2:23, 34:22, 8:22, 9:22, 11:19, 17:14, 33:13,
  27:12, 28:12, 5:12, 14:11, 21:11 ... (full map in JSON). Thresholds for some features are large
  (e.g. feat 30 ~ 3990..7400, feat 3 ~ hundreds) and others are 0..1 — i.e. mixed-scale accel /
  spectral / magnitude features typical of activity recognition.

## Feature vector (what the 41 indices mean — partial / honest)
The exact feature → name mapping is NOT recoverable from this image (no apply function references
the table, and the band's accel feature extractor that fills feat[0..40] is a separate module).
What is recoverable from the value distributions in the trees:
- Several features compare against large thresholds ~3900–7400 (feat 30, 1, 5, 6, 30…): magnitude /
  energy / FFT-bin style accelerometer features.
- Many features compare against 0..1 thresholds (feat 8, 9, 11, 22, 27, 37…): normalised ratios /
  correlations / standardised features (consistent with the 0x082df480 standardisation header).
- A handful compare against small integers (1.5, 2.5, 4.5, 6.5, 14.5, 16.5, 18.5, 22.5): count /
  zero-crossing / step-like features.
This is the fingerprint of a classic accelerometer **activity-type classifier** (e.g. walk / run /
cycle / elliptical / rowing / static), matching the symbol `alg_activity_recognition`.

## Preprocessing header (0x082df480 .. 0x082df6b8)
Repeating float quartets `{±a, 0, ±a, ±b, 1.0}` interleaved with `0x0000000F` (=15) count markers
and one `0xC37F0000` (=-255.0) sentinel — per-feature standardisation / quantile-normaliser params
applied to the raw features before the trees. (Exact transform left UNPROVEN; recover empirically
if porting.)

## Caller-chain identification (Job 3)
- Master per-epoch dispatcher **FUN_080f4040** runs the sibling alg modules with identical
  `(timestamp, flag)` signatures: FUN_08112c00 (= the **stress** state machine — its body is full of
  `SSTRESS ...`, `PERIODIC_MODE`, `manual_stress` logs, NOT sleep), FUN_0816d9d4, FUN_0818e8e0.
- The science-sleep toggle path FUN_0815b3bc → FUN_0814ff10 only flips a global flag; it does not
  invoke any tree apply.
- The KWS/voice candidates (FUN_08147628 `KWSLP` / `recognize_result`) are the voice-assistant
  decoder, unrelated.
- None of these reach the forest by address (registrar-walked, see above). The decisive identifier
  is therefore the **.rodata adjacency + the `alg_activity_recognition_init` name owning this block**
  + the 41 accel-style features + the multiclass leaf structure.

## Is it portable to our Whoop data?
**Not usefully for sleep.** It is an activity/exercise-type recogniser, not a sleep stager, and its
41-feature input is the band's internal accel feature bank with an unknown standardiser. It could in
principle be ported to classify Whoop accel windows into activity types, but it does **not** help the
sleep-staging goal. The sleep model remains the 26-int16 `science_sleep` block (extracted, ordering
unproven) per ADDR_MAP.md / SCIENCE_SLEEP_APPLY.md.

## Cross-check
GTS2 (NEWTON 4.4.1.1) and GTR2 (LISBON 6.4.1.1): forest is **byte-identical** (8376 bytes), both
carry `alg_activity_recognition_init`. Stable shared factory model.
