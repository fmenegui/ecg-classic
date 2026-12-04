# What PMcardio does, seen from the outside (Dec 3, 2026)

Owner's request: "a strategy to beat PMcardio", inspired by PMcardio digitizations found on Dr.
Smith's ECG blog and elsewhere. This file has the evidence and a **proposed** strategy. Changing the
order of `docs/master-plan.md` needs the owner's ok; nothing here is adopted yet.

## 1. Sources

- **Dr. Smith's ECG blog** (drsmithsecgblog.com, CC BY-NC 4.0). The WordPress search API returns 242
  posts that mention PMcardio. Their 1,874 images were screened by colour (PMcardio's output has its
  own light-blue grid, blue labels and the footer "ECG enhanced by PMcardio Digitize"): 228
  PMcardio renderings in 125 posts. Dr. Ken Grauer's comments routinely say "I've digitized the
  original ECG using PMcardio", so most posts show the original photo and PMcardio's rendering of it.
  22 hard originals with a matching PMcardio rendering were selected by eye (§3).
- **The paper** (Demolder et al., medRxiv 2024.08.31.24312876; J. Electrocardiology 2025) and the
  **patent** US 12,614,244 B2 (Rovder et al., Powerful Medical; granted Apr 28, 2026), "methods for
  generating an undistorted image ... based on position information of grid vertices of the unit
  cell".
- **Product pages**: PMcardio Digitize's own three steps are "Select format", "Scan or upload",
  "Wait 3 seconds"; the app shows "Visualization | Original" side by side.

The images stay out of this repository (licence and size); `benchmarks/pmcardio_blog/cases.json`
lists the posts and image URLs.

## 2. Their method (paper + what the outputs show)

| Stage | PMcardio | ecgdig today |
|---|---|---|
| Format, lead order, rotation | given by the user or detected (not for multi-photo ECGs); **the product asks for the format first** | detected only |
| Speed, gain | user inputs | detected (right on 96% of PM dev pages) |
| Geometry | "Dotter": U-Net + ResBlocks, mask of grid intersections, trained on **176 hand-annotated images** (~1,944 dots each); "Gridder" builds the lattice; per-cell 4-point undistortion (patented) | classical grid + page network (rows/columns) + dewarp networks; no lattice of intersections |
| Trace | "Leader": U-Net mask of the leads on the **whole undistorted page**, trained on **232 hand-annotated real images**; post-processing for overlaps and gaps, baseline per lead, path extension | classical extraction + row network on row strips, downstream of the page structure |
| Failure | NaN filled with zeros; 6.62% failed leads on PM-ECG-ID; output always rendered | layouts such as `rows` give no 12-lead output at all |

What the renderings show: every one is a clean redraw on the same blue grid (3x4 + rhythm "r1_II",
calibration pulses redrawn), with **gaps** where the trace was not found (V3 of the fax in post
3074), and an occasional grid line taken as trace (a spike in the fax's rhythm strip).

## 3. The 22 hard originals, read by ecgdig (hybrid default, Dec 3)

No ground truth: PMcardio's rendering is the visual reference. **Selection bias**: the blog shows
cases PMcardio read; its failures are not posted.

| Post | Capture | ecgdig layout | Verdict by eye |
|---|---|---|---|
| 3074 | fax, black aliased grid as dark as the trace | 3x2-limb | fails |
| 3925 | dense fax, binarised | 6x2+3 | fails |
| 4204 (2nd) | pink photo | 3x2-limb | fails |
| 4377 | portrait 6x2, curved | rows (no 12-lead output) | fails |
| 17421 | dark photo, low contrast | rows | fails |
| 3858 | photo of a screen, moiré | rows | fails |
| 3986 | 3x4 + 3 rhythm, glare | 3x4+1 | limb leads wrong |
| 17808 | two photos (limb / chest pages) | 3x4+1-cabrera | wrong structure |
| 4204 (1st), 3545, 4556 | photos | 3x4+2 | right leads, extra or short rhythm row |
| 4341, 28793, 31123, 21355, 4102, 1419, 26208, 30544, 2542, 4407, 16884 | shadows, curl, folds, screens, B&W | right | plausible |

**About 11 of 22 read well, 3 partly, 8 fail.** All 8 failures start in the **structure** (no
layout, half a layout, wrong layout); two also have a grid as dark as the trace (faxes). With the
format given (3x4+1), the fax of post 3074 gets the right rows, but the trace still jumps to grid
lines on the limb leads.

## 4. Why they win (inference)

1. **They do not guess the structure.** The product asks for the format; the paper allows format,
   rotation and lead order as inputs. Our own PM-ECG-ID run with the format given (diary, assisted
   mode) halved failed leads (11.0% → 5.4%) but added only +0.08 dB, so on the benchmark this is not
   the gap; on real-world pages (this blog set) it is most of the failures.
2. **Geometry from a lattice of grid intersections**, learned from real annotated images, is
   layout-free: the page is undistorted before anything about rows is decided. Our geometry oracle
   is worth +0.8 dB on PM (classic roadmap C7).
3. **The trace network sees the whole undistorted page and real captures** (232 images: enough when
   they are real and diverse). Ours sees row strips after our structure, and its real training
   strips are Kaggle scans with coloured grids; it never saw a black fax grid, a screen moiré or a
   dark phone photo. Our "fax" augmentation binarises after drawing a light grid, so the grid
   mostly vanishes (the opposite of a real fax).
4. **Small hand-annotated sets suffice when they are real.** 176 + 232 images, not millions.

## 5. Proposed strategy

Two fronts. The benchmark front fits the master plan's Phase 1 (label factory) and C6/C7; the
real-world front is new.

**A. Real world and the web site (free, first):**

- A1. **Format, speed and gain as optional inputs** in the web page and the CLI (`Config.layout`
  exists): "automatic" by default, the 6 common formats one click away, as PMcardio does.
- A2. **Never return nothing.** When the structure fails (`rows`, `3x2-limb` on a page with 12
  leads), fall back to the best standard format by the joint page score (C6), flag it, and render.
- A3. **Blog test set** (`benchmarks/pmcardio_blog/`): these 22 originals plus more, scored by hand
  for structure (layout right, 12 leads present) like LITFL. Test only: never for training, and
  PMcardio's renderings are never used as labels (their product's output; the blog's licence is
  non-commercial).

**B. PM-ECG-ID (~2.5 dB missing):**

- B1. **Degradations from the blog's failure modes** in the synthetic generators: black aliased
  fax grids as dark as the trace, dithering, screen moiré and pixel grid, dark low-contrast photos,
  two-photo ECGs. Cheap; retrain the row network (one cheap-GPU run).
- B2. **A grid-coordinate network**: per pixel, the paper's (x, y) in mm (or the intersection mask
  à la Dotter), trained on unlimited synthetic pages with exact labels (crumple, fold, curl,
  perspective, screens, faxes) plus label-factory pages. Undistort with a smooth global warp
  (thin-plate spline or a dense flow), not the patented per-cell 4-point warp, unless a lawyer
  says the claims allow it. Rows and layout are then read on a flat page. Target: the +0.8 dB of the
  geometry oracle and the 19 hard scenarios.
- B3. **A whole-page trace network** on the undistorted page (the row network's targets, but over
  the full page), so a structure error no longer hides the trace; the structure is then read from
  the trace mask.
- B4. **~250 real labelled pages**, as PMcardio did, from the label factory (Kaggle records with a
  known signal) and the owner's kit photos; never PM-ECG-ID or LITFL.

Order: A1, A2, A3 and B1 first (free, this week); then B2 (largest expected gain, GPU), B3, B4.
Each through `experiment.yml` and a whole-database pair before it becomes a default.
