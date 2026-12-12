# Bare-board baseline: inspection from one photo

Classical Track B pipeline, self-contained (it does not need the `pcbcheck` package or `ground_truth/`): a top-view photo of a bare single-layer board is
registered to its KiCad layout, the exposed ENIG copper is segmented, its
connected components are read as nets, and the result is compared with the
design. The use case is incoming inspection of bare PCBs before assembly.

```
pip install -r requirements.txt
python bareboard.py photo.jpg ../kicad/03_transistor_switch/03_transistor_switch.kicad_pcb --out out
python evaluate.py --photos ../photos --kicad-root ../kicad --out ../eval_out --jobs 4 --save-defects
```

`--kicad-root` is the folder that holds `01_led_resistor/`, `02_divider_rc_filter/` and so on.
`evaluate.py` finds the board label (1a, 2c, ...) in each photo's file or folder
name. It skips title shots: files with "title" in the name, and any JPG with
no DNG of the same name beside it when the folder has DNGs. If the names carry no label,
give it `--map labels.csv` with rows `relative/path.jpg,1a`.
Try `--limit 2` first for a quick run.

`--save-defects` also writes the simulated defects **before analysis** to
`eval_out/defects/`, for the first photo of each board (`--save-defects all` does
every photo, about 3 MB per image):

| File | What it is |
|---|---|
| `<board>_<photo>_clean.jpg` | The good photo straightened to the board frame (20 px/mm) |
| `<board>_<photo>_<kind>.jpg` | The same image with one open, short or spur painted in: exactly what the checker gets |
| `<board>_<photo>_<kind>_marked.jpg` | The same, with a red box and a label on the defect |
| `index.csv` | One row per defect: kind, position (mm from the board's top-left corner), size, bounding box in px, and whether the check caught it |

`overlays/` holds the same defects **after** analysis. Defects are painted into
the straightened image, not the raw photo, because that is the frame the
checker works in.

## Tests

From `baseline\`: `python -m pytest tests -q` (34 tests, about 15 s; needs the KiCad files in `..\kicad`
or the `KICAD_ROOT` environment variable).

* `test_kicad_pcb.py`: the S-expression parser, all five designs parse, and every pad name is unique
  (regression test for the push-button bug that hid an open).
* `test_netlist.py`: open, short and missing-pad logic of `compare` on hand-made netlists; the
  reference netlist equals KiCad's on all five designs; a clean synthetic render of each layout
  passes; an injected open, short and spur are each caught for the right reason; defect injection
  is deterministic; narrow design gaps are cut.
* `test_photo.py`: the committed sample photo `tests/data/3c_IMG_2150.JPG` (held-out board 3c)
  registers (ECC correlation above 0.85), passes with the exact reference netlist, fails once
  each defect is painted in, and gives a visible trace width between 0.35 and 0.6 mm.
* `test_evaluate.py`: Wilson intervals (0 of 60 gives [0, 6.0%]), the threshold rule (midway
  between 0.115 and 0.253 gives 0.184), rates, ROC ends, and board labels from photo paths.

## Report

`Project 3 Report IEEE.ipynb` (in the project root) reads `eval_out/summary.json`,
`project3_checks.json` and `figures/`. To rebuild those after a new evaluation run
(with `--save-defects`), from `baseline/`:

```
python make_report_figures.py --photos ../photos --kicad-root ../kicad --eval ../eval_out --figures ../figures --checks ../project3_checks.json
```

## Method

| Step | What it does | Where |
|---|---|---|
| Ground truth | Parses the .kicad_pcb (S-expression): Edge.Cuts outline, pads with footprint rotation applied, F.Cu segments, F.SilkS legend. Rasterises a pixel-exact copper mask in a board frame of 20 px/mm. The reference netlist is the connected components of that mask, so it is the netlist **visible on the top side** (the B.Cu GND pour is not visible and is not assumed). | `kicad_pcb.py`, `bareboard.reference` |
| Board detection | Otsu on Lab lightness separates the dark mask from the light background. Blobs touching the photo border are skipped; the rest are scored by rectangularity and match to the design's aspect ratio. 4 corners from approxPolyDP, refined by Huber line fits on each edge (robust to mouse-bite nubs). | `find_board_quad` |
| Registration | Homography from the 4 corners to the Edge.Cuts rectangle. The boards have **no fiducials**, so the outline is the registration target. All 4 rotations are tried at quarter resolution; the one whose lightness best correlates with the design's copper **plus silkscreen legend** wins (copper alone is ambiguous: design 1's trace loop looks the same turned 180°). Coarse-to-fine ECC (homography, 1/4 then 1/2 scale) on the mask openings vs a copper-likelihood map refines it. | `register` |
| Copper | Copper = bright (L above a point 35% of the way from the mask median to the copper median, found by Otsu) **and** at least 6 units of b* yellower than the mask. The design's silkscreen legend is excluded, except inside mask openings where the fab never prints. The legend is first shifted by its print offset (searched within ±0.3 mm), since the fab prints it in a separate step. L is used for shape because JPEG stores colour at half resolution, so b* bleeds across narrow gaps. | `threshold_copper`, `align_legend` |
| Nets | 8-connected components. Each pad takes the label under its annular ring. Design gaps under 0.45 mm (the 0.22 mm TO-92 pad gaps) are cut along their mid-line first, because the camera cannot resolve them; shorts across those gaps are not inspected. | `analyze`, `narrow_gap_cut` |
| Netlist diff | Open = a reference net split over several components. Short = one component touching several reference nets. Missing pad = less than 25% copper on the ring. | `compare` |
| Pixel diff | Extra copper more than 0.35 mm outside the mask opening, and design copper with no detected copper within 0.35 mm. Extra copper must also look like exposed metal (lightness at least half way to copper, b* 10 above the mask), so glare and the lighter mask along the board edge do not count. Score = largest blob in mm². | `pixel_defects` |
| Trace width | Lightness profiles across every straight trace, every 0.25 mm, sampled from the original photo through the inverse homography; edges at sub-pixel half-maximum. | `measure.py` |

## Evaluation design (bare boards)

* Every real photo is a good board. Defective samples are made by painting one
  synthetic open, short and spur into each registered good photo, with colours
  and noise sampled from that photo (`defects.py`). Shorts never cross the
  silkscreen or an uninspected sub-0.45 mm gap, and are 0.5 to 6 mm long.
* Split by physical board: the last board of each design (1e and 1f for design 1)
  is held out for test. The threshold is set on validation: among thresholds with
  FNR <= 5%, the fewest false positives, then the fewest misses, placed midway
  between the highest good score and the lowest caught defect.
* Reported: FPR/FNR with Wilson 95% intervals, ROC (netlist + pixel, and pixel
  only), recall per defect kind, connection-level netlist precision/recall,
  trace width vs design and its repeatability, time per photo (mean ± SD).

## Results (Dec 11: 18 bare boards, 180 photos)

Full run: `python evaluate.py --photos ../photos --kicad-root ../kicad --out ../eval_out`
(180 photos, 540 synthetic defects, about 3 minutes on 4 cores). See `../eval_out/summary.md`.

| Split | Good | Defective | FPR (95% Wilson) | FNR (95% Wilson) |
|---|---:|---:|---|---|
| val (12 boards) | 120 | 360 | 0.0% [0.0, 3.1] | 0.0% [0.0, 1.1] |
| test (1e, 1f, 2c, 3c, 4c, 5c) | 60 | 180 | 0.0% [0.0, 6.0] | 0.0% [0.0, 2.1] |

* Operating point from validation: fail on any netlist error, or a copper blob of 0.184 mm² or more.
  The worst good photo scores 0.12 mm².
* All 180 good photos give the exact reference netlist (3120 of 3120 pad-to-pad connections).
* Recall is 100% for opens, shorts and spurs on both splits. The netlist check alone misses 33%
  (every spur), the pixel check alone 48% (every open, about half the shorts).
* Bug found from a defect crop: the push button (SW1, design 3) repeats pad numbers, and pads were
  keyed by name, so an open between its two pads 2 was invisible (the one validation miss of the
  first run). `Board.pad_labels()` now gives each pad a unique name (SW1.2, SW1.2#2).
* Visible trace width: median 0.47 mm against 0.2 mm design copper. What the camera sees is the
  0.6 mm mask opening, blurred at about 10 px/mm. Repeatability: SD 0.004 mm within a board,
  0.024 mm between boards.
* 0.88 ± 0.57 s per photo with 4 parallel jobs on a Windows PC (0.36 s design 1, 1.8 s design 4).
* The 5 early phone photos (6 boards) still all pass.

## Known limits, worth a line in the report

* Shorts across design gaps under 0.45 mm (the TO-92 and CP_Radial pads), and bridges under silkscreen, are not detectable from a top-view photo at this resolution.
* A short or open under the solder mask does not show in the photo; only exposed copper is inspected.
* All photos were taken in one session with the same phone and light; the 0% FPR is for that setup.
* Defects are synthetic; a few real ones (a knife cut, a strip of copper tape) on a spare design-1 board would make a useful sanity check.
* Only the top side is inspected; the B.Cu GND pour is not.
