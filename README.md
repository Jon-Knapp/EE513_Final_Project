# Bare-Board PCB Inspection From One Phone Photo

EE 513 Intro to Image Processing, Project 3 (Track B, industrial inspection), Jon Knapp, Portland State University.

A command-line tool that takes **one top-view phone photo of a bare printed circuit board** and the board's
**KiCad layout**, and reports **opens, shorts, missing pads and stray copper**. It is a classical pipeline:
registration, thresholding, morphology and connected components. It uses no training data.

<!--
IMAGES: every image below is loaded from the GitHub release "v1.0".
Create the release (Releases > Draft a new release > tag v1.0) and attach the files in readme_images/
with these exact names:
  before_after_3c.jpg, before_after_1e.jpg, before_after_5c.jpg,
  defects_before_after.png, pipeline_stages.png, scores_roc.png
If you use another tag, replace "download/v1.0/" below.
-->

![Before and after: phone photo of board 3c, and the tool's overlay with every pad ringed green and each net in its own color](https://github.com/Jon-Knapp/EE513_Final_Project/releases/download/v1.0/before_after_3c.jpg)

*Before: the phone photo of board 3c as taken. After: the photo registered to the KiCad layout, the copper
segmented, each net drawn in its own color, and every pad ringed green. Verdict: PASS.*

## The problem

Bare boards are tested before assembly, because a fault found then costs one board instead of an assembled
one. Factories use flying-probe testers or automated optical inspection. This project asks how much of that
check **one phone photo and the layout file** can do. The 18 boards (5 designs, made by OSH Park) have purple
solder mask, gold (ENIG) 0.2 mm traces in 0.6 mm mask openings, a white legend, and **no fiducials**.

## Run it on the sample data (one command)

The repository includes three sample photos in `sample/`, one each of boards 1e, 3c and 5c. These boards were
held out of all tuning. The KiCad layouts are in `kicad/`.

```bash
pip install -r baseline/requirements.txt
python baseline/bareboard.py sample --out demo_out
```

Example output:

```
1e_IMG_2019.JPG: PASS  opens=0 shorts=0 missing_pads=0 largest_copper_blob=0.00 mm2 (0.493 s)
3c_IMG_2150.JPG: PASS  opens=0 shorts=0 missing_pads=0 largest_copper_blob=0.00 mm2 (0.545 s)
5c_IMG_2253.JPG: PASS  opens=0 shorts=0 missing_pads=0 largest_copper_blob=0.00 mm2 (1.61 s)
3 photos: 3 PASS, 0 FAIL; 1.69 s per photo, outputs in demo_out
```

The tool works out each photo's layout from the board label in the file name: `3c_...` means design 3, so it
uses `kicad/03_*/*.kicad_pcb`. To check one photo against one layout, give both:

```bash
python baseline/bareboard.py sample/3c_IMG_2150.JPG kicad/03_transistor_switch/03_transistor_switch.kicad_pcb --out demo_out
```

For each photo, `demo_out/` gets:

| File | What it is |
|---|---|
| `<photo>_overlay.png` | Registered photo with each extracted net in one color, pads ringed (green: connected as designed), the verdict, and red boxes on extra or missing copper |
| `<photo>_registered.png` | The photo warped onto the layout at 20 px/mm |
| `<photo>_copper.png` | The segmented copper mask |
| `<photo>_result.json` | Verdict, opens, shorts, missing pads, extracted and reference netlists, copper blobs, registration details and timing |

The exit code is 0 if every photo passes and 1 if any photo fails, so the tool can be used in a script.

### More before and after

![Before and after: boards 1e and 5c](https://github.com/Jon-Knapp/EE513_Final_Project/releases/download/v1.0/before_after_1e.jpg)
![](https://github.com/Jon-Knapp/EE513_Final_Project/releases/download/v1.0/before_after_5c.jpg)

![Simulated defects before (top) and the overlays that find them (bottom)](https://github.com/Jon-Knapp/EE513_Final_Project/releases/download/v1.0/defects_before_after.png)

*Top row: simulated defects, exactly as the checker receives them. Bottom row: what the tool reports.*
- *(a) An open splits one net into two colors.*
- *(b) A short merges two nets, and the extra copper gets a red box.*
- *(c) A spur changes no net, so only the pixel check catches it.*
- *(d) An open that the first full run missed. Its overlay plainly showed two nets, which exposed a bug: a push button repeats pad numbers, so its pads were merged by name. The bug is now fixed, and a test covers it.*

## Method

```mermaid
flowchart LR
    A[Phone photo] --> B["Find the board<br/>Otsu on CIELAB L*,<br/>robust edge fits"]
    K[KiCad .kicad_pcb] --> R["Rasterize layout<br/>20 px/mm: copper,<br/>pads, legend"]
    B --> C["Register<br/>outline homography,<br/>orientation from copper + legend,<br/>ECC refinement"]
    R --> C
    C --> D["Segment copper<br/>L* and b* relative<br/>to the mask, legend<br/>masked out"]
    R --> N["Reference netlist<br/>connected components<br/>of the layout raster"]
    D --> E["Extracted netlist<br/>8-connected components,<br/>pads by majority on ring"]
    E --> F{"Compare"}
    N --> F
    D --> P["Pixel check<br/>extra / missing copper<br/>vs. the mask openings"]
    F --> V["Verdict<br/>opens, shorts,<br/>missing pads, blobs"]
    P --> V
```

![Pipeline stages on board 3c](https://github.com/Jon-Knapp/EE513_Final_Project/releases/download/v1.0/pipeline_stages.png)

1. **Reference from the layout.** A small parser reads the `.kicad_pcb` file and rasterizes the outline,
   pads, F.Cu tracks and F.SilkS legend at 20 px/mm. The reference netlist is the set of connected components
   of this raster, read by the same code as the photo. On all five designs it equals KiCad's own net list.
   Design gaps under 0.45 mm (such as the TO-92 pads) are cut in both the reference and the photo, and are
   declared uninspected. The camera cannot resolve them.
2. **Registration.** Otsu's threshold separates the dark board from the white table. The four edges are refit
   with Huber-weighted lines, and a homography maps the corners onto the layout outline. The orientation is
   chosen by matching the copper and the legend. ECC then refines the alignment coarse to fine; its median
   correlation is 0.904 over 180 photos.
3. **Copper and nets.** A pixel counts as copper when its lightness L\* and its b\* are both well above the
   solder mask's. b\* is CIELAB's blue-to-yellow axis: gold is yellow, the purple mask is blue. The white
   legend is as bright as copper, so the layout's legend is masked out. It is first shifted by its
   per-photo print offset, searched within ±0.3 mm. Each 8-connected copper component is a net. A pad
   takes the component under most of its ring. An **open** is a reference net split over components. A
   **short** is a component touching two reference nets.
4. **Pixel check.** A spur changes no net, so the copper is also compared pixel by pixel. Extra copper more
   than 0.35 mm outside the mask openings fails the board if its largest blob is at least **0.184 mm²**. That
   is the operating point, set on validation boards. Missing design copper is checked the same way.

## Results

180 photos of 18 good boards (5 designs, 10 photos each), plus 540 synthetic defects. One open, one short and
one spur were painted into every photo. The split is **by physical board**: 12 boards set the operating point,
and 6 held-out boards (1e, 1f, 2c, 3c, 4c, 5c) were never used for tuning. Intervals are 95% Wilson intervals.

| Split | Good photos | Defects | False alarms (FPR) | Missed defects (FNR) |
|---|---:|---:|---|---|
| Validation (12 boards) | 120 | 360 | 0 / 120, 0% [0, 3.1%] | 0 / 360, 0% [0, 1.1%] |
| **Test (6 held-out boards)** | **60** | **180** | **0 / 60, 0% [0, 6.0%]** | **0 / 180, 0% [0, 2.1%]** |

**Baseline comparison.** Each check alone, at the same operating point, on the test boards:

| Detector | Opens caught | Shorts caught | Spurs caught | Missed (FNR) |
|---|---:|---:|---:|---|
| Netlist check alone | 60 / 60 | 60 / 60 | 0 / 60 | 60 / 180, 33% [27, 41%] |
| Pixel check alone | 0 / 60 | 33 / 60 | 60 / 60 | 87 / 180, 48% [41, 56%] |
| **Both (this tool)** | **60 / 60** | **60 / 60** | **60 / 60** | **0 / 180, 0% [0, 2.1%]** |

![Decision scores and ROC](https://github.com/Jon-Knapp/EE513_Final_Project/releases/download/v1.0/scores_roc.png)

- **Netlist accuracy:** all 180 good photos reproduce the reference netlist exactly, 3120 of 3120 pad-to-pad
  connections, with none added.
- **Operating point and margin:** fail on any netlist error, or on a copper blob of 0.184 mm² or more. The
  highest-scoring good photo is at 0.115 mm², and the smallest caught defect is at 0.253 mm².
- **Speed:** 0.88 ± 0.57 s per photo (mean ± s.d. over the photos) on a Windows PC running 4 photos in parallel.
  That ranges from 0.36 s for design 1 to 1.8 s for design 4. The full evaluation takes about 3 minutes.
- **Trace width:** the median visible width is 0.472 mm, not 0.2 mm, because at about 10 px/mm the copper
  blurs into the laminate inside its 0.6 mm opening. It repeats to 0.004 mm (mean s.d. over each board's 10
  photos), and board means spread by 0.024 mm.

## Reproduce the full evaluation

The photos are too large to commit, so they are published as **GitHub releases** instead:

| Release | Assets | Use |
|---|---|---|
| [`data-v1`](https://github.com/Jon-Knapp/EE513_Final_Project/releases/tag/data-v1) | `photos_<design>.zip` (all 180 analysed JPEGs, byte-identical), `photos_manifest.csv` (SHA-256 of every photo), board label shots | Input to the evaluation |
| [`synthetic-v1`](https://github.com/Jon-Knapp/EE513_Final_Project/releases/tag/synthetic-v1) | `synthetic_defects_design<N>.zip` (every painted defect as the checker received it), `defects_index.csv`, `evaluation_results.zip` | Check the findings without rerunning, or compare after a rerun |
| [`v1.0`](https://github.com/Jon-Knapp/EE513_Final_Project/releases/tag/v1.0) | README figures and the report PDF | Documentation |

Download the five `photos_*.zip` files from `data-v1` into the repository root and unzip them there.
This recreates `photos/<design>/<board>/IMG_####.JPG`. Then run:

```bash
cd baseline
python evaluate.py --photos ../photos --kicad-root ../kicad --out ../eval_out --jobs 4 --save-defects all
python make_report_figures.py --photos ../photos --kicad-root ../kicad --eval ../eval_out --figures ../figures --checks ../project3_checks.json
```

The defects are seeded from each file name, so this run regenerates the same 540 defects as `synthetic-v1`.
`eval_out/summary.md` and `summary.json` hold every number above. `eval_out/defects/` holds each simulated
defect as the checker received it, with `index.csv`. The report notebook,
`Project 3 Report IEEE.ipynb`, reads these files. `baseline/README.md` documents every option.
`baseline/package_release.py` rebuilds the release assets, and `release_notes/` holds the release descriptions.

## Tests

```bash
cd baseline
python -m pytest tests -q
```

The suite has 34 tests and runs in about 15 s:
- the KiCad parser, including a regression test for the repeated-pad-number bug;
- the open, short and missing-pad logic on hand-made netlists;
- the reference netlist against KiCad's for all five designs;
- a clean synthetic render of every layout must pass, and each injected defect must fail for the right reason;
- end to end on a committed sample photo: registration, verdict and trace width;
- the Wilson interval and the threshold rule.

## Data and capture procedure

To reproduce the work, shoot your own photos this way:

- **Boards:** 5 two-layer designs drawn in KiCad and made by OSH Park: purple mask, ENIG, white legend,
  0.2 mm F.Cu traces in 0.6 mm mask openings, GND pour on B.Cu. There are 18 boards: 6 of design 1
  (labeled 1a–1f) and 3 each of designs 2–5 (2a–2c ... 5a–5c).
- **Camera:** iPhone 16 Pro Max main (1×) camera, through the ProCamera app, saving 4032 × 3024 JPEG plus DNG.
  Only the JPEGs are used. The board covers about 9.5 to 9.7 px/mm.
- **Setup:** the board lies flat on a white table in the corner of an L-shaped wooden guide (visible in the
  before images). It is shot from above; the homography corrects moderate tilt.
- **Frame count:** 10 photos per board, which gives 180 photos. One extra "title"
  photo per board shows its label, and the tool skips it.
- **Layout on disk:** `photos/01_led_resistor/1a/IMG_####.JPG` (and `.DNG`). The board label (`1a`) must
  appear in the folder or file name.

| Design | Size (mm) | Parts / pads | Nets | Boards |
|---|---|---|---:|---|
| 1. LED + resistor | 45.5 × 61 | 3 / 6 | 3 | 1a–1f |
| 2. Divider + RC filter | 90 × 71 | 6 / 12 | 4 | 2a–2c |
| 3. Transistor switch | 65.5 × 75.5 | 7 / 17 | 6 | 3a–3c |
| 4. CE amplifier | 141 × 100.5 | 12 / 25 | 7 | 4a–4c |
| 5. Astable multivibrator | 148 × 96 | 12 / 24 | 8 | 5a–5c |

## Limits

- **Uninspected gaps:** shorts across design gaps under 0.45 mm cannot be seen at this resolution. Neither can
  defects under the legend or under the solder mask.
- **Synthetic defects:** the test defects are painted in, and some painted shorts look paler than real ENIG.
- **One setup:** all photos come from one phone under one light, so the 0% false-positive rate is for that setup.
- **Top side only:** the B.Cu pour is not inspected.

## Repository layout

| Path | Contents |
|---|---|
| `baseline/` | The tool: `bareboard.py` (CLI and pipeline), `kicad_pcb.py` (layout parser), `defects.py` (defect simulator), `measure.py` (trace width), `evaluate.py` (evaluation), `make_report_figures.py`, `tests/` |
| `kicad/` | The five KiCad designs |
| `sample/` | Three sample photos for the demo |
| `eval_out/` | Summary and per-photo results of the full evaluation (defect images not committed) |
| `figures/`, `project3_checks.json` | Report figures and numbers |
| `Project 3 Report IEEE.ipynb` / `.pdf` | The report |

Other folders (`pcbcheck/`, `ground_truth/`, `scripts/`) are not needed to run the tool.

See `LICENSE` for the license.
