# synthetic-v1: Synthetic defects and evaluation outputs

No real defective boards were made, so the evaluation paints one **open**, one **short** and one **spur**
into each of the 180 registered photos (540 defects). This release holds every one of those images
exactly as the checker received them, plus the evaluation's outputs, so the findings can be checked
without rerunning anything, or compared file by file after a rerun.

## Contents

| File | Contents |
|---|---|
| `synthetic_defects_design1.zip` ... `design5.zip` | `eval_out/defects/` for that design. Per photo: `<board>_<photo>_clean.jpg` (the registered good photo), `_open.jpg`, `_short.jpg`, `_spur.jpg` (what the checker analysed), and `_<kind>_marked.jpg` (the same with a red box on the defect) |
| `defects_index.csv` | One row per defect: image files, board, split, kind, position in mm from the board's top-left corner, size (mm for opens, mm² for spurs, length for shorts), bounding box in px, netlist result, pixel score, and whether it was caught |
| `evaluation_results.zip` | `eval_out/summary.json` and `summary.md` (every reported number), `results.csv` (one row per good photo and per defect), `roc.png`, and `overlays/` (what the tool reported) |
| `SHA256SUMS.txt` | Checksums of the release files |

## How the defects are made

* **Open:** a 0.30 to 1.00 mm gap across a straight trace, painted in the solder mask's color.
* **Short:** a copper strip 0.2 to 0.4 mm wide and 0.8 to 6.7 mm long joining two different nets,
  avoiding the legend and the design gaps under 0.45 mm that the tool does not inspect.
* **Spur:** a copper ellipse of 0.30 to 1.49 mm², at least 1 mm from any copper.

Colors and noise are sampled from the same photo. The random generator is seeded with the CRC32 of the
photo's file name, so `evaluate.py --save-defects all` regenerates the same defects on any machine
(see `baseline/defects.py`). Defects are painted into the registered image, not the raw photo, because
that is the frame the checker works in.

## Findings these files support

* All 540 defects are caught: 0 of 360 missed on validation, 0 of 180 on the held-out test boards.
* The netlist check alone catches every open and short but no spur (33% missed); the pixel check alone
  catches every spur and about half the shorts but no open (48% missed). Both together miss none.
* Known limit: the painted shorts look paler than real ENIG, and none of these are real manufacturing defects.
