# data-v1: Photos of the 18 bare boards (180 JPEGs)

Every photo the evaluation used, so anyone can rerun the analysis and check the reported numbers.
The JPEGs are stored in the zips without recompression; they are byte-identical to the camera files
(see `photos_manifest.csv` for each file's SHA-256).

## Contents

| File | Contents |
|---|---|
| `photos_01_led_resistor.zip` | 60 photos, boards 1a–1f (10 each) |
| `photos_02_divider_rc_filter.zip` | 30 photos, boards 2a–2c |
| `photos_03_transistor_switch.zip` | 30 photos, boards 3a–3c |
| `photos_04_common_emitter_amplifier.zip` | 30 photos, boards 4a–4c |
| `photos_05_astable_multivibrator.zip` | 30 photos, boards 5a–5c |
| `board_label_photos.zip` | One label shot per board, showing its label. Not analysed. |
| `photos_manifest.csv` | One row per analysed photo: file, board, design, split (`val` or `test`), bytes, SHA-256 |
| `SHA256SUMS.txt` | Checksums of the release files |

The held-out test boards are **1e, 1f, 2c, 3c, 4c and 5c**; the other 12 boards set the operating point.

## Capture

iPhone 16 Pro Max main camera through the ProCamera app, 4032 × 3024 JPEG (the DNGs were also saved but
are not used and not included). Each board lay flat on a white table in the corner of an L-shaped wooden
guide and was photographed 10 times from above, giving about 9.5 to 9.7 px/mm on the board. The boards
are OSH Park two-layer boards: purple solder mask, ENIG, white legend, 0.2 mm traces in 0.6 mm mask openings.

## Reproduce the analysis

```bash
git clone https://github.com/Jon-Knapp/EE513_Final_Project.git
cd EE513_Final_Project
# download the five photos_*.zip files from this release into this folder, then:
unzip -o 'photos_*.zip'          # Windows PowerShell: Get-ChildItem photos_*.zip | Expand-Archive -DestinationPath . -Force
pip install -r baseline/requirements.txt
cd baseline
python evaluate.py --photos ../photos --kicad-root ../kicad --out ../eval_out --jobs 4 --save-defects all
```

Expected (`eval_out/summary.md`), at the operating point of 0.184 mm² or any netlist error:

| Split | False alarms | Missed defects |
|---|---|---|
| Validation (12 boards) | 0 / 120, 95% Wilson [0, 3.1%] | 0 / 360, [0, 1.1%] |
| Test (6 boards) | 0 / 60, [0, 6.0%] | 0 / 180, [0, 2.1%] |

and all 180 good photos reproduce the reference netlist (3120 of 3120 pad-to-pad connections).
The synthetic defects are seeded from each file name, so the same photos give the same defects on
any machine; the **synthetic-v1** release holds the images the evaluation generated, for comparison.
