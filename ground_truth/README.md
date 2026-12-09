# Ground truth from KiCad

Built by `python scripts/build_ground_truth.py` from the KiCad 10 projects in `kicad/`
(copies of `EE513/Project 3/kicad10_schematics/01..05`). Rebuild after any layout change.
Needs Python 3.11+, numpy and opencv-python; kicad-cli 10 (found at the default Windows install path,
on PATH, or via `KICAD_CLI`) is used for the netlist export, the SVG and the renders. Takes about 2 minutes,
almost all of it the 3D renders (`--no-render` skips them).

| Design | Board (mm) | Parts | Pads | Nets | Pin-pair connections |
|---|---|--:|--:|--:|--:|
| 01_led_resistor | 45.5 × 61.0 | 3 | 6 | 3 | 3 |
| 02_divider_rc_filter | 90.0 × 71.0 | 6 | 12 | 4 | 13 |
| 03_transistor_switch | 65.5 × 75.5 | 7 | 17 | 6 | 14 |
| 04_common_emitter_amplifier | 141.0 × 100.5 | 12 | 25 | 7 | 41 |
| 05_astable_multivibrator | 148.0 × 96.0 | 12 | 24 | 8 | 27 |

Checks that passed on all five (in each `board.json` under `checks`):

- The schematic netlist from kicad-cli and the PCB's pad nets give the same connections and the same parts.
- Every net is one connected island of **top** copper, so a good photo should show exactly one copper
  component per net. The back-side GND pour is never needed to join anything, and no two nets touch.
- All top tracks are 0.2 mm wide with a 0.2 mm solder-mask margin, so each sits in a 0.6 mm mask opening.
  No vias, no arcs, no fiducials.

## Files per design (`ground_truth/<design>/`)

| File | What it is |
|---|---|
| `board.json` | Everything below in one place: outline, footprints with pad centres and courtyards, nets, top tracks, top-copper islands, checks, stats |
| `pads.csv` | One row per pad: ref, pin, net, centre in board and KiCad coordinates, shape, size, drill, value |
| `netlist_sch.net` | `kicad-cli sch export netlist` (kicadsexpr), the reference for the netlist diff |
| `masks/copper_top.png` | 255 where top copper is (pads and tracks), drill holes cut out |
| `masks/mask_open.png` | 255 where the solder mask is open: what looks gold or bare laminate instead of purple |
| `masks/net_labels.png` | Net index on top copper (1-based; names in `masks/raster.json`), 0 elsewhere |
| `masks/drills.png`, `masks/board.png` | Drilled holes; the board outline |
| `masks/preview.png` | Colour picture of the above, one colour per net, courtyards and refs drawn |
| `masks/raster.json` | Pixel frame: pixels per mm, size, origin, net index table |
| `kicad_top.svg` | KiCad's own plot of F.Cu, F.Mask and Edge.Cuts, board area only |
| `render_top_bare.png` | KiCad 3D render from the top, orthographic, purple mask, no parts: a stand-in for a bare-board photo |
| `render_top.png` | The same with the 3D part models |

## Coordinates

- `*_board` fields are millimetres from the top-left corner of the Edge.Cuts outline, x right, y down,
  seen from the top. `*_kicad` fields are KiCad's own page coordinates. Rotations are degrees, counter-clockwise on screen.
- `outline.corners_board` lists the four corners top-left, top-right, bottom-right, bottom-left: the targets
  for the photo homography.
- The masks are at 40 px/mm by default (`--ppm`), and pixel (u, v) has its centre at
  `x_board = (u + 0.5) / ppm`, `y_board = (v + 0.5) / ppm`. So a homography from a photo to
  board millimetres, scaled by ppm, lands the photo on the masks directly.
- The renders are framed by KiCad's camera, not by the board, so they need the same registration as a photo.
  That makes them the first test of the registration step.

## For the netlist diff

`board.json["nets"]` maps each net to its pins (`R1-2` is pin 2 of R1). `pcbcheck.connectivity.connections()`
turns a netlist into the set of pin pairs that share a net, which is the unit for connection-level precision
and recall. A net found split in a photo is an open; two nets found joined is a short.
