# Bare-board check: evaluation

180 real photos (all good, bare boards) and 540 synthetic defects. Held-out boards: 1e, 1f, 2c, 3c, 4c, 5c.

Operating point (set on validation for FNR <= 5%): fail if netlist check fails or a copper blob >= 0.184 mm^2.

| Split | Good | Defective | FPR (95% Wilson) | FNR (95% Wilson) |
|---|---:|---:|---|---|
| val | 120 | 360 | 0.0% [0.0, 3.1] | 0.0% [0.0, 1.1] |
| test | 60 | 180 | 0.0% [0.0, 6.0] | 0.0% [0.0, 2.1] |

| Defect kind | Recall, test (95% Wilson) |
|---|---|
| open | 100.0% [94.0, 100.0] |
| short | 100.0% [94.0, 100.0] |
| spur | 100.0% [94.0, 100.0] |

Netlist connections on good photos: precision 1.0000, recall 1.0000.

Trace width: median 0.472 mm measured vs 0.2 mm design copper (0.6 mm mask opening); repeatability SD 0.0038 mm within a board, 0.0242 mm between boards.

Time per photo: 0.83 s +/- 0.50 s (n=179, 4 parallel jobs).

