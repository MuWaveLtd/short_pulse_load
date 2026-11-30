# Short Pulse Load Study

Modelling work for short-pulse dummy-load development, including analytical calculations, CAD, and Ansys Zemax ray-trace workflows.

## Contents

- `analytical/`: reduced-order models, 105 GHz paper-method comparison, CAD builder, and CAD viewer notebook.
- `zemax/`: geometric ray-trace, design-space sweep, post-processing, and adaptive ROC search scripts.
- `generated_data/analytical/`: analytical plots, tables, and STEP geometry.
- `generated_data/zemax/`: sweep results, absorber maps, CSV summaries, and plots. Large raw ray-history files are intentionally excluded; lightweight Zemax system files and post-processed maps are retained.
- `literature/`: design references and source papers.
- `generated_data/zemax/design_space_100mm/cad_R200_L1500_ROC6000/`: example CAD exports for the 200 mm load-radius, 1500 mm length, 6000 mm mirror-ROC design, with and without a 75 mm-radius nib.

## Model Scope

The geometric Zemax tracer records ray-surface encounters and normalizes them to input power. The separate post-processor applies an effective bore-wall power reflectance of 0.15 (85% absorption per bore hit); other surfaces remain lossless. This is not a coolant or wall-temperature solution.

The analytical model is reduced-order and separate from the Zemax traces. The 105 GHz paper-method module uses its own stated assumptions.

## Large-File Policy

Raw `.ZRD`, `.PAF`, and `.ZDA` data and raw `geometric_raytrace_*.npz` / `geometric_load_*.npz` hit histories are not included. They are ignored by Git; regenerate them with the Zemax scripts when needed.
