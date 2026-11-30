#!/usr/bin/env python3
"""Parametric CAD for the 28 GHz, 100 kW, 100 ms cylindrical dummy load.

Axis is Z, entrance beam waist at z=0. The convex mirror apex is at z=L and its
rim sits sag(r) further from the entrance. Water jacket, liner and cooling
channels are not modeled; this is the vacuum/optical envelope only.
"""
import math
from pathlib import Path

import cadquery as cq
import numpy as np

HERE = Path(__file__).resolve().parent
GENERATED_DIR = HERE.parent / "generated_data" / "analytical"

LENGTH = 1500.0          # entrance plane to mirror apex [mm]
BORE_DIA = 800.0         # inside diameter of the load [mm]
WALL = 6.0               # placeholder; no vacuum-buckling check done
MIRROR_ROC = 2000.0      # main convex mirror ROC [mm]
MIRROR_CLEAR_DIA = 780.0 # main mirror clear diameter [mm]
NIB_DIA = 300.0          # central dispersing nib diameter [mm]
NIB_ROC = 500.0          # nib ROC [mm]; nib rim sits on the main surface, dome protrudes toward the entrance

# DN160CF (8.00 in) nominal dimensions; verify against the vendor drawing.
CF_OD = 203.2
CF_BOLT_CIRCLE = 181.0
CF_BOLT_COUNT = 20
CF_BOLT_HOLE = 8.4
CF_THICKNESS = 22.5
CF_BORE = 150.0


def sag(radius, roc):
    return roc - np.sqrt(roc**2 - radius**2)


def build_parts():
    r_in = BORE_DIA / 2.0
    r_m = MIRROR_CLEAR_DIA / 2.0
    r_n = NIB_DIA / 2.0
    z_rim = LENGTH + sag(r_m, MIRROR_ROC)
    z_main_n = LENGTH + sag(r_n, MIRROR_ROC)   # main surface at the nib rim
    z_apex = z_main_n - sag(r_n, NIB_ROC)      # nib apex, ahead of the main mirror vertex
    z_main_mid = LENGTH + sag((r_m + r_n) / 2, MIRROR_ROC)
    z_nib_mid = z_apex + sag(r_n / 2, NIB_ROC)

    outer = (cq.Workplane("XY").workplane(offset=-WALL)
             .circle(r_in + WALL).extrude(z_rim + 2 * WALL))

    # Cavity: bore, main mirror surface in to the nib rim, then the protruding nib dome.
    cavity = (cq.Workplane("XZ").moveTo(0, 0).lineTo(r_in, 0).lineTo(r_in, z_rim)
              .lineTo(r_m, z_rim).threePointArc(((r_m + r_n) / 2, z_main_mid), (r_n, z_main_n))
              .threePointArc((r_n / 2, z_nib_mid), (0, z_apex))
              .close().revolve(360, (0, 0, 0), (0, 1, 0)))
    body = outer.cut(cavity)

    port = cq.Workplane("XY").workplane(offset=-WALL).circle(CF_BORE / 2).extrude(WALL)
    body = body.cut(port)

    flange = (cq.Workplane("XY").workplane(offset=-WALL - CF_THICKNESS)
              .circle(CF_OD / 2).circle(CF_BORE / 2).extrude(CF_THICKNESS))
    holes = (cq.Workplane("XY").workplane(offset=-WALL - CF_THICKNESS)
             .polarArray(CF_BOLT_CIRCLE / 2, 0, 360, CF_BOLT_COUNT)
             .circle(CF_BOLT_HOLE / 2).extrude(CF_THICKNESS))
    flange = flange.cut(holes)

    # Mirror is a plug flush with the rear face; shell + mirror reproduce the one-piece body.
    mirror = (cq.Workplane("XZ").moveTo(0, z_apex).threePointArc((r_n / 2, z_nib_mid), (r_n, z_main_n))
              .threePointArc(((r_m + r_n) / 2, z_main_mid), (r_m, z_rim))
              .lineTo(r_m, z_rim + WALL).lineTo(0, z_rim + WALL)
              .close().revolve(360, (0, 0, 0), (0, 1, 0)))
    shell = body.cut(mirror)
    return {"flange": flange, "shell": shell, "mirror": mirror}, z_rim - LENGTH


def build():
    parts, sag = build_parts()
    return parts["shell"].union(parts["mirror"]).union(parts["flange"]), sag


if __name__ == "__main__":
    solid, sag = build()
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    out = GENERATED_DIR / "dummy_load_28GHz_100kW.step"
    cq.exporters.export(solid, str(out))
    bb = solid.val().BoundingBox()
    print(f"saved {out.name}; valid={solid.val().isValid()} volume={solid.val().Volume()/1e6:.3f} L")
    print(f"mirror sag={sag:.2f} mm; bbox X={bb.xlen:.1f} Z={bb.zlen:.1f} mm")
