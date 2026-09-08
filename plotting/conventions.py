"""Marker and colour conventions shared by every figure in both analyses.

A reader looks at a BAO figure and a ShapeFit figure in the same talk and has to
read them the same way. That only holds if the conventions live in one place:
`bao/comparison_plots.py` and `shapefit/comparison_plots.py` grew 823 and 1320
lines side by side across 51 commits and independently arrived at the same
marker scheme -- one as a constant, one described in prose -- which is one edit
away from silently diverging. The tracer colours already had, three ways (see
`util.TRACER_COLORS`).

WHAT IS SETTLED HERE

  estimator   glyph   fill     meaning
  Fisher      "o"     OPEN     a forecast, computed
  MCMC        "D"     FILLED   a sampled posterior, with seed-rms bars
  DESI        "s"     OPEN     the published reference, drawn in black

The open/filled split is doing real work: Fisher and MCMC points for the same
tracer usually land on top of each other, because the estimator moves sigma far
less than the covariance does. Filled-on-open reads as a diamond inside a ring;
filled-on-filled reads as one point, and the reader silently loses half the
information.

SIZES ARE IN MARKER DIAMETER (matplotlib `ms=`). `ax.scatter` takes an AREA
instead, so bao's scatter calls pass `area(MS_FISHER)`. That conversion is the
only reason the two files' numbers ever looked different: bao's `s=64` and
shapefit's `ms=8` are the same marker.

NOT YET UNIFIED: the MCMC marker size. bao draws `s=34` (diameter 5.8),
shapefit `ms=7`. Both are here rather than one, because collapsing them CHANGES
a figure and so cannot ride along with a pure extraction -- it needs its own
commit and a look by eye.
"""
from __future__ import annotations

# Estimator glyphs.
MARKER_FISHER = "o"
MARKER_MCMC = "D"
MARKER_DESI = "s"

# Diameters (matplotlib `ms=`). See the note above on scatter's area units.
MS_FISHER = 8.0
MS_DESI = 10.0
MS_MCMC_BAO = 34.0 ** 0.5      # bao's historical s=34
MS_MCMC_SHAPEFIT = 7.0         # shapefit's historical ms=7

# Line weights that go with them, so an open marker reads as open at any size.
LW_FISHER = 1.5
LW_DESI = 1.6

# Draw order: DESI reference behind, Fisher next, MCMC on top, so a coincident
# triple still shows all three.
Z_DESI = 6
Z_FISHER = 4
Z_MCMC = 5
Z_ERRORBAR = 3


def area(ms: float) -> float:
    """Marker diameter -> `ax.scatter` area, so both APIs quote one number."""
    return float(ms) ** 2
