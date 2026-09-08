"""Marker conventions shared by every figure in both analyses.

A reader meets a BAO figure and a ShapeFit figure in the same talk and decodes
them the same way, so the glyphs are defined once here rather than per file.
Colour is the other axis and is not set here: it carries the covariance or the
tracer, per figure (tracers: `util.TRACER_COLORS`).

  estimator   glyph   fill     meaning
  Fisher      "o"     OPEN     a forecast, computed
  MCMC        "D"     FILLED   a sampled posterior, with seed-rms bars
  DESI        "x"     n/a      the published reference, drawn in black

Fisher variants -- the same forecast under a different covariance or window --
keep the Fisher ring and separate by colour. Shape says which ESTIMATOR, colour
says which INPUT; a figure that spent a second shape on an input would leave the
reader no way to tell the two apart.

DESI is "x": the only glyph here that is not roundish, so the published
reference never reads as one more of our own series, and it stays legible when a
Fisher ring lands on top of it.

The open/filled split is doing real work. Fisher and MCMC for the same tracer
usually land on top of each other, because the estimator moves sigma far less
than the covariance does; filled-on-open reads as a diamond inside a ring, while
filled-on-filled reads as one point and silently loses half the information.

SIZES ARE MARKER DIAMETER (matplotlib `ms=`). `ax.scatter` wants an AREA, so
scatter calls pass `area(MS_FISHER)`; both APIs then quote the same number.
"""
from __future__ import annotations

# Estimator glyphs.
MARKER_FISHER = "o"
MARKER_MCMC = "D"
MARKER_DESI = "x"

# Diameters (matplotlib `ms=`). See the note above on scatter's area units.
MS_FISHER = 8.0
MS_DESI = 7.5
MS_MCMC = 6.0          # sits comfortably inside the Fisher ring

# Line weights that go with them, so an open marker reads as open at any size.
LW_FISHER = 1.5
LW_DESI = 1.6

# Draw order, highest last: the DESI reference stays on top wherever series
# pile up, then MCMC, then the Fisher ring it sits inside, then the error bars.
Z_DESI = 6
Z_FISHER = 4
Z_MCMC = 5
Z_ERRORBAR = 3


def area(ms: float) -> float:
    """Marker diameter -> `ax.scatter` area, so both APIs quote one number."""
    return float(ms) ** 2
