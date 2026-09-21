"""Package marker so tests/shapefit and tests/<other> may carry the SAME basenames.

The two pipelines mirror each other, so their tests do too: both trees have a
`test_fixed_fiducial_template.py` and a `test_closure_matches_labels.py`, each
testing its own pipeline. Without these markers pytest imports test modules by
basename alone, and the second one collected raises "import file mismatch",
which breaks `pytest tests/` entirely while `pytest tests/<one dir>` still
passes -- the same shape as the #17 collision, one level up.
"""
