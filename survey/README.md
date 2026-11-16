# survey/ — builders for the vendored DESI survey tables

Offline scripts that reduce DESI's DR1 catalogues and randoms into the small
tables committed under `data/dr1/`. Both analyses (`bao/`, `shapefit/`) read those
tables; nothing here is imported at runtime. What each table holds, and why it is
vendored rather than regenerated on the fly, is in `data/dr1/PROVENANCE.md`.

| script | writes | reads |
|---|---|---|
| `make_nz_slices.py` | `data/dr1/nz_slices/{tracer}_nz_slices.csv` — n(z) shape per slice | `*_clustering.dat.fits` |
| `make_desi_nx.py` | `data/dr1/nz_slices/{tracer}_desi_nx.csv` — NX, S1, FKP pivot per slice | `*_clustering.ran.fits` (randoms) |
| `nersc_make_desi_nx.py` | same table, built on NERSC; no repo imports, bit-identical to `make_desi_nx.py` | randoms on CFS |
| `make_fkp_moments.py` | `data/dr1/fkp_moments/{tracer}_fkp_moments.npz` — NX histograms for the FKP integrals | randoms |
| `make_lya_noise.py` | `data/dr1/lya_noise/Lya_QSO_forest_noise.npz` — Lya forest pixel-noise histograms per absorber redshift | DR1 VAC lya-deltas (`~/data/desi/lya_dr1/delta-lya-0-0`) |

Fetch the inputs with `python init_desi_data.py` (repo root; `--what randoms` for
the randoms). Every builder has a `--check` or `--out-dir` mode that rebuilds without
overwriting — use it and diff before `--install`, since these tables become
training labels.

Run from this directory with the emulator env, as for the pipeline CLIs:

```bash
cd ~/tracer-forecast-emulator/survey
LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
    ~/miniconda3/envs/emulator/bin/python make_desi_nx.py --tracers LRG2 --check
```
