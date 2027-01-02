# survey/ — builders for the vendored DESI survey tables

Offline scripts that reduce DESI's DR1 catalogues and randoms into the small
tables committed under `src/tracer_forecast_emulator/data/dr1/` (`data/dr1/` below). Both analyses (`bao/`, `shapefit/`) read those
tables; nothing here is imported at runtime. What each table holds, and why it is
vendored rather than regenerated on the fly, is in `data/dr1/PROVENANCE.md`.

| script | writes | reads |
|---|---|---|
| `make_nz_slices.py` | `data/dr1/nz_slices/{tracer}_nz_slices.csv` — n(z) shape per slice | `*_clustering.dat.fits` |
| `make_desi_nx.py` | `data/dr1/nz_slices/{tracer}_desi_nx.csv` — NX, S1, FKP pivot per slice | `*_clustering.ran.fits` (randoms) |
| `nersc_make_desi_nx.py` | same table, built on NERSC; no repo imports, bit-identical to `make_desi_nx.py` | randoms on CFS |
| `make_fkp_moments.py` | `data/dr1/fkp_moments/{tracer}_fkp_moments.npz` — NX histograms for the FKP integrals | randoms |
| `make_shot_noise.py` | `data/dr1/shot_noise/{tracer}_shot_noise.csv` — shot noise of DESI's P(k) estimator against density; no repo imports, so it also runs on NERSC | galaxy catalogs and randoms |
| `make_clustering_amplitude.py` | `data/dr1/clustering_amplitude.csv` — galaxy bias per bin from the DR1 power spectrum | DR1 full-shape likelihood files; for LRG3_ELG1 the catalogs and randoms (`--spectrum` first) |
| `make_lya_noise.py` | `data/dr1/lya/Lya_QSO_forest_noise{,_regionB}.npz` — Lya forest pixel-noise histograms per absorber redshift, regions A and B (`--region`) | DR1 VAC lya-deltas (`~/data/desi/lya_dr1/delta-ly{a,b}-0-0`) |
| `make_lya_qso_nz.py` | `data/dr1/lya/dr1_lya_qso_tracer_counts.csv` — Lya x QSO tracer counts per redshift bin | DR1 VAC zlya quasar catalog (`~/data/desi/lya_dr1/zlya_v1.0`) |
| `make_lya_p1d.py` | `data/dr1/lya/dr1_p1d_smooth.csv`, `dr1_lya_flux_params.csv` — DR1 P_1D, beta_F(z), Arinyo parameters | DR1 P1D Zenodo release (`~/data/desi/lya_dr1/p1d_karacayli2025`) |
| `make_desi_syst.py` | `data/dr1/desi_syst_shapefit.csv` — ShapeFit's systematic covariance against N_tracers, from DESI's systematic matrix of the power spectrum (`--check`) | DR1 full-shape likelihood and HOD covariance files (`--what fs`), survey kernels |

Fetch the inputs with `python -m tracer_forecast_emulator.init_desi_data` (`--what randoms` for
the randoms). Every builder has a `--check` or `--out-dir` mode that rebuilds without
overwriting — use it and diff before `--install`, since these tables become
training labels.

Run from this directory with the emulator env, as for the pipeline CLIs:

```bash
cd ~/tracer-forecast-emulator/survey
LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
    ~/miniconda3/envs/emulator/bin/python make_desi_nx.py --tracers LRG2 --check
```
