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
| `nersc_make_tables.py` | the n(z), density and FKP-moment tables of any release, under `{out}/{release}/`; `--check` compares with existing ones. No repo imports, for running where the catalogs are | catalogs and randoms of `--cat-dir` |
| `nersc_make_window_ffts.py` | window FFTs for `bao/thecov_kernels.py --ffts`, one file per bin; `--check` compares with a kernel file. No repo imports | randoms and catalogs of `--lss-dir` |
| `nersc_make_survey_integrals.py` | `survey_integrals/{bin}_survey_integrals.npz` and `window_matrices/win_{bin}.npy` — the rest of what a windowed forecast needs from the randoms. No repo imports; needs pypower and `nersc_make_window_ffts.py` beside it | randoms and catalogs of `--lss-dir` |
| `make_fkp_moments.py` | `data/dr1/fkp_moments/{tracer}_fkp_moments.npz` — NX histograms for the FKP integrals | randoms |
| `make_shot_noise.py` | `data/dr1/shot_noise/{tracer}_shot_noise.csv` — shot noise of DESI's P(k) estimator against density; no repo imports, so it also runs on NERSC | galaxy catalogs and randoms |
| `make_clustering_amplitude.py` | `data/dr1/clustering_amplitude.csv` — galaxy bias per bin from the DR1 power spectrum | DR1 full-shape likelihood files; for LRG3_ELG1 the catalogs and randoms (`--spectrum` first) |
| `make_lya_noise.py` | `data/dr1/lya/Lya_QSO_forest_noise{,_regionB}.npz` — Lya forest pixel-noise histograms per absorber redshift, regions A and B (`--region`) | DR1 VAC lya-deltas (`~/data/desi/lya_dr1/delta-ly{a,b}-0-0`) |
| `make_lya_qso_nz.py` | `data/dr1/lya/dr1_lya_qso_tracer_counts.csv` — Lya x QSO tracer counts per redshift bin | DR1 VAC zlya quasar catalog (`~/data/desi/lya_dr1/zlya_v1.0`) |
| `make_lya_dr2_tables.py` | `{out}/dr2/lya/`: DR2's forest noise, quasar counts and footprint, estimated from DR1's forests and what the DR2 Lya BAO paper publishes about the survey. Not shipped | the three above's DR1 inputs, DR1's public redshift catalog (streamed), the paper's figure data (doi:10.5281/zenodo.15690869) |
| `make_lya_p1d.py` | `data/dr1/lya/dr1_p1d_smooth.csv`, `dr1_lya_flux_params.csv` — DR1 P_1D, beta_F(z), Arinyo parameters | DR1 P1D Zenodo release (`~/data/desi/lya_dr1/p1d_karacayli2025`) |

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
