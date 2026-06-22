# GlacierJEPA

**Interpretable Machine Learning and a Self-Supervised Mesh-Graph Fleet for Subglacial Processes**
*Mashrekur Rahman and Aleah Sommers, Dartmouth College*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<a href="https://doi.org/10.5281/zenodo.20792802"><img src="https://zenodo.org/badge/1276646623.svg" alt="DOI"></a>

Code accompanying the manuscript in preparation for *Environmental Research Letters*. The work treats coupled subglacial-hydrology and ice-dynamics simulations (SHAKTI inside ISSM) of four contrasting glaciers as a controlled laboratory. It uses interpretable machine learning, from linear models to an LSTM, to recover what controls basal sliding, then builds a fleet of self-supervised graph encoders, one joint-embedding predictive architecture (JEPA) per glacier, queried through a routing language-model agent.

The four sites are Drang Drung (Ladakh, Himalaya), Helheim (southeast Greenland), Thwaites (Antarctica), and a northwest Greenland system. Simulations are provided by the second author; the remote-sensing layers are sampled at each mesh vertex from Google Earth Engine.

---

## What's in this repository

```
GlacierJEPA/
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── README.md                          you are here
│
├── scripts/                           data, supervised ML, mesh assembly, fleet pretraining
│   ├── 00_data_census.py              inventory of the simulation files (shapes, variables, ranges)
│   ├── 00b_inspect_cross_sites.py     verify variable layout in the non-Drang-Drung files
│   ├── 01_multiyear_lagged_rf.py      memory-timescale curve with the present state included
│   ├── 01b_forcing_only_memory.py     true fast memory: forcing history alone vs state alone
│   ├── 02_lstm_dd.py                  LSTM, forcing-only and forcing-plus-state variants
│   ├── 03_cross_site_physics.py       cross-site comparison of the learned physics (full data)
│   ├── 03b_cross_site_physical.py     the same comparison on the physically valid subset
│   ├── 04_acquire_gee.py              sample AlphaEarth, ERA5-Land, MODIS, DEM at mesh vertices
│   ├── 04b_probe_gee_assets.py        probe Earth Engine asset availability
│   ├── 05_assemble_mesh.py            fuse simulation, geometry, and remote sensing into mesh graphs
│   ├── 06_inspect_data.py             offline quality control of the assembled graphs
│   └── 07_train_minijepa.py           train one self-supervised graph encoder per site
│
├── agent/                             agentic system (no LLM-API runner)
│   ├── 08_minijepa_meta.py            per-site capability cards the router reads
│   ├── 09_build_minijepa_indices.py   FAISS indices over the learned and AlphaEarth spaces
│   ├── 10_glacier_tools.py            retrieval and metadata engine exposed to the router
│   ├── 12_glacier_query_sets.py       stratified evaluation question set
│   └── 14_glacier_eval_summary.py     tables and headline figure from a completed run
│
└── figures/                           paper-figure code
    ├── fig1a_pipeline.py              schematic of both modeling arms
    ├── fig2_locations_map.py          study-area map with per-site mesh footprints
    ├── fig3_mechanism.py              isolating the sliding mechanism at Drang Drung
    ├── fig4_memory.py                 where the predictive memory lives
    ├── fig5_regime_plane.py           the sliding-law fingerprint across sites
    ├── fig6_feature_importance.py     per-site feature importance
    ├── fig_model_performance.py       full model-performance benchmark
    └── fig_fleet_pretraining.py       self-supervised pretraining curves for the fleet
```

A note on what's excluded: the LLM-evaluation runner (`13_glacier_eval.py`) and the router (`11_glacier_router.py`) live in the private working tree because they depend on an institutional API key (Dartmouth Chat) and would not run for anyone else without modification. The retrieval engine (`10_glacier_tools.py`), the metadata cards (`08`), the FAISS index builder (`09`), the query set (`12`), and the post-hoc summary that consumes the runner's outputs (`14`) are all included.

Scripts read inputs from `data/` and write to `figures/`, `results/`, and `models/`. Those output directories are created on demand and are not tracked here.

---

## Pipeline overview

The work has four stages, and the directory layout follows them.

1. **Data.** Load the SHAKTI-ISSM outputs for the four glaciers and sample the remote-sensing layers (AlphaEarth, ERA5-Land, MODIS, Copernicus DEM) at each mesh vertex through Google Earth Engine.
2. **Interpretable supervised ML.** Fit a ladder of models (linear baseline, random forest, LSTM) to the simulations and probe them with permutation importance and SHAP. Each rung answers one physical question about the meltwater-to-sliding response and how its controls shift across the four sites.
3. **Self-supervised fleet.** Train one mesh-graph JEPA encoder per glacier directly on its finite-element mesh, write a capability card per site, and index the learned and AlphaEarth embeddings with FAISS.
4. **Agent and evaluation.** Route glaciology questions to the right site specialist(s), retrieve from the indices, synthesize an answer, and score it with a cross-model judge. The API-dependent routing and judging step is private; everything around it is here.

Scripts in `scripts/` cover stages one through three; scripts in `agent/` cover stages three and four (without the API-dependent runner and router).

---

## Quick start

### 1. Environment

Tested with Python 3.10-3.12 on Ubuntu (WSL2) with an NVIDIA RTX 5090. A conda environment is recommended because Cartopy and a GPU build of PyTorch install most cleanly that way.

```bash
git clone https://github.com/<your-username>/GlacierJEPA.git
cd GlacierJEPA

conda create -n glacier python=3.11
conda activate glacier
conda install -c conda-forge cartopy        # pulls in GEOS and PROJ

pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA version. The LSTM (`02`) and the fleet pretraining (`07`) use the GPU when one is present and fall back to CPU otherwise.

### 2. Data

The SHAKTI-ISSM outputs are large MATLAB files (hundreds of megabytes each) and are not redistributed here; they are available from the authors. Place them under `data/` with the names the scripts expect, for example `data/DD_modeled.mat` and `data/DD_meltinput_2018_fs_Mash.mat` (one per year), plus the cross-site files. Run the two census scripts first; they print the exact variables and shapes found so the loaders can be matched to your copy.

The remote-sensing step needs a Google Earth Engine account and a registered project:

```bash
earthengine authenticate
export EARTHENGINE_PROJECT=your-earth-engine-project
```

The supervised analysis (stage two) needs only the simulation files; the fleet (stages three and four) additionally needs the Earth Engine step.

### 3. Run the pipeline

Run from the repository root so the relative paths resolve.

```bash
# Stage 1-2: data census and interpretable supervised ML (simulations only)
python scripts/00_data_census.py
python scripts/00b_inspect_cross_sites.py
python scripts/01_multiyear_lagged_rf.py
python scripts/01b_forcing_only_memory.py
python scripts/02_lstm_dd.py
python scripts/03_cross_site_physics.py
python scripts/03b_cross_site_physical.py

# Stage 1 (remote sensing) and Stage 3: the self-supervised fleet
python scripts/04_acquire_gee.py
python scripts/05_assemble_mesh.py
python scripts/06_inspect_data.py
python scripts/07_train_minijepa.py

# Stage 4 retrieval scaffolding (the router and judge themselves are private)
python agent/08_minijepa_meta.py
python agent/09_build_minijepa_indices.py
python agent/12_glacier_query_sets.py
# 14_glacier_eval_summary.py is run against a completed evaluation run directory
```

### 4. Build the figures

The figure scripts read the CSVs produced above and write to `figures/paper/`.

```bash
python figures/fig1a_pipeline.py
python figures/fig2_locations_map.py
python figures/fig3_mechanism.py
python figures/fig4_memory.py
python figures/fig5_regime_plane.py
python figures/fig6_feature_importance.py
python figures/fig_model_performance.py
python figures/fig_fleet_pretraining.py
```

Each figure is written as a PDF (for the manuscript) and a PNG, with embedded fonts and 300 dpi raster panels.

---

## File-by-file reference

### `scripts/00_data_census.py`
Inventories the simulation files before anything is modeled: opens each `.mat`, reports its variables, array shapes and orientations, value ranges, and missing-data fractions. This is the ground truth the downstream loaders are matched against.

### `scripts/00b_inspect_cross_sites.py`
Focused check on the three non-Drang-Drung files, which carry different variable names and time conventions. Prints exactly which fields are present and their `(time, vertices)` orientation so the cross-site loader is patched against reality rather than assumptions.

### `scripts/01_multiyear_lagged_rf.py`
The memory experiment with the present pressure state available to the model. For increasing meltwater-history horizons (0 to 72 hours of lags and rolling means) it trains a random forest to predict basal sliding at Drang Drung, holding out two later years. The resulting skill-versus-horizon curve, together with permutation importance, shows how little past forcing adds once the state is visible.

### `scripts/01b_forcing_only_memory.py`
The corrected memory experiment. It removes effective pressure and head, forcing the model to reconstruct sliding from meltwater forcing history alone, and contrasts that against a state-only reference. This separates the system's true fast memory (how long meltwater takes to travel and pressurize the bed) from the information already compressed into the present pressure state.

### `scripts/02_lstm_dd.py`
Two LSTMs on 72-hour forcing windows at Drang Drung, one fed forcing only and one fed forcing plus the pressure state, with sampling and year holdout matched to the random-forest experiments. The pair isolates what temporal sequence structure contributes over a bag of lagged snapshots, and where it only pays off once anchored by state.

### `scripts/03_cross_site_physics.py`
Cross-site comparison of the learned physics on the full simulation data. Each glacier is modeled in its native form, then compared on three axes: the raw effective-pressure-to-velocity correlation, permutation importance, and the SHAP dependence on effective pressure. The census-correct loader auto-selects the right forcing channel per site.

### `scripts/03b_cross_site_physical.py`
The same cross-site comparison restricted to the physically valid subset (positive effective pressure, velocities below the solver cap), which removes the unphysical extremes the instant-delivery assumption can produce. It writes `results/phase4_site_summary_physical.csv`, the per-feature importance table that Figures 5 and 6 read.

### `scripts/04_acquire_gee.py`
Samples the remote-sensing layers at every mesh vertex through Google Earth Engine: the AlphaEarth Satellite Embedding, ERA5-Land monthly fields, MODIS land-surface temperature and snow cover, and the Copernicus DEM. Batched and resumable, with per-site coordinate-reference handling, writing one parquet file per layer under `data/rs/<site>/`.

### `scripts/04b_probe_gee_assets.py`
Small utility that probes Earth Engine asset identifiers and availability, used to confirm which layers can be pulled directly and which require an alternate source.

### `scripts/05_assemble_mesh.py`
Builds one graph per glacier. Each node is a mesh vertex carrying a fused feature vector (simulation physics, geometry, and the sampled remote-sensing layers); edges come from a Delaunay triangulation of the vertices and carry direction and distance. Unusable fields are dropped and the result is saved as a PyTorch-Geometric-style graph plus a features table and metadata.

### `scripts/06_inspect_data.py`
Offline quality control of the assembled graphs: layer coverage and missing-data fractions, spatial maps of key fields on the mesh, cross-layer relationships, and a hemisphere check that flags wrong-projection coordinates. This is the check that caught a coordinate-export issue at one site.

### `scripts/07_train_minijepa.py`
Trains the fleet, one self-supervised graph encoder per glacier. A connected patch of mesh nodes is hidden; a context encoder sees the rest and a predictor must reproduce a target encoder's embeddings at the hidden nodes, with the target an exponential-moving-average copy of the context encoder and a VICReg penalty preventing collapse. Outputs a per-site encoder, 64-dimensional per-vertex embeddings, and a training-curve figure.

### `agent/08_minijepa_meta.py`
Builds a compact capability card per site from the trained encoder: a physics profile, which variable most strongly leads velocity at that site, the effective dimensionality of the learned embedding space, and human-readable regime tags. The cards are short enough to sit in the router's prompt and are what it reads to decide which specialist fits a question.

### `agent/09_build_minijepa_indices.py`
Builds two FAISS indices per site, one over the 64-dimensional learned embeddings and one over the 64-dimensional AlphaEarth bands (the dual-retrieval layer). Similarity is cosine via normalized inner product, and each index ships with a sidecar table of per-vertex physics so retrievals stay interpretable.

### `agent/10_glacier_tools.py`
The retrieval and metadata engine exposed to the router and synthesis steps: list sites, fetch one site's card, and retrieve nearest vertices in either the learned space or the AlphaEarth space, each neighbor carrying its physics. Imported by the (private) router rather than run directly; it includes a small self-test.

### `agent/12_glacier_query_sets.py`
Generates the stratified evaluation question set across categories (site-specific, comparative, hydraulic, geometric, and applied), each question tagged with the site(s) a correct router should select. The tags are used for routing-accuracy scoring and are not shown to the model.

### `agent/14_glacier_eval_summary.py`
Reads a completed evaluation run's judge scores and produces the headline tables and a publication-quality figure: per-condition and per-category means across the rubric, routing accuracy, and the key contrasts (routing versus the generalist, and the effect of adding AlphaEarth on top of routed specialists). The run itself is produced by the private runner.

### `figures/fig1a_pipeline.py`
Methods schematic of both arms: the supervised model ladder on fused features and sequences on top, and the self-supervised graph-JEPA pretraining (connected-node masking, context and target encoders, predictor, VICReg) on the bottom. Self-contained matplotlib, no data inputs.

### `figures/fig2_locations_map.py`
Study-area figure: a global locator plus one zoomed inset per site showing the actual mesh footprint, in consistent per-site colors. Reads the assembled features table per site for the footprints.

### `figures/fig3_mechanism.py`
The mechanism figure at Drang Drung. Panel (a) shows the confounding on total velocity, where the effective-pressure control is masked; panel (b) shows that isolating basal sliding recovers it. Both correlations are recomputed live from the Drang Drung files.

### `figures/fig4_memory.py`
Where the predictive memory lives. Panel (a) compares information sources on unseen years (forcing history adds little, the present state adds a lot); panel (b) compares the random forest to the LSTM. Reads the memory-curve and LSTM-metric CSVs from `01b` and `02`.

### `figures/fig5_regime_plane.py`
Places the four glaciers in a plane of reliance on hydraulic variables versus the geometric variable, separating them into hydraulically-controlled and geometrically-controlled regimes. Reads `phase4_site_summary_physical.csv` from `03b`.

### `figures/fig6_feature_importance.py`
The same per-site importances shown plainly, one panel per glacier, so the full ranking is visible alongside the summary in Figure 5. Reads `phase4_site_summary_physical.csv` from `03b`.

### `figures/fig_model_performance.py`
Full model-performance benchmark. It recomputes predictions (none were saved by the analysis scripts) and plots predicted-versus-observed for every model at Drang Drung and for the cross-site random forests on the physical subset, plus metric bars. The data builds mirror `01b` and `02` at the same samples.

### `figures/fig_fleet_pretraining.py`
Self-supervised pretraining curves for the fleet: the prediction loss and the embedding-standard-deviation collapse guard across training, per site.

---

## Reproducibility notes

- **Run from the repository root.** Scripts use paths relative to the working directory (`data/`, `results/`, `figures/`, `models/`), so invoke them as `python scripts/<name>.py` from the root.
- **Simulations are a tool, not ground truth.** Under the instant-meltwater-delivery assumption the model can produce unphysical states (locally negative effective pressure, velocities at the solver cap). These are kept and reported rather than deleted: the fraction of negative effective pressure is recorded as a diagnostic of where the sliding law is pushed past its valid range, and the cross-site result is repeated on the physical subset (`03b`) to show the headline does not depend on the extremes.
- **Remote-sensing layers** come from public Earth Engine products sampled at the mesh vertices; source identifiers are listed in the manuscript.
- **Compute.** A single RTX 5090 workstation suffices for everything here. Fleet pretraining is quick per site and scales with mesh size.

---

## Citation

If you use this code, please cite the paper (details to be finalized on publication):

> Rahman, M. and Sommers, A. (2026). Interpretable machine learning and self-supervised embeddings for understanding subglacial processes and enabling glaciological intelligence. *Environmental Research Letters* (in preparation).

A `CITATION.cff` is provided at the repository root for citation-management tools.

---

## License

MIT, see `LICENSE`.

---

## Contact

Mashrekur Rahman, mashrekur.rahman@dartmouth.edu
