#!/usr/bin/env python
# ============================================================================
# 05_assemble_mesh.py - Build per-site GlacierJEPA graphs (nodes + edges)
# ============================================================================
# Fuses, per glacier:
#   - SIMULATION physics  (from the .mat files: N, head, u_b/vel, tau_b, water)
#   - REMOTE SENSING      (data/rs/<site>/*.parquet: AlphaEarth-64, ERA5,
#                          MODIS LST, MODIS snow, DEM)
#   - GEOMETRY            (zs, zb, H)
# into a graph where:
#   - each NODE = one mesh vertex, feature vector x = [physics | geometry | RS]
#   - each EDGE = a Delaunay-triangulation connection between vertices,
#     edge_attr = [dx, dy, distance]  (so the encoder feels direction + slope)
#
# Why a graph: subglacial water pressure at a vertex is set by its NEIGHBORS
# (where water can flow to/from). A flat table loses that; the mesh graph keeps
# it. This is the substrate for mesh-JEPA pretraining + the site encoders.
#
# Time handling: simulation vars are hourly/daily; RS + geometry are static.
# For the spatial JEPA pass we collapse simulation vars to a melt-season
# summary (median + a high-percentile) per vertex → one feature vector/node.
# Temporal dynamics are added later via the sequence head, not here.
#
# Outputs per site:
#   data/graphs/<site>.pt            PyG Data object (x, edge_index, edge_attr, pos)
#   data/graphs/<site>_features.parquet   flat vertex×feature table (inspection)
#   data/graphs/<site>_meta.json     feature names, scaling stats, provenance
#
# Setup:
#   pip install torch-geometric pyarrow scipy
#
# Run:
#   python 05_assemble_mesh.py                  # all sites with RS data present
#   python 05_assemble_mesh.py --sites drang_drung
# ============================================================================
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
import scipy.io as sio
from scipy.spatial import Delaunay

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('assemble')

DATA_DIR  = Path('data')
RS_DIR    = Path('data/rs')
OUT_DIR   = Path('data/graphs'); OUT_DIR.mkdir(parents=True, exist_ok=True)

# Melt-season month window used to summarize time-varying simulation fields
MELT_MONTHS = (5, 6, 7, 8, 9)

# ----------------------------------------------------------------------------
# Site registry - how to read each site's simulation file + coordinates
# ----------------------------------------------------------------------------
SITES = {
    'drang_drung': {
        'sim_file': 'DD_meltinput_2018_fs_Mash.mat',
        'coord_file': 'DD_modeled.mat', 'coord_reader': 'scipy', 'epsg': 32643,
        'target': 'u_b', 'hourly': True},
    'helheim': {
        'sim_file': 'Helheim_big_seasonal_bigmelt_for_Mash.mat',
        'coord_file': None, 'epsg': 3413, 'target': 'vel', 'hourly': False},
    'thwaites': {
        'sim_file': 'Thwaites_11points_for_Mash.mat',
        'coord_file': None, 'epsg': 3031, 'target': 'vel', 'hourly': False},
    'nw_greenland': {
        'sim_file': 'NW_IS_MERRA2_for_Mash.mat',
        'coord_file': None, 'epsg': 3413, 'target': 'vel', 'hourly': False},
}

RS_LAYERS = ['alphaearth', 'era5land', 'modis_lst', 'modis_snow', 'dem']


# ----------------------------------------------------------------------------
# Readers
# ----------------------------------------------------------------------------
def _xy_to_lonlat(x, y, epsg):
    from pyproj import Transformer
    t = Transformer.from_crs(f'EPSG:{epsg}', 'EPSG:4326', always_xy=True)
    lon, lat = t.transform(x, y)
    return np.asarray(lon), np.asarray(lat)


def read_coords(cfg):
    """Return (x, y) projected coords for triangulation, plus (lon, lat)."""
    cname = cfg.get('coord_file') or cfg['sim_file']
    reader = cfg.get('coord_reader', 'h5')
    fp = DATA_DIR / cname
    if reader == 'scipy':
        m = sio.loadmat(fp)
        x = np.ravel(m['x'].astype(float)); y = np.ravel(m['y'].astype(float))
    else:
        with h5py.File(fp, 'r') as f:
            x = np.ravel(np.array(f['x']).astype(float))
            y = np.ravel(np.array(f['y']).astype(float))
    lon, lat = _xy_to_lonlat(x, y, cfg['epsg'])
    return x, y, lon, lat


def summarize_sim(cfg):
    """Collapse time-varying simulation fields to per-vertex summary features."""
    fp = DATA_DIR / cfg['sim_file']
    out = {}
    with h5py.File(fp, 'r') as f:
        def field(name):
            return np.array(f[name]).astype(np.float32) if name in f else None

        N    = field('N')
        head = field('head')
        W    = field('waterinput')
        tgt  = field(cfg['target'])           # u_b or vel
        # tau_b is MATLAB-complex; read real part if present
        tau  = None
        if 'tau_b' in f:
            tb = f['tau_b']
            try:
                tau = np.array(tb['real']).astype(np.float32)
            except Exception:
                tau = np.array(tb).astype(np.float32)

    # Determine time axis and melt-season mask
    n_t = tgt.shape[0]
    if cfg['hourly']:
        doy = np.arange(n_t) // 24
    else:
        doy = np.arange(n_t)                  # daily
    edges = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    months = np.searchsorted(edges, doy, side='right')
    melt = np.isin(months, MELT_MONTHS)
    if melt.sum() < 5:                        # single-snapshot files
        melt = np.ones(n_t, dtype=bool)

    def summ(arr, prefix):
        if arr is None:
            return
        a = arr[melt]
        out[f'{prefix}_median'] = np.nanmedian(a, axis=0)
        out[f'{prefix}_p90']    = np.nanpercentile(a, 90, axis=0)
        out[f'{prefix}_std']    = np.nanstd(a, axis=0)

    summ(N / 1e6 if N is not None else None, 'N_MPa')
    summ(head, 'head')
    summ(W, 'water')
    summ(tau, 'tau_b')
    # target summary (kept separate; used as label / validation, not input)
    tgt_m = tgt[melt]
    out['target_median'] = np.nanmedian(tgt_m, axis=0)
    out['target_p90']    = np.nanpercentile(tgt_m, 90, axis=0)
    # fraction of time with negative N (unphysical-regime diagnostic)
    if N is not None:
        out['frac_negN'] = np.mean(N[melt] < 0, axis=0).astype(np.float32)
    return out


def load_rs(site):
    """Merge available RS parquet layers on vertex_id → DataFrame."""
    site_dir = RS_DIR / site
    merged = None
    for layer in RS_LAYERS:
        fp = site_dir / f'{layer}.parquet'
        if not fp.exists():
            log.warning(f'  [{site}] RS layer missing: {layer}')
            continue
        df = pd.read_parquet(fp)
        keep = [c for c in df.columns if c not in ('lon', 'lat')]
        df = df[keep].rename(columns={c: c for c in keep})
        # prefix non-id columns with layer name to avoid collisions
        df = df.rename(columns={c: (c if c == 'vertex_id' else f'{layer}__{c}')
                                for c in df.columns})
        merged = df if merged is None else merged.merge(df, on='vertex_id',
                                                        how='outer')
    return merged


# ----------------------------------------------------------------------------
# Graph construction
# ----------------------------------------------------------------------------
def build_edges(x, y):
    """Delaunay triangulation → undirected edge_index + edge_attr [dx,dy,dist]."""
    pts = np.column_stack([x, y])
    tri = Delaunay(pts)
    edges = set()
    for s in tri.simplices:                   # each triangle → 3 edges
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
            edges.add((min(a, b), max(a, b)))
    e = np.array(sorted(edges)).T             # (2, E)
    # make bidirectional
    src = np.concatenate([e[0], e[1]])
    dst = np.concatenate([e[1], e[0]])
    dx = x[dst] - x[src]
    dy = y[dst] - y[src]
    dist = np.sqrt(dx**2 + dy**2)
    edge_index = np.vstack([src, dst]).astype(np.int64)
    edge_attr = np.column_stack([dx, dy, dist]).astype(np.float32)
    return edge_index, edge_attr


def assemble_site(site, cfg):
    log.info(f'\n=== {site} ===')
    x, y, lon, lat = read_coords(cfg)
    n_v = len(x)
    log.info(f'  {n_v:,} vertices')

    sim = summarize_sim(cfg)
    sim_names = list(sim.keys())
    # geometry
    cname = cfg.get('coord_file') or cfg['sim_file']
    reader = cfg.get('coord_reader', 'h5')
    if reader == 'scipy':
        m = sio.loadmat(DATA_DIR / cname)
        zs = np.ravel(m['zs'].astype(np.float32)); zb = np.ravel(m['zb'].astype(np.float32))
    else:
        with h5py.File(DATA_DIR / cname, 'r') as f:
            zs = np.ravel(np.array(f['zs']).astype(np.float32))
            zb = np.ravel(np.array(f['zb']).astype(np.float32))
    H = zs - zb

    # RS
    rs = load_rs(site)
    if rs is not None:
        rs = rs.sort_values('vertex_id').set_index('vertex_id')
        rs = rs.reindex(range(n_v))           # align to vertex order, fill gaps
    rs_names = list(rs.columns) if rs is not None else []

    # --- assemble feature matrix ---
    feat_cols, mat = [], []
    for k in sim_names:                       # simulation summaries (exclude target)
        if k.startswith('target'):
            continue
        feat_cols.append(f'sim__{k}'); mat.append(np.asarray(sim[k], np.float32))
    for nm, arr in [('geom__zs', zs), ('geom__zb', zb), ('geom__H', H)]:
        feat_cols.append(nm); mat.append(arr.astype(np.float32))
    if rs is not None:
        for c in rs_names:
            feat_cols.append(c); mat.append(rs[c].to_numpy(np.float32))
    X = np.column_stack(mat)                   # (n_v, F)

    # targets (kept separate)
    y_med = np.asarray(sim['target_median'], np.float32)
    y_p90 = np.asarray(sim['target_p90'], np.float32)

    # impute NaNs with column medians; record mask
    nan_mask = np.isnan(X)
    col_med = np.nanmedian(X, axis=0)
    col_med = np.where(np.isnan(col_med), 0.0, col_med)
    X = np.where(nan_mask, col_med, X)

    # standardize features (store stats for inverse / reuse)
    mu = X.mean(0); sd = X.std(0) + 1e-6
    Xz = (X - mu) / sd

    # edges
    edge_index, edge_attr = build_edges(x, y)
    log.info(f'  graph: {X.shape[1]} node features, '
             f'{edge_index.shape[1]:,} directed edges')

    # --- save PyG graph ---
    import torch
    from torch_geometric.data import Data
    data = Data(
        x=torch.tensor(Xz, dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
        pos=torch.tensor(np.column_stack([x, y]), dtype=torch.float32),
    )
    data.y_median = torch.tensor(y_med)
    data.y_p90 = torch.tensor(y_p90)
    data.lon = torch.tensor(lon, dtype=torch.float32)
    data.lat = torch.tensor(lat, dtype=torch.float32)
    torch.save(data, OUT_DIR / f'{site}.pt')

    # --- save flat table + meta ---
    tbl = pd.DataFrame(X, columns=feat_cols)
    tbl.insert(0, 'vertex_id', np.arange(n_v))
    tbl['lon'] = lon; tbl['lat'] = lat
    tbl['target_median'] = y_med; tbl['target_p90'] = y_p90
    tbl.to_parquet(OUT_DIR / f'{site}_features.parquet', index=False)

    meta = {
        'site': site, 'n_vertices': int(n_v),
        'n_node_features': int(X.shape[1]),
        'n_edges_directed': int(edge_index.shape[1]),
        'feature_names': feat_cols,
        'rs_layers_present': [l for l in RS_LAYERS
                              if (RS_DIR / site / f'{l}.parquet').exists()],
        'target': cfg['target'],
        'feature_mean': mu.tolist(), 'feature_std': sd.tolist(),
        'nan_fraction_per_feature': nan_mask.mean(0).round(4).tolist(),
    }
    (OUT_DIR / f'{site}_meta.json').write_text(json.dumps(meta, indent=2))
    log.info(f'  ✓ saved {site}.pt, {site}_features.parquet, {site}_meta.json')
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sites', nargs='+', default=list(SITES.keys()))
    args = ap.parse_args()
    summary = {}
    for site in args.sites:
        if not (RS_DIR / site).exists():
            log.warning(f'{site}: no RS data dir yet - run 04_acquire_gee first. Skipping.')
            continue
        summary[site] = assemble_site(site, SITES[site])
    (OUT_DIR / 'assembly_summary.json').write_text(
        json.dumps(summary, indent=2, default=str))
    log.info(f'\n✓ All done. Graphs in {OUT_DIR}/')


if __name__ == '__main__':
    main()
