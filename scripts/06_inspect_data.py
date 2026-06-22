#!/usr/bin/env python
# ============================================================================
# 06_inspect_data.py - Visual + numeric QC of all acquired data per site
# ============================================================================
# Works fully OFFLINE on already-downloaded files. For each site it:
#   1. Reports RS layer coverage, NaN fractions, value ranges (numeric QC)
#   2. Plots spatial maps of key fields on the mesh (lon/lat scatter), so you
#      can eyeball whether each layer landed in the right place and looks sane
#   3. Plots cross-layer relationships (e.g. simulation N vs observed context)
#   4. Flags obvious problems: wrong-hemisphere coords, all-NaN layers,
#      degenerate constant fields
#
# Reads:
#   data/rs/<site>/*.parquet                 (RS layers)
#   data/graphs/<site>_features.parquet       (assembled features, if present)
#
# Outputs:
#   figures/inspection/<site>_rs_maps.png      spatial maps of each RS layer
#   figures/inspection/<site>_distributions.png  histograms of all features
#   figures/inspection/<site>_correlations.png   feature correlation heatmap
#   results/data_inspection_report.txt          numeric QC across all sites
#
# Run (offline OK):
#   python 06_inspect_data.py
#   python 06_inspect_data.py --sites helheim
# ============================================================================
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('inspect')

RS_DIR  = Path('data/rs')
GR_DIR  = Path('data/graphs')
FIG_DIR = Path('figures/inspection'); FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR = Path('results'); RES_DIR.mkdir(exist_ok=True)

RS_LAYERS = ['alphaearth', 'era5land', 'modis_lst', 'modis_snow', 'dem']

# Expected geographic bounds per site (sanity check for projection errors)
EXPECTED_BOUNDS = {  # (lon_min, lon_max, lat_min, lat_max)
    'drang_drung': (75, 78, 32, 35),       # Ladakh, India
    'helheim':     (-42, -37, 65, 68),     # SE Greenland
    'thwaites':    (-115, -100, -76, -73), # Antarctica (note: SOUTH)
    'nw_greenland':(-62, -45, 73, 78),     # NW Greenland
}

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 200, 'font.size': 9,
    'axes.titlesize': 10, 'font.family': 'sans-serif', 'savefig.bbox': 'tight',
})

report = []
def rep(s=''):
    print(s); report.append(s)


def representative_cols(df):
    """Pick a few interpretable columns to map (skip the 64 AE dims)."""
    pri = ['era5land__era5_t2m', 'era5land__era5_runoff',
           'modis_lst__modis_lst_day', 'modis_snow__first',
           'dem__dem_elev', 'dem__dem_slope', 'alphaearth__A00']
    return [c for c in pri if c in df.columns]


def load_merged_rs(site):
    """Merge all RS layers for a site on vertex_id."""
    site_dir = RS_DIR / site
    merged = None
    for layer in RS_LAYERS:
        fp = site_dir / f'{layer}.parquet'
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        df = df.rename(columns={c: (c if c in ('vertex_id', 'lon', 'lat')
                                    else f'{layer}__{c}') for c in df.columns})
        if merged is None:
            merged = df
        else:
            drop = [c for c in ('lon', 'lat') if c in df.columns]
            merged = merged.merge(df.drop(columns=drop), on='vertex_id', how='outer')
    return merged


def inspect_site(site):
    rep('=' * 78)
    rep(f'SITE: {site}')
    rep('=' * 78)

    df = load_merged_rs(site)
    if df is None:
        rep('  no RS data found - skipping'); return
    n = len(df)
    rep(f'  vertices: {n:,}')

    # --- geographic sanity ---
    if 'lon' in df and 'lat' in df:
        lo, la = df['lon'], df['lat']
        rep(f'  bounds: lon {lo.min():.2f}..{lo.max():.2f}  '
            f'lat {la.min():.2f}..{la.max():.2f}')
        if site in EXPECTED_BOUNDS:
            xlo, xhi, ylo, yhi = EXPECTED_BOUNDS[site]
            ok = (xlo <= lo.mean() <= xhi) and (ylo <= la.mean() <= yhi)
            if not ok:
                rep(f'  ⚠ WARNING: coords outside expected bounds '
                    f'{EXPECTED_BOUNDS[site]} - likely projection error!')

    # --- per-layer numeric QC ---
    rep('  layer coverage / quality:')
    for layer in RS_LAYERS:
        cols = [c for c in df.columns if c.startswith(f'{layer}__')]
        if not cols:
            rep(f'    {layer:12s} MISSING'); continue
        sub = df[cols]
        nan_frac = sub.isna().mean().mean()
        const = sum(sub[c].nunique() <= 1 for c in cols)
        rep(f'    {layer:12s} {len(cols):2d} cols | NaN {nan_frac*100:4.1f}% | '
            f'{const} constant cols')

    # --- figure 1: spatial maps of representative layers ---
    mcols = representative_cols(df)
    if mcols and 'lon' in df:
        ncol = 3
        nrow = int(np.ceil(len(mcols) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.4 * nrow),
                                 squeeze=False)
        for i, c in enumerate(mcols):
            ax = axes[i // ncol][i % ncol]
            vals = df[c].to_numpy()
            finite = np.isfinite(vals)
            sc = ax.scatter(df['lon'][finite], df['lat'][finite],
                            c=vals[finite], s=3, cmap='viridis')
            ax.set_title(c.replace('__', '\n'), fontsize=8)
            ax.set_aspect('equal', 'box')
            plt.colorbar(sc, ax=ax, shrink=0.8)
        for j in range(len(mcols), nrow * ncol):
            axes[j // ncol][j % ncol].axis('off')
        fig.suptitle(f'{site}: RS layers on the mesh', y=1.00, fontsize=12)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f'{site}_rs_maps.png'); plt.close(fig)
        rep(f'  ✓ {FIG_DIR}/{site}_rs_maps.png')

    # --- figure 2: distributions (assembled features if available) ---
    feat_fp = GR_DIR / f'{site}_features.parquet'
    src = pd.read_parquet(feat_fp) if feat_fp.exists() else df
    num = src.select_dtypes(include=[np.number])
    # don't plot all 90; pick non-AE + a couple AE
    plot_cols = [c for c in num.columns
                 if not c.startswith('alphaearth__')
                 and c not in ('vertex_id',)][:16]
    if plot_cols:
        ncol = 4; nrow = int(np.ceil(len(plot_cols) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow),
                                 squeeze=False)
        for i, c in enumerate(plot_cols):
            ax = axes[i // ncol][i % ncol]
            v = num[c].replace([np.inf, -np.inf], np.nan).dropna()
            ax.hist(v, bins=40, color='#1565C0', alpha=0.8)
            ax.set_title(c, fontsize=7)
            ax.tick_params(labelsize=6)
        for j in range(len(plot_cols), nrow * ncol):
            axes[j // ncol][j % ncol].axis('off')
        fig.suptitle(f'{site}: feature distributions', y=1.00, fontsize=12)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f'{site}_distributions.png'); plt.close(fig)
        rep(f'  ✓ {FIG_DIR}/{site}_distributions.png')

    # --- figure 3: correlation heatmap (non-AE features) ---
    corr_cols = [c for c in num.columns
                 if not c.startswith('alphaearth__')
                 and c not in ('vertex_id', 'lon', 'lat')]
    if len(corr_cols) >= 3:
        C = num[corr_cols].replace([np.inf, -np.inf], np.nan).corr()
        fig, ax = plt.subplots(figsize=(0.5 * len(corr_cols) + 2,
                                        0.5 * len(corr_cols) + 2))
        im = ax.imshow(C, cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_cols)))
        ax.set_xticklabels(corr_cols, rotation=90, fontsize=6)
        ax.set_yticks(range(len(corr_cols)))
        ax.set_yticklabels(corr_cols, fontsize=6)
        plt.colorbar(im, ax=ax, shrink=0.8, label='correlation')
        ax.set_title(f'{site}: feature correlations')
        fig.tight_layout()
        fig.savefig(FIG_DIR / f'{site}_correlations.png'); plt.close(fig)
        rep(f'  ✓ {FIG_DIR}/{site}_correlations.png')

    rep('')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sites', nargs='+',
                    default=['drang_drung', 'helheim', 'thwaites', 'nw_greenland'])
    args = ap.parse_args()
    for site in args.sites:
        if (RS_DIR / site).exists():
            inspect_site(site)
        else:
            rep(f'{site}: no data dir yet, skipping')
    (RES_DIR / 'data_inspection_report.txt').write_text('\n'.join(report))
    log.info(f'\n✓ Report: {RES_DIR}/data_inspection_report.txt')
    log.info(f'  Figures: {FIG_DIR}/')


if __name__ == '__main__':
    main()
