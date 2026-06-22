#!/usr/bin/env python
# ============================================================================
# fig2_locations_map.py - Figure 2 (Methods / Study Area): the four sites
# ============================================================================
# A compact global locator (labeled lat/lon graticule) plus one zoomed inset
# per site showing the actual mesh footprint over a light land basemap, each
# with its own coordinate grid. Purely geographic: no results shown. Per-site
# colors are consistent identity colors used across the paper.
#
# Insets use a SQUARE projected extent so the bottom row packs evenly (no
# distortion, just symmetric padding around each footprint).
#
# Setup:  pip install cartopy pyarrow
# Run:    python fig2_locations_map.py
# Out:    figures/paper/fig2_locations_map.{pdf,png}
# ============================================================================
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import cartopy.crs as ccrs
import cartopy.feature as cfeature

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'axes.linewidth': 0.8,
})
INK, MUTED = '#1b1b1b', '#6f6f6f'
LAND, OCEAN, COAST, GRIDC = '#ece7db', '#ffffff', '#b9b3a6', '#cdc7ba'

# display name, region, identity color, global-label offset (dx,dy pts), ha
SITE = {
    'drang_drung':  dict(name='Drang Drung', region='Ladakh, Himalaya',
                         color='#E69F00', off=(8, -1), ha='left'),
    'helheim':      dict(name='Helheim', region='SE Greenland',
                         color='#56B4E9', off=(9, 0), ha='left'),    # -> Atlantic
    'thwaites':     dict(name='Thwaites', region='Amundsen Sea, Antarctica',
                         color='#D55E00', off=(0, 9), ha='center'),
    'nw_greenland': dict(name='NW Greenland', region='Greenland (NW margin)',
                         color='#0072B2', off=(0, 9), ha='center'),  # straight up
}
ORDER = ['drang_drung', 'helheim', 'thwaites', 'nw_greenland']
GRAPH_DIR = Path('data/graphs')
PC = ccrs.PlateCarree()


def load_lonlat(site):
    fp = GRAPH_DIR / f'{site}_features.parquet'
    if not fp.exists():
        return None
    df = pd.read_parquet(fp, columns=['lon', 'lat'])
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=['lon', 'lat'])


def add_basemap(ax, scale='50m'):
    try:
        ax.add_feature(cfeature.OCEAN.with_scale(scale), facecolor=OCEAN, zorder=0)
        ax.add_feature(cfeature.LAND.with_scale(scale), facecolor=LAND, zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale(scale), edgecolor=COAST,
                       linewidth=0.6, zorder=1)
    except Exception as e:
        print(f'  [basemap skipped: {e}]'); ax.set_facecolor(OCEAN)


def add_grid(ax, xlocs=None, ylocs=None, nbins=None):
    """Horizontal, bottom+left-only coordinate labels; version-robust."""
    try:
        gl = ax.gridlines(draw_labels=True, linewidth=0.4, color=GRIDC,
                          alpha=0.9, linestyle=(0, (1, 2)))
    except Exception:
        gl = ax.gridlines(draw_labels=False, linewidth=0.4, color=GRIDC,
                          alpha=0.9, linestyle=(0, (1, 2)))
    if xlocs is not None: gl.xlocator = mticker.FixedLocator(list(xlocs))
    elif nbins is not None: gl.xlocator = mticker.MaxNLocator(nbins)
    if ylocs is not None: gl.ylocator = mticker.FixedLocator(list(ylocs))
    elif nbins is not None: gl.ylocator = mticker.MaxNLocator(nbins)
    # turn OFF top + right, keep horizontal - try new + old cartopy attr names
    for attr, val in (('top_labels', False), ('right_labels', False),
                      ('xlabels_top', False), ('ylabels_right', False),
                      ('rotate_labels', False)):
        try: setattr(gl, attr, val)
        except Exception: pass
    for attr in ('xlabel_style', 'ylabel_style'):
        try: setattr(gl, attr, {'size': 6.5, 'color': MUTED})
        except Exception: pass
    return gl


def frame_color(ax, c, lw):
    try:
        ax.spines['geo'].set_edgecolor(c); ax.spines['geo'].set_linewidth(lw)
    except Exception:
        try: ax.outline_patch.set_edgecolor(c); ax.outline_patch.set_linewidth(lw)
        except Exception: pass


def tag(ax, letter):
    ax.text(0.04, 0.94, letter, transform=ax.transAxes, fontsize=12.5,
            fontweight='bold', va='top', ha='left', color='white', zorder=10,
            bbox=dict(boxstyle='round,pad=0.22', fc=INK, ec='none'))


def square_extent(ax, proj, lon, lat, margin=0.22):
    """Set a SQUARE extent (in projected coords) around the footprint."""
    p = proj.transform_points(PC, lon, lat)
    xs, ys = p[:, 0], p[:, 1]
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2
    half = max(half, 1.0) * (1 + margin)
    ax.set_extent([cx - half, cx + half, cy - half, cy + half], crs=proj)


# ---------------------------------------------------------------------------
data = {s: load_lonlat(s) for s in ORDER}
miss = [s for s in ORDER if data[s] is None]
if miss: print('WARNING: missing feature parquets for:', ', '.join(miss))
cent = {s: ((float(d['lon'].median()), float(d['lat'].median())) if d is not None else (0, 0))
        for s, d in data.items()}

fig = plt.figure(figsize=(13, 7.0))
gs = fig.add_gridspec(2, 4, height_ratios=[0.80, 1.0], hspace=0.40, wspace=0.14,
                      left=0.04, right=0.96, top=0.97, bottom=0.12)

# ---- (a) compact global locator -------------------------------------------
axg = fig.add_subplot(gs[0, 1:3], projection=PC)
axg.set_global()
add_basemap(axg, '110m')
add_grid(axg, xlocs=range(-180, 181, 60), ylocs=range(-90, 91, 30))
frame_color(axg, '#dcd7ca', 0.9)
for s in ORDER:
    if data[s] is None: continue
    lon0, lat0 = cent[s]; c = SITE[s]['color']
    axg.scatter(lon0, lat0, s=85, transform=PC, zorder=6,
                facecolor=c, edgecolor='white', linewidth=1.3)
    axg.annotate(SITE[s]['name'], xy=(lon0, lat0),
                 xycoords=PC._as_mpl_transform(axg),
                 xytext=SITE[s]['off'], textcoords='offset points',
                 ha=SITE[s]['ha'], va='center', fontsize=8, color=c,
                 fontweight='bold', zorder=7)
tag(axg, 'a')

# ---- (b-e) per-site square insets -----------------------------------------
cells = [gs[1, 0], gs[1, 1], gs[1, 2], gs[1, 3]]; tags = ['b', 'c', 'd', 'e']
for j, s in enumerate(ORDER):
    lon0, lat0 = cent[s]
    proj = ccrs.Stereographic(central_latitude=lat0, central_longitude=lon0)
    ax = fig.add_subplot(cells[j], projection=proj)
    d = data[s]; c = SITE[s]['color']
    if d is not None:
        lon, lat = d['lon'].to_numpy(), d['lat'].to_numpy()
        square_extent(ax, proj, lon, lat)
        add_basemap(ax, '50m')
        ax.scatter(lon, lat, s=2.2, c=c, alpha=0.55, linewidths=0,
                   transform=PC, zorder=3, rasterized=True)
    add_grid(ax, nbins=3)
    frame_color(ax, c, 1.6)
    ax.set_title(SITE[s]['name'], color=c, fontsize=12, fontweight='bold', pad=6)
    ax.text(0.5, -0.22, SITE[s]['region'], transform=ax.transAxes, ha='center',
            va='top', color=MUTED, fontsize=8.5)
    tag(ax, tags[j])

out = Path('figures/paper'); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / 'fig2_locations_map.pdf', bbox_inches='tight')
fig.savefig(out / 'fig2_locations_map.png', dpi=300, bbox_inches='tight')
print('wrote', out / 'fig2_locations_map.pdf', 'and .png')
