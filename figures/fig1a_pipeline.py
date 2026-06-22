#!/usr/bin/env python
# ============================================================================
# fig1a_pipeline.py - Figure 1a (methods): how the models are trained
# ============================================================================
# CS-infographic, two bands:
#   TOP   Supervised modeling - fused features/sequences -> the model ladder
#         (Linear / Random Forest / LSTM) -> predict ice velocity / sliding,
#         with the year-holdout + cross-site validation protocol.
#   BOTTOM  1 Data        per-site mesh graphs + fused feature sources
#           2 GNN-JEPA    self-supervised pretraining architecture
#                         (connected-node masking, context + EMA target
#                          encoders, predictor, VICReg) -> 64-d embeddings.
# Methods-only: no learned-result labels.  Self-contained pure matplotlib.
# Run:  python fig1a_pipeline.py  ->  figures/paper/fig1a_pipeline.{pdf,png}
# ============================================================================
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
})
INK, MUTED, RULE = '#1b1b1b', '#6f6f6f', '#d8d3c6'
BOX, BOX_E = '#f4f1ea', '#cdc7ba'
TOK_G, TOK_T = '#e3e3e3', '#d9cfb6'
CTX_C, MSK_C = '#cfe0f0', '#2b2b2b'
WHITE = '#ffffff'
SITE = ['#E69F00', '#56B4E9', '#D55E00', '#0072B2']
SRC = {'sim': '#1b1b1b', 'geom': '#8c6d4b', 'ae': '#009E73',
       'era5': '#CC79A7', 'modis': '#7d7d7d'}
LSTM_C = '#0072B2'


def spaced(s, gap='\u200a\u200a'): return gap.join(list(s))

def badge(ax, x, y, num, title, fs=16):
    ax.add_patch(FancyBboxPatch((x, y - 2.0), 4.0, 4.0,
                 boxstyle='round,pad=0,rounding_size=0.8', fc=INK, ec='none', zorder=6))
    ax.text(x + 2.0, y, str(num), ha='center', va='center', color='white',
            fontsize=13, fontweight='bold', zorder=7)
    ax.text(x + 5.6, y, title, ha='left', va='center', color=INK, fontsize=fs, fontweight='bold')

def rbox(ax, x, y, w, h, fc=BOX, ec=BOX_E, lw=1.2, dashed=False, rs=1.0, z=2):
    ls = (0, (4, 3)) if dashed else 'solid'
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={rs}',
                 fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=z))

def cbox(ax, x, y, w, h, title, sub, fill=BOX, tcolor=INK, tfs=11.5):
    rbox(ax, x, y, w, h, fc=fill)
    ax.text(x + w/2, y + h*0.62, title, ha='center', va='center', color=tcolor,
            fontsize=tfs, fontweight='bold')
    if sub:
        ax.text(x + w/2, y + h*0.27, sub, ha='center', va='center', color=MUTED, fontsize=8.6)

def srow(ax, x, y, w, h, name, spec, bar):
    rbox(ax, x, y, w, h, fc=WHITE, lw=1.0, rs=0.6)
    ax.add_patch(FancyBboxPatch((x + 0.4, y + 0.5), 0.8, h - 1.0,
                 boxstyle='round,pad=0,rounding_size=0.25', fc=bar, ec='none', zorder=3))
    ax.text(x + 2.2, y + h/2, name, ha='left', va='center', color=INK, fontsize=9.8, fontweight='bold')
    ax.text(x + w - 1.4, y + h/2, spec, ha='right', va='center', color=MUTED, fontsize=8.4)

def tokens(ax, x, y, n, color, bw=1.7, bh=5.8, gap=0.7):
    for i in range(n):
        rbox(ax, x + i*(bw+gap), y, bw, bh, fc=color, ec=BOX_E, lw=0.8, rs=0.4, z=3)

def arrow(ax, x0, y0, x1, y1, lw=1.5, color=INK, dashed=False):
    ls = (0, (4, 3)) if dashed else 'solid'
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=13,
                 lw=lw, color=color, linestyle=ls, shrinkA=0, shrinkB=0, zorder=5))

def line(ax, x0, y0, x1, y1, lw=1.3, color=INK, z=3):
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw, zorder=z, solid_capstyle='round')

def mesh(ax, cx, cy, rx, ry, n=22, masked=False, seed=4):
    rng = np.random.default_rng(seed)
    pts = np.column_stack([cx + rng.uniform(-rx, rx, n), cy + rng.uniform(-ry, ry, n)])
    from itertools import combinations
    for i, j in combinations(range(n), 2):
        if ((pts[i]-pts[j])**2).sum()**0.5 < min(rx, ry)*0.9:
            line(ax, *pts[i], *pts[j], lw=0.6, color=BOX_E, z=2)
    if masked:
        mflag = rng.random(n) < 0.35
        for k, p in enumerate(pts):
            ax.add_patch(Circle(p, 0.8, fc=(MSK_C if mflag[k] else CTX_C), ec='white', lw=0.5, zorder=4))
    else:
        for k, p in enumerate(pts):
            ax.add_patch(Circle(p, 0.8, fc=SITE[k % 4], ec='white', lw=0.5, zorder=4))

# --------------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=(17, 12.6))
ax.set_xlim(0, 172); ax.set_ylim(0, 126); ax.axis('off')

# ============================ TOP - SUPERVISED MODELING =====================
ax.text(3, 123, 'Supervised modeling', ha='left', va='center', color=INK, fontsize=15.5, fontweight='bold')
ax.text(3, 118.7, 'predict ice velocity / basal sliding $u_b$ from the fused mesh features',
        ha='left', va='center', color=MUTED, fontsize=9.6)

YB = 95          # one baseline -> arrows stay horizontal
H = 9
# Inputs -> Model -> Prediction -> Loss -> Optimize
cbox(ax, 6,   YB - H/2, 24, H, 'Inputs', 'features \u00b7 sequences', tfs=10.5)
cbox(ax, 39,  YB - H/2, 24, H, 'Model', 'linear \u00b7 RF \u00b7 LSTM', tfs=10.5)
cbox(ax, 72,  YB - H/2, 20, H, 'Prediction', '$\\hat{y}$', tfs=10.5)
cbox(ax, 101, YB - H/2, 20, H, 'Loss', '$\\hat{y}$ vs $y$', tfs=10.5)
cbox(ax, 130, YB - H/2, 24, H, 'Optimize', 'update params', tfs=10.5)
# Target feeds the loss from above
cbox(ax, 101, 107, 20, H, 'Target', 'velocity / $u_b$', tfs=10.5)
arrow(ax, 111, 107, 111, YB + H/2 + 0.2)          # target -> loss (vertical)
# horizontal flow arrows (all on YB)
arrow(ax, 30, YB, 38.4, YB)
arrow(ax, 63, YB, 71.4, YB)
arrow(ax, 92, YB, 100.4, YB)
arrow(ax, 121, YB, 129.4, YB)
# feedback loop: optimize -> back to model (elbow below the baseline)
line(ax, 142, YB - H/2, 142, 84, lw=1.3, color=MUTED)
line(ax, 142, 84, 51, 84, lw=1.3, color=MUTED)
arrow(ax, 51, 84, 51, YB - H/2 - 0.2, lw=1.3, color=MUTED)
ax.text(96.5, 82.3, 'iterate to fit', ha='center', va='center', color=MUTED,
        fontsize=8.2, style='italic')
# validation protocol
ax.text(96.5, 77.0, 'train 2018\u201320  \u2192  test 2022\u201323   \u00b7   per-site cross-validation',
        ha='center', va='center', color=MUTED, fontsize=8.8)

# ============================ divider =======================================
line(ax, 3, 67, 169, 67, lw=1.1, color=RULE)

# ============================ BOTTOM-LEFT - 1 DATA ==========================
badge(ax, 3, 60, 1, 'Data')
mesh(ax, 28, 51, 13, 3.6, n=24, seed=7)
ax.text(28, 44.5, 'per-site Delaunay mesh graphs', ha='center', va='center',
        color=MUTED, fontsize=8.8, style='italic')
ax.text(3, 41.0, spaced('FUSED FEATURE SOURCES'), ha='left', va='center',
        color=MUTED, fontsize=7.8, fontweight='bold')
rows = [('SHAKTI\u2013ISSM', '$N$ \u00b7 head \u00b7 water \u00b7 gap \u00b7 $u_b$', SRC['sim']),
        ('Geometry / DEM', 'surface \u00b7 bed \u00b7 thickness', SRC['geom']),
        ('AlphaEarth', '64-d satellite embedding', SRC['ae']),
        ('ERA5-Land', 'climate reanalysis', SRC['era5']),
        ('MODIS', 'land-surface temp \u00b7 snow', SRC['modis'])]
ry = 39.0
for nm, sp, bar in rows:
    srow(ax, 3, ry - 2.8, 50, 2.8, nm, sp, bar); ry -= 3.4
ax.text(3, 18.6, '\u2192  ~83 fused features per mesh vertex', ha='left', va='center',
        color=INK, fontsize=9.8, fontweight='bold')

# ============================ BOTTOM-RIGHT - 2 GNN-JEPA =====================
badge(ax, 64, 60, 2, 'GNN-JEPA pretraining', fs=15)
ax.text(64, 54.6, 'connected-node masking  \u00b7  context + EMA target encoders  \u00b7  VICReg',
        ha='left', va='center', color=MUTED, fontsize=9.0)
mesh(ax, 79, 45, 8, 4.4, n=24, masked=True, seed=3)
ax.add_patch(Circle((70, 36), 0.8, fc=CTX_C, ec='white', lw=0.4, zorder=4)); ax.text(71.3, 36, 'context', va='center', fontsize=8.2, color=INK)
ax.add_patch(Circle((79, 36), 0.8, fc=MSK_C, ec='white', lw=0.4, zorder=4)); ax.text(80.3, 36, 'masked', va='center', fontsize=8.2, color=INK)
cbox(ax, 95, 44.5, 26, 8, 'Context encoder', 'GNN \u00b7 4 MP \u00b7 128 h', tfs=10.5)
cbox(ax, 95, 30.5, 26, 8, 'Target encoder', 'GNN \u00b7 EMA \u00b7 no grad', tfs=10.5)
cbox(ax, 128, 44.5, 23, 8, 'Predictor', 'reps at masked nodes', tfs=10.5)
tokens(ax, 155, 45.5, 4, TOK_G); ax.text(159, 43.0, 'predicted reps', ha='center', va='top', fontsize=8.0, color=MUTED)
tokens(ax, 128, 31.5, 4, TOK_T); ax.text(135.5, 29.0, 'target reps @ masked nodes', ha='left', va='top', fontsize=8.0, color=MUTED)
arrow(ax, 86, 46, 94.4, 48.5)
arrow(ax, 86, 44, 94.4, 34.5)
arrow(ax, 121, 48.5, 127.4, 48.5)
arrow(ax, 151, 48.5, 154.6, 48.5)
arrow(ax, 121, 34.5, 127.4, 34.5)
arrow(ax, 108, 44.5, 108, 38.7, dashed=True, color=MUTED)
ax.text(109.5, 41.6, 'EMA', ha='left', va='center', fontsize=8.0, color=MUTED)
ax.text(159, 34.5, 'GNN-JEPA\n+ VICReg', ha='center', va='center', color=INK, fontsize=10, fontweight='bold', linespacing=1.25)
ax.text(64, 23.0, 'smooth-L1 prediction loss  +  VICReg (variance + covariance)   \u2192   64-d embedding / vertex',
        ha='left', va='center', color=INK, fontsize=9.0, fontweight='bold')

out = Path('figures/paper'); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / 'fig1a_pipeline.pdf', bbox_inches='tight')
fig.savefig(out / 'fig1a_pipeline.png', dpi=300, bbox_inches='tight')
print('wrote', out / 'fig1a_pipeline.pdf', 'and .png')
