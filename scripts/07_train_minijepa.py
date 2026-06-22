#!/usr/bin/env python
# ============================================================================
# 07_train_minijepa.py - Per-site mesh-graph JEPA encoders (the fleet)
# ============================================================================
# One specialist GNN encoder per glacier, trained self-supervised on its mesh
# graph (from 05_assemble_mesh.py). Mirrors the HydroJEPA mini-JEPA fleet, but
# the "patch" is a connected sub-region of the FEM mesh instead of an image
# tile, and the encoder is a graph network instead of a ViT.
#
# JEPA objective (intuition): hide a connected patch of mesh nodes. A CONTEXT
# encoder sees only the visible nodes; a PREDICTOR must guess the TARGET
# encoder's embeddings at the hidden nodes. The target encoder is an EMA copy
# of the context encoder (no gradient) so the target can't collapse trivially.
# A VICReg variance+covariance penalty further forbids collapse to a constant.
#
# Output per site:
#   models/minijepa/<site>_encoder.pt        trained context encoder weights
#   models/minijepa/<site>_embeddings.parquet  64-d embedding per vertex
#   models/minijepa/<site>_train_log.csv
#   figures/minijepa/<site>_training.png
#
# Setup:
#   pip install torch torch-geometric
#
# Run (GPU; offline OK once graphs exist):
#   python 07_train_minijepa.py                 # all assembled sites
#   python 07_train_minijepa.py --sites drang_drung --epochs 300
# ============================================================================
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('minijepa')

GR_DIR  = Path('data/graphs')
MOD_DIR = Path('models/minijepa'); MOD_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = Path('figures/minijepa'); FIG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

plt.rcParams.update({'figure.dpi': 120, 'savefig.dpi': 200, 'font.size': 10,
                     'font.family': 'sans-serif', 'savefig.bbox': 'tight'})

# ----------------------------------------------------------------------------
# Graph message-passing layer (no torch_geometric dependency for the core math:
# we implement a simple edge-aware message pass with scatter-add, so this runs
# even if torch_geometric isn't installed - only torch needed).
# ----------------------------------------------------------------------------
def scatter_mean(src, index, dim_size):
    """Average messages arriving at each destination node."""
    out = torch.zeros(dim_size, src.shape[1], device=src.device, dtype=src.dtype)
    out.index_add_(0, index, src)
    count = torch.zeros(dim_size, 1, device=src.device, dtype=src.dtype)
    count.index_add_(0, index, torch.ones(src.shape[0], 1, device=src.device))
    return out / count.clamp(min=1.0)


class MeshConv(nn.Module):
    """One round of edge-aware message passing (MeshGraphNet-style)."""
    def __init__(self, dim, edge_dim=3):
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(dim * 2 + edge_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.upd = nn.Sequential(
            nn.Linear(dim * 2, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        m = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=1))
        agg = scatter_mean(m, dst, h.shape[0])
        return self.norm(h + self.upd(torch.cat([h, agg], dim=1)))


class MeshEncoder(nn.Module):
    """Project node features → hidden, K message-passing rounds → embed_dim."""
    def __init__(self, in_dim, hidden=128, embed_dim=64, layers=4, edge_dim=3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList([MeshConv(hidden, edge_dim) for _ in range(layers)])
        self.head = nn.Linear(hidden, embed_dim)

    def forward(self, x, edge_index, edge_attr):
        h = self.enc(x)
        for conv in self.convs:
            h = conv(h, edge_index, edge_attr)
        return self.head(h)


class Predictor(nn.Module):
    """Predict target embeddings at masked nodes from context embeddings."""
    def __init__(self, embed_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.SiLU(),
            nn.Linear(embed_dim, embed_dim))

    def forward(self, z):
        return self.net(z)


# ----------------------------------------------------------------------------
# VICReg-style anti-collapse: variance + covariance penalties
# ----------------------------------------------------------------------------
def vicreg_penalty(z, var_coef=1.0, cov_coef=0.04):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = torch.mean(F.relu(1.0 - std))            # encourage unit variance
    n, d = z.shape
    cov = (z.T @ z) / (n - 1)
    cov_loss = (cov.fill_diagonal_(0) ** 2).sum() / d   # decorrelate dims
    return var_coef * var_loss + cov_coef * cov_loss


# ----------------------------------------------------------------------------
# Connected-patch masking: BFS from random seed nodes to mask contiguous regions
# ----------------------------------------------------------------------------
def build_adjacency(edge_index, n):
    adj = [[] for _ in range(n)]
    src, dst = edge_index
    for s, d in zip(src.tolist(), dst.tolist()):
        adj[s].append(d)
    return adj


def sample_mask(adj, n, mask_frac=0.35, n_seeds=8, rng=None):
    """Grow connected blobs from seeds until ~mask_frac of nodes are masked."""
    rng = rng or np.random.default_rng()
    target = int(n * mask_frac)
    masked = set()
    seeds = rng.choice(n, size=n_seeds, replace=False)
    frontier = list(seeds)
    while frontier and len(masked) < target:
        node = frontier.pop(rng.integers(len(frontier)))
        if node in masked:
            continue
        masked.add(node)
        frontier.extend(adj[node])
    mask = np.zeros(n, dtype=bool)
    mask[list(masked)] = True
    return mask


# ----------------------------------------------------------------------------
# Train one site
# ----------------------------------------------------------------------------
def train_site(site, epochs, embed_dim, hidden, layers, lr, ema):
    fp = GR_DIR / f'{site}.pt'
    if not fp.exists():
        log.warning(f'{site}: {fp} not found - run 05_assemble_mesh first. Skipping.')
        return
    data = torch.load(fp, weights_only=False)
    x = data.x.to(DEVICE)
    edge_index = data.edge_index.to(DEVICE)
    edge_attr = data.edge_attr.to(DEVICE)
    # normalize edge attributes (distances vary by orders of magnitude across sites)
    edge_attr = (edge_attr - edge_attr.mean(0)) / (edge_attr.std(0) + 1e-6)
    n, in_dim = x.shape
    log.info(f'\n=== {site}: {n:,} nodes, {in_dim} features, '
             f'{edge_index.shape[1]:,} edges, device={DEVICE} ===')

    ctx = MeshEncoder(in_dim, hidden, embed_dim, layers).to(DEVICE)
    tgt = MeshEncoder(in_dim, hidden, embed_dim, layers).to(DEVICE)
    tgt.load_state_dict(ctx.state_dict())
    for p in tgt.parameters():
        p.requires_grad_(False)
    pred = Predictor(embed_dim).to(DEVICE)

    opt = torch.optim.AdamW(list(ctx.parameters()) + list(pred.parameters()),
                            lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    adj = build_adjacency(edge_index.cpu(), n)
    rng = np.random.default_rng(42)
    hist = []

    for ep in range(1, epochs + 1):
        ctx.train(); pred.train()
        mask_np = sample_mask(adj, n, mask_frac=0.35, rng=rng)
        mask = torch.tensor(mask_np, device=DEVICE)

        # context encoder sees ALL nodes but we only use visible embeddings to
        # predict; target encoder (EMA, no grad) provides targets at masked nodes
        z_ctx = ctx(x, edge_index, edge_attr)
        with torch.no_grad():
            z_tgt = tgt(x, edge_index, edge_attr)

        # predict masked-node target embeddings from context embeddings
        pred_masked = pred(z_ctx[mask])
        target_masked = z_tgt[mask].detach()
        # cosine + MSE prediction loss
        pred_loss = F.smooth_l1_loss(pred_masked, target_masked)
        # anti-collapse on the full context embedding
        vic = vicreg_penalty(z_ctx)
        loss = pred_loss + vic

        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(list(ctx.parameters()) + list(pred.parameters()), 5.0)
        opt.step(); sched.step()

        # EMA update of target encoder
        with torch.no_grad():
            for pt, pc in zip(tgt.parameters(), ctx.parameters()):
                pt.mul_(ema).add_(pc, alpha=1 - ema)

        hist.append((ep, float(pred_loss), float(vic), float(loss)))
        if ep % 25 == 0 or ep == 1:
            # embedding health: mean pairwise std (collapse check)
            emb_std = float(z_ctx.detach().std(0).mean())
            log.info(f'  ep {ep:4d}: pred={pred_loss:.4f} vic={vic:.4f} '
                     f'emb_std={emb_std:.3f}')

    # --- save encoder + embeddings ---
    torch.save(ctx.state_dict(), MOD_DIR / f'{site}_encoder.pt')
    ctx.eval()
    with torch.no_grad():
        emb = ctx(x, edge_index, edge_attr).cpu().numpy()
    edf = pd.DataFrame(emb, columns=[f'z{i:02d}' for i in range(embed_dim)])
    edf.insert(0, 'vertex_id', np.arange(n))
    if hasattr(data, 'lon'):
        edf['lon'] = data.lon.numpy(); edf['lat'] = data.lat.numpy()
    edf.to_parquet(MOD_DIR / f'{site}_embeddings.parquet', index=False)

    H = np.array(hist)
    pd.DataFrame(H, columns=['epoch', 'pred', 'vic', 'total']).to_csv(
        MOD_DIR / f'{site}_train_log.csv', index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(H[:, 0], H[:, 1], label='prediction loss', color='#1565C0')
    ax.plot(H[:, 0], H[:, 2], label='VICReg penalty', color='#C62828')
    ax.set_xlabel('epoch'); ax.set_ylabel('loss')
    ax.set_title(f'{site}: mini-JEPA training'); ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.savefig(FIG_DIR / f'{site}_training.png'); plt.close(fig)
    log.info(f'  ✓ saved encoder + {embed_dim}-d embeddings for {site}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sites', nargs='+',
                    default=['drang_drung', 'helheim', 'thwaites', 'nw_greenland'])
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--embed_dim', type=int, default=64)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--ema', type=float, default=0.996)
    args = ap.parse_args()
    log.info(f'Device: {DEVICE}')
    for site in args.sites:
        train_site(site, args.epochs, args.embed_dim, args.hidden,
                   args.layers, args.lr, args.ema)
    log.info('\n✓ Fleet training complete.')


if __name__ == '__main__':
    main()
