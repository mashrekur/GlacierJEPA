#!/usr/bin/env python
# ============================================================================
# 09_build_minijepa_indices.py - FAISS indices over the fleet embeddings
# ============================================================================
# Transposes HydroJEPA's build_minijepa_indices.py. For each site, builds a
# FAISS index over its 64-d mini-JEPA embeddings so the router can retrieve
# the most relevant vertices for a query ("find vertices like this pressure
# state", "show me the fast-sliding region").
#
# Two index types per site:
#   - embedding index  : over the 64-d learned vectors (semantic similarity
#     in the encoder's learned space)
#   - alphaearth index : over the 64-d AlphaEarth bands (raw satellite-context
#     similarity) - the HydroJEPA dual-retrieval (C5) layer, ice version
#
# Each index ships with a sidecar parquet of per-vertex metadata (vertex_id,
# lon, lat, key physics values) so retrieved hits are interpretable.
#
# Reads:
#   models/minijepa/<site>_embeddings.parquet
#   data/graphs/<site>_features.parquet
#
# Writes:
#   models/minijepa/index/<site>_emb.faiss      + <site>_emb_meta.parquet
#   models/minijepa/index/<site>_ae.faiss       + <site>_ae_meta.parquet
#   models/minijepa/index/index_manifest.json
#
# Setup:
#   pip install faiss-cpu
#
# Run (offline):
#   python 09_build_minijepa_indices.py
# ============================================================================
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('faiss')

GR_DIR  = Path('data/graphs')
MOD_DIR = Path('models/minijepa')
IDX_DIR = MOD_DIR / 'index'; IDX_DIR.mkdir(parents=True, exist_ok=True)

SITES = ['drang_drung', 'helheim', 'thwaites', 'nw_greenland']

# physics columns kept in the sidecar so retrieved vertices are interpretable
META_COLS = ['vertex_id', 'lon', 'lat', 'sim__N_MPa_median', 'sim__head_median',
             'sim__water_median', 'geom__H', 'geom__zb', 'target_median']


def build_index(vectors):
    """L2-normalize → inner-product FAISS index (cosine similarity)."""
    import faiss
    X = vectors.astype(np.float32).copy()
    faiss.normalize_L2(X)
    index = faiss.IndexFlatIP(X.shape[1])
    index.add(X)
    return index


def sidecar(feats, emb):
    """Per-vertex metadata aligned to index row order (vertex_id)."""
    cols = [c for c in META_COLS if c in feats.columns]
    md = feats[cols].copy()
    if 'lon' not in md.columns and 'lon' in emb.columns:
        md['lon'] = emb['lon'].values
        md['lat'] = emb['lat'].values
    return md


def main():
    import faiss
    manifest = {}
    for site in SITES:
        emb_fp = MOD_DIR / f'{site}_embeddings.parquet'
        if not emb_fp.exists():
            log.warning(f'{site}: no embeddings, skipping'); continue
        emb = pd.read_parquet(emb_fp)
        feats = pd.read_parquet(GR_DIR / f'{site}_features.parquet')

        # embedding index (learned space)
        zcols = [c for c in emb.columns if c.startswith('z')]
        Z = emb[zcols].to_numpy()
        idx_emb = build_index(Z)
        faiss.write_index(idx_emb, str(IDX_DIR / f'{site}_emb.faiss'))

        # alphaearth index (raw satellite context)
        aecols = [c for c in feats.columns if c.startswith('alphaearth__')]
        wrote_ae = False
        if aecols:
            AE = feats[aecols].to_numpy()
            # impute any residual NaN with column means before indexing
            col_mean = np.nanmean(AE, axis=0)
            AE = np.where(np.isnan(AE), col_mean, AE)
            idx_ae = build_index(AE)
            faiss.write_index(idx_ae, str(IDX_DIR / f'{site}_ae.faiss'))
            wrote_ae = True

        # shared sidecar metadata
        md = sidecar(feats, emb)
        md.to_parquet(IDX_DIR / f'{site}_emb_meta.parquet', index=False)
        if wrote_ae:
            md.to_parquet(IDX_DIR / f'{site}_ae_meta.parquet', index=False)

        manifest[site] = {
            'n_vectors': int(len(Z)),
            'emb_dim': len(zcols),
            'ae_dim': len(aecols),
            'emb_index': f'{site}_emb.faiss',
            'ae_index': f'{site}_ae.faiss' if wrote_ae else None,
        }
        log.info(f'{site}: emb index {len(Z)}x{len(zcols)}, '
                 f'ae index {len(Z)}x{len(aecols)}')

    (IDX_DIR / 'index_manifest.json').write_text(json.dumps(manifest, indent=2))
    log.info(f'\n✓ Indices in {IDX_DIR}/  (manifest: index_manifest.json)')


if __name__ == '__main__':
    main()
