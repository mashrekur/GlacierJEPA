#!/usr/bin/env python
# ============================================================================
# 10_glacier_tools.py - Tool engine for the glacier router
# ============================================================================
# Transposes HydroJEPA's minijepa_tools.py. Provides the router with:
#   - list_sites()                  → rendered capability cards (for routing)
#   - get_site_meta(site)           → one site's machine-readable card
#   - retrieve_site(site, ...)      → FAISS neighbors in that site's learned space
#   - retrieve_ae(site, ...)        → FAISS neighbors in AlphaEarth space (dual-RAG)
#
# Retrieval is query-by-vector: given a query vertex (or a physics probe), return
# the k most similar vertices in the chosen index, each carrying interpretable
# physics (N, head, water, H, bed, velocity) so the LLM can reason from evidence.
#
# Reads artifacts built by scripts 07/08/09:
#   models/minijepa/fleet_meta.json
#   models/minijepa/fleet_cards.txt
#   models/minijepa/index/<site>_{emb,ae}.faiss  + *_meta.parquet
#
# This module is imported by the router; not usually run directly. Smoke test:
#   python 10_glacier_tools.py
# ============================================================================
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger('tools')

MOD_DIR = Path('models/minijepa')
IDX_DIR = MOD_DIR / 'index'

SITE_LIST = ['drang_drung', 'helheim', 'thwaites', 'nw_greenland']


class ToolEngine:
    """Lazy-loading retrieval + metadata engine over the glacier fleet."""

    def __init__(self, lazy: bool = True, verbose: bool = False):
        self.verbose = verbose
        self._faiss = None
        self._indices = {}        # (site, kind) -> faiss index
        self._meta = {}           # (site, kind) -> sidecar DataFrame
        self._cards = None
        self._fleet = None
        self._log = []
        if not lazy:
            self._load_all()

    # ---- logging (mirrors HydroJEPA ToolEngine API) ----
    def reset_log(self): self._log = []
    def dump_log(self): return list(self._log)
    def _record(self, tool, **kw): self._log.append({'tool': tool, **kw})

    # ---- lazy loaders ----
    def _faiss_mod(self):
        if self._faiss is None:
            import faiss
            self._faiss = faiss
        return self._faiss

    def _load_cards(self):
        if self._cards is None:
            self._cards = (MOD_DIR / 'fleet_cards.txt').read_text()
            self._fleet = json.loads((MOD_DIR / 'fleet_meta.json').read_text())

    def _load_index(self, site, kind):
        key = (site, kind)
        if key not in self._indices:
            faiss = self._faiss_mod()
            ipath = IDX_DIR / f'{site}_{kind}.faiss'
            mpath = IDX_DIR / f'{site}_{kind}_meta.parquet'
            if not ipath.exists():
                return None, None
            self._indices[key] = faiss.read_index(str(ipath))
            self._meta[key] = pd.read_parquet(mpath)
        return self._indices[key], self._meta[key]

    def _load_all(self):
        self._load_cards()
        for s in SITE_LIST:
            for k in ('emb', 'ae'):
                self._load_index(s, k)

    # ---- tools ----
    def list_sites(self):
        """Return rendered capability cards for routing."""
        self._load_cards()
        self._record('list_sites')
        return {'rendered': self._cards, 'sites': SITE_LIST}

    def get_site_meta(self, site):
        self._load_cards()
        self._record('get_site_meta', site=site)
        return self._fleet.get(site, {})

    def _query_vector(self, site, kind, probe):
        """Build a query vector. If probe is None, use the site centroid
        (returns most-representative vertices). If probe is an int, use that
        vertex's own vector. If probe is a dict of physics, find the nearest
        vertex by those columns and use its vector."""
        index, meta = self._load_index(site, kind)
        if index is None:
            return None, meta
        d = index.d
        if probe is None:
            # reconstruct all, take mean as centroid
            vecs = index.reconstruct_n(0, index.ntotal)
            q = vecs.mean(0, keepdims=True)
        elif isinstance(probe, int):
            q = index.reconstruct(probe).reshape(1, -1)
        elif isinstance(probe, dict):
            # nearest vertex by physics columns, then use its embedding
            cols = [c for c in probe if c in meta.columns]
            if not cols:
                vecs = index.reconstruct_n(0, index.ntotal)
                q = vecs.mean(0, keepdims=True)
            else:
                sub = meta[cols].to_numpy(float)
                target = np.array([[probe[c] for c in cols]], float)
                j = int(np.nanargmin(((sub - target) ** 2).sum(1)))
                q = index.reconstruct(j).reshape(1, -1)
        else:
            q = np.asarray(probe, np.float32).reshape(1, -1)
        return q.astype(np.float32), meta

    def retrieve_site(self, site, probe=None, k=5):
        """k nearest vertices in the site's LEARNED embedding space."""
        faiss = self._faiss_mod()
        index, meta = self._load_index(site, 'emb')
        if index is None:
            self._record('retrieve_site', site=site, error='no index')
            return []
        q, meta = self._query_vector(site, 'emb', probe)
        faiss.normalize_L2(q)
        sims, idx = index.search(q, min(k, index.ntotal))
        out = self._rows(site, 'emb', meta, idx[0], sims[0])
        self._record('retrieve_site', site=site, k=k, n=len(out))
        return out

    def retrieve_ae(self, site, probe=None, k=5):
        """k nearest vertices in AlphaEarth space (dual-RAG layer)."""
        faiss = self._faiss_mod()
        index, meta = self._load_index(site, 'ae')
        if index is None:
            self._record('retrieve_ae', site=site, error='no index')
            return []
        q, meta = self._query_vector(site, 'ae', probe)
        faiss.normalize_L2(q)
        sims, idx = index.search(q, min(k, index.ntotal))
        out = self._rows(site, 'ae', meta, idx[0], sims[0])
        self._record('retrieve_ae', site=site, k=k, n=len(out))
        return out

    @staticmethod
    def _rows(site, kind, meta, idxs, sims):
        rows = []
        for j, s in zip(idxs, sims):
            if j < 0:
                continue
            r = meta.iloc[int(j)].to_dict()
            r['site'] = site
            r['source'] = f'{site}:{kind}'
            r['similarity'] = float(s)
            rows.append(r)
        return rows

    def call_tool(self, name, **kw):
        return getattr(self, name)(**kw)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    eng = ToolEngine(lazy=True, verbose=True)
    print(eng.list_sites()['rendered'][:600], '...\n')
    for site in SITE_LIST:
        hits = eng.retrieve_site(site, probe=None, k=3)
        print(f'{site}: {len(hits)} neighbors; '
              f'first vel={hits[0].get("target_median") if hits else "NA"}')
