#!/usr/bin/env python
# ============================================================================
# 08_minijepa_meta.py - Per-site capability cards for the router
# ============================================================================
# Transposes HydroJEPA's minijepa_meta.py to the glacier fleet. For each site
# encoder it builds a compact summary the router can read to decide WHICH site
# specialist fits a query - without loading the full embeddings.
#
# For each site it computes:
#   - physics_profile : median/spread of the key physical variables (N, head,
#     water, velocity, geometry) → "what regime does this glacier live in?"
#   - which_variable_leads : correlation of each sim/geom feature with velocity
#     (the site's dominant control - hydraulic vs geometric, from our SHAP work)
#   - embedding_geometry : effective dimensionality + spread of the 64-d space
#     (how rich / structured is what this encoder learned?)
#   - regime_tags : human-readable descriptors (sliding law, continent, marine
#     vs land-terminating, melt intensity) for the LLM router's system prompt
#
# Reads:
#   data/graphs/<site>_features.parquet       (assembled features + target)
#   data/graphs/<site>_meta.json              (feature names)
#   models/minijepa/<site>_embeddings.parquet (64-d embeddings)
#
# Writes:
#   models/minijepa/fleet_meta.json           machine-readable, all sites
#   models/minijepa/fleet_cards.txt           human/LLM-readable capability cards
#
# Run (offline):
#   python 08_minijepa_meta.py
# ============================================================================
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('meta')

GR_DIR  = Path('data/graphs')
MOD_DIR = Path('models/minijepa')

SITES = ['drang_drung', 'helheim', 'thwaites', 'nw_greenland']

# Static domain knowledge per site (the LLM router reasons from these tags).
# Mirrors HydroJEPA's MODALITY_PHYSICS taglines.
SITE_PROFILE = {
    'drang_drung': {
        'display': 'GlacierJEPA-DrangDrung (Ladakh, Himalaya)',
        'continent': 'High Mountain Asia',
        'sliding_law': 'Regularized Coulomb',
        'terminus': 'land-terminating valley glacier',
        'forcing': 'hourly meltwater input, strong diurnal cycle',
        'tagline': 'Small steep mountain glacier. Hydraulic control: effective '
                   'pressure (N) strongly modulates sliding. Water-resource relevance '
                   'for downstream Himalayan communities.'},
    'helheim': {
        'display': 'GlacierJEPA-Helheim (SE Greenland)',
        'continent': 'Greenland',
        'sliding_law': 'Budd',
        'terminus': 'marine-terminating outlet glacier',
        'forcing': 'seasonal meltwater (big-melt scenario), moulin-fed',
        'tagline': 'Fast marine outlet glacier. Mixed hydraulic/geometric control. '
                   'Large velocities, deep bed below sea level near terminus.'},
    'thwaites': {
        'display': 'GlacierJEPA-Thwaites (Amundsen Sea, Antarctica)',
        'continent': 'Antarctica',
        'sliding_law': 'as configured (marine ice sheet)',
        'terminus': 'marine ice sheet, grounding-line dynamics',
        'forcing': 'low surface melt; ocean-driven; sparse MODIS coverage',
        'tagline': 'Marine ice sheet, sea-level-rise critical. Geometric control '
                   'with deep retrograde bed. Low surface-melt regime; dynamics '
                   'dominated by grounding-line and basal conditions.'},
    'nw_greenland': {
        'display': 'GlacierJEPA-NWGreenland (regional, NW Greenland)',
        'continent': 'Greenland',
        'sliding_law': 'Budd',
        'terminus': 'regional outlet system (multiple glaciers)',
        'forcing': 'MERRA-2 forced, regional scale',
        'tagline': 'Regional ice-sheet margin. Geometric control: bed elevation '
                   'and thickness lead over hydrology. Largest, most heterogeneous '
                   'domain in the fleet.'},
}

PHYS_VARS = ['sim__N_MPa_median', 'sim__head_median', 'sim__water_median',
             'geom__zs', 'geom__zb', 'geom__H', 'sim__frac_negN',
             'era5land__era5_t2m', 'era5land__era5_runoff']


def effective_dim(emb):
    """Participation-ratio dimensionality of the embedding cloud.
    Plain idea: if all variance sits in a few directions, eff_dim is small
    (simple manifold); if spread across many, eff_dim is large (rich)."""
    X = emb - emb.mean(0)
    cov = np.cov(X.T)
    eig = np.linalg.eigvalsh(cov)
    eig = eig[eig > 0]
    return float((eig.sum() ** 2) / (np.square(eig).sum() + 1e-12))


def card_for_site(site):
    feats = pd.read_parquet(GR_DIR / f'{site}_features.parquet')
    emb = pd.read_parquet(MOD_DIR / f'{site}_embeddings.parquet')
    zcols = [c for c in emb.columns if c.startswith('z')]
    Z = emb[zcols].to_numpy()

    # physics profile
    profile = {}
    for v in PHYS_VARS:
        if v in feats.columns:
            col = feats[v].replace([np.inf, -np.inf], np.nan).dropna()
            profile[v] = {'median': float(col.median()),
                          'p10': float(col.quantile(0.1)),
                          'p90': float(col.quantile(0.9))}

    # which variable leads (|correlation| with target velocity)
    leads = {}
    if 'target_median' in feats.columns:
        tgt = feats['target_median'].replace([np.inf, -np.inf], np.nan)
        for v in feats.columns:
            if v.startswith(('sim__', 'geom__')) and v != 'target_median':
                c = feats[v].replace([np.inf, -np.inf], np.nan)
                m = c.notna() & tgt.notna()
                if m.sum() > 50 and c[m].std() > 0:
                    leads[v] = float(np.corrcoef(c[m], tgt[m])[0, 1])
    top_leads = sorted(leads.items(), key=lambda kv: -abs(kv[1]))[:5]

    card = {
        'site': site,
        **SITE_PROFILE[site],
        'n_vertices': int(len(feats)),
        'embedding_dim': len(zcols),
        'embedding_eff_dim': round(effective_dim(Z), 2),
        'embedding_spread': round(float(Z.std()), 3),
        'velocity_median': float(feats['target_median'].median())
        if 'target_median' in feats else None,
        'velocity_p90': float(feats['target_median'].quantile(0.9))
        if 'target_median' in feats else None,
        'dominant_controls': [{'feature': k, 'corr_with_velocity': round(v, 3)}
                              for k, v in top_leads],
        'physics_profile': profile,
    }
    return card


def render_card(c):
    """Human/LLM-readable capability card (compact, like HydroJEPA's prompt block)."""
    lines = [f'## {c["display"]}',
             f'  Region: {c["continent"]} | Sliding law: {c["sliding_law"]} '
             f'| {c["terminus"]}',
             f'  Forcing: {c["forcing"]}',
             f'  Physics: {c["tagline"]}',
             f'  Scale: {c["n_vertices"]:,} mesh vertices; '
             f'velocity median {c["velocity_median"]:.1f}, '
             f'p90 {c["velocity_p90"]:.1f} m/yr',
             f'  Learned embedding: eff_dim {c["embedding_eff_dim"]} '
             f'(of {c["embedding_dim"]}), spread {c["embedding_spread"]}',
             '  Dominant controls on velocity:']
    for d in c['dominant_controls']:
        lines.append(f'    - {d["feature"]} (r={d["corr_with_velocity"]:+.2f})')
    return '\n'.join(lines)


def main():
    cards, rendered = {}, []
    for site in SITES:
        if not (MOD_DIR / f'{site}_embeddings.parquet').exists():
            log.warning(f'{site}: no embeddings, skipping'); continue
        c = card_for_site(site)
        cards[site] = c
        rendered.append(render_card(c))
        log.info(f'{site}: eff_dim {c["embedding_eff_dim"]}, '
                 f'lead control {c["dominant_controls"][0]["feature"]}')

    (MOD_DIR / 'fleet_meta.json').write_text(json.dumps(cards, indent=2))
    (MOD_DIR / 'fleet_cards.txt').write_text('\n\n'.join(rendered))
    log.info(f'\n✓ Wrote {MOD_DIR}/fleet_meta.json and fleet_cards.txt')
    print('\n' + '=' * 70 + '\nFLEET CAPABILITY CARDS\n' + '=' * 70)
    print('\n\n'.join(rendered))


if __name__ == '__main__':
    main()
