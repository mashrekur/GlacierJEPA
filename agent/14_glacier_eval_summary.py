#!/usr/bin/env python
# ============================================================================
# 14_glacier_eval_summary.py - Tables + headline figure for a run
# ============================================================================
# Transposes HydroJEPA's minijepa_eval_summary.py. Reads judge_scores.jsonl,
# produces per-condition and per-category tables and a publication-quality
# figure comparing the three conditions (C2 ae_only, C4 multi_select,
# C5 dual_rag) across the rubric criteria, plus routing accuracy.
#
# Headline comparisons (when all three present):
#   C4 vs C2  - does site-routing beat the AE generalist?
#   C5 vs C4  - does adding AlphaEarth on top of routed specialists help?
#   C5 vs C2  - full system vs generalist reference
#
# Run:
#   python 14_glacier_eval_summary.py --run claude-sonnet-4.6__sonnet46
#   python 14_glacier_eval_summary.py --list
# ============================================================================
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RUNS = Path('data/glacier_eval/runs')
FIG  = Path('figures/glacier_eval'); FIG.mkdir(parents=True, exist_ok=True)

CRITERIA = ['physical_correctness', 'evidence_use', 'regime_awareness', 'clarity']
COND_ORDER = ['ae_only', 'multi_select', 'dual_rag']
COND_LABEL = {'ae_only': 'C2 AE-only', 'multi_select': 'C4 multi-select',
              'dual_rag': 'C5 dual-RAG'}
COND_COLOR = {'ae_only': '#9E9E9E', 'multi_select': '#1565C0', 'dual_rag': '#C62828'}

plt.rcParams.update({'figure.dpi': 120, 'savefig.dpi': 300, 'font.size': 10,
                     'font.family': 'sans-serif', 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()

    if args.list:
        for d in sorted(RUNS.glob('*')):
            if d.is_dir():
                print(' ', d.name)
        return

    run_dir = RUNS / args.run if args.run else sorted(RUNS.glob('*'))[-1]
    jf = run_dir / 'judge_scores.jsonl'
    if not jf.exists() or jf.stat().st_size == 0:
        raise SystemExit(f'No judge scores yet at {jf}. Run 13_glacier_eval.py first '
                         f'(it must finish the judge phase before summarizing).')
    df = pd.DataFrame([json.loads(l) for l in open(jf)])
    for c in CRITERIA:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['mean_score'] = df[CRITERIA].mean(axis=1)

    # ---- tables ----
    per_cond = df.groupby('condition')[CRITERIA + ['mean_score']].mean().round(3)
    per_cond = per_cond.reindex([c for c in COND_ORDER if c in per_cond.index])
    per_cat = df.groupby(['category', 'condition'])['mean_score'].mean().unstack().round(3)
    routing = df[df['routing_jaccard'].notna()].groupby('condition')['routing_jaccard'].mean().round(3)

    per_cond.to_csv(run_dir / 'summary_per_condition.csv')
    per_cat.to_csv(run_dir / 'summary_per_category.csv')

    print('\n=== Per-condition mean scores ===')
    print(per_cond.to_string())
    print('\n=== Routing accuracy (Jaccard vs expected sites) ===')
    print(routing.to_string())
    print('\n=== Per-category mean score ===')
    print(per_cat.to_string())

    # headline deltas
    if {'ae_only', 'multi_select', 'dual_rag'} <= set(per_cond.index):
        c2 = per_cond.loc['ae_only', 'mean_score']
        c4 = per_cond.loc['multi_select', 'mean_score']
        c5 = per_cond.loc['dual_rag', 'mean_score']
        print('\n=== Headline deltas ===')
        print(f'  C4 - C2 (routing vs generalist): {c4 - c2:+.3f}')
        print(f'  C5 - C4 (adding AE):             {c5 - c4:+.3f}')
        print(f'  C5 - C2 (full vs generalist):    {c5 - c2:+.3f}')

    # ---- figure: grouped bars across criteria ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5),
                                   gridspec_kw={'width_ratios': [3, 1]})
    conds = [c for c in COND_ORDER if c in per_cond.index]
    x = np.arange(len(CRITERIA)); w = 0.8 / max(len(conds), 1)
    for i, c in enumerate(conds):
        vals = [per_cond.loc[c, crit] for crit in CRITERIA]
        ax1.bar(x + i * w, vals, w, label=COND_LABEL[c], color=COND_COLOR[c])
    ax1.set_xticks(x + w * (len(conds) - 1) / 2)
    ax1.set_xticklabels([c.replace('_', '\n') for c in CRITERIA])
    ax1.set_ylabel('mean judge score (1-5)'); ax1.set_ylim(0, 5)
    ax1.legend(frameon=False, fontsize=9); ax1.grid(axis='y', alpha=0.25)
    ax1.set_title('Judge scores by criterion')

    overall = [per_cond.loc[c, 'mean_score'] for c in conds]
    ax2.bar([COND_LABEL[c] for c in conds], overall,
            color=[COND_COLOR[c] for c in conds])
    ax2.set_ylim(0, 5); ax2.set_ylabel('overall mean'); ax2.grid(axis='y', alpha=0.25)
    ax2.set_title('Overall'); ax2.tick_params(axis='x', rotation=20)

    fig.suptitle(f'GlacierJEPA router evaluation - {run_dir.name}', y=1.02)
    fig.tight_layout()
    out = FIG / f'eval_summary__{run_dir.name}.png'
    fig.savefig(out); plt.close(fig)
    print(f'\n✓ Figure: {out}')
    print(f'✓ Tables: {run_dir}/summary_per_condition.csv, summary_per_category.csv')


if __name__ == '__main__':
    main()
