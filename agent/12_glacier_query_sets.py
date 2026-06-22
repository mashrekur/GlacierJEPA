#!/usr/bin/env python
# ============================================================================
# 12_glacier_query_sets.py - Stratified Q&A set for the eval
# ============================================================================
# Transposes HydroJEPA's minijepa_query_sets.py. Builds a stratified set of
# glaciology questions across categories, each with the site(s) we'd expect a
# correct router to select (used for routing-accuracy scoring, not given to
# the model).
#
# Categories:
#   site_specific   - answer depends on ONE glacier's regime (tests routing)
#   comparative     - explicitly compares ≥2 sites (tests multi-select)
#   hydraulic       - about N / water-pressure control on sliding
#   geometric       - about bed/thickness control
#   applied         - water resources, sea level, hazards (stakeholder framing)
#
# Writes:
#   data/glacier_eval/qa_set.jsonl   (one question per line)
#   data/glacier_eval/qa_set.csv
#
# Run:
#   python 12_glacier_query_sets.py
#   python 12_glacier_query_sets.py --per_category 8
# ============================================================================
import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
OUT = Path('data/glacier_eval'); OUT.mkdir(parents=True, exist_ok=True)

# Curated seed questions with expected routing. Expand by paraphrase per category.
SEED = {
    'site_specific': [
        ('How does effective pressure control sliding at Drang Drung, and what '
         'does that imply for downstream water release in Ladakh?', ['drang_drung']),
        ('What makes Thwaites a sea-level-rise concern from a basal-dynamics '
         'perspective?', ['thwaites']),
        ('Describe the velocity regime of Helheim as a marine-terminating outlet '
         'glacier.', ['helheim']),
        ('In the NW Greenland regional domain, what primarily controls ice '
         'velocity?', ['nw_greenland']),
    ],
    'comparative': [
        ('Compare hydraulic versus geometric control on sliding between Drang '
         'Drung and NW Greenland.', ['drang_drung', 'nw_greenland']),
        ('How does the meltwater-sliding relationship differ between a Himalayan '
         'valley glacier and an Antarctic marine ice sheet?', ['drang_drung', 'thwaites']),
        ('Contrast the role of bed elevation in Helheim versus Thwaites.',
         ['helheim', 'thwaites']),
    ],
    'hydraulic': [
        ('Where does increasing water input most strongly reduce effective '
         'pressure and accelerate sliding?', ['drang_drung', 'helheim']),
        ('Explain the sign of the N–velocity relationship and where it is '
         'strongest in the fleet.', ['drang_drung', 'thwaites']),
    ],
    'geometric': [
        ('Which sites show bed elevation and thickness dominating over hydrology '
         'in setting velocity?', ['nw_greenland', 'helheim']),
        ('How does a deep retrograde bed shape the dynamics at Thwaites?',
         ['thwaites']),
    ],
    'applied': [
        ('For a water manager in Ladakh, what does the subglacial hydrology of '
         'Drang Drung imply for seasonal melt timing?', ['drang_drung']),
        ('Which glacier in the fleet is most relevant to global sea-level '
         'projections and why?', ['thwaites']),
    ],
}


def paraphrases(q):
    """Cheap deterministic paraphrase variants to reach per_category counts."""
    stems = [
        q,
        'From a subglacial hydrology standpoint, ' + q[0].lower() + q[1:],
        q.rstrip('?') + ', based on the modeled fields?',
    ]
    return stems


def build(per_category):
    rows = []
    qid = 0
    for cat, items in SEED.items():
        pool = []
        for text, sites in items:
            for v in paraphrases(text):
                pool.append((v, sites))
        for text, sites in pool[:per_category]:
            qid += 1
            rows.append({'qid': f'g{qid:03d}', 'category': cat,
                         'question': text, 'expected_sites': sites})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per_category', type=int, default=8)
    args = ap.parse_args()
    rows = build(args.per_category)
    with open(OUT / 'qa_set.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    import csv
    with open(OUT / 'qa_set.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['qid', 'category', 'question', 'expected_sites'])
        for r in rows:
            w.writerow([r['qid'], r['category'], r['question'],
                        '|'.join(r['expected_sites'])])
    from collections import Counter
    dist = Counter(r['category'] for r in rows)
    logging.info(f'Wrote {len(rows)} questions: {dict(dist)}')
    logging.info(f'  {OUT}/qa_set.jsonl')


if __name__ == '__main__':
    main()
