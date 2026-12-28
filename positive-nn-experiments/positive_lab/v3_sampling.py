"""Deterministic, family-preserving evaluation samples for synthetic corpus_v3.

Run `python -m positive_lab.v3_sampling` after building v3 to audit selection
without checkpoints. Training batches and historical result files are untouched.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import hashlib
import json

METHOD = 'v3_unique_family_stage_round_robin_v1'
GATING_SOURCES = ('domain_drone', 'stories', 'domain_culinary', 'domain_astronomy', 'binding', 'belief')


def counts(rows) -> dict:
    return dict(
        records=len(rows),
        families=len({r['family_id'] for r, _ in rows}),
        by_stage=dict(sorted(Counter(r['stage'] for r, _ in rows).items())),
        by_source=dict(sorted(Counter(r['source'] for r, _ in rows).items())),
    )


def sample(rows, *, max_families=None, max_records=None):
    """Cycle through nonempty (stage, source, QA/prose) strata deterministically.

    All v3 records have a family ID. Arithmetic, prose and domain QA are
    singletons. A family is never split to meet a cap or resolve a duplicate.
    """
    families = defaultdict(list)
    stages = defaultdict(set)
    for item in rows:
        rec = item[0]
        families[rec['family_id']].append(item)
        stages[rec['prompt'] or rec['text']].add(rec['stage'])

    def priority(fid):
        # Prefer examples confined to one stage, leaving shared prompts for
        # stages with fewer unique candidates. Break ties independently of file order.
        options = min(len(stages[r['prompt'] or r['text']]) for r, _ in families[fid])
        return options, hashlib.sha256(fid.encode()).digest()

    strata = defaultdict(deque)
    for fid in sorted(families, key=priority):
        family = sorted(families[fid], key=lambda x: x[0]['text'])
        first = family[0][0]
        strata[first['stage'], first['source'], bool(first['prompt'])].append(family)

    picked, seen = [], set()
    n_families = 0
    while strata:
        for key in sorted(strata):
            if ((max_families is not None and n_families >= max_families)
                    or (max_records is not None and len(picked) >= max_records)):
                return picked
            queue = strata[key]
            while queue:
                family = queue.popleft()
                if max_records is not None and len(picked) + len(family) > max_records:
                    continue
                keys = {r['prompt'] or r['text'] for r, _ in family}
                if len(keys) != len(family) or seen.intersection(keys):
                    continue
                seen.update(keys)
                picked.extend(family)
                n_families += 1
                break
            if not queue:
                del strata[key]
    return picked


def prepare_evaluation(train, rows):
    """Remove exact train texts and evaluation duplicates before computing any metrics."""
    train_texts = {r['text'] for r, _ in train}
    matches = [r for r, _ in rows if r['text'] in train_texts]
    blocked = {r['family_id'] for r in matches}
    candidates = [item for item in rows if item[0]['family_id'] not in blocked]
    picked = sample(candidates)
    audit = dict(
        method=METHOD,
        input_records=len(rows),
        exact_train_matches=len(matches),
        matches_by_source=dict(sorted(Counter(r['source'] for r in matches).items())),
        records_excluded_with_train_overlap=len(rows) - len(candidates),
        records_excluded_with_duplicate_prompt_or_prose=len(candidates) - len(picked),
        selected=counts(picked),
    )
    return picked, audit


def domain_qa(rows):
    def select(sources):
        return sample([item for item in rows if item[0]['source'] in sources and item[0]['prompt']],
                      max_records=80)

    return select(('domain_drone',)), select(('domain_culinary', 'domain_astronomy'))


def gating_samples(rows):
    """Use the same unique QA samples as the unmasked scorecard."""
    subset, by_source = [], {}
    for src in GATING_SOURCES:
        # A per-source cap alone can give almost twice the weight to stages
        # with prose. Use the same quota for each available stage instead.
        stages = defaultdict(list)
        for item in rows:
            if item[0]['source'] == src:
                stages[item[0]['stage']].append(item)
        quota = min([40] + [len(items) for items in stages.values()])
        group = [item for stage in sorted(stages)
                 for item in sample(stages[stage], max_records=quota)]
        subset.extend(group)
        by_source[src] = counts(group)
    drone, control = domain_qa(rows)
    details = dict(method=METHOD, loss_by_source=by_source, drone_qa=counts(drone), control_qa=counts(control))
    return subset, drone, control, details


def selection_audit(train, rows):
    """Compare archived family-ID prefix samples to corrected samples on the same records."""
    train_texts = {r['text'] for r, _ in train}
    ordered = sorted(rows, key=lambda item: item[0]['family_id'])
    old_math = [item for item in ordered if item[0]['source'] == 'math_skills' and item[0]['prompt']][:80]
    old_drone = [r['prompt'] for r, _ in ordered if r['source'] == 'domain_drone' and r['prompt']][:80]
    old_control = [r['prompt'] for r, _ in ordered
                   if r['source'] in ('domain_culinary', 'domain_astronomy') and r['prompt']][:80]
    old_overlaps = {}
    for src in GATING_SOURCES:
        group = [r for r, _ in ordered if r['source'] == src][:160]
        old_overlaps[src] = sum(r['text'] in train_texts for r in group)
    picked, details = prepare_evaluation(train, rows)
    math = sample([item for item in picked if item[0]['source'] == 'math_skills' and item[0]['prompt']],
                  max_records=80)
    return dict(
        archived=dict(math=counts(old_math), distinct_math_prompts=len({r['prompt'] for r, _ in old_math}),
                      distinct_drone_qa=len(set(old_drone)), distinct_control_qa=len(set(old_control)),
                      gating_train_matches=old_overlaps),
        evaluation=details, math=counts(math), distinct_math_prompts=len({r['prompt'] for r, _ in math}),
        gating=gating_samples(picked)[3],
    )


if __name__ == '__main__':
    from curriculum import corpus_v3 as c3

    print(json.dumps(selection_audit(c3.load_stage_records('train'), c3.load_stage_records('test')), indent=2))
