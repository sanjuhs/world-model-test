"""Replay final binding checkpoints on three-owner validation contrasts only."""
import argparse
import json
from pathlib import Path

import torch

from . import phase0_binding as binding
from .phase0_model import Phase0LM


def rate(mask):
    return dict(count=int(mask.sum()), total=mask.numel(),
                rate=float(mask.double().mean()) if mask.numel() else None)


def error_breakdown(rows, hits, role):
    errors = ~hits
    mistakes = errors.reshape(-1, 6).sum(1)
    missed = mistakes[mistakes > 0]
    distance = torch.tensor([x.index(y) - x.index(x[-1]) for x, y in rows]).reshape_as(role)
    owner = torch.tensor([x[-1] for x, _ in rows]).reshape_as(role)
    if distance.min() < 3 or distance.max() > 5:
        raise ValueError('Unexpected noun distance')
    return dict(
        prompt_errors=rate(errors),
        scenes_by_mistakes=torch.bincount(mistakes, minlength=7).tolist(),
        missed_once=rate(missed == 1), missed_multiple=rate(missed >= 2),
        by_distance={str(d): rate(errors[distance == d]) for d in (3, 4, 5)},
        by_slot_and_distance={str(j+1): {str(d): rate(errors[(role == j) & (distance == d)])
                                       for d in (3, 4, 5)} for j in range(3)},
        by_name={w: rate(errors[owner == binding.data.INDEX[w]]) for w in binding.data.NAMES
                 if (owner == binding.data.INDEX[w]).any()},
    )


def contrasts(rows, logits):
    """Each six-row scene contains the three queries twice, reversing just facts."""
    if not rows or len(rows) % 6 or logits.shape != (len(rows), len(binding.data.VOCAB)):
        raise ValueError('Expected full-vocabulary scores for groups of six')
    items = {binding.data.INDEX[w] for w in binding.data.NOUNS}
    people = {binding.data.INDEX[w] for w in binding.data.NAMES}
    # Identify the target's slot from the actual inputs, independently of labels.
    stories = []
    roles = []
    for start in range(0, len(rows), 6):
        group = rows[start:start+6]
        for i, (x, y) in enumerate(group):
            names = [w for w in x[:-1] if w in people]
            nouns = [w for w in x[:-1] if w in items]
            if (len(set(names)) != 3 or len(set(nouns)) != 3
                    or len(names) != 3 or len(nouns) != 3
                    or x[:-1] != group[3*(i//3)][0][:-1]
                    or y != nouns[names.index(x[-1])]
                    or x[-1] != group[i % 3][0][-1] or y != group[i % 3][1]):
                raise ValueError('Query or label mismatch')
            stories.append(nouns)
            roles.append(names.index(x[-1]))
    nouns = torch.tensor(stories).reshape(-1, 2, 3, 3)
    role = torch.tensor(roles).reshape(-1, 2, 3)
    if (not torch.equal(nouns[:, 0], nouns[:, 1].flip(-1))
            or not torch.equal(role.sort(-1).values, torch.arange(3).expand_as(role))
            or not torch.equal(role[:, 0], 2-role[:, 1])):
        raise ValueError('Missing change of query or reversal')

    pred = logits.argmax(-1).reshape_as(role)
    hits = pred == torch.tensor([y for _, y in rows]).reshape_as(role)
    slots = nouns == pred.unsqueeze(-1)
    candidate = slots.any(-1)
    top3 = logits.topk(3).indices.reshape_as(nouns).sort(-1).values
    recovered = (top3 == nouns.sort(-1).values).all(-1)
    chosen = torch.where(candidate, slots.long().argmax(-1), 3)
    # Columns are first, middle, last and outside the story.
    matrix = torch.bincount((4*role + chosen).flatten(), minlength=12).reshape(3, 4)
    # Each of the three pairs in a group differs only in its final name.
    switched = pred != pred.roll(1, -1)
    p = logits.double().softmax(-1).reshape(*role.shape, -1)
    tv = (p - p.roll(1, -2)).abs().sum(-1)/2
    return dict(
        scenes=rate(hits.all(-1).all(-1)), prompts=rate(hits), candidate=rate(candidate),
        errors=error_breakdown(rows, hits, role),
        all_candidates_in_top_three=rate(recovered),
        selection=[rate(chosen == j) for j in range(4)],
        accuracy_by_target_slot=[rate(hits[role == j]) for j in range(3)],
        target_by_selection=matrix.tolist(), same_answer_all_three=rate(~switched.any(-1)),
        three_distinct_answers=rate(switched.all(-1)),
        changed_with_query=rate(switched), mean_query_tv=float(tv.mean()),
        changed_with_reversal=rate(pred[:, 0] != pred[:, 1]),
        correct_both_orders=rate(hits.all(1)),
    )


def cycle_owners(rows):
    """Permute the three actor names in both stories while leaving queries fixed."""
    changed = []
    for start in range(0, len(rows), 6):
        group = rows[start:start+6]
        people = [x[-1] for x, _ in group[:3]]
        rename = dict(zip(people, people[1:] + people[:1]))
        new_answer = {rename[x[-1]]: y for x, y in group[:3]}
        for x, y in group:
            revised = tuple(rename.get(k, k) for k in x[:-1]) + (x[-1],)
            if (new_answer[x[-1]] == y or sorted(x) != sorted(revised)
                    or sum(a != b for a, b in zip(x, revised)) != 3):
                raise ValueError('Expected exactly three actor changes and a different answer')
            changed.append((revised, new_answer[x[-1]]))
    return changed


def intervention(rows, logits, changed, revised_logits):
    original = logits.argmax(-1)
    revised = revised_logits.argmax(-1)
    hit = original == torch.tensor([y for _, y in rows])
    follows = revised == torch.tensor([y for _, y in changed])
    return dict(changed_answer=rate(original != revised), cycled_correct=rate(follows),
                correct_before_and_after=rate(hit & follows),
                scenes_after=rate(follows.reshape(-1, 6).all(-1)),
                scenes_before_and_after=rate((hit & follows).reshape(-1, 6).all(-1)),
                cycled_rows_sha256=binding.row_hash(changed))


@torch.inference_mode()
def analyze(kind, seed, frames):
    rec = binding.verified_record(kind, seed)
    path = binding.OUT / f'{kind}_{seed}.pt'
    saved = torch.load(path, weights_only=True, map_location='cpu')
    net = Phase0LM(kind, len(binding.data.VOCAB), **binding.SHAPE).eval()
    net.load_state_dict(saved['weights'])
    result = dict(kind=kind, seed=seed, split='val', owners=3, regime='mixed',
                  checkpoint_sha256=rec['sha256'], model_sha256=rec['model_sha256'],
                  analysis_sha256=binding.digest(Path(__file__)), frames={})

    def predict(rows):
        return torch.cat([binding.predict(net, x, n) for x, n, _ in binding.pack(rows, 128)])

    for key in ('brief', 'full'):
        rows = frames[key]
        logits = predict(rows)
        stats = contrasts(rows, logits)
        prior = rec['scores']['3'][key]
        if (stats['scenes']['count'] != prior['scenes']
                or stats['prompts']['count'] != prior['correct']
                or stats['prompts']['total'] != prior['prompts']):
            raise ValueError('Replayed scores differ from original validation')
        result['frames'][key] = dict(stats, rows_sha256=binding.row_hash(rows))
        if key == 'brief':
            changed = cycle_owners(rows)
            result['actor_intervention'] = intervention(rows, logits, changed, predict(changed))
    return result


def report(records, seed):
    lines = [
        f'# Which owner does the model choose?  ·  Seed {seed}', '',
        'Each of 450 validation scenes pairs three owners with three items. '
        'We ask about each owner in both clause orders. Only six correct answers '
        'earn credit. These supervised checkpoints are separate from the language models.', '',
        '| Model | Brief scenes | Full scenes | Brief answers | Picks a listed item | '
        'Same answer to all three | Changes with query | Changes on reversal |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    def pct(stat):
        return f"{stat['rate']:.2%}" if stat['rate'] is not None else '—'

    for r in records:
        brief, full = r['frames']['brief'], r['frames']['full']
        row = [f"`{r['kind']}`", f"{brief['scenes']['count']}/450", f"{full['scenes']['count']}/450"]
        row.extend(pct(brief[k]) for k in ('prompts', 'candidate', 'same_answer_all_three',
                                          'changed_with_query', 'changed_with_reversal'))
        lines.append('| ' + ' | '.join(row) + ' |')
    lines += [
        '', '“Brief” uses the unseen four-word question. “Full” uses a familiar '
        'six-word question on the same facts. All percentages use brief questions. '
        'The first two percentages cover 2,700 prompts. We count constant predictions '
        'over 900 groups of three questions, then compare all 2,700 pairs differing '
        'only in the final name. Reversal compares 1,350 pairs with identical queries '
        'and the order of the facts reversed.', '',
        '## Where the answer appears', '',
        '| Model | Picks first / middle / last / other | Accurate when first / middle / last | '
        'Correct in both orders |', '|---|---:|---:|---:|',
    ]
    for r in records:
        b = r['frames']['brief']
        row = [f"`{r['kind']}`", ' / '.join(map(pct, b['selection'])),
               ' / '.join(map(pct, b['accuracy_by_target_slot'])), pct(b['correct_both_orders'])]
        lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', 'Selections cover 2,700 predictions. Accuracy conditions on each '
              'target position (900 prompts each). The last column counts 1,350 '
              'owner queries. Always choosing one listed position scores exactly '
              'one third of prompts and zero scenes. Changing answers with the '
              'query is necessary but cannot alone establish correct binding.', '',
              '## Which questions fail?', '',
              '| Model | Mistakes | Errors at distances 3 / 4 / 5 | Missed scenes | '
              'One / multiple mistakes | Highest observed error rate by name |',
              '|---|---:|---:|---:|---:|---:|']
    for r in records:
        e = r['frames']['brief']['errors']
        worst = max(e['by_name'], key=lambda w: e['by_name'][w]['rate'])
        name = e['by_name'][worst]
        row = [f"`{r['kind']}`", str(e['prompt_errors']['count']),
               ' / '.join(f"{x['count']}/{x['total']}" for x in e['by_distance'].values()),
               str(e['missed_once']['total']), pct(e['missed_once']) + ' / ' + pct(e['missed_multiple']),
               f"{worst} {name['count']}/{name['total']} ({pct(name)})" if name['count'] else '—']
        lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', 'Distance counts token positions from the owner to their item in the '
              'facts. Different verbs accompany different distances. The two mistake '
              'percentages condition on missed scenes. The last column shows the largest '
              'of 20 observed name error rates, a descriptive comparison on one seed.', '',
              '## Do answers follow the owner?', '',
              'We cycle the three names in the facts while keeping the question, '
              'item positions and word counts fixed. The right answer changes '
              'for every prompt. The first column asks whether the original top '
              'three guesses recover exactly the three listed items. Percentages '
              'use 2,700 brief prompts. A scene passes both assignments only '
              'with all 12 answers correct.', '',
              '| Model | All items in top three | Answer changes | Correct after cycle | '
              'Correct before and after | Scenes passing both |', '|---|---:|---:|---:|---:|---:|']
    for r in records:
        c = r['actor_intervention']
        row = [f"`{r['kind']}`", pct(r['frames']['brief']['all_candidates_in_top_three']),
               pct(c['changed_answer']), pct(c['cycled_correct']), pct(c['correct_before_and_after']),
               f"{c['scenes_before_and_after']['count']}/450"]
        lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', 'This intervention is exploratory. The gate uses the original validation scenes.', '',
              f'[All counts and confusion matrices](errors_{seed}.json) · '
              '[Replay code](../../phase0_binding_errors.py) · [Protocol](README.md)', '']
    (binding.OUT / f'errors_{seed}.md').write_text('\n'.join(lines))


def run(seed):
    frames = binding.data.heldout(3, mixed=True, split='val')
    dest = binding.OUT / f'errors_{seed}.json'
    previous = json.loads(dest.read_text()) if dest.exists() else []
    records = []
    sha = binding.digest(Path(__file__))
    for kind in binding.KINDS:
        if not (binding.OUT / f'{kind}_{seed}.json').exists():
            continue
        rec = binding.verified_record(kind, seed)
        cached = next((r for r in previous if r['kind'] == kind
                       and r['analysis_sha256'] == sha
                       and r['checkpoint_sha256'] == rec['sha256']), None)
        records.append(cached or analyze(kind, seed, frames))
    if not records:
        raise FileNotFoundError('No completed binding runs')
    binding.write_json(dest, records)
    report(records, seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=101)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
