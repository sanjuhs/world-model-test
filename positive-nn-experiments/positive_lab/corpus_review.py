"""Read only the v1 training and validation files. Print audit results or sample text."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import struct

from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parents[1] / 'corpus_v1' / 'data'
COLORS = set('red blue green yellow black white pink gold purple brown'.split())
SPLITS = ('train', 'val')
WIDTH = 10


def stream(split):
    assert split in SPLITS
    for stage in range(1, 5):
        path = DATA / f'{split}_{stage}.jsonl'
        with path.open(encoding='utf8') as f:
            for line in f:
                r = json.loads(line)
                assert (r['stage'], r['split']) == (stage, split)
                yield r


def samples():
    for split in SPLITS:
        seen = set()
        for r in stream(split):
            key = (r['stage'], r['source'], r['mode'])
            if r['lesson'] == r['stage'] and key not in seen:
                seen.add(key)
                yield r


def words(text):
    return tuple(re.findall('[a-z0-9]+', text.lower()))


def spans(tokens):
    for i in range(len(tokens) - WIDTH + 1):
        yield tokens[i:i+WIDTH]


def color_counts(text):
    return tuple(sorted(Counter(w for w in words(text) if w in COLORS).values()))


def location(text):
    w = text.split()
    return w[8] if w[0] == w[10] else w[20]


def arithmetic_answer(r):
    task = r['task']
    if task in ('addition', 'subtraction', 'multistep_arithmetic'):
        n = int(re.search(r'\d+', r['context'])[0])
        events = re.findall(r'(gets|gives away) (\d+)', r['context'])
        assert len(events) == (2 if task == 'multistep_arithmetic' else 1)
        return n + sum(int(v) if verb == 'gets' else -int(v) for verb, v in events)
    if task == 'multiplication':
        a, b = map(int, re.findall(r'\d+', r['context']))
        return a * b
    if task == 'num_pattern':
        seq = re.search(r'(\d+), (\d+), (\d+)', r['context'])
        a, b, c = map(int, seq.groups())
        assert b-a == c-b
        return c + (b-a)


def plot(r):
    f = r['facts']
    return (f['problem'], f['help'], f['result'])


def report():
    tok = Tokenizer.from_file(str(DATA / 'tokenizer.json'))

    @lru_cache(maxsize=None)
    def target_bytes(answer):
        suffix = ' ' + answer + ('' if answer[-1] in '.?!"' else '.')
        ids = tok.encode(suffix).ids + [tok.token_to_id('<eos>')]
        return struct.pack(f'<{len(ids)}H', *ids)

    counts = defaultdict(Counter)
    val = list(stream('val'))
    windows = {span for r in val for span in spans(words(r['context'] + ' ' + r['question']))}
    matching = {}
    task_answers = defaultdict(set)
    statement_table = defaultdict(Counter)
    plots = defaultdict(set)
    grouped = defaultdict(lambda: defaultdict(list))
    train_ids, train_contexts, train_questions = set(), set(), set()
    for split in SPLITS:
        old_stage = None
        for r in (stream('train') if split == 'train' else val):
            stage, source, task = r['stage'], r['source'], r['task']
            mode, answer = r['mode'], r['answer']
            if old_stage != stage:
                data = (DATA / f'{split}_{stage}.bin').read_bytes()
                old_stage = stage
            count = counts[f'{split}/{stage}']
            count['rows'] += 1
            count[mode] += 1
            count['tokens'] += r['tokens']
            if r['lesson'] < stage:
                count['earlier_lesson_tokens'] += r['tokens']
            context, question = words(r['context']), words(r['question'])
            prompt = context + question
            if mode == 'lm':
                count['once_upon_a_time'] += context[:4] == ('once','upon','a','time')
                count['over_128'] += r['tokens'] > 128
                count['words'] += len(r['context'].split())
            else:
                gold = target_bytes(answer)
                end = 2 * (r['offset'] + r['tokens'])
                assert data[end-len(gold):end] == gold
                count[mode + '_suffix'] += len(gold) // 2
                if mode == 'qa':
                    target = ' ' + ' '.join(words(answer)) + ' '
                    count['answer_in_context'] += target in (' ' + ' '.join(context) + ' ')
                    count['answer_in_question'] += target in (' ' + ' '.join(question) + ' ')
            a = arithmetic_answer(r)
            if a is not None:
                counts['arithmetic/' + split]['checked'] += 1
                counts['arithmetic/' + split]['mismatch'] += str(a) != answer
            if task == 'belief_location':
                counts['belief/' + split]['rows'] += 1
                counts['belief/' + split]['correct'] += location(r['context']) == answer
                if split == 'val':
                    grouped[task][r['group']].append(location(r['context']) == answer)
            if task == 'creative_story':
                plots[split].add(plot(r))
                counts['creative/' + split]['rows'] += 1
                counts['creative/' + split]['unique_plots'] = len(plots[split])
                if split == 'val':
                    counts['creative/val']['plot_seen'] += plot(r) in plots['train']
            if split == 'train':
                train_ids.add(r['id'])
                train_contexts.add(context)
                if question:
                    train_questions.add(question)
                if mode == 'qa':
                    task_answers[task].add(answer)
                if task == 'statement_kind':
                    key = color_counts(r['context'])
                    statement_table[key][answer] += 1
                for span in spans(prompt):
                    if span in windows:
                        matching.setdefault(span, r['id'])
            else:
                overlap = counts['overlap/' + mode]
                overlap['n'] += 1
                overlap['same_prompt'] += r['id'] in train_ids
                overlap['same_context'] += context in train_contexts
                if question:
                    overlap['same_question'] += question in train_questions
                overlap['shared_10_words'] += any(span in matching for span in spans(prompt))
                if mode == 'qa':
                    found = answer in task_answers[task]
                    overlap['same_task_answer'] += found
                    s = counts['qa/' + source]
                    s['n'] += 1
                    s['same_task_answer'] += found
                    if task == 'eng_meaning':
                        counts['eng_meaning']['n'] += 1
                        counts['eng_meaning']['same_task_answer'] += found
                if task == 'statement_kind':
                    key = color_counts(r['context'])
                    vote = statement_table.get(key)
                    pred = vote.most_common(1)[0][0] if vote else None
                    counts['statement/val']['rows'] += 1
                    counts['statement/val']['correct'] += answer == pred
                    if r.get('group'):
                        grouped[task][r['group']].append(answer == pred)
                if task == 'alternate_ending':
                    counts['alternate/val']['keep'] += question[:4] == ('keep', 'the', 'first', 'sentence')
                    counts['alternate/val']['repeated'] += answer.startswith(r['context'].split('.')[0] + '.')
    for task, groups in grouped.items():
        size = 4 if task == 'statement_kind' else 2
        assert all(len(group) == size for group in groups.values())
        counts['groups/' + task] = {'groups': len(groups), 'all_correct': sum(map(all, groups.values()))}
    for key, votes in statement_table.items():
        counts['statement/train/' + str(key)] = votes
    return dict(sorted(counts.items()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', action='store_true')
    if parser.parse_args().sample:
        for r in samples():
            print(r['split'], r['stage'], r['source'], r['mode'], r['task'], r['id'],
                  r['text'].replace('\n', ' '))
    else:
        print(json.dumps(report(), indent=2))
