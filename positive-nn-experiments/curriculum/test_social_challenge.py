"""Read challenge text independently and check counterfactual controls."""
from collections import Counter, defaultdict
from itertools import product
import re
import unittest

from . import social_challenge as sc


def read_statement(text):
    """Resolve reality and belief from the visible passage without row metadata."""
    who, listener, item, claim, box = re.search(
        r'(\w+) tells (\w+), "The (\w+) is in the (\w+) (\w+)\."', text).groups()
    assert text.endswith(f'{who} wants {listener} to believe this.')
    objective = '. '.join(text.split('. ')[:2])
    reality = re.search(
        rf'The {item} (?:is|sits) in the (\w+) {box}|'
        rf'The (\w+) {box} holds the {item}|Inside the (\w+) {box} is the {item}', objective)
    actual, = (w for w in reality.groups() if w)
    belief = re.search(rf'\. {who} (?:thinks|believes) the {item} is in the (\w+) {box}\.', text)
    if not belief:
        assert re.search(rf'We do not know where {who} (?:thinks|believes) the {item} is\.', text)
        assert actual != claim
        return 'unknown'
    if actual == claim:
        assert belief[1] == claim
        return 'truth'
    return 'mistake' if belief[1] == claim else 'lie'


def read_location(text, question):
    item, start, box = re.search(r'saw the (\w+) in the (\w+) (\w+)\.', text).groups()
    finish = re.search(rf'The {item} has now been moved to the (\w+) {box}\.', text)[1]
    witness = re.search(r'(\w+) (?:saw|watched) the move and knows', text)[1]
    absent = re.search(r'(\w+) (?:missed the move|saw no change) and still', text)[1]
    query = re.search(r'does (\w+) (?:think|believe)|asks (\w+),|(\w+) thinks the', question)
    subject, = (w for w in query.groups() if w)
    assert subject in (witness, absent) and witness != absent and start != finish
    return finish if subject == witness else start


class SocialChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {s: sc.make_data(s) for s in sc.SIZES}

    def test_visible_text_is_sufficient(self):
        for rows in self.data.values():
            for r in rows:
                c, q = r['context'], r['question']
                self.assertEqual(r['prompt'], f'{c}\nQ: {q}\nA:')
                ans = read_statement(c) if r['task'] == 'statement_kind' else read_location(c, q)
                self.assertEqual(ans, r['answer'])
                self.assertIn(ans, r['choices'])

    def test_new_combinations_and_reproducibility(self):
        used, ids = set(), set()
        for split, rows in self.data.items():
            self.assertEqual(rows, sc.make_data(split))
            self.assertEqual(len(rows), sc.SIZES[split] * 32)
            pairs = {tuple(sorted(set(sc.words(r['context'])) & set(sc.COLORS))) for r in rows}
            self.assertEqual({len(pair) for pair in pairs}, {2})
            self.assertEqual(set().union(*map(set, pairs)), set(sc.COLORS))
            self.assertFalse(pairs & used)
            used.update(pairs)
            for r in rows:
                self.assertNotIn(r['id'], ids)
                ids.add(r['id'])

    def test_bags_and_shortcuts(self):
        for rows in self.data.values():
            report = sc.audit(rows)  # checks exact word, punctuation and BPE multisets
            self.assertLessEqual(report['max_targets'], 128)
            s, b = report['statement_kind'], report['belief_location']
            for metric in ['color_count_ceiling', 'word_bag_ceiling', 'question_only_ceiling']:
                self.assertEqual(4*s[metric], s['n'])
            for metric in ['word_bag_ceiling', 'context_only_ceiling',
                           'first_color_correct', 'last_color_correct']:
                self.assertEqual(2*b[metric], b['n'])
            self.assertEqual(2*b['v1_position_correct'], b['n'])

    def test_balanced_roles_and_orders(self):
        for rows in self.data.values():
            by_family = defaultdict(list)
            by_group = defaultdict(list)
            for row in rows:
                by_family[row['family']].append(row)
                by_group[row['group']].append(row)
            for family in by_family.values():
                statements = [r for r in family if r['task'] == 'statement_kind']
                lookup = {(r['answer'], r['switched_speaker'], r['reversed_order']): r for r in statements}
                self.assertEqual(set(lookup), set(product(sc.LABELS, (False, True), (False, True))))
                for label, reverse in product(sc.LABELS, (False, True)):
                    left, right = (lookup[label, switch, reverse] for switch in (False, True))
                    a, b = left['facts']['speaker'], right['facts']['speaker']
                    self.assertNotEqual(a, b)
                    renamed = re.sub(r'\b\w+\b', lambda m: {a:b, b:a}.get(m[0], m[0]), left['prompt'])
                    self.assertEqual(renamed, right['prompt'])
                    twin = lookup[label, False, not reverse]
                    self.assertEqual(left['facts'], twin['facts'])
                    self.assertNotEqual(left['context'], twin['context'])
                    self.assertEqual(Counter(left['context'].split('. ')), Counter(twin['context'].split('. ')))
            for group in by_group.values():
                if group[0]['task'] == 'belief_location':
                    self.assertEqual(sorted(Counter(r['context'] for r in group).values()), [2]*4)
                    self.assertEqual(sorted(Counter(r['question'] for r in group).values()), [4]*2)
                    for story in set(r['context'] for r in group):
                        self.assertEqual(len({r['answer'] for r in group if r['context']==story}), 2)


if __name__ == '__main__':
    unittest.main()
