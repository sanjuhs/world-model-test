"""Selection checks for synthetic v3. No model checkpoint or accelerator required."""
from collections import Counter
import unittest

from curriculum import corpus_v3 as c3
from positive_lab import v3_sampling as sampling


def row(stage, family, prompt, text=None):
    return dict(stage=stage, source='binding', family_id=family, prompt=prompt,
                text=prompt + ' yes' if text is None else text), [1, 2]


class SamplingTests(unittest.TestCase):
    def test_family_balance_order_and_caps(self):
        rows = [row(stage, f'{stage}-{k}', f'{stage}-{k}-{q}')
                for stage in range(1, 5) for k in range(6) for q in range(2)]
        picked = sampling.sample(rows, max_families=8)
        self.assertEqual(picked, sampling.sample(rows[::-1], max_families=8))
        self.assertEqual(sampling.counts(picked)['by_stage'], {s: 4 for s in range(1, 5)})
        self.assertEqual(set(Counter(r['family_id'] for r, _ in picked).values()), {2})
        self.assertEqual(sampling.sample(rows, max_records=17), picked)

    def test_exact_train_overlap_and_duplicates_exclude_whole_families(self):
        train = [row(1, 't', '', 'repeated prose'), row(2, 'u', 'seen')]
        rows = [row(2, 'a', 'seen'), row(2, 'a', 'sibling'), row(1, 'b', '', 'repeated prose'),
                row(3, 'c', 'shared'), row(3, 'c', 'other'), row(4, 'd', 'shared'),
                row(4, 'd', 'another'), row(3, 'e', '', 'new prose'), row(4, 'f', '', 'new prose')]
        picked, audit = sampling.prepare_evaluation(train, rows)
        self.assertEqual(audit['exact_train_matches'], 2)
        self.assertEqual(audit['records_excluded_with_train_overlap'], 3)
        self.assertEqual(audit['records_excluded_with_duplicate_prompt_or_prose'], 3)
        self.assertEqual(len({r['text'] for r, _ in picked}), 3)
        self.assertTrue(all(r['family_id'] not in ('a', 'b') for r, _ in picked))
        self.assertEqual(picked, sampling.prepare_evaluation(train, rows[::-1])[0])

    def test_empty_and_short_samples(self):
        self.assertEqual(sampling.sample([]), [])
        self.assertEqual(sampling.sample([row(1, 'a', 'q')], max_families=0), [])
        rows = [row(1, 'a', 'q'), row(2, 'b', 'q'), row(1, 'c', 'other')]
        self.assertEqual(len(sampling.sample(rows, max_records=80)), 2)

    @unittest.skipUnless((c3.DATA / 'test_4.bin').is_file(), 'build corpus_v3 first for the split regression')
    def test_rebuilt_v3_split_regression(self):
        train = c3.load_stage_records('train')
        test = c3.load_stage_records('test')
        audit = sampling.selection_audit(train, test)
        old = audit['archived']
        self.assertEqual(old['math']['by_stage'], {1: 80})
        self.assertEqual(old['distinct_math_prompts'], 35)
        self.assertEqual((old['distinct_drone_qa'], old['distinct_control_qa']), (57, 54))
        self.assertEqual(old['gating_train_matches']['domain_drone'], 15)
        self.assertEqual(old['gating_train_matches']['domain_astronomy'], 42)
        self.assertEqual(audit['evaluation']['input_records'], 4144)
        self.assertEqual(audit['evaluation']['exact_train_matches'], 77)
        self.assertEqual(audit['distinct_math_prompts'], 80)
        train_texts = {r['text'] for r, _ in train}
        for split, expected_size in [(test, 3293), (c3.load_stage_records('val'), 3219)]:
            clean, _ = sampling.prepare_evaluation(train, split)
            self.assertEqual(len(clean), expected_size)
            self.assertFalse(train_texts.intersection(r['text'] for r, _ in clean))
            self.assertEqual(len({r['prompt'] or r['text'] for r, _ in clean}), expected_size)
            math = sampling.sample([x for x in clean if x[0]['source'] == 'math_skills'], max_records=80)
            loss, drone, control, details = sampling.gating_samples(clean)
            for records in (math, drone, control):
                self.assertEqual(sampling.counts(records)['by_stage'], {s: 20 for s in range(1, 5)})
                self.assertEqual(len({r['prompt'] for r, _ in records}), 80)
            self.assertEqual(sampling.counts(control)['by_source'], {'domain_astronomy': 40, 'domain_culinary': 40})
            for selected in details['loss_by_source'].values():
                self.assertEqual(len(selected['by_stage']), 4)
                self.assertEqual(len(set(selected['by_stage'].values())), 1)
            self.assertEqual(set(Counter(r['family_id'] for r, _ in loss
                                         if r['source'] in ('binding', 'belief')).values()), {4})


if __name__ == '__main__':
    unittest.main()
