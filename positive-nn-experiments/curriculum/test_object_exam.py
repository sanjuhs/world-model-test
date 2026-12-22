from collections import Counter
import json
import unittest
from . import object_exam, objects, stories
from .verify import FACETS


class ObjectExamTests(unittest.TestCase):
    def test_coverage_and_swaps(self):
        rows = list(object_exam.examples())
        self.assertEqual(rows, list(object_exam.examples()))
        self.assertEqual(len(rows), 1100)
        self.assertEqual(Counter(r['facet'] for r in rows), {f:100 for f in FACETS})
        self.assertEqual(len({stories.fingerprint(r['context']+' '+r['question']) for r in rows}), 1100)
        for obj in objects.inventory():
            x = obj['noun']
            cases = {r['facet']:r for r in rows if r['noun']==x}
            self.assertEqual(set(cases), set(FACETS))
            a, b = cases['owner_use']['answer'], cases['transfer']['answer']
            self.assertNotEqual(a,b)
            self.assertIn(f'{a} holds the {x} card.', cases['owner_use']['context'])
            self.assertIn(f'{b} holds the ', cases['transfer']['context'])
            self.assertTrue(cases['transfer']['context'].startswith(cases['owner_use']['context']))
            self.assertEqual(cases['perspective_use']['answer'], a)
            self.assertIn(cases['link']['answer'], cases['link']['context'].lower())
