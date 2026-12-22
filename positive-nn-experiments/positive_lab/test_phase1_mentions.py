import unittest

from . import phase1_mentions as m


class MentionCheck(unittest.TestCase):
    def test_order(self):
        answers=[' The ball.', ' The feather.']
        self.assertEqual(m.later_word('The ball came before the feather.',answers),1)
        self.assertEqual(m.later_word('Feather first, then Ball.',answers),0)
        for s in ['ball and balls','ball feather feather','feather balls']:
            self.assertIsNone(m.later_word(s,answers))
        self.assertIsNone(m.later_word('ball blue feather',[' The ball.', ' The blue feather.']))

    def test_labels(self):
        groups=[dict(family=str(i), choice=p, greedy=g) for i,(p,g) in enumerate([
            ([0,0],[0,1]),([0,1],[None,None]),([1,0],[1,0]),([1,1],[1,1]),([0,0],[None,0])])]
        counts=m.count(groups,{str(i):1 for i in range(4)})
        self.assertEqual(counts['constant'],3)
        self.assertEqual(counts['eligible'],4)
        for label in ['choice_first','choice_last','choice_correct','choice_reversed',
                      'greedy_correct','greedy_reversed','greedy_last','greedy_unmatched']:
            self.assertEqual(counts[label],1)
