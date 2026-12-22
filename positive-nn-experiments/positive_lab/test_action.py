import unittest
from . import action as audit


class ActionTest(unittest.TestCase):
    def test_pairs_and_answers(self):
        d=audit.s.d
        rows,_=audit.prepare(d.cases('val')['brief4'])
        for context in rows.values():
            for x,y in context:
                names=[x[j] for j in range(0,20,5)]
                self.assertEqual(len(set(names)),2 if context is rows['challenge'] else 4)
                answers=[x[j+3] for j in range(0,20,5) if (x[j],x[j+1])==(x[-1],x[-3])]
                self.assertEqual(answers,[y])
        for (x,y),(other,z) in zip(rows['control'],rows['challenge']):
            self.assertEqual(y,z)
            for j in range(24):
                if j not in (0,5,10,15,23):
                    self.assertEqual(x[j],other[j])
