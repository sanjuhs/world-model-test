import itertools
import unittest

import torch
from . import transfer as t
from curriculum import binding as d


class TransferTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_matched_sets(self):
        rules=t.pairs()
        for n in [2,3,4]:
            data=t.heldout(n)
            for label,(x,y) in data.items():
                self.assertEqual(x.shape,(400*2*n,n*5+len(t.FRAMES[label].split())+1))
                self.assertTrue(torch.equal(y,data['full'][1]))
                self.assertTrue(torch.equal(x[:,:n*5],data['full'][0][:,:n*5]))
                self.assertTrue(torch.equal(x[:,-1],data['full'][0][:,-1]))
            x,y=data['full']
            for chunk,answers in zip(x.split(2*n),y.split(2*n)):
                clauses=chunk[:,:n*5].reshape(2*n,n,5)
                self.assertTrue(torch.equal(clauses[0],clauses[n].flip(0)))
                self.assertEqual(len(set(answers.tolist())),n)
                self.assertEqual(set(answers[:n].tolist()),set(answers[n:].tolist()))
                objects=[d.VOCAB[i] for i in clauses[0,:,3].tolist()]
                links=[rules[tuple(sorted(q))] for q in itertools.combinations(objects,2)]
                self.assertEqual(links.count('test'),1)
                self.assertNotIn('val',links)
                for prompt,target in zip(chunk.tolist(),answers.tolist()):
                    self.assertEqual(dict(zip(prompt[:n*5:5],prompt[3:n*5:5]))[prompt[-1]],target)

    def test_training_example_and_parameter_constraints(self):
        rules=t.pairs()
        for x,y in itertools.islice(t.training(181),30):
            for prompt,target in zip(x.tolist(),y.tolist()):
                n=2 if len(prompt)<=15 else 3
                nouns=[d.VOCAB[i] for i in prompt[3:n*5:5]]
                self.assertEqual(dict(zip(prompt[:n*5:5],prompt[3:n*5:5]))[prompt[-1]],target)
                self.assertTrue(all(rules[tuple(sorted(q))]=='train' for q in itertools.combinations(nouns,2)))
        for k in t.ARMS:
            net=t.create(k,'constant')
            self.assertFalse(net.layers[1].bias.requires_grad)
            self.assertTrue(net.layers[0].bias.requires_grad)
            outs,tr=net(torch.randint(0,50,(8,25)))
            self.assertTrue(all(y.isfinite().all() for y in outs))
            if k!='tied_signed':
                self.assertTrue(all(y.min()>=0 for block in tr for y in block))
