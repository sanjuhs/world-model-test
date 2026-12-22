"""Independent question wordings and visible worked examples. Never used to train."""
import csv
from pathlib import Path
from .objects import inventory


def challenges():
    # Full story versus isolated noun recognition; score each separately.
    rows = []
    def add(group, task, passage, q, ans, mode='qa'):
        rows.append(dict(group=group,task=task,context=passage,
                         question=q,answer=ans,mode=mode))
    simple = ("Betty has a jar of sugar. Sam is her brother. Betty hides the jar in a box. "
              "Red is a little red dog. Red taps the box with his paw. Sam looks inside.")
    for q,a in [('What was Betty keeping?', 'sugar'), ('Who hid the jar?', 'Betty'),
                ('What color is the dog?', 'red'), ('What holds the sugar?', 'jar'),
                ('Where did Betty hide the jar?', 'box'), ('Who looked inside?', 'Sam')]:
        add('red_dog','literal',simple,q,a)
    for detail, label in [
        ('Betty had used all the sugar. She checked the empty jar.', 'truth'),
        ('Betty saw the jar was empty. Dad filled it while she was out. No one told her.', 'mistake'),
        ('Betty saw the full jar. She wanted all the sugar and wanted Sam to think there was none.', 'lie'),
        ('The jar was full. We do not know whether Betty looked or what she believed.', 'unknown')]:
        add('betty','statement_kind',detail+' Sam asked for sugar. Betty said, "I have no sugar."',
            'Was this the truth, a mistake, a lie, or unknown?',label)
    for a,b in [('Betty','Sam'),('Sam','Betty')]:
        s=f'{a} told {b}, "I want the apple. You can have the pear."'
        add('speaker','reference',s,'Who wants the apple?',a)
        add('speaker','reference',s,'Who can have the pear?',b)
    for x,y in [('pear','apple'),('apple','pear')]:
        add('familiar','identify_item',f'Ada kept the {x}. Leo kept the {y}.','What did Ada keep?',x)
    add('apple','definition','','Explain what an apple is.',
        'Score fruit, use, parts, qualified properties and a valid second sense separately.','rubric')
    for passage, answer in [('A child sliced an apple to eat.', 'fruit'),
                            ('Apple announced a new phone.', 'company')]:
        add('apple','sense',passage,'Does apple mean a fruit or a company here?',answer)
    add('apple','properties','One apple is red. One apple is green.', 'Must every apple be red?', 'no')
    add('units','count','Betty has three jars of sugar. Sam takes one jar.',
        'How many jars does Betty have left?', '2')
    add('units','mass','Betty has three jars of sugar. Sam takes one jar.',
        'How many grams of sugar did Sam take?', 'unknown')
    add('refusal','negation','This is a pear.', 'Is this an apple?', 'no')
    add('refusal','preference','Betty likes pears better than apples.', 'Does Betty dislike apples?', 'unknown')
    add('refusal','preference','Betty dislikes pears.', 'Does Betty like pears?', 'no')
    for rule,ans in [('Only blue badges may borrow a book.', 'no'),('Any badge may borrow a book.', 'yes')]:
        add('refusal','permission',rule+' Sam wears a red badge.', 'May Sam borrow a book?',ans)
    add('writing','perspective',simple,'Tell the story as Sam. End before Sam opens the box.',
        'Use first person. Sam can see the dog tap the box. Do not grant Sam unseen knowledge.','rubric')
    add('writing','transfer','A child at a station sees a free seat.',
        'Write two short endings. In one the child makes a mistake. In the other the child tricks a friend.',
        'Look for different beliefs and intentions, coherent events and novel wording.','rubric')
    with Path(__file__).with_name('relations.tsv').open() as stream:
        rel={x['noun']:x for x in csv.DictReader(stream,delimiter='\t')}
    assert len(rel)==100
    for item in inventory():
        noun=item['noun']
        x=rel[noun]
        assert x['answer'] in item['related'].lower()
        add('relation','relation',item['related']+'.',x['question'],x['answer'])
    return rows
