# A walk through the training corpus

Across four stages, **178,994 examples** provide **10,001,748 tokens**. The questions and answers below come directly from the training files. Writing examples show one possible continuation.

| Stage | Rows | Tokens |
|---|---:|---:|
| 1 | 25,706 | 1,000,119 |
| 2 | 40,886 | 2,000,356 |
| 3 | 53,042 | 3,000,381 |
| 4 | 59,360 | 4,000,892 |

## 1. Identify people and things

June kept the banana. Ada kept the plum.

> What did June keep?

**banana**

Jade points to the cracker on a snack plate and nods. The cracker has a crisp edge.

> What does the cracker have?

**a crisp edge**

Hana copies 13 in yellow ink.

> What is the same number in words?

**thirteen**

## 2. Follow references and changes

Maya said to Omar, "I have my book and you have your mask."

> Who does the word "your" refer to here?

**Omar**

At the hall, Jack put the card in the gold basket. Zara moved it to the pink basket.

> Where is the card now?

**pink basket**

Ravi starts with 6 toys and gets 4 more.

> How many toys does Ravi end up with?

**10**

## 3. Compare viewpoints and causes

Eli said to Niko, "I want the flute." Niko replied, "I want the shell."

> As Eli speaking to Niko, fill in both blanks. "I want the ___ and you want the ___." What is the full sentence?

**I want the flute and you want the shell**

At the camp, Sofia put the toy car in the white bag. Zara moved it to the blue bag. Sofia was away during the move. Nobody told Sofia.

> Where does Sofia think the toy car is?

**white bag**

Raj points to the shoe by the door and nods. Ben reads a card about the shoe. It says, "I lift the shoe off the floor. The sole no longer touches the floor."

> What action caused this result?

**I lift the shoe off the floor**

## 4. Reason across events and write

At the playground, the marble was in the purple bin. Eli trusted a note that named the purple bin. Eli wanted Jack to believe it was in the purple bin. "The marble is in the purple bin," said Eli.

> How should we classify what Eli said?

**truth**

Mia buys 3 packs of 37 buttons each and gives away 45 buttons.

> How many buttons are left?

**66**

Characters: Arlo and Finn. Setting: the community garden. Include a picnic.

> Write three sentences about a problem and how the friends solve it.

**At the community garden, Arlo planned a picnic but forgot the blanket. Finn found a big table. Arlo set out the food.**

## Checks and limits

All 187,446 corpus prompts are unique after case and punctuation normalization. The 129 [diagnostics](diagnostics.jsonl) are separate from the corpus. Questions may reuse vocabulary, facts and story patterns.

The [coverage table](coverage.tsv) counts examples for each object and question type. The [audit](audit.json) checks file integrity, lengths, tokenization and selected answer rules. These checks do not establish the accuracy or naturalness of every story.
