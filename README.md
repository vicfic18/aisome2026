# AI in Social Media

## Task

climate change and global warming is a serious concern

classification: for / neutral / against

## Start here

dataset.ipynb is dataset collation
r1, r2 .ipynb is my different approaches.

## Dataset

Given is english dataset. convert it into bengali and hindi and finetune the model
They gave [Das2025] as a reference on how the convertion of training data was done.

GWStance        - https://github.com/yiweiluo/GWStance/blob/master/GWSD.tsv - 0-4 is placeholder use only from 5th percentage given for each of three classes
SemEval Tweets  - https://alt.qcri.org/semeval2016/task6/data/uploads/semeval2016-task6-trainingdata.txt - Straight up classes 
use only the tweets labeled with the target class "Climate Change is a Real Concern", corresponding to tweet IDs in the range [614, 1008]


## Approaches

A. Language conversion

Local translation tools - TranslateGemma-12B / Aya Expanse 8B

B. Model finetuning

https://doi.org/10.1016/j.ijdrr.2025.105673

So, these guys did similar stuff with a natural disaster tweet dataset that
they compiled (no translation, raw bengali tweets), and trained it on normal
classical BERT models, like XLM-RoBERTa, MuRIL, mBERT, and IndicBERT.

We find that transformer-based multilingual classifiers, when fine-tuned on
labeled tweets from the same disaster event, can outperform general-purpose
LLMs.

I propose we do it the same way

## How do we win.

Ultimately everything is in the dataset and quality of translation. There might
be nuances in the bengali phrasings which might indicate sarcasm and other
social ques which a conventional classifier might miss. And the only open part
of the process only needs to be the classifier itself, not the translation
provider.

We could shill out for a good high quality bengali translation from large LLMs
and then use that for some of these.

### Plan

1. Get unified dataset.
    i. probability based
    ii. direct classification

2. Do initial simple translation with (do it with english itself first), then get that direct
   classification dataset to finetune the model. See the accuracy

3. Repeat the same procedure across all the bert variations.

### Alternative Plan

Taking a large enough multilingual supporting LLM for this case might prove
beneficial becuase there is a lot of roundabout way of discussing the inner
meaning and hidden agendas inside a statement. A purposeful reasoning model
might benefit here with its general purpose knowledge.

1. Choose an LLM, fill its context windows to the maximum threshold with
   examples, and then make it as a continuation thingy.
2. I have a feeling that instruction tuned models will perform worse then
   foundation finetuned models. Though it is an interesting thing to see.

Once results from this is out, then we can further do focused finetuning on the
pretrained foundation models.

### Alternative Plan B

The hybrid embedding research paper also sounds interesting, gotta look into
that as well.

---

## What I did

r1 performed mid with 70% acc (150m params)
r2 performed mid with 75% acc (400m params)

I want to do r3 again with softlabels and see the difference,
then somebody to translate it to bengali

### r3 — train.py

Wrote `train.py` to actually do the r3 idea (a script now, not a notebook):

- soft-label training: ~84% of final.tsv rows have graded labels that r1/r2
  threw away with argmax. There's a SOFT_LABELS toggle that trains soft
  cross-entropy against the full disagree/agree/neutral distribution (flip it
  off to get the old hard-label behaviour for comparison).
- stratified train/eval split so the disagree minority (~17%) actually shows
  up in eval instead of getting randomly under-sampled.
- picks the best checkpoint on macro-F1 (what the task scores) instead of loss.
- prints a real classification report + confusion matrix, then runs on
  testset.tsv and writes submission.tsv (guid, sentence, predicted_label) —
  the notebooks never produced a submission.
- MODEL_ID is one switch: defaults to multilingual xlm-roberta-base for the
  bn/hi deliverable, swap one line for the English baselines. Runs fp32 on MPS.