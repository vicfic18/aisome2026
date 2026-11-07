# Swathi B | AISoMe 2026

### Evidential Optimization for Cross-Lingual Climate Stance Detection

**Research work with Varghese K James and Aadit P**  
**Sri Sivasubramaniya Nadar College of Engineering**

We worked on this project for the AISoMe 2026 shared task at FIRE 2026. The task looks straightforward when written as a label-prediction problem: read a Hindi or Bengali YouTube comment and assign Favour, Against, or None. The part that interested me was everything hidden behind those three labels.

A stance label is not a sentiment label. A comment can sound angry and still support the claim. It can sound positive while opposing it. The model has to understand what the writer is saying *about a particular proposition*, not just whether the sentence feels positive or negative.

As the first author, I took technical ownership of the architecture and implementation. I worked on the data pipeline, the model and loss design, training, evaluation, target-language inference, and the analysis used to explain the results. The work was done with my co-authors, and the paper and code are both in this repository.

## I did not want to call an English model a cross-lingual result

The benchmark asks about Hindi and Bengali comments, but we did not have a labelled dataset for those languages and this exact climate-change claim. Instead of pretending that the target-language evaluation problem was solved, we began with two English datasets that use the same proposition:

- GWSD, which contains news opinion spans and annotator vote distributions.
- The climate-change subset of SemEval-2016 Task 6, which contains tweets with majority-vote stance labels.

Together they gave us 2,445 examples: 2,050 from GWSD and 395 from SemEval. We made a stratified split of 2,079 training examples and 366 validation examples.

The first useful discovery came before training. These datasets were imbalanced in different ways. GWSD had 400 Against examples, while the SemEval climate-change subset had only 15. Combining the sources helped, but it did not make the data problem disappear. It also introduced a register difference: news text and tweets do not express a position in the same way. Their unigram Jensen–Shannon divergence was 0.311.

That changed how I thought about the training objective. I did not want to treat every label as equally certain when the annotations themselves were not equally certain.

## The disagreement in the labels mattered

GWSD gives us more than a final class. Its items have probability distributions derived from multiple annotator votes. That information is easy to throw away when building a classifier, but I wanted the model to use it.

The disagreement was not uniform across the three classes. The paper reports a class-wise ANOVA statistic of *F* = 71.67 with *p* below .0001. Against had the highest mean disagreement, followed by Favour; None was close to zero. Sentence length barely explained the disagreement (*r* = 0.007).

To me, that was a good reason to investigate evidential learning rather than simply apply ordinary cross-entropy to a hard label. The ambiguity was not just a property of the model. Some of it was already present in the human annotations.

## I made the model predict evidence, not just a class

The main encoder is `google/muril-base-cased`. MuRIL's Indian-language and transliteration coverage made it a sensible encoder to investigate for Hindi and Bengali text, including comments that may switch between native script, Romanized words, and English. The experiment itself still fine-tunes it on English data; the choice of encoder should not be confused with target-language training.

The encoder's token representations are mean-pooled. An evidence head maps the pooled vector to non-negative evidence, and adding one gives the Dirichlet concentration parameters for Favour, Against, and None. From that distribution, the model has two related outputs:

- the mean belief across the three stance classes; and
- vacuity, which is higher when the model has accumulated less evidence overall.

The evidential objective combines expected soft cross-entropy with a KL regularizer against a uniform Dirichlet prior. The regularizer uses the soft target distribution, so evidence is penalized according to how little support a class receives. Its weight is annealed during training.

This was one of the most important design decisions in the project: the objective can learn from the disagreement encoded in GWSD's soft labels, instead of forcing every sentence into an artificially certain one-hot target.

SemEval is different. It supplies a majority label, not the same kind of annotator probability distribution. We apply small label smoothing to those examples, but keep them marked as non-genuine soft labels. I did not want the pipeline to imply that those two kinds of supervision were equivalent.

## Augmentation had to pass more than a language-model check

The Against class was particularly sparse. We used Gemini to generate English paraphrases from minority-class seeds. The generated examples included a target stance, a candidate soft-label distribution, and a confidence value.

I did not want to accept a paraphrase just because the generation looked fluent. We used two additional models as filters:

- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` for semantic similarity;
- `cross-encoder/nli-deberta-v3-base` for entailment between the seed and generated sentence.

The default run asks `gemini-3.5-flash-lite` for five variants per seed. A candidate must fall between 0.70 and 0.97 SBERT cosine similarity and reach at least 0.90 NLI entailment. There is an optional Jensen–Shannon divergence limit against the seed's human soft-label distribution, but it is not active by default. The accepted candidates are ranked using `0.45 × similarity + 0.35 × entailment + 0.20 × Gemini confidence`.

There is an important distinction here: the human soft labels are retained as provenance for comparison. They are not simply copied into every generated sentence as though a human had annotated it. The generated examples carry their own model-proposed stance distributions.

## Why paraphrase consistency belongs beside evidential learning

A paraphrase should not change the stance of a sentence merely because its wording changed. For each seed and its variants, we therefore treat the sentences as a cluster and minimize the average pairwise symmetrized KL divergence between their predicted Dirichlet distributions.

I liked this formulation because it asks for consistency in more than the winning class. Two paraphrases should not only land on the same label; their evidence distributions should also remain reasonably close. The loss works directly with the Dirichlet outputs used by the evidential objective.

## The part of the architecture that still needs an experiment

The code also contains a Sinkhorn optimal-transport alignment path. It combines a distance between learned projection vectors with a Jensen–Shannon distance between stance beliefs. The transport plan is computed in the log domain. An exponential-moving-average teacher provides target-side predictions so that the target beliefs used in the alignment cost do not receive gradients through the live model.

That is the intended cross-lingual extension. But there is a distinction I want to keep clear: **the OT mechanism was not active in the experiment reported in the paper.** The current training entry point passes `target_texts_unlabeled=None`, and the training function disables OT when no target pool is supplied.

So the result is an English-source fine-tuned model that we then apply to Hindi and Bengali comments without target-language labels. It is not evidence that optimal transport improved cross-lingual transfer. To make that claim, I still need a run that actually supplies the target-language pool and compares the aligned and unaligned settings.

I would rather state that plainly than make the architecture sound more experimentally complete than it is.

## The result I can stand behind

The paper reports the following results:

| Evaluation | Macro-F1 | What it measures |
|---|---:|---|
| English validation | **0.6817** | Best validation checkpoint at epoch 11 |
| Separate English evaluation | **0.7806** | 300-example independently sampled hold-out set |

The final English evaluation per-class F1 was:

| Favour | Against | None | Macro |
|---:|---:|---:|---:|
| 0.7174 | 0.8020 | 0.8224 | **0.7806** |

The reported ECE was 0.2115. In our implementation, confidence for this calculation is `1 - vacuity`. The paper's reliability analysis showed a sharp change around 0.6 confidence: low-confidence predictions were wrong in that evaluation, while the higher-confidence region was much more reliable. I would not describe this as smooth calibration. It is a useful pattern, but it also tells me that confidence needs more careful treatment before it can be used as a finely graded reliability estimate.

And one boundary matters more than the headline score: **0.7806 is an English evaluation result.** The Hindi and Bengali spreadsheets each contain 500 unlabeled comments. We generated predictions and measured vacuity, predicted class distribution, and Proxy A-distance, but we do not have target-language ground truth in this repository to calculate a Hindi or Bengali F1 score.

## The work in this repository

The implementation is organized around the full path from source data to target-language predictions:

- `config.py` and `dataset.py` : define the shared configuration and prepare the datasets used across training, evaluation, and inference.
- `scripts/data_pipeline.py` : download, harmonize, and split GWSD and SemEval data.
- `scripts/eda.py` : inspect class balance, annotator disagreement, lexical shift, and the None class.
- `scripts/llm_augmentation.py` : Gemini generation, SBERT similarity, NLI verification, and augmentation export.
- `model.py` and `losses.py` : MuRIL evidence and projection heads, evidential loss, Dirichlet consistency, and Sinkhorn OT.
- `train.py` and `evaluate.py` : training, checkpoint selection, and validation metrics.
- `predict.py` : Hindi/Bengali inference and unsupervised diagnostics.
- `visualize.py` : figures generated from the processed data and model outputs.

For dependencies, exact commands, data paths, and the full repository map, see [`README.md`](README.md). The research paper is included in the repository as well.

---

I came away from this project with a more precise way of thinking about model confidence and cross-lingual claims. A model can return a label, an architecture can contain an alignment module, and a paper can report a strong score; those are three different things. The work is to connect them with the right data and experiments, and to be clear about the distance that still remains between them.
