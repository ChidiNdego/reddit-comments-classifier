# Classifying Reddit comments by clinical profession

This repository records a three-way text-classification experiment. A fine-tuned `bert-base-uncased` model assigns a Reddit comment to **Medical Doctor**, **Veterinarian**, or **Others**. Labels come from `gpt-3.5-turbo`. A second run adds LLM-written Medical Doctor sentences and selects hyperparameters with Optuna. Metrics below are copied from the notebook outputs.

## Problem

`reddit_comments.csv` has 3,276 rows. The columns used in `train.ipynb` are `username` and `comments`. There is no profession label. Each `comments` cell stores the same text repeated and joined with `|`.

The labeling prompt defines the classes as:

- **Medical Doctor**: human care in a clinical or hospital setting
- **Veterinarian**: animal health care, including veterinarians and related work
- **Others**: any statement outside those two fields

The first 1,000 labeled rows contain 9 Medical Doctor comments, 140 Veterinarian comments, and 851 Others comments. Accuracy on that distribution can look strong when the model rarely predicts the rare class. The second run is an attempt to give Medical Doctor as many rows as Veterinarian before tuning.

## Data

### Cleaning

`train.ipynb` splits `comments` on `|`, drops duplicate segments while preserving order, and joins the remaining segments with spaces into `processed_comments`.

### LLM labels

Rows `[0:1000]` are labeled with `gpt-3.5-turbo` (`max_tokens=50`) through the Chat Completions API. The model is asked to answer as `category|reason`. A substring rule then standardizes the label: text containing `veterinarian` becomes Veterinarian; text containing `doctor` or `medical` becomes Medical Doctor; every remaining string becomes Others.

`len(new_df)` is 1000. `standardized_label` counts:

| Label | Rows |
| --- | ---: |
| Others | 851 |
| Veterinarian | 140 |
| Medical Doctor | 9 |

The line that would write `processed_data.csv` is commented out, and that file is not in the repository. `model_without_synthetic_data.ipynb` reads it. The notebook header states that this run uses those 1,000 rows, and the printed evaluation covers 200 examples, which matches `test_size=0.2`.

### Synthetic Medical Doctor text

`gpt-3.5-turbo` was prompted to write 131 sentences a medical doctor might post on Reddit, so the class would match the 140 Veterinarian rows (9 + 131). The printed completion has 131 numbered lines and 89 distinct sentences (42 extra copies of repeated sentences). The parser keeps every numbered line. After concatenation the recorded counts are:

| Label | Rows |
| --- | ---: |
| Others | 851 |
| Veterinarian | 140 |
| Medical Doctor | 140 |

`train.ipynb` writes this table to `balanced_data.csv`. That file is not committed.

### Sample used for tuning

`classifier.ipynb` loads `balanced_data (1).csv`, which is also absent. It keeps a hard-coded list of 21 usernames (the executed cell reports `len(filtered_df) == 21`), samples 140 Others rows with `random_state=42`, keeps every Veterinarian row and every Medical Doctor row, and concatenates those pieces. The concatenation does not drop duplicates. The executed `value_counts` are:

| Label | Rows |
| --- | ---: |
| Others | 161 |
| Medical Doctor | 143 |
| Veterinarian | 108 |

That is 412 rows, and it is the frame the Optuna run trains on. These counts differ from the 851 / 140 / 140 table written by `train.ipynb`.

## Method

`LabelEncoder.fit_transform` sorts class names, so label ids are Medical Doctor = 0, Others = 1, Veterinarian = 2. Tokenization uses truncation and padding with `max_length=512`.

Both executed runs score predictions with accuracy and with precision, recall, and F1 from `precision_recall_fscore_support(..., average="weighted")`.

The executed `TrainingArguments` leave `fp16` and `bf16` unset. `fine-tuned-bert/config.json` records `torch_dtype` `float32`.

### Run A — BERT on the labeled comments

Notebook: `model_without_synthetic_data.ipynb`.

- Model: `BertForSequenceClassification` from `bert-base-uncased`, 3 labels
- Split: `train_test_split(..., test_size=0.2, random_state=42)` on the 1,000 labeled rows (800 train / 200 test)
- The test split is passed as `eval_dataset`. `load_best_model_at_end` is unset. The printed metrics come from `trainer.evaluate()` after training
- Epochs: 3
- Train and eval batch size: 8
- Warmup steps: 500
- Weight decay: 0.01
- Learning rate: unset in the notebook (the Trainer default for the installed Transformers version)
- Optuna: not used

### Run B — BERT with synthetic text and Optuna

Notebook: `classifier.ipynb`, section “Training using the BERT model”. These cells have execution output. The checkpoint in `fine-tuned-bert/` comes from this run: its dropout values match trial 6 below, and `config.json` reports Transformers 4.40.2.

- Model: `bert-base-uncased`, 3 labels
- Data: the 412-row sample above
- Outer split: `train_test_split(..., test_size=0.25, random_state=42)` (309 train / 103 test)
- Optuna study: `direction="minimize"`, `n_trials=8`. The objective is the mean `eval_loss` of `KFold(n_splits=3)` on the training split (`shuffle` left at the KFold default, `False`). `train_test_split` itself shuffles before that
- Eval batch size during search and final training: 8
- The objective samples `dropout_rate` and does not write it onto the fold models. Only the final fit assigns that value to `hidden_dropout_prob` and `attention_probs_dropout_prob`

Search space:

| Hyperparameter | Range |
| --- | --- |
| `num_train_epochs` | integer, 6 to 10 |
| `per_device_train_batch_size` | 8 or 16 |
| `learning_rate` | log-uniform, 1e-5 to 1e-4 |
| `weight_decay` | uniform, 0.001 to 0.1 |
| `gradient_accumulation_steps` | integer, 1 to 4 |
| `warmup_steps` | integer, 0 to 1000 |
| `dropout_rate` | uniform, 0.1 to 0.3 |

Mean 3-fold `eval_loss` for each trial:

| Trial | Mean 3-fold eval loss |
| ---: | ---: |
| 0 | 0.9451134006182352 |
| 1 | 1.0815092325210571 |
| 2 | 0.9692188103993734 |
| 3 | 0.7250445286432902 |
| 4 | 0.9106202324231466 |
| 5 | 0.8894423246383667 |
| 6 | **0.633239726225535** |
| 7 | 1.0957351525624592 |

Trial 6 is the minimum, with:

| Hyperparameter | Value |
| --- | --- |
| `num_train_epochs` | 10 |
| `per_device_train_batch_size` | 8 |
| `learning_rate` | 7.891426108585595e-05 |
| `weight_decay` | 0.04491877838405888 |
| `gradient_accumulation_steps` | 4 |
| `warmup_steps` | 733 |
| `dropout_rate` | 0.1411093280797467 |

The final fit copies those values except the epoch count, which the cell sets to **14**. `load_best_model_at_end=True` and `metric_for_best_model="eval_loss"`, with the test split as `eval_dataset`. `trainer.evaluate()` then reports the reloaded checkpoint at epoch `12.923076923076923`. The model and tokenizer are saved to `./fine-tuned-bert`.

### RoBERTa

`classifier.ipynb` also contains a `roberta-base` section: `test_size=0.3`, 5-fold Optuna, 20 trials, and a wider search space (epochs 3–8, batch size 16 or 32, learning rate 1e-6 to 1e-4, weight decay 0.01 to 0.3, gradient accumulation 1–8, dropout 0.1 to 0.5). Every cell in that section is commented out and has no output. The repository has no RoBERTa metrics and no RoBERTa checkpoint.

## Results

Figures are the weighted test metrics printed by `Trainer.evaluate()`. Run A and Run B use different rows, different test fractions, and different training procedures. Each row is that run’s own test output.

`eval_runtime × eval_samples_per_second` is 6.2123 × 32.194 = 200 for Run A and 3.3302 × 30.929 = 103 for Run B, matching the splits above.

| Run | Model | Test examples | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Eval loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. Labeled data only, fixed hyperparameters | `bert-base-uncased` | 200 | 0.955 | 0.9530846917080086 | 0.955 | 0.9523223232962007 | 0.1795024871826172 |
| B. Synthetic text, Optuna, final fit | `bert-base-uncased` | 103 | 0.8932038834951457 | 0.9195917351257157 | 0.8932038834951457 | 0.8970979993169215 | 0.3015095293521881 |
| RoBERTa section (commented out) | `roberta-base` |  |  |  |  |  |  |

On single-label multiclass problems, weighted recall equals accuracy, so those two columns match. Both training logs emit `UndefinedMetricWarning`: precision and F-score were set to 0 for at least one label that received no predictions. The notebooks do not contain a classification report or a confusion matrix.

Run A’s 0.955 accuracy is on a draw from a label set that is 851/1000 Others. Run B reloads the checkpoint with the lowest **test** loss before reporting test metrics. In the baseline notebook, the string `I'm a medical doctor` is classified as Veterinarian.

Exact `trainer.evaluate()` dictionaries:

Run A, `model_without_synthetic_data.ipynb`:

```text
{'eval_loss': 0.1795024871826172,
 'eval_accuracy': 0.955,
 'eval_f1': 0.9523223232962007,
 'eval_precision': 0.9530846917080086,
 'eval_recall': 0.955,
 'eval_runtime': 6.2123,
 'eval_samples_per_second': 32.194,
 'eval_steps_per_second': 4.024,
 'epoch': 3.0}
```

Run B, `classifier.ipynb`:

```text
{'eval_loss': 0.3015095293521881,
 'eval_accuracy': 0.8932038834951457,
 'eval_f1': 0.8970979993169215,
 'eval_precision': 0.9195917351257157,
 'eval_recall': 0.8932038834951457,
 'eval_runtime': 3.3302,
 'eval_samples_per_second': 30.929,
 'eval_steps_per_second': 3.904,
 'epoch': 12.923076923076923}
```

## Reproducing the runs

The training notebooks were executed on Google Colab (the logs reference `/usr/local/lib/python3.10/dist-packages` and a Colab Hugging Face token warning). The saved Run B checkpoint names Transformers 4.40.2.

`requirements.txt` covers the demo: `torch`, `transformers`, `scikit-learn`, `pandas`, `streamlit`. The notebooks also import `optuna`, `openai`, `aiohttp`, `nest_asyncio`, `cachetools`, `python-dotenv`, and `accelerate`.

```bash
git clone https://github.com/ChidiNdego/reddit-comments-classifier.git
cd reddit-comments-classifier
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install optuna openai aiohttp nest_asyncio cachetools python-dotenv accelerate
```

Put `OPENAI_API_KEY` in a local `.env` file. `train.ipynb` loads it with `load_dotenv(find_dotenv(), override=True)`. Labeling calls the API with `aiohttp`. The synthetic-generation cell calls `client.chat.completions.create`; the committed notebook imports `OpenAI` and never assigns `client`.

1. `train.ipynb` — clean `reddit_comments.csv`, label the first 1,000 comments, generate the 131 synthetic sentences, write `balanced_data.csv`.
2. `model_without_synthetic_data.ipynb` — Run A. Requires `processed_data.csv`.
3. `classifier.ipynb` — Run B. Requires `balanced_data (1).csv`. The RoBERTa cells stay commented out unless that separate protocol is intentionally run.
4. `streamlit run app.py` — demo over the committed `fine-tuned-bert` weights. Upload a CSV with a `comments` column. The app applies the same pipe-split deduplication and adds a `prediction` column. Interface screenshots: `images/web_app_01.jpg`, `images/web_app_02.jpg`.

## Limitations and follow-up

- Labels are `gpt-3.5-turbo` strings. The repository contains no human adjudication. Standardization is a substring match, so a free-form answer can be remapped by the words `doctor`, `medical`, or `veterinarian`.
- Medical Doctor has 9 real labeled rows. The added text is generic health advice, and 42 of the 131 generated lines repeat an earlier sentence. Those copies were kept.
- Only the first 1,000 of 3,276 comments were labeled, in file order.
- Run A evaluates on the test split every epoch. Run B chooses the reported checkpoint by test loss. A later experiment should hold out a validation split that the test set never enters, and should record why the final epoch count is 14 when the search returned 10.
- Trial losses do not depend on `dropout_rate`: the search samples it, and only the final checkpoint applies it.
- Stored scores are weighted. With this imbalance, macro-F1 and a confusion matrix are still missing.
- `processed_data.csv`, `balanced_data.csv`, and `balanced_data (1).csv` are not in the repository, so the 412-row tuning sample cannot be rebuilt from `reddit_comments.csv` alone.
- The RoBERTa protocol exists only as commented-out cells. A matched comparison would train `roberta-base` on the same rows, split, and metrics as Run B.

## Contact

- [LinkedIn](https://www.linkedin.com/in/chidindego)
- [Email](mailto:chidindego@gmail.com)
- [Twitter](https://twitter.com/SoyChidi)
