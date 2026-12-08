# DaLA: Danish Linguistic Acceptability Evaluation Guided by Real World Errors

<p align="center">
  <img src="assets/dala_logo.jpeg" width="400">
</p>

## Overview
This repository contains the source code for creating the Danish Corpus of Linguistic Acceptability (DaLA). Related paper: [DaLA: Danish Linguistic Acceptability Evaluation Guided by Real World Errors](https://arxiv.org/abs/2512.04799).

The corpus is designed to evaluate linguistic acceptability in Danish. Part of this code matches or has been adapted from [EuroEval](https://aclanthology.org/2023.nodalida-1.20/) (Nielsen, 2023) in order for this dataset to be easily used via the [EuroEval evaluation framework](https://euroeval.com/). 

## Citation

```
@inproceedings{barmina-etal-2026-dala,
  title = {DaLA: Danish Linguistic Acceptability Evaluation Guided by Real World Errors},
  author = {Barmina, Gianluca and Norman, Nathalie Carmen Hau and Schneider-Kamp, Peter and Poech, Lukas Galke},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference (LREC 2026)},
  month = {May},
  year = {2026},
  pages = {4312--4326},
  address = {Palma, Mallorca, Spain},
  publisher = {European Language Resources Association (ELRA)},
  editor = {Piperidis, Stelios and Bel, Núria and van den Heuvel, Henk and Ide, Nancy and Krek, Simon and Toral, Antonio},
  doi = {10.63317/4kcbotaa3zgo},
}
```

[//]: # (```)

[//]: # (@inproceedings{)

[//]: # (barmina2026dala,)

[//]: # (title={DaLA: Danish Linguistic Acceptability Evaluation Guided by Real World Errors},)

[//]: # (author={Gianluca Barmina and Nathalie Hau Norman and Peter Schneider-Kamp and Lukas Galke Poech},)

[//]: # (booktitle={The Fifteenth biennial Language Resources and Evaluation Conference &#40;LREC&#41;},)

[//]: # (year={2026},)

[//]: # (url={https://openreview.net/forum?id=MPJ3oXtTZl})

[//]: # (})

[//]: # (```)

## Dataset(s)
The DaLA dataset and its variants are available on Hugging Face (in parentheses the number of sentences for train, validation and test splits):
- [DaLA](https://huggingface.co/datasets/giannor/dala) (1024, 256, 2048)
- [DaLA Medium](https://huggingface.co/datasets/giannor/dala_medium) (4952, 386, 2678)
- [DaLA Large](https://huggingface.co/datasets/giannor/dala_large) (6124, 384, 1148)

## Methodology
This method starts from existing original Danish sentences (from [Universal Dependencies Danish](https://github.com/UniversalDependencies/UD_Danish-DDT)) and corrupts them in various ways to create minimal pairs. For each sentence exactly one error is introduced, and the resulting sentence is labeled as either acceptable or unacceptable. This method can be easily extended to apply more than one error to a sentence, but in this first version we only apply one, as done by many previous works (e.g. BLiMP, ScaLA), in order to be comparable with them.

## Evaluation
The evaluation of the DaLA corpus aims to ensure that the corruptions injected make the sentences not acceptable. This is performed using an hybrid approach that combines human and automatic evaluation. The human evaluation is conducted by native Danish linguists who assess the acceptability of the sentences. The automatic evaluation uses a well performing [Danish industrial tool](https://www.writeassistant.com/) (similar to grammarly) openly available. First a set of sentences is evaluated by the tool, and then the sentences not flagged by the tool are evaluated by the linguists. The sentences flagged by the tool are considered acceptable, while those not flagged are considered unacceptable.

## Running the Code

We suggest using Python $\geq$ 3.12. You can install all the required packeges using the `requirements.txt` file:

```bash
pip install -r requirements.txt
```

### DaLA Dataset Creation

The DaLA creation script is located in `dala/create_dala.py` file. You can run it with the following command:

```bash
python dala/create_dala.py
```

At the top of the script, you can set some parameters for the dataset creation:

- `MIN_NUM_CHARS_IN_DOCUMENT`: Minimum number of characters in a sentence to be considered for the dataset.
- `MAX_NUM_CHARS_IN_DOCUMENT`: Maximum number of characters in a sentence to be considered for the dataset.
- `USE_SPLIT_PROPORTIONS`: If set to `True`, the dataset will be split into training, validation, and test sets with the proportions defined in
  - `TRAIN_PROPORTION`
  - `TEST_PROPORTION`
  - Validation set will be the remaining proportion.
  - If set to `False`, the dataset will be split according to original ScaLA proportions from EuroEval.
  - For DaLA Medium and DaLA Large, the proportions used (train, test) are respectively (0.6, 0.35) and (0.8, 0.15).
- `DATASET_ID`: The id of the Hugging Face dataset to be created. This will be used to upload the dataset to the Hugging Face Hub.
  - Note: for the dataset to be uploaded, you need to have a Hugging Face account and be logged in. You can log in using the `huggingface-cli login` command.

The script will also save the dataset locally in a directory named `la_output` in CSV format.

#### Running with a YAML config

Instead of editing the constants, you can pass a YAML config. If `--config` is given, the constants are ignored; the DaLA filtering, splitting and corruption logic is the same in both modes.

```bash
cd dala
python create_dala.py --config ../configs/dala_ud.yaml
python create_dala.py --config ../configs/dala_wikipedia.yaml
```

```yaml
name: dala_gen_v2          # used as is; files: la_output/dala_gen_v2/, HF: giannor/dala_gen_v2
input:
  type: wikipedia          # ud (default) | wikipedia
  path: output/wikipedia/dawiki_new_20261020_20261124_sentences.parquet
splits:                    # omit for the ScaLA split sizes (default)
  train: 0.8
  test: 0.15               # validation = the rest
generative: true
```

- `input.type: wikipedia` reads a `*_sentences.parquet` file from `fetch_recent_wikipedia.py` and POS-tags it with spaCy (`da_core_news_md`). Optional keys:
  - `only_candidates` (default `true`)
  - `exclude_translations` (default `false`)
  - `exclude_ai_declared` (default `false`)
- Without `splits`, the ScaLA sizes are used, with the `full_train` split, as when `USE_SPLIT_PROPORTIONS = False`. The generative version without `splits` uses 0.8 / 0.15, as in the constants mode.
- Optional keys:
  - `push_to_hub` (default `true`; `false` only writes the CSVs and needs no `HF_TOKEN`). Pushing deletes an existing repo with the same name first, as before.
  - `private` (default `true`; `false` makes the Hugging Face dataset public)
  - `hf_namespace` (default `giannor`)
  - `output_dir` (default `la_output`)
- Outputs go to `la_output/<name>/`: one `<name>_<split>.csv` per split, plus `<name>_summary.md` with the settings, the split sizes, the error distribution of each split, and the distances between the train/val/test error distributions (as in `data_proportion.ipynb`).
- Relative paths are resolved against the project root. See [configs/](configs/) for documented examples.

The different corruption functions are implemented and briefly documented in `data/dala_corrupt.py`. There is one function for each type of corruption. We analyzed the corruption frequency for each error type in the dataset, and we fixed the order of the corruption functions application to ensure that each error is represented as best as possible in the dataset, considering the fact that some errors are intrinsically more frequent than others.


### Contamination-free source sentences from new Danish Wikipedia articles

`dala/fetch_recent_wikipedia.py` collects sentences from Danish Wikipedia articles **created** recently, so that their text cannot be part of the training data of models trained before the creation date. It walks the page-creation log back in time from `--end` (default: now) until `--target-sentences` unique candidate sentences have been collected (default: 10,000), and reports how many days of new articles this took. The date of the oldest article used is the contamination cutoff of the corpus.

```bash
python dala/fetch_recent_wikipedia.py                                   # 10k sentences back from now
python dala/fetch_recent_wikipedia.py --end 2026-11-24 --exclude-translations --exclude-ai-declared
python dala/fetch_recent_wikipedia.py --target-sentences 0 --days 7     # everything from a fixed window
```

- Only articles created in the main namespace are used. Redirects, disambiguation pages, deleted pages, and pages that received older history (merges, undeletions, imports) are dropped. Edits to old articles are ignored.
- Only prose paragraphs are kept: no infoboxes, lists, tables, captions or references. Sentences are split with NLTK Danish Punkt.
- Articles whose creation summary declares a translation (e.g. "Opretter artikel fra en:wiki") or the use of AI are flagged, and can be excluded with `--exclude-translations` / `--exclude-ai-declared`.
- `is_candidate` marks sentences that pass the filters of `create_dala.py` that do not need POS tags.
- Output goes to `output/wikipedia/`: one parquet file of articles, one of sentences, and a JSON file with the run statistics.
- Wikimedia limits clients without contact info to 10 requests/min. Set `WIKIMEDIA_USER_AGENT="DaLA-wiki/0.1 (you@example.org)"` in `envs.env`, or pass `--user-agent`, to get 200 requests/min.

### Data Proportions
In `data_proportion.ipynb`, you can find the code that calculates the proportions of each type of corruption in the dataset for each split, prints it and plots it. To ensure that the different splits have similar proportions, we also use calculate difference distribution distance measures between the splits.


### DaLA Dataset Evaluation
The evaluation notebook (regarding the automatic evaluation part) is located in `evaluation/write_assistant_evaluation.ipynb`. The evaluation is done at error level, meaning that each error is evaluated separately on the whole original dataset (UD Danish). For each corrupted sentence, the [Write Assistant](https://www.writeassistant.com/) tool is used to check if the sentence is flagged as acceptable or not and we output:

- Number of corrupted sentences
- Number of sentences flagged as unacceptable (True Positives)
- Number of sentences flagged as acceptable (False Positives)
- Precision

We consider only precision because we are only interested in evaluating the corruption quality. This means that we consider and evaluate only the corrupted (positives) sentences.


### Models evaluation on DaLA
The model evaluation is not included in this repository as it is based on the original [EuroEval](https://euroeval.com/) evaluation framework. However, since this dataset matches the linguistic acceptability dataset format expected by EuroEval the process to replicate the evaluation is straightforward:

- Install [EuroEval](https://github.com/EuroEval/EuroEval)
- Go to EuroEval's folder in your virtual environment (e.g. miniconda3/envs/,your_env>/lib/python3.x/site-packages/euroeval/) 
- Go to `dataset_configs/danish.py`
- In `SCALA_DA_CONFIG` replace the `huggingface_id` value with the Hugging Face dataset ID you set in the `create_dala.py` script (or `giannor/dala` (or one of the variants) to use the existing DaLA dataset on Hugging Face).
- After that you can run the evaluation using the EuroEval framework from the code as you would normally do, for example (for evaluating a model only on Danish linguistic acceptability):

```python
from euroeval import Benchmarker

hf_token = your_huggingface_token
model = huggingface_model_id_or_path
la_task = "linguistic-acceptability"

benchmark = Benchmarker(force=True)

benchmark(model=model, task=la_task, api_key=hf_token, verbose=True, raise_errors=True, language="da")
```

