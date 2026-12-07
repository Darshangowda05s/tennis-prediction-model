# Tennis Match Prediction Model

A Python project for cleaning historical ATP match data, training and comparing
match-outcome classifiers, and predicting the winner of a match from player and
match features.

## Project layout

```text
data/                     Local input and generated datasets (not committed)
models/                   Locally trained models (not committed)
notebooks/                Exploratory analysis and model notebooks
src/data_cleaning.py      Clean raw match CSVs and engineer model features
src/train_models.py       Train and compare classifiers
src/predict.py            Run match predictions
dataset_columns.md        Column headings for the local datasets
matches_data_dictionary.txt
requirements.txt          Python dependencies
```

Datasets and trained models are intentionally excluded from Git. You need to
provide the raw match CSVs locally and train a model before making predictions.

## Requirements

- Python
- The packages listed in [`requirements.txt`](requirements.txt)
- Historical ATP match CSV files named `atp_matches_*.csv`

Place the raw CSV files in `data/raw/`. The cleaning script reads matching files
from that directory.

## Setup

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```sh
source .venv/bin/activate
```

Optionally copy `.env.example` to `.env` to override the default paths and
settings. The `.env` file is local and should not be committed.

## Prepare the data

1. Put the raw ATP match CSV files in `data/raw/`.
2. Run the cleaning pipeline:

   ```sh
   python src/data_cleaning.py
   ```

By default, the cleaned dataset is written to `data/clean_dataset.csv`. The
input and output paths can be changed with `DATA_DIR` and `CLEAN_DATA_PATH` in
`.env`. The cleaning script also accepts `RANDOM_SEED`.

The generated dataset's column headings, along with headings for the other
local datasets, are listed in [`dataset_columns.md`](dataset_columns.md).

## Train models

After generating `data/clean_dataset.csv`, run:

```sh
python src/train_models.py
```

The script compares Logistic Regression, Random Forest, XGBoost, Gradient
Boosting, Support Vector Machine, and K-Nearest Neighbors models. It writes the
trained models, scaler, best-model metadata, and comparison results to
`models/`. By default, it uses an 80/20 stratified train/test split. Configure
`CLEAN_DATA_PATH`, `MODEL_DIR`, `RANDOM_SEED`, or `TEST_SIZE` in `.env` to
override the defaults.

## Make predictions

Training creates `models/best_model.joblib`, which the prediction script loads.
Run the interactive examples with:

```sh
python src/predict.py
```

Or provide the rank difference and match context as command-line options:

```sh
python src/predict.py --rank-diff -15 --surface Clay --level A
```

Feature differences are Player 1 minus Player 2; for example, a negative
`rank_diff` means Player 1 has the smaller (better) rank number. Run
`python src/predict.py --help` to see all supported options.

## Data and generated files

The `.gitignore` excludes `data/`, `models/`, CSV files, `.env`, and common
Python-generated files. This keeps local datasets, trained artifacts, and
configuration secrets out of commits. The repository includes
[`matches_data_dictionary.txt`](matches_data_dictionary.txt) for raw match
field descriptions; it does not include match data itself.
