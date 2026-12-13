# Breast Cancer Classification: From Notebook to Production Python

## Project Goal

This project classifies breast tumors as **malignant** or **benign**. It was built as a practice in moving from an experimental Jupyter notebook to a clean, reproducible Python application with configuration, logging, error handling, model persistence, and code-quality tooling.

The goal is the engineering workflow, not the highest possible accuracy.

## Dataset

**Breast Cancer Wisconsin (Diagnostic)**, loaded from `sklearn.datasets.load_breast_cancer`.

- 569 samples, 30 numeric features
- 2 classes: `malignant` (0) and `benign` (1)
- No missing values
- Slightly imbalanced: about 63% benign and 37% malignant

## ML Pipeline

```
Load data -> Inspect -> Split train/test -> Preprocess -> Fit model -> Evaluate
-> Save fitted pipeline -> Reload -> Predict
```

1. **Load**: the dataset is loaded as a pandas DataFrame.
2. **Split**: 80% train / 20% test, stratified so both sets keep the same class ratio.
3. **Preprocess + Fit**: a scikit-learn `Pipeline` combines `StandardScaler` and `LogisticRegression`.
4. **Evaluate**: accuracy, precision, recall, F1, and a confusion matrix on the test set.
5. **Save**: the whole fitted pipeline (scaler + model) is saved with `joblib`.
6. **Predict**: the saved pipeline is loaded and used for prediction, with **no retraining**.

**Data leakage prevention:** the scaler lives inside the Pipeline, so it learns its mean and standard deviation from the training data only, and then applies them to the test data and to new samples.

## Model Choice

**Logistic Regression** with standardized features. It is simple, fast, works well on a small tabular dataset, and is easy to interpret. Advanced tuning was intentionally not part of this assignment.

## Project Structure

```
ml-production-project/
|-- notebooks/
|   `-- 01_exploration.ipynb   # experiments and baseline validation
|-- production_app/
|   |-- __init__.py            # marks the folder as a package
|   |-- config.py              # settings loaded from environment variables
|   |-- logging_config.py      # logging setup and logger helper
|   |-- data.py                # dataset loading and train/test split
|   |-- preprocessing.py       # preprocessing step definitions
|   |-- training.py            # builds and fits the Pipeline
|   |-- evaluation.py          # classification metrics
|   |-- model_service.py       # save / load model and predict
|   `-- main.py                # workflow orchestration
|-- models/                    # saved model artifact (model.joblib)
|-- run.py                     # command-line entry point
|-- .env.example               # example environment variables
|-- .gitignore
|-- .pre-commit-config.yaml    # code-quality hooks
|-- pyproject.toml             # dependencies and tool settings
|-- uv.lock                    # locked dependency versions
`-- README.md
```

The notebook is the experimentation record. The `production_app` package is the source of truth for the application.

## Evaluation Results

Results on the test set (114 samples), `random_seed=42`, `test_size=0.2`:

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 0.9825 |
| Precision | 0.9861 |
| Recall    | 0.9861 |
| F1-score  | 0.9861 |

Confusion matrix:

```
[[41  1]
 [ 1 71]]
```

Only 2 of 114 test samples were misclassified.

## Installation and Usage

### Prerequisites

- [Git](https://git-scm.com/)
- [uv](https://docs.astral.sh/uv/), which also installs the right Python version

Install uv on Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

On macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart the terminal and check with `uv --version`.

### 1. Clone the repository

```bash
git clone https://github.com/MARY-MAHER/ml-production-project.git
cd ml-production-project
```

### 2. Install dependencies

```bash
uv sync
```

This creates the `.venv` virtual environment and installs the exact versions from `uv.lock`.

### 3. Configure environment variables

Copy the example file:

```powershell
copy .env.example .env      # Windows
```
```bash
cp .env.example .env        # macOS / Linux
```

| Variable       | Meaning                                  | Default                |
|----------------|------------------------------------------|------------------------|
| `MODEL_PATH`   | where the trained pipeline is saved      | `models/model.joblib`  |
| `LOG_LEVEL`    | logging level (DEBUG, INFO, WARNING...)  | `INFO`                 |
| `ENVIRONMENT`  | environment name                         | `development`          |
| `TEST_SIZE`    | fraction of data used for testing        | `0.2`                  |
| `RANDOM_SEED`  | seed for reproducible results            | `42`                   |

### 4. Train the model

```bash
uv run python run.py train
```

This loads the data, trains the pipeline, logs the evaluation metrics, and saves the model to `models/model.joblib`.

### 5. Predict with the saved model

```bash
uv run python run.py predict --index 3
```

This loads the saved pipeline (no retraining) and predicts the class of the dataset row at the given index.

If the model file does not exist yet, or the index is out of range, the app logs a clear error message instead of crashing.

### 6. Code quality checks

```bash
uv run ruff check .
uv run black --check .
uv run pre-commit run --all-files
```

Enable the git hook once with `uv run pre-commit install`.

### 7. Notebook

Open `notebooks/01_exploration.ipynb` in VS Code and select the `.venv` kernel.
