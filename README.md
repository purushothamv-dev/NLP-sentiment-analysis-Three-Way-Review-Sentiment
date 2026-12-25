# nlp-sentiment-analysis: Three-Way Review Sentiment

A three-way sentiment classifier for English reviews (negative, neutral, positive). It uses TF-IDF word and character n-grams, handles negation such as "not good", compares three classical models with cross-validated macro F1, and saves metrics, a confusion matrix, top indicative terms and misclassified examples. It runs offline with no GPU and no pretrained downloads.

## Features

- **Text preprocessing**: URL normalization and negation scope tracking. Words after "not", "never", "didn't" and similar are tagged `NOT_word` until the next punctuation mark or "but".
- **Features**: word 1–2 grams plus character 2–5 grams, both TF-IDF weighted, combined with a `FeatureUnion`.
- **Models**: logistic regression (two regularization strengths) and Complement Naive Bayes, selected by stratified cross-validated macro F1.
- **Explainability**: `top_terms.json` lists the strongest features for each class.
- **Error analysis**: `errors.csv` lists misclassified test reviews.
- **CLI**: `generate-data`, `train` and `predict` (raw text or CSV).
- **Quality**: pytest suite, GitHub Actions CI, and a Dockerfile.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

sentiment generate-data --rows 3000 --out data/reviews.csv
sentiment train --data data/reviews.csv --artifacts artifacts
sentiment predict --text "The delivery was fast and the app works perfectly." "Not worth the money, very disappointed."
sentiment predict --input data/reviews.csv --output predictions.csv
pytest -q
```

Training writes these files to the artifacts folder:

| File | Contents |
| --- | --- |
| `model.joblib` | Fitted feature pipeline and classifier |
| `metrics.json` | Candidate CV scores and test accuracy, macro F1, per-class report, confusion matrix |
| `top_terms.json` | Top 15 indicative features per class |
| `errors.csv` | Up to 50 misclassified test reviews |
| `confusion_matrix.png` | Test-set confusion matrix |

## Input data format

Training CSVs need a `text` column and a `label` column. Labels must be `negative`, `neutral` or `positive`. Prediction CSVs need only `text`.

## Project layout

```
src/sentiment/
  config.py      # Labels, split sizes, feature limits, paths
  preprocess.py  # Cleaning and negation-aware tokenizer
  data.py        # Synthetic review generator and dataset validation
  model.py       # TF-IDF feature union and candidate classifiers
  train.py       # Cross-validated selection, final fit, artifact saving
  evaluate.py    # Metrics, error analysis, top terms, plots
  predict.py     # Scoring text and CSV files
  cli.py         # Command-line interface
tests/           # pytest suite
.github/workflows/ci.yml
Dockerfile
```

## Docker

```bash
docker build -t sentiment-analysis .
docker run --rm -v "$PWD/data:/app/data" sentiment-analysis train --data /app/data/reviews.csv
```

## Extending

- Replace the synthetic data with real labelled reviews that use the same columns.
- Add candidates in `build_candidates()` in `src/sentiment/model.py`.
- For higher accuracy on real text, swap the classifier for a fine-tuned transformer. The CLI and evaluation code can stay as they are.

## License

MIT. Add a `LICENSE` file before publishing.
