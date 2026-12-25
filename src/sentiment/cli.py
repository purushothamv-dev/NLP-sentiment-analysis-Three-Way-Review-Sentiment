"""Command-line interface: sentiment {generate-data,train,predict}."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import Config
from .data import generate_synthetic_reviews, load_dataset
from .predict import load_model, predict_csv, predict_texts
from .train import train_and_save
  

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sentiment", description="Review sentiment classifier.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-data", help="Create a synthetic labelled review CSV.")
    gen.add_argument("--rows", type=int, default=3000)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--out", type=Path, default=Path("data/reviews.csv"))

    train = sub.add_parser("train", help="Compare classifiers, train the best and save artifacts.")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    train.add_argument("--cv-folds", type=int, default=5)

    pred = sub.add_parser("predict", help="Classify text or a CSV of reviews.")
    pred.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    group = pred.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", nargs="+", help="One or more review texts to classify.")
    group.add_argument("--input", type=Path, help="CSV with a 'text' column.")
    pred.add_argument("--output", type=Path, default=Path("predictions.csv"))

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config()

    if args.command == "generate-data":
        df = generate_synthetic_reviews(n_rows=args.rows, seed=args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"Wrote {len(df)} labelled reviews to {args.out}")

    elif args.command == "train":
        df = load_dataset(args.data, cfg)
        cfg = replace(cfg, artifacts_dir=args.artifacts, cv_folds=args.cv_folds)
        summary = train_and_save(df, cfg)
        print(json.dumps(summary, indent=2))

    elif args.command == "predict":
        if args.text:
            model = load_model(args.model)
            result = predict_texts(model, args.text)
            print(result[["text", "predicted_label", "confidence"]].to_string(index=False))
        else:
            result = predict_csv(args.model, args.input, args.output, cfg)
            print(f"Scored {len(result)} reviews; predictions written to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
