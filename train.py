import argparse
import os
from typing import List, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score


def load_data(path: str) -> Tuple[List[str], List[str]]:
    texts = []
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # split on last semicolon to separate label (some sentences may contain semicolons)
            if ";" not in line:
                continue
            text, label = line.rsplit(";", 1)
            texts.append(text.strip())
            labels.append(label.strip())
    return texts, labels


def build_pipeline() -> Pipeline:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), max_features=5000, lowercase=True)),
        # use a faster one-vs-rest solver for multiclass to reduce training time in small environments
        ("clf", LogisticRegression(max_iter=1000, solver="liblinear", multi_class="ovr", random_state=42)),
    ])
    return pipe


def main():
    parser = argparse.ArgumentParser(description="Train a simple text emotion classifier from a semicolon-labeled file")
    parser.add_argument("--data-file", type=str, required=True, help="Path to train.txt (format: text;label per line)")
    parser.add_argument("--model-out", type=str, default="model.joblib", help="Path to save trained model (joblib)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction for test split")
    args = parser.parse_args()

    if not os.path.isfile(args.data_file):
        raise SystemExit(f"Data file not found: {args.data_file}")

    texts, labels = load_data(args.data_file)
    if not texts:
        raise SystemExit("No data found in the provided file.")

    print(f"Loaded {len(texts)} samples from {args.data_file}")

    le = LabelEncoder()
    y = le.fit_transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(texts, y, test_size=args.test_size, random_state=42, stratify=y)

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    pipe = build_pipeline()
    print("Training model...")
    pipe.fit(X_train, y_train)

    print("Evaluating on test set...")
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, target_names=le.classes_))

    out = {"pipeline": pipe, "label_encoder": le}
    joblib.dump(out, args.model_out)
    print(f"Saved model and label encoder to {args.model_out}")


if __name__ == "__main__":
    main()
