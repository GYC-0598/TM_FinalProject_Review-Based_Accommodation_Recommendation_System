"""Train an aspect-conditioned 4-class ABSA classifier on TRABL's Hotel subset.

Default: fine-tune BERT. Use --backend tfidf for reproducible CPU baseline.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from absa.absa_common import (ASPECTS, ID2LABEL, LABEL2ID, LABELS, evaluate_by_aspect, evaluate_predictions,
                         find_split_file, hotel_review_ids, json_dump, make_samples)


def make_text(row):
    return "Aspect: " + row["aspect"] + " [SEP] Review: " + row["text"]


def save_metrics(metrics, backend, outdir):
    json_dump(metrics, outdir / f"metrics_{backend}.json")
    labels = metrics["test"]["confusion_matrix_labels"]
    mat = metrics["test"]["confusion_matrix"]
    with (outdir / f"confusion_matrix_{backend}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["actual / predicted", *labels])
        for label, row in zip(labels, mat):
            writer.writerow([label, *row])
    print("\nValidation F1:", round(metrics["validation"]["macro_f1_four_way"], 4))
    print("Test F1:", round(metrics["test"]["macro_f1_four_way"], 4))
    print("Test mentioned F1:", round(metrics["test"]["mentioned_detection"]["f1"], 4))
    print("Results in", outdir.resolve())


def train_tfidf(train, val, test, outdir, args):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=120_000, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight={"Not Mentioned": 1, "Negative": 2, "Neutral": 1, "Positive": 2}, random_state=args.seed),
    )
    model.fit([make_text(r) for r in train], [r["label"] for r in train])
    model_dir = outdir / "models" / "tfidf"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    json_dump({"backend": "tfidf", "aspects": ASPECTS, "labels": LABELS,
               "input": "Aspect: <aspect> [SEP] Review: <text>"}, model_dir / "model_meta.json")
    eval_ = {}
    for split, items in (("validation", val), ("test", test)):
        preds = model.predict([make_text(r) for r in items]).tolist()
        eval_[split] = evaluate_predictions([r["label"] for r in items], preds)
        eval_[split]["by_aspect"] = evaluate_by_aspect(items, preds)
    save_metrics(eval_, "tfidf", outdir)


def train_bert(train, val, test, outdir, args):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print("Training device:", device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True
    )
    model.to(device)

    class PairDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, i):
            row = self.rows[i]
            return row["text"], row["aspect"], LABEL2ID[row["label"]]

    def collate(batch):
        texts, aspects, ids = zip(*batch)
        tokens = tokenizer(list(texts), list(aspects), truncation=True,
                           padding=True, max_length=args.max_length, return_tensors="pt")
        tokens["labels"] = torch.tensor(ids, dtype=torch.long)
        return tokens

    def eval_model(rows):
        loader = DataLoader(PairDataset(rows), batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate)
        preds, true = [], []
        model.eval()
        with torch.inference_mode():
            for batch in loader:
                gold = batch.pop("labels")
                tensor_batch = {k: v.to(device) for k,v in batch.items()}
                logits = model(**tensor_batch).logits
                preds.extend(ID2LABEL[i] for i in logits.argmax(-1).cpu().tolist())
                true.extend(ID2LABEL[i] for i in gold.tolist())
        metrics = evaluate_predictions(true, preds)
        metrics["by_aspect"] = evaluate_by_aspect(rows, preds)
        return metrics

    train_loader = DataLoader(PairDataset(train), batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    update_steps = max(1, (len(train_loader) + args.grad_accum - 1) // args.grad_accum)
    schedule = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(update_steps * args.epochs * 0.1)),
        num_training_steps=update_steps * args.epochs
    )
    model_dir = outdir / "models" / "bert"
    best_score = -1.0
    best_epoch = None
    history = []
    for epoch in range(1, args.epochs+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k,v in batch.items()}
            loss = model(**batch).loss
            total_loss += float(loss.detach().item())
            (loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0 or step + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
        val_metrics = eval_model(val)
        val_score = val_metrics["macro_f1_four_way"]
        history.append({"epoch": epoch, "average_training_loss": total_loss / len(train_loader),
                        "validation_macro_f1": val_score,
                        "validation_mentioned_f1": val_metrics["mentioned_detection"]["f1"]})
        print(f"Epoch {epoch}/{args.epochs}: train loss={total_loss/len(train_loader):.4f}, "
              f"val 4-class macro F1={val_score:.4f}, "
              f"mention F1={val_metrics['mentioned_detection']['f1']:.4f}", flush=True)
        if val_score > best_score:
            best_score, best_epoch = val_score, epoch
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(model_dir, safe_serialization=True)
            tokenizer.save_pretrained(model_dir)
    json_dump({"best_epoch": best_epoch, "history": history}, outdir / "train_history_bert.json")
    # Evaluate both sets using the best-validation checkpoint (not last epoch).
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    metrics = {"validation": eval_model(val), "test": eval_model(test)}
    json_dump({"backend": "bert", "model_name": args.model_name, "aspects": ASPECTS,
               "labels": LABELS, "max_length": args.max_length,
               "best_epoch": best_epoch}, model_dir / "model_meta.json")
    save_metrics(metrics, "bert", outdir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--backend", choices=["bert", "bert_frozen", "tfidf"], default="bert")
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--train-neg-per-snippet", type=int, default=2,
                        help="Synthetic Not Mentioned examples per snippet for training")
    parser.add_argument("--annotator", type=int, choices=[1, 2], default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1 or args.train_neg_per_snippet < 0:
        parser.error("epochs,batch-size,grad-accum must be positive; negative count >=0")
    data_dir = Path(args.data_dir)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {name: find_split_file(data_dir, name) for name in ("train", "val", "test")}
    ids = {s: hotel_review_ids(p, annotator=args.annotator) for s,p in paths.items()}
    for a,b in (("train","val"),("train","test"),("val","test")):
        overlap = ids[a] & ids[b]
        if overlap:
            raise ValueError(f"Hotel review id leakage {a}/{b}: {len(overlap)} overlaps")
    training = {}
    summaries = {}
    for s, p in paths.items():
        rows, summary = make_samples(p, split=s, annotator=args.annotator,
                                      train_neg_per_snippet=args.train_neg_per_snippet, seed=args.seed)
        training[s] = rows
        summaries[s] = summary
        print(f"{s:5} hotel reviews: {summary['hotel_reviews']:4} | "
              f"snippets: {summary['unique_snippets']:5} | pairs: {summary['pairs']:6}")
    json_dump({"source": "TRABL Hotel only, annotator 1 by default", "split_summary": summaries,
               "aspects": ASPECTS, "labels": LABELS, "backend": args.backend,
               "seed": args.seed}, outdir / "dataset_summary.json")
    if args.backend == "tfidf":
        train_tfidf(training["train"], training["val"], training["test"], outdir, args)
    elif args.backend == "bert_frozen":
        from absa.frozen_bert import train_frozen_bert

        metrics = train_frozen_bert(training["train"], training["val"], training["test"], outdir, args)
        save_metrics(metrics, args.backend, outdir)
    else:
        train_bert(training["train"], training["val"], training["test"], outdir, args)

if __name__ == "__main__":
    main()
