"""Fit a four-way linear head on fixed, pretrained BERT representations."""
from pathlib import Path

import numpy as np

from absa.absa_common import ASPECTS, ID2LABEL, LABEL2ID, LABELS, evaluate_by_aspect, evaluate_predictions, json_dump


def train_frozen_bert(train, val, test, outdir, args):
    import torch
    from sklearn.linear_model import LogisticRegression
    from transformers import BertForSequenceClassification, AutoTokenizer

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Frozen BERT device: {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model, loading_info = BertForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
        output_loading_info=True,
    )
    missing_encoder_keys = set(loading_info["missing_keys"]) - {"classifier.weight", "classifier.bias"}
    if missing_encoder_keys:
        raise ValueError(f"Base BERT is missing pretrained weights: {sorted(missing_encoder_keys)}")
    model.bert.requires_grad_(False)
    model.to(device).eval()

    def encode(rows, split):
        tokens = tokenizer(
            [row["text"] for row in rows], [row["aspect"] for row in rows],
            truncation=True, max_length=args.max_length,
        )
        order = sorted(range(len(rows)), key=lambda i: len(tokens["input_ids"][i]))
        embeddings = np.empty((len(rows), model.config.hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(rows), args.batch_size):
                batch = order[start:start + args.batch_size]
                padded = tokenizer.pad(
                    [{key: values[i] for key, values in tokens.items()} for i in batch],
                    padding=True, return_tensors="pt",
                )
                pooled = model.bert(**padded.to(device)).pooler_output
                embeddings[batch] = pooled.cpu().numpy()
                if (start // args.batch_size + 1) % 100 == 0:
                    print(f"{split}: encoded {start + len(batch)}/{len(rows)} pairs", flush=True)
        print(f"{split}: encoded all {len(rows)} pairs", flush=True)
        return embeddings

    def evaluate(rows, predictions):
        gold = [row["label"] for row in rows]
        predicted = [ID2LABEL[int(label)] for label in predictions]
        metrics = evaluate_predictions(gold, predicted)
        metrics["by_aspect"] = evaluate_by_aspect(rows, predicted)
        return metrics

    train_features = encode(train, "train")
    val_features = encode(val, "validation")
    y_train = [LABEL2ID[row["label"]] for row in train]
    best = None
    history = []
    for regularization in (0.01, 0.1, 1.0, 10.0):
        head = LogisticRegression(C=regularization, max_iter=2000, random_state=args.seed)
        head.fit(train_features, y_train)
        metrics = evaluate(val, head.predict(val_features))
        f1 = metrics["macro_f1_four_way"]
        history.append({"C": regularization, "validation_macro_f1": f1})
        print(f"C={regularization:g}: validation macro F1={f1:.6f}", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, head, metrics)

    _, head, validation_metrics = best
    if head.classes_.tolist() != list(ID2LABEL):
        raise ValueError("Training data did not contain all four ABSA classes")
    with torch.no_grad():
        model.classifier.weight.copy_(torch.from_numpy(head.coef_))
        model.classifier.bias.copy_(torch.from_numpy(head.intercept_))
    model_dir = outdir / "models" / "bert_frozen"
    model.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    revision_path = Path(args.model_name) / "source_revision.txt"
    revision = revision_path.read_text(encoding="utf-8").strip() if revision_path.is_file() else model.config._commit_hash
    json_dump({
        "backend": "bert_frozen", "model_name": args.model_name, "base_revision": revision,
        "encoder_frozen": True, "head": "multinomial logistic regression on pooled BERT output",
        "selected_C": head.C, "aspects": ASPECTS, "labels": LABELS, "max_length": args.max_length,
        "batch_size": args.batch_size, "seed": args.seed,
    }, model_dir / "model_meta.json")
    json_dump({"selected_C": head.C, "validation_search": history}, outdir / "train_history_bert_frozen.json")
    return {
        "validation": validation_metrics,
        "test": evaluate(test, head.predict(encode(test, "test"))),
    }
