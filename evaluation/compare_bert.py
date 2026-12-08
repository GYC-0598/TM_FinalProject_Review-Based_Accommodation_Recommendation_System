"""Compare a trained frozen BERT head with the verified fine-tuned BERT outputs."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from absa.absa_common import json_dump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="output/reproduction/frozen_bert", type=Path)
    parser.add_argument("--recommendation-dir", default="output/recommendation", type=Path)
    parser.add_argument("--finetuned-metrics", default="output/metrics_bert.json", type=Path)
    parser.add_argument("--finetuned-profiles", default="output/reproduction/drive_models/profiles_bert.csv", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    def run(module, *values):
        subprocess.run([sys.executable, "-u", "-m", module, *map(str, values)], check=True)

    output = args.run_dir
    model_dir = output / "models" / "bert_frozen"
    model_metadata = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
    max_length = model_metadata["max_length"]
    frozen = json.loads((output / "metrics_bert_frozen.json").read_text(encoding="utf-8"))
    tuned = json.loads(args.finetuned_metrics.read_text(encoding="utf-8"))
    for split in ("validation", "test"):
        if frozen[split]["n_pairs"] != tuned[split]["n_pairs"]:
            raise ValueError(f"BERT experiment sample counts differ for {split}")

    run("absa.predict_absa", "--backend", "bert_frozen", "--model-dir", model_dir,
        "--max-length", max_length, "--output", output / "demo_bert_frozen.json")
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        inputs = (
            "selected_reviews.csv", "selected_listings.csv", "preference_cases.csv",
            "evaluation_candidates.csv", "human_evaluation_A.csv", "human_evaluation_B.csv",
        )
        for filename in inputs:
            shutil.copyfile(args.recommendation_dir / filename, work / filename)
        shutil.copyfile(args.finetuned_profiles, work / "profiles_bert.csv")

        run("recommendation.build_absa_profiles", "--backend", "bert_frozen",
            "--model-dir", model_dir, "--batch-size", args.batch_size, "--pair-chunk", 2048,
            "--max-length", max_length, "--output-dir", work)
        for filename in ("profiles_bert_frozen.csv", "profiles_bert_frozen_manifest.json"):
            shutil.copyfile(work / filename, output / filename)
        run("recommendation.rank_recommendations", "--output-dir", work, "--methods", "bert_frozen", "bert")
        run("evaluation.merge_human_evaluations", "--output-dir", work)
        run("evaluation.evaluate_ndcg", "--output-dir", work, "--k", 5, 10)
        for filename in (
            "recommendation_rankings.csv", "ndcg_by_case.csv", "ndcg_summary.csv",
            "ndcg_pairwise_comparison.csv", "ndcg_evaluation_notes.json",
        ):
            shutil.copyfile(work / filename, output / filename)

    classification = {}
    for split in ("validation", "test"):
        row = {}
        for key in ("accuracy", "macro_f1_four_way"):
            row[key] = {
                "frozen": frozen[split][key],
                "fine_tuned": tuned[split][key],
                "fine_tuned_minus_frozen": tuned[split][key] - frozen[split][key],
            }
        classification[split] = row
    json_dump({
        "classification": classification,
        "fine_tuned_metrics_source": str(args.finetuned_metrics),
        "fine_tuned_profiles_source": str(args.finetuned_profiles),
        "recommendation_input_dir": str(args.recommendation_dir),
        "frozen_model": model_metadata,
    }, output / "comparison.json")


if __name__ == "__main__":
    main()
