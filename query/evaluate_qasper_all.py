import subprocess
import json
import csv

results = []

for split in ["train", "validation", "test"]:
    for method in ["bm25", "hybrid", "dense"]:
        print(f"{split}_{method}")

        output = subprocess.check_output([
            "python", "query/evaluate_qasper.py",
            "--gold", f"data/qasper/{split}.json",
            "--predictions", f"predictions/qasper/{split}_{method}.jsonl"
        ], text=True)

        # Extract JSON output
        metrics = json.loads(output)

        results.append({
            "split": split,
            "method": method,
            "extractive_f1": round(metrics["Answer F1 by type"]["extractive"] * 100, 2),
            "abstractive_f1": round(metrics["Answer F1 by type"]["abstractive"] * 100, 2),
            "yes/no_f1": round(metrics["Answer F1 by type"]["boolean"] * 100, 2),
            "unanswerable_f1": round(metrics["Answer F1 by type"]["none"] * 100, 2),
            "evidence_f1": round(metrics["Evidence F1"] * 100, 2),
            "answer_f1": round(metrics["Answer F1"] * 100, 2),  
            "missing_predictions": metrics["Missing predictions"]
        })

# Write CSV
with open("predictions/qasper/qasper_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("Saved to qasper_results.csv")