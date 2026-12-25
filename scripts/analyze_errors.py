"""Deterministic, descriptive error taxonomy for the frozen RxHandBD test predictions."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from compare_ocr import normalize, edit_distance, read_run

NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)*")
DECIMAL = re.compile(r"[0-9]+[.,][0-9]+")
UNIT = re.compile(r"(?<![A-Za-z])(?:mg|ml|mcg|kg|g|iu|μg|µg)(?![A-Za-z])", re.I)
SIMILAR = {frozenset(x) for x in [("l","1"),("o","0"),("n","u"),("c","e")]}


def alignment(ref, pred):
    """Minimum character alignment; tie preference: diagonal, deletion, insertion."""
    m, n = len(ref), len(pred)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(ref[i-1] != pred[j-1]))
    i, j = m, n
    ops = []
    while i or j:
        if i and j and dp[i][j] == dp[i-1][j-1] + (ref[i-1] != pred[j-1]):
            a, b = ref[i-1], pred[j-1]
            if a != b:
                ops.append(("S", a, b))
            i -= 1
            j -= 1
        elif i and dp[i][j] == dp[i-1][j] + 1:
            ops.append(("D", ref[i-1], ""))
            i -= 1
        else:
            ops.append(("I", "", pred[j-1]))
            j -= 1
    assert len(ops) == dp[m][n] == edit_distance(ref, pred)
    return list(reversed(ops))


def taxonomy(rows, references):
    if {k: r["ref"] for k, r in rows.items()} != references:
        raise ValueError("Prediction IDs or reference labels differ from official test manifest")
    counts, crops, similar, substitutions = Counter(), Counter(), Counter(), Counter()
    per_crop = []
    numeric = Counter()
    for k in sorted(rows):
        r = rows[k]
        a, b = normalize(references[k]), normalize(r["pred"]) if r["status"] == "ok" else ""
        if not a:
            raise ValueError("Empty reference")
        ops = alignment(a, b)
        by_op = Counter(op for op, x, y in ops)
        counts.update(by_op)
        substitutions.update((x, y) for op, x, y in ops if op == "S")
        similar.update((x, y) for op, x, y in ops
                       if op == "S" and frozenset((x.lower(), y.lower())) in SIMILAR)
        flags = {
            "mismatch": bool(ops),
            "space_insertion": any(op=="I" and y==" " for op,x,y in ops),
            "space_deletion": any(op=="D" and x==" " for op,x,y in ops),
            "more_tokens": len(b.split()) > len(a.split()),
            "fewer_tokens": len(b.split()) < len(a.split()),
        }
        crops.update(key for key, val in flags.items() if val)
        ref_numbers, pred_numbers = NUMBER.findall(a), NUMBER.findall(b)
        numeric["reference_crops"] += bool(ref_numbers)
        numeric["number_list_exact"] += bool(ref_numbers) and ref_numbers == pred_numbers
        numeric["number_list_mismatch"] += bool(ref_numbers) and ref_numbers != pred_numbers
        numeric["decimal_reference_crops"] += bool(DECIMAL.search(a))
        numeric["unit_pattern_reference_crops"] += bool(UNIT.search(a))
        per_crop.append({"id": k, "reference": a, "prediction": b, "character_edits": len(ops),
                         "substitutions": by_op["S"], "insertions": by_op["I"], "deletions": by_op["D"],
                         **flags, "reference_numbers": ref_numbers, "prediction_numbers": pred_numbers})
    def pairs(counter):
        return [{"reference_character": x, "predicted_character": y, "count": c}
                for (x, y), c in sorted(counter.items(), key=lambda v: (-v[1], v[0]))]
    return {
        "crops": len(rows),
        "reference_characters": sum(len(normalize(ref)) for ref in references.values()),
        "character_edits": {k: counts[v] for k,v in (("substitutions","S"),("insertions","I"),("deletions","D"))},
        "crop_counts": dict(sorted(crops.items())),
        "similar_character_substitutions": pairs(similar),
        "most_frequent_substitutions": pairs(substitutions)[:20],
        "numeric_text": dict(numeric),
    }, per_crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_labels", type=Path)
    parser.add_argument("trocr_csv", type=Path)
    parser.add_argument("paddle_csv", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.test_labels.open(encoding="utf-8-sig", newline="") as f:
        labels = list(csv.DictReader(f))
    refs = {r["Images"]: r["Text"] for r in labels}
    if len(refs) != 1115 or len(labels) != 1115:
        raise ValueError("Expected 1,115 unique official test labels")
    summary = {"method": "NFC and collapsed whitespace; minimum character Levenshtein alignment, diagonal/deletion/insertion ties; descriptive only. Numeric strings are text, not clinical dose annotations."}
    for name, path in (("trocr",args.trocr_csv),("paddleocr",args.paddle_csv)):
        stats, per_crop = taxonomy(read_run(path), refs)
        summary[name] = stats
        summary[name]["illustrative_numeric_errors"] = [
            {k:r[k] for k in ("id","reference","prediction","reference_numbers","prediction_numbers")}
            for r in per_crop if r["reference_numbers"] and r["reference_numbers"] != r["prediction_numbers"]
        ][:5]
    blob = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(blob)
    print(blob, end="")


if __name__ == "__main__":
    main()
