"""Score paired RxHandBD v3 OCR runs (no inference or clinical interpretation)."""
import argparse
import csv
import json
import math
import random
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())

def edit_distance(ref, pred):
    prev = list(range(len(pred) + 1))
    for i, a in enumerate(ref, 1):
        curr = [i]
        for j, b in enumerate(pred, 1):
            curr.append(min(curr[-1]+1, prev[j]+1, prev[j-1]+(a != b)))
        prev = curr
    return prev[-1]

def read_run(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"id","ref","pred","ms","error","status"} <= set(rows[0]):
        raise ValueError("Missing expected prediction fields")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate crop IDs")
    if len(rows) != 1115:
        raise ValueError("Expected official 1,115-crop test coverage")
    return {r["id"]: r for r in rows}

def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    x=(len(values)-1)*q
    lo=math.floor(x)
    hi=math.ceil(x)
    return values[lo]+(values[hi]-values[lo])*(x-lo)

def score(rows, ids):
    ce, we, chars, words, exact = [], [], [], [], []
    latency = []
    for k in ids:
        r = rows[k]
        ref = normalize(r["ref"])
        pred = normalize(r["pred"]) if r["status"] == "ok" else ""
        ce.append(edit_distance(ref, pred))
        we.append(edit_distance(ref.split(), pred.split()))
        chars.append(len(ref))
        words.append(len(ref.split()))
        exact.append(ref == pred)
        if r["status"] in ("ok","blank"):
            ms = float(r["ms"])
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError("Invalid latency")
            latency.append(ms)
    failures = sum(rows[k]["status"] != "ok" for k in ids)
    return {"scored_crops":len(ids),"status_counts":dict(Counter(r["status"] for r in rows.values())),
            "failed_attempts":failures,"processing_failure_rate_pct":100*failures/len(ids),
            "pooled_cer_pct":100*sum(ce)/sum(chars),"pooled_wer_pct":100*sum(we)/sum(words),
            "exact_match_pct":100*sum(exact)/len(ids),"mean_ms":statistics.mean(latency) if latency else None,
            "p50_ms":percentile(latency,.50),"p95_ms":percentile(latency,.95),
            "timed_crops":len(latency)},ce,chars

def compare(trocr, paddle, seed=42, n_boot=10000):
    if set(trocr) != set(paddle):
        raise ValueError("Crop ID mismatch")
    if any(trocr[k]["ref"] != paddle[k]["ref"] for k in trocr):
        raise ValueError("Reference mismatch")
    ids=sorted(k for k in trocr if normalize(trocr[k]["ref"]))
    excluded=len(trocr)-len(ids)
    if not ids:
        raise ValueError("No scorable references")
    t, te, chars=score(trocr,ids)
    p, pe, pc=score(paddle,ids)
    assert chars==pc
    diffs=[a-b for a,b in zip(te,pe)]
    rng=random.Random(seed)
    n=len(ids)
    draws=[]
    for _ in range(n_boot):
        num=den=0
        for j in rng.choices(range(n),k=n):
            num+=diffs[j]
            den+=chars[j]
        draws.append(100*num/den)
    return {"excluded_empty_references":excluded,"normalization":"NFC and collapse/trim whitespace; preserve case, punctuation, digits and units",
            "trocr":t,"paddleocr":p,"cer_difference_trocr_minus_paddle_pp":100*sum(diffs)/sum(chars),
            "bootstrap":{"resamples":n_boot,"seed":seed,"one_sided_upper_95_pp":percentile(draws,.95)}}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trocr_csv",type=Path)
    parser.add_argument("paddle_csv",type=Path)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    summary=compare(read_run(args.trocr_csv),read_run(args.paddle_csv),seed=args.seed)
    blob=json.dumps(summary,indent=2)+"\n"
    if args.output:
        with args.output.open("x") as f: f.write(blob)
    print(blob,end="")

if __name__=="__main__":
    main()
