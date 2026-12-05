"""Convert squad_bench.py answer logs into EvalGate results, for repeat runs and regression gates.

Run the benchmark several times, one samples file per run (same questions: keep --seed fixed):

    for i in 0 1 2 3 4; do
      python eval/squad_bench.py --samples eval/runs/run$i.jsonl --out eval/runs/run$i.json
    done

Then convert and compare with EvalGate (https://github.com/khush-ahuja/EvalGate):

    python eval/to_evalgate.py eval/runs/run*.jsonl --out eval/runs/evalgate.jsonl
    evalgate summary eval/runs/evalgate.jsonl
    evalgate compare eval/runs/evalgate.jsonl --baseline plain_rag --candidate docpilot --html eval/runs/report.html

A verdict counts as correct when the system answered an answerable question correctly, or declined an
unanswerable one, which is the same rule squad_bench.py uses for overall accuracy.
"""
import argparse
import json
import sys
from pathlib import Path


def convert(paths: list[str]) -> list[dict]:
    """Each input file is one run; its position in `paths` is the run number."""
    records = []
    for run, path in enumerate(paths):
        seen = set()
        for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            x = json.loads(line)
            key = (x["system"], x["id"])
            if key in seen:
                raise ValueError(f"{path}:{n}: duplicate answer for {key}")
            seen.add(key)
            correct = x["label"] == ("correct" if x["answerable"] else "abstained")
            records.append({"system": x["system"], "run": run, "question_id": x["id"], "correct": correct,
                            "category": "answerable" if x["answerable"] else "unanswerable",
                            "latency_s": x.get("latency_s"), "label": x["label"]})
    return records


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("samples", nargs="+", help="squad_samples.jsonl files, one per run")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    records = convert(a.samples)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    systems = sorted({r["system"] for r in records})
    print(f"wrote {len(records)} results ({len(a.samples)} run(s), systems: {', '.join(systems)}) to {a.out}")


if __name__ == "__main__":
    sys.exit(main())
