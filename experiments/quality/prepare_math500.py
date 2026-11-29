"""Create ThinKV prompt manifests from a local Hugging Face MATH-500 test.jsonl."""

import argparse
import json
from pathlib import Path


# Original test-split order for each archived cohort. IDs verify dataset order.
GREEDY10 = (
    (11, "test/intermediate_algebra/1197.json"), (224, "test/precalculus/190.json"),
    (353, "test/counting_and_probability/1014.json"), (158, "test/algebra/2570.json"),
    (84, "test/algebra/893.json"), (447, "test/prealgebra/996.json"),
    (24, "test/algebra/2427.json"), (209, "test/number_theory/234.json"),
    (163, "test/algebra/2517.json"), (377, "test/number_theory/1185.json"),
)
SUFFIX = "\n\n" + r"Please reason step by step, and put your final answer within \boxed{}."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="MATH-500 test.jsonl")
    parser.add_argument("--cohort", choices=("reference", "rkv-comparison"), default="reference")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(source) != 500:
        parser.error("the MATH-500 test split must contain 500 records")
    selected = GREEDY10 if args.cohort == "reference" else tuple(row for row in GREEDY10 if row[0] in (84, 224))
    rows = []
    for index, identifier in selected:
        row = source[index]
        if row.get("unique_id") != identifier:
            parser.error(f"unexpected MATH-500 record at index {index}")
        rows.append({"id": f"math500.test.{index}", "prompt": row["problem"].strip() + SUFFIX,
                     "answer": row["answer"], "source_id": identifier,
                     "subject": row["subject"], "level": row["level"]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
