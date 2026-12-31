"""python -m trestlesort.data --out DIR"""

from __future__ import annotations

import argparse
from pathlib import Path

from trestlesort import contracts as c
from trestlesort.data.write import write_data


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m trestlesort.data", description="Write the synthetic work orders.")
    parser.add_argument("--out", type=Path, default=c.ROOT / "data" / "generated", help="folder for the five files")
    parser.add_argument("--seed", type=int, default=c.load_config()["seed"])
    args = parser.parse_args()
    paths = write_data(args.out, args.seed)
    for check in c.load_json(paths["eda"])["quality_checks"]:
        print(f"ok  {check['name']}: {check['detail']}")
    for path in paths.values():
        print(f"{c.sha256_file(path)[:12]}  {path.name}")


if __name__ == "__main__":
    main()
