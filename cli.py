# cli.py
from __future__ import annotations

import argparse

from .service import analyze_ocel

def main():
    parser = argparse.ArgumentParser(description="OCEL backend analysis")
    parser.add_argument("path", help="Path to OCEL SQLite file")
    args = parser.parse_args()

    result = analyze_ocel(args.path)

    cfg0 = tuple([0] * len(result.types))
    cfg1 = tuple([1] * len(result.types))

    print(f"File: {result.path}")
    print(f"Executions: {len(result.executions)}")
    print(f"Object types: {len(result.types)} -> {result.types}")
    print(f"Configurations: {len(result.pyramid)}")
    print(f"Classes at level 0: {result.pyramid[cfg0]['n_classes']}")
    print(f"Classes at max level: {result.pyramid[cfg1]['n_classes']}")
    print(f"Global iso-classes: {len(set(result.global_ids.values()))}")

if __name__ == "__main__":
    main()