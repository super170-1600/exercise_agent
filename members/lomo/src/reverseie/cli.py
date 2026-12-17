from __future__ import annotations

import argparse
import logging

import yaml

from reverseie.pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser(prog="reverseie")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    report = run(args.config)
    print(yaml.safe_dump(report, allow_unicode=True, sort_keys=False))


if __name__ == "__main__":
    main()
