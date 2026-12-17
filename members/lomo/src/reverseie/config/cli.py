"""Managed execution of existing pipeline configurations."""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml
from reverseie.config import load_experiment_config
from reverseie.config.runs import record_run, snapshot_config, validate_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root")
    parser.add_argument("--resolve-only", action="store_true")
    args = parser.parse_args(argv)
    config = load_experiment_config(args.config)
    if args.output_root:
        config["output_root"] = args.output_root
    if args.resolve_only:
        print(yaml.safe_dump(snapshot_config(config), allow_unicode=True, sort_keys=False))
        return 0
    validate_experiment(config)
    name = config.get("experiment", {}).get("name", Path(args.config).stem)
    output = Path(config["output_root"]) if config.get("output_root") else Path(config.get("output", {}).get("directory", "outputs")) / name
    config["output_root"] = str(output)
    with record_run(config, args.config, output, arguments=vars(args)) as metrics:
        # Execute the exact resolved mapping through the existing path API.
        # Preserve literal credentials only in memory; never write them to disk.
        from reverseie.config.loader import experiment_config_override
        from reverseie.pipeline import run
        with experiment_config_override(args.config, config):
            report = run(args.config)
        metrics.update(report)
    print(yaml.safe_dump(report, allow_unicode=True, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
