"""Generate publication-quality report figures in reports/figures/ from results JSONs."""

from __future__ import annotations

import argparse
from pathlib import Path

from uplift.config import load_config, resolve_path
from uplift.plots import generate_all_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory containing results/*.json (defaults to training.results_dir in config).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Output directory for generated PNG figures.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output image resolution in DPI (default 150).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    results_dir = resolve_path(
        args.results_dir if args.results_dir is not None else cfg["training"]["results_dir"]
    )
    figures_dir = resolve_path(args.figures_dir)

    paths = generate_all_figures(results_dir, figures_dir, dpi=int(args.dpi))
    if not paths:
        raise FileNotFoundError(f"No result JSON files found in {results_dir}; no figures created.")

    print(f"Generated {len(paths)} figure(s) in {figures_dir} (dpi={args.dpi}):")
    for p in paths:
        size_kb = p.stat().st_size / 1024.0
        print(f"  {p.name} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
