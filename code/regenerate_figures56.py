#!/usr/bin/env python3
"""Regenerate manuscript Figures 5 and 6 without creating retired figures."""
from __future__ import annotations

import shutil
from pathlib import Path

import plotting


ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    plotting.make_figure5()
    plotting.make_figure678()
    mapping = {
        "Fig5_temporal_panorama.png": "Fig5_temporal_panorama.png",
        "Fig678_network_analytics.png": "Fig6_network_analytics.png",
    }
    for source_name, target_name in mapping.items():
        source = Path(plotting.OUT_DIR) / source_name
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, ROOT / "figures" / target_name)


if __name__ == "__main__":
    main()
