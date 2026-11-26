"""Run with the mjlab_research interpreter and Python's -I flag."""

import sys
from pathlib import Path

# Installed rsl_rl must take precedence over AMP_mjlab's older vendored tree.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from stablemimic.cli import main  # noqa: E402


if __name__ == "__main__":
    main()
