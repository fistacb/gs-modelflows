"""Enlarge part of a drawing with a labeled grid: measure_grid.py IMAGE LEFT TOP RIGHT BOTTOM OUT.png"""
import argparse
import sys
from pathlib import Path

_skill = Path(__file__).resolve().parents[1]
for _root in (_skill, _skill.parent.parent, _skill.parent.parent.parent):
    if (_root / "shared" / "geometry.py").is_file():
        sys.path.insert(0, str(_root))
        break
else:
    raise ImportError("Missing shared modules. Install this skill with install_skills.py.")

from shared.quarter_view import grid

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("box", type=int, nargs=4)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    grid(a.image, a.box, a.out)
