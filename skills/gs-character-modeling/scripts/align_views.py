"""Bring the drawings of one character to one scale on one sheet: align_views.py VIEWS.json OUT"""
import argparse
import json
import sys
from pathlib import Path

_skill = Path(__file__).resolve().parents[1]
for _root in (_skill, _skill.parent.parent, _skill.parent.parent.parent):
    if (_root / "shared" / "geometry.py").is_file():
        sys.path.insert(0, str(_root))
        break
else:
    raise ImportError("Missing shared modules. Install this skill with install_skills.py.")

from PIL import Image

from shared.align_views import align
from shared.texture_sampling import rgb


def main(config, out):
    views = json.loads(config.read_text(encoding="utf8"))

    def load(name):
        with Image.open(config.parent/name) as im:
            return im.convert("RGBA")

    sheet,reference,back,missed = align(views,load,rgb)
    out.mkdir(parents=True,exist_ok=True)
    sheet.save(out/"sheet.png")
    if back is not None:
        back.save(out/"back.png")
    (out/"reference.json").write_text(json.dumps(dict(sheet="sheet.png",**reference),indent=1),encoding="utf8")
    for name,view in reference.items():
        print(f"{name}: origin {view['origin']}, crop {view['crop']}")
    for name,off in missed.items():
        print(f"{name}: heights off after fitting, in front pixels: {off}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.config,a.out)
