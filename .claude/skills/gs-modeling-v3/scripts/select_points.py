"""Find candidate splat IDs by a box in the registered front frame."""
import argparse
from pathlib import Path
import json
import numpy as np

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cloud", type=Path)
    ap.add_argument("bounds", type=float, nargs=6, help="x0 y0 z0 x1 y1 z1")
    ap.add_argument("--opacity", type=float, default=.1)
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()
    data = np.load(args.cloud, allow_pickle=False)
    p, opacity = data["xyz"], data["opacity"]
    ids = np.where(((p >= args.bounds[:3]) & (p <= args.bounds[3:])).all(axis=1)
                   & (opacity >= args.opacity))[0]
    take = ids[:args.limit]
    print(json.dumps(dict(total=len(ids), ids=take.tolist(), xyz=p[take].round(3).tolist(),
                          rgb=data["rgb"][take].round(3).tolist(), opacity=opacity[take].tolist())))
