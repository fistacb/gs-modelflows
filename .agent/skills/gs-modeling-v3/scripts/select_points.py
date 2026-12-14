"""Find candidate splat IDs by a box in the registered front frame."""
import argparse
import hashlib
from pathlib import Path
import json
import numpy as np

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cloud", type=Path)
    ap.add_argument("bounds", type=float, nargs=6, help="x0 y0 z0 x1 y1 z1")
    ap.add_argument("--opacity", type=float, default=.1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, help="save all matching IDs (.npy, .json, or .txt) and print compact summary")
    args = ap.parse_args()
    data = np.load(args.cloud, allow_pickle=False)
    p, rgb, opacity = data["xyz"], data["rgb"], data["opacity"]
    ids = np.where(((p >= args.bounds[:3]) & (p <= args.bounds[3:])).all(axis=1)
                   & (opacity >= args.opacity))[0]
    if args.out is not None:
        out_path = args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()
        if suffix == ".npy":
            np.save(out_path, ids.astype(np.int64))
        elif suffix == ".json":
            out_path.write_text(json.dumps(ids.tolist()), encoding="utf-8")
        elif suffix == ".txt":
            text = "\n".join(map(str, ids.tolist())) + ("\n" if len(ids) else "")
            out_path.write_text(text, encoding="utf-8")
        else:
            ap.error("--out must end with .npy, .json, or .txt")
        sample_n = 5 if args.limit is None else args.limit
        summary = dict(
            total=int(len(ids)),
            out=str(out_path),
            sha256=hashlib.sha256(out_path.read_bytes()).hexdigest(),
            sample_ids=ids[:sample_n].tolist(),
        )
        if len(ids):
            summary.update(
                xyz_min=p[ids].min(axis=0).round(3).tolist(),
                xyz_max=p[ids].max(axis=0).round(3).tolist(),
                xyz_median=np.median(p[ids], axis=0).round(3).tolist(),
                rgb_mean=rgb[ids].mean(axis=0).round(3).tolist(),
            )
        print(json.dumps(summary))
    else:
        limit = 100 if args.limit is None else args.limit
        take = ids[:limit]
        print(json.dumps(dict(total=int(len(ids)), ids=take.tolist(), xyz=p[take].round(3).tolist(),
                              rgb=rgb[take].round(3).tolist(), opacity=opacity[take].tolist())))
