"""Capture a reviewed v1 face against its uncorrected version."""
import argparse
from pathlib import Path
import character_layers  # locate shared modules in source and standalone installs
from shared.face_fit import capture

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("approved",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--parts",nargs="+",required=True)
    a=p.parse_args()
    capture(a.original,a.approved,a.parts,a.output)
