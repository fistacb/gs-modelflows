"""Versioned stage boundaries. Numeric arrays remain in NPZ without pickle."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from contracts.schema import read,keep,kept,stored,Broken


@dataclass(frozen=True)
class Measured:
    folder: Path
    figures: dict
    regions: dict
    pieces: dict

    @classmethod
    def load(cls,folder):
        if not (folder/"pieces.npz").is_file():
            raise Broken("Missing measured pieces")
        return cls(folder,*(read(folder/f"{key}.json") for key in ("figures","regions","pieces")))


@dataclass(frozen=True)
class Inferred:
    order: list
    hosts: dict
    coverage: dict
    edges: dict
    openings: dict
    sweeps: dict
    columns: dict

    def save(self,folder):
        keep(folder/"construction.npz",dict(version=1,**vars(self)))

    @classmethod
    def load(cls,folder):
        if not (folder/'construction.npz').is_file():
            raise Broken('Missing construction.npz. Run infer again.')
        data = kept(folder/"construction.npz")
        if data.pop("version",None)!=1 or set(data)!=set(cls.__annotations__):
            raise Broken("Unexpected construction data. Run infer again.")
        plan = cls(**data)
        if any(len(pair)!=2 or any(type(x) is not bool for x in pair)
               for pair in plan.coverage.values()):
            raise Broken("Invalid coverage flags")
        if len(set(plan.order))!=len(plan.order) or set(plan.order)-plan.coverage.keys():
            raise Broken("Missing coverage or duplicate parts")
        for view in plan.edges.values():
            for a in view.values():
                if a.ndim!=3 or a.shape[1:]!=(2,3):
                    raise Broken("Invalid edge constraints")
        return plan


@dataclass(frozen=True)
class PlacementInput:
    plan: Inferred
    measurements: dict
    description: dict
    joints: dict
    names: tuple
    tables: dict
    appearance: dict

    @classmethod
    def load(cls,folder):
        plan = Inferred.load(folder)
        with np.load(folder/"tables.npz") as z:
            tables = dict(z)
        colors = stored(folder/"figure.npz")
        return cls(plan,read(folder/"measurements.json"),read(folder/"described.json"),
                   read(folder/"joints.json"),tuple(q["id"] for q in read(folder/"parts.json")),
                   tables,{k:colors[k] for k in ("corner","tint","sure")})


@dataclass(frozen=True)
class Placed:
    assembly: dict
    geometry: dict
    spacing: dict
    appearance: dict

    @classmethod
    def load(cls,folder):
        assembly = read(folder/"placement.json")
        geometry = kept(folder/"values.npz")
        spacing = read(folder/"sampling.json")
        cls.validate(assembly["parts"],geometry,spacing)
        return cls(assembly,geometry,spacing,kept(folder/"ink.npz"))

    @staticmethod
    def validate(parts,geometry,spacing):
        if not geometry.keys()==parts.keys()==spacing.keys():
            raise Broken("Placement parts disagree")
        for name,part in geometry.items():
            if set(part)!={"value","color","drawn","move"} or "kind" not in part["value"]:
                raise Broken("Invalid placed geometry: "+name)
            if not np.isfinite(spacing[name]) or spacing[name]<=0:
                raise Broken("Invalid sampling interval: "+name)
