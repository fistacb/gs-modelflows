"""Enforce package dependency direction and persisted data contracts."""
import ast
from pathlib import Path
import tempfile
import unittest
import numpy as np
from contracts.schema import Broken,keep
from contracts.stages import Inferred,Placed

ROOT = Path(__file__).resolve().parents[1]
STAGES = {"measure","infer","place","build"}


class Architecture(unittest.TestCase):
    def test_dependencies(self):
        libraries = {"common","contracts","geometry"}
        internal = STAGES | libraries | {"make","review","tests","checks","checks_shape"}
        for package in STAGES | libraries:
            allowed = {package,"common","contracts"}
            if package in {"place","build","geometry"}:
                allowed.add("geometry")
            for file in (ROOT/package).rglob("*.py"):
                tree = ast.parse(file.read_text(encoding="utf8"))
                for node in ast.walk(tree):
                    if isinstance(node,ast.Import):
                        imports = [alias.name for alias in node.names]
                    elif isinstance(node,ast.ImportFrom):
                        self.assertLessEqual(node.level,1,str(file))
                        imports = [] if node.level else [node.module]
                    else:
                        continue
                    for name in imports:
                        dep = name.split(".")[0]
                        if dep in internal:
                            self.assertIn(dep,allowed,f"{file}:{node.lineno} imports {name}")

    def test_no_image_decisions_after_inference(self):
        for stage in ("place","build"):
            for file in (ROOT/stage).rglob("*.py"):
                tree = ast.parse(file.read_text(encoding="utf8"))
                for node in ast.walk(tree):
                    if isinstance(node,ast.Constant) and isinstance(node.value,str):
                        self.assertFalse(set(node.value.split("/")) &
                            {"regions.npz","pieces.npz","views.npz","sheet.png","owners.png"},str(file))
                    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                        self.assertNotIn(node.func.attr,{"covering","read_parts","read_relations","border"},str(file))

    def test_inference_does_not_accept_placed_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            plan = Inferred(["hair"],{},{"hair":[False,True]},{},{},{},{})
            plan.save(path)
            self.assertEqual(Inferred.load(path).order,plan.order)
            keep(path/"construction.npz",dict(version=1,**vars(plan),geometry={}))
            with self.assertRaises(Broken):
                Inferred.load(path)

    def test_sampling_is_separate_from_geometry(self):
        part = dict(value={"kind":"surface"},color={},drawn="figure",move=[0,0,0])
        Placed.validate({"hair":{}},{"hair":part},{"hair":1.})
        for spacing in ({},{"hair":np.nan},{"hair":0}):
            with self.assertRaises(Broken):
                Placed.validate({"hair":{}},{"hair":part},spacing)
        with self.assertRaises(Broken):
            Placed.validate({"hair":{}},{"hair":dict(part,size=1.)},{"hair":1.})
