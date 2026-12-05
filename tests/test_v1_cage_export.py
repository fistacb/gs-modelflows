from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "gs-modeling" / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    from step7_build_v1_package import add_cage_bones, apply_skin_bin, map_bin_weights, unpack_spark_skin_bin
    from harmonic_dqs import pack_spark_skin_weights


class CageExportTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.bones = {
            "root": {"parent": None, "head": [0, 0, 0], "tail": [0, 0, 0.1]},
            "head": {"parent": "root", "head": [0, 0, 0.8], "tail": [0, 0, 1.0]},
            "thigh_L": {"parent": "root", "head": [0.1, 0, 0.5], "tail": [0.1, 0, 0.25]},
        }
        self.xyz = np.concatenate([
            rng.normal([0, 0, 0.9], 0.03, (100, 3)),      # head
            rng.normal([0.1, 0, 0.38], 0.02, (100, 3)),   # thigh
            rng.normal([0, 0.1, 0.7], 0.02, (50, 3)),     # tentacle (cage)
        ]).astype(np.float32)
        self.bnames = ["root", "head", "thigh_L"]
        W = np.zeros((250, 3), np.float32); W[:100, 1] = 1; W[100:200, 2] = 1; W[200:, 1] = 1
        self.W = W
        body_W = np.zeros((250, 4), np.float32); body_W[:, :3] = W; body_W[200:] = [0, 0, 0, 1]
        self.body_W = body_W
        self.doc = {"skin_bones": self.bnames, "cages": [{
            "name": "tent", "bone": "cage_tent", "bone_index": 3, "base_weights": {"head": 1.0},
            "pivot": [0, 0.1, 0.75], "samples": self.xyz[200:].tolist(), "max_deg": 60.0, "spring_rad": 0.35,
            "pen_scale": 0.01, "damping": 0.5, "collide": ["thigh"]}]}

    def test_cage_bone_weights_and_colliders(self):
        bones, names, W, cols, rep, Wb = add_cage_bones(self.doc, self.xyz, self.body_W, self.bones,
                                                        self.xyz, self.bnames, self.W)
        self.assertEqual(names[-1], "cage_tent")
        b = bones["cage_tent"]
        self.assertEqual(b["parent"], "head")
        self.assertEqual(b["head"], [0, 0.1, 0.75])
        self.assertEqual(b["cage"]["collide"], ["thigh"])
        self.assertEqual(b["limits_deg"]["x"], [-60.0, 60.0])
        np.testing.assert_allclose(W[200:, 3], 1.0)
        np.testing.assert_allclose(W[:200, 3], 0.0)
        np.testing.assert_allclose(W.sum(1), 1.0, atol=1e-6)
        self.assertEqual([c["bone"] for c in cols], ["thigh_L"])
        self.assertEqual(rep["cages"]["cage_tent"]["splats"], 50)
        # skin_weights.npz side: the cage column goes back onto its base bone
        self.assertEqual(Wb.shape, (250, 3))
        np.testing.assert_allclose(Wb[200:, 1], 1.0)

    def test_bin_weights_replace_harmonic(self):
        body_W = self.body_W.copy()
        body_W[100:200, :3] = [0, 0.3, 0.7]                      # refined thigh weights
        _, _, W, _, _, Wb = add_cage_bones(self.doc, self.xyz, body_W, self.bones, self.xyz, self.bnames, self.W)
        np.testing.assert_allclose(W[100:200, :3], [[0, 0.3, 0.7]] * 100, atol=1e-6)
        np.testing.assert_allclose(Wb[100:200], [[0, 0.3, 0.7]] * 100, atol=1e-6)

    def test_twist_folds_into_forearm(self):
        bw = np.array([[0.2, 0.5, 0.3]], np.float32)
        out = map_bin_weights(bw, ["hand_L", "forearm_twist_L", "forearm_L"], ["forearm_L", "hand_L"])
        np.testing.assert_allclose(out, [[0.8, 0.2]], atol=1e-6)
        with self.assertRaises(ValueError):
            map_bin_weights(bw, ["hand_L", "tail_0", "forearm_L"], ["forearm_L", "hand_L"])

    def test_skin_bin_without_cages(self):
        bw = np.zeros((250, 3), np.float32); bw[:, 2] = 1
        W, hit = apply_skin_bin(self.xyz[:200], bw[:200], self.bnames, self.xyz, self.bnames, self.W)
        self.assertEqual(int(hit.sum()), 200)
        np.testing.assert_allclose(W[:200, 2], 1.0)
        np.testing.assert_allclose(W[200:], self.W[200:])

    def test_unmatched_splats_keep_harmonic_weights(self):
        far = self.xyz + 0.5
        _, _, W, _, rep, _ = add_cage_bones(self.doc, far, self.body_W, self.bones, self.xyz, self.bnames, self.W)
        self.assertEqual(rep["matched_splats"], 0)
        np.testing.assert_allclose(W[:, 3], 0.0)

    def test_unpack_inverts_pack(self):
        path = Path(__file__).with_name("_tmp_skin.bin")
        try:
            pack_spark_skin_weights(self.body_W).tofile(path)
            np.testing.assert_allclose(unpack_spark_skin_bin(path, 4), self.body_W, atol=1e-6)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
