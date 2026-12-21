from pathlib import Path
import tempfile
import unittest
import numpy as np
from shared.face_fit import KEY,adjust,digest,prepare


class FaceFit(unittest.TestCase):
    def setUp(self):
        self.data = np.zeros((5,17),"<f4")
        self.data[3:,:3] = [[.02,-.20,.5],[.04,-.21,.49]]
        self.parts = dict(head=dict(start=0,stop=3,bone="head",
            rows=[[30,40,60,-10,10],[50,40,60,-10,10],[70,40,60,-10,10]]),
            iris=dict(start=3,stop=5,bone="head"))
        for p in self.parts.values():
            p["hash"] = digest(self.data[p["start"]:p["stop"]])

    def fit(self, cfg, folder=None):
        return prepare(dict(frame=[50,100,100],face_fit=dict(host="head",**cfg)),
                       folder,self.parts,self.data,{},lambda rows:np.array(
                       [[y,50,10,f,b] for y,l,r,b,f in rows]))

    def test_follow(self):
        xy = self.data[:,[0,2]].copy()
        meta,cache,report = self.fit(dict(lifts=dict(iris=.45)))
        self.assertGreater(report["iris"]["before"],9)
        self.assertAlmostEqual(report["iris"]["after"],.45,places=4)
        np.testing.assert_array_equal(xy,self.data[:,[0,2]])
        delta = np.zeros((2,3))
        delta[:,0] = .012
        adjusted = adjust(meta,cache,"gaze","iris",self.data[3:,:3],delta)
        self.assertTrue((adjusted[:,1]>0).all())
        with self.assertRaises(ValueError):
            self.fit(dict(lifts=dict(iris=2)))

    def test_archive_local_ids(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = dict(frame=[50,100,100],keys={"blink":{"iris":"blink"}},
                blocks={k:dict(original=p["hash"],bone="head",token=k) for k,p in self.parts.items()})
            self.fit(dict(lifts=dict(iris=.45)))
            approved = self.data.copy()
            self.setUp()
            delta = np.zeros(1,KEY)
            delta["id"] = 1
            delta["delta"][0,2] = .01
            np.savez(folder/"face.npz",manifest=json.dumps(manifest),head=approved[:3],
                     iris=approved[3:],blink=delta)
            meta,cache,_ = self.fit(dict(archive="face.npz"),folder)
            np.testing.assert_array_equal(approved,self.data)
            result = adjust(meta,cache,"blink","iris",self.data[3:,:3],None)
            self.assertEqual(result[0,2],0)
            self.assertAlmostEqual(result[1,2],.01)
            with self.assertRaisesRegex(ValueError,"Stale face"):
                self.fit(dict(archive="face.npz"),folder)
