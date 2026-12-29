import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.character_shapes import generate
from shared.geometry import Profile
from shared.repeat import mark, on_bands, pairs
from shared.strands import strands


def solid(rows, **k):
    sections = lambda r: [[y,(a+b)/2,(b-a)/2,f,c] for y,a,b,c,f in r]
    return Profile(dict(id="x",sections=sections(rows),**k)),sections


ROWS = [[0,-20,20,-20,20],[40,-30,30,-30,30],[80,-40,40,-40,40]]


def build(item, hosts):
    return strands(item,1.,np.random.default_rng(0),hosts)[0]


class Repeat(unittest.TestCase):
    def test_a_part_sits_on_the_outside_of_a_band(self):
        host,_ = solid(ROWS)
        band = dict(id="band",kind="strand",width=8,thickness=6,locks=[dict(around=dict(host="x",y=40))])
        buckle = dict(id="buckle",kind="strand",host="band",width=2,thickness=1,locks=[dict(frame=dict(center=[0,40],radii=[5,3]))])
        plain = dict(buckle,id="plain",host="x")
        belt,on,same = on_bands([band,buckle,plain])
        self.assertEqual((belt,same),(band,plain))
        outside = build(belt,{"x":host})[:,2].max()
        self.assertAlmostEqual(build(on,{"x":host})[:,2].mean(),outside,delta=.5)
        self.assertLess(build(same,{"x":host})[:,2].max(),outside-1)
        pin = dict(id="pin",kind="decal",host="band",center=[0,40],radii=[2,2])
        self.assertAlmostEqual(on_bands([band,pin])[1]["lift"],3.8)

    def test_marks_lie_on_the_surface_in_one_part(self):
        host,_ = solid(ROWS)
        for kind in ("ring","frame","dot"):
            for side,at in (("front",(4,40)),("right",(-3,45))):
                q = build(dict(id="m",host="x",side=side,width=2,thickness=1,locks=[
                    {kind:dict(center=list(at),radii=[6,4])},{kind:dict(center=[at[0],at[1]+20],radii=[6,4])}]),{"x":host})
                across,out = (q[:,0],q[:,2]) if side=="front" else (q[:,2],q[:,0])
                self.assertLess(abs(out-host.reach(side,across,q[:,1])).max(),2.5,(kind,side))
                if kind!="dot":
                    self.assertGreater((out-host.reach(side,across,q[:,1])).min(),-.5,(kind,side))
                first = q[:,1]<at[1]+10
                self.assertAlmostEqual(np.ptp(across[first]),14 if kind!="dot" else 12,delta=1.5)
                self.assertAlmostEqual((across[first].max()+across[first].min())/2,at[0],delta=.6)
        hollow = build(dict(id="m",width=1,ring=dict(center=[0,0,9],radii=[6,6])),{})
        self.assertGreater(np.hypot(hollow[:,0],hollow[:,1]).min(),5)
        self.assertLess(abs(hollow[:,2]-9).max(),1)
        for bad in (dict(ring=dict(center=[0,0],radii=[1,1])),dict(dot=dict(center=[0,0,0],radii=[0,1])),
                    dict(ring=dict(center=[0,0,0],radii=[1,1]),dot=dict(center=[0,0,0],radii=[1,1]))):
            with self.assertRaises(ValueError):
                mark(bad)

    def test_the_other_side_is_the_reflection(self):
        axis = 50
        first = [dict(id="leg_R",bone="shin_R",layer="b",color="808080",mirror=dict(id="leg_L",bone="shin_L"),
                      rows=[[0,10,30,-10,12],[40,14,38,-12,9],[80,12,30,-9,15]],creases=[dict(path=[[20,20],[26,40]],depth=2,width=3),dict(path=[[0,20],[4,50]],side="left",depth=2,width=3)]),
                 dict(id="trim_R",bone="shin_R",layer="b",color="808080",kind="strand",width=2,mirror=dict(id="trim_L",bone="shin_L"),
                      locks=[dict(host="leg_R",ring=dict(center=[22,40],radii=[4,6])),dict(host="leg_R",side="left",dot=dict(center=[1,50],radii=[3,3])),
                             dict(around=dict(host="leg_R",y=20,angles=[-30,80])),dict(path=[[10,10,5],[0,30,9],[6,50,2]],face=[-1,0,.4])]),
                 dict(id="ring_R",bone="shin_R",layer="b",color="808080",kind="torus",center=[5,40,3],R=8,r=1,theta=30,mirror=dict(id="ring_L"))]
        parts = pairs(first,axis)
        self.assertEqual([p["id"] for p in parts],["leg_R","leg_L","trim_R","trim_L","ring_R","ring_L"])
        self.assertEqual([p["bone"] for p in parts[:2]],["shin_R","shin_L"])
        self.assertFalse(any("mirror" in p for p in parts))
        self.assertEqual({k["host"] for k in parts[3]["locks"] if "host" in k},{"leg_L"})
        sections = lambda r: [[y,(a+b)/2,(b-a)/2,f,c] for y,a,b,c,f in r]
        hosts = {p["id"]:Profile(dict(p,sections=sections(p["rows"]))) for p in parts if "rows" in p}
        from scipy.spatial import cKDTree
        for a,b in zip(parts[::2],parts[1::2]):
            qa,qb = [generate(p,p.get("rows",[]),1.,np.random.default_rng(0),hosts,sections)[0] for p in (a,b)]
            turned = np.asarray(qa)*[-1,1,1]+[2*axis,0,0]
            self.assertLess(cKDTree(turned).query(qb)[0].max(),1.6,a["id"])
            self.assertLess(cKDTree(qb).query(turned)[0].max(),1.6,a["id"])
        with self.assertRaisesRegex(ValueError,"cannot turn front"):
            pairs([dict(first[0],front="a.png")],axis)


if __name__=="__main__":
    unittest.main()
