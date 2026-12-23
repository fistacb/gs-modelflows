import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared import gaussian_preview as g


class Speed(unittest.TestCase):
    @unittest.skipIf(g.njit is None,"numba is not installed")
    def test_fast_and_slow_draw_the_same_picture(self):
        rng = np.random.default_rng(3)
        n,w,h = 4000,120,90
        u,v,sigma = rng.uniform(-5,w+5,n),rng.uniform(-5,h+5,n),rng.uniform(.6,4,n)
        color,opacity = rng.uniform(0,255,(n,3)),rng.uniform(.1,.98,n)
        result = []
        for draw in (g._composite,g._numpy):
            acc,trans = np.zeros((h,w,3),np.float32),np.ones((h,w),np.float32)
            draw(acc,trans,np.arange(n),u,v,sigma,color,opacity)
            result.append((acc,trans))
        np.testing.assert_allclose(result[0][0],result[1][0],atol=.05)
        np.testing.assert_allclose(result[0][1],result[1][1],atol=1e-4)

    def test_slow_fallback_says_so(self):
        for missing,count,expected in ((None,10**6,True),(None,100,False),(len,10**6,False)):
            out = io.StringIO()
            with mock.patch.object(g,"njit",missing),contextlib.redirect_stderr(out):
                g.slow_notice(count)
            self.assertEqual("numba" in out.getvalue(),expected)


if __name__ == "__main__":
    unittest.main()
