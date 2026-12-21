import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from quality_cycles import reserve


class BudgetTest(unittest.TestCase):
    def test_shared_cap(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"counter.sqlite"
            self.assertEqual(reserve(path,"first","shape"),1)
            with self.assertRaises(RuntimeError):
                reserve(path,"first","shape")
            for i in range(2,4):
                self.assertEqual(reserve(path,"first",str(i)),i)
            with self.assertRaises(RuntimeError):
                reserve(path,"first","another-stage")
            self.assertEqual(reserve(path,"second","shape"),1)
            with self.assertRaises(RuntimeError):
                reserve(path,"first","later")
