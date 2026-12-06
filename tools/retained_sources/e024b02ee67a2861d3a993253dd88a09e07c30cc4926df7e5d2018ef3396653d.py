import unittest
from outputs.diagnostics.tight_paired_dagger_20261122_01.paired_uncertainty_supplement12 import paired_bounds


class Intervals(unittest.TestCase):
    def test_all_ties_retains_nonzero_uncertainty(self):
        lower,upper=paired_bounds(0,0,64)
        exact=100*(1-.0125**(1/64))
        self.assertAlmostEqual(upper,exact)
        self.assertAlmostEqual(lower,-exact)
        self.assertGreater(upper,5)

    def test_swapping_policies_reverses_bounds(self):
        a=paired_bounds(7,2,64);b=paired_bounds(2,7,64)
        self.assertAlmostEqual(a[0],-b[1]);self.assertAlmostEqual(a[1],-b[0])
        self.assertLess(a[0],100*5/64);self.assertGreater(a[1],100*5/64)

    def test_no_tied_family_may_be_counted_twice_as_discordant(self):
        for args in [(40,30,64),(-1,0,64),(1,0,0),(True,0,64)]:
            with self.assertRaises(ValueError):paired_bounds(*args)


if __name__=='__main__':unittest.main()
