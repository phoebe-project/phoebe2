import numpy as np
from phoebe.utils import phase_mask_inds


def test_any_number_of_ranges():
    phases = np.linspace(-0.5, 0.5, 21)
    ranges = [(-0.12, 0.12), (-0.32, -0.28), (0.28, 0.32), (0.44, 0.46)]
    for n in range(1, 5):
        expected = np.any([(phases >= lo) & (phases <= hi) for lo, hi in ranges[:n]], axis=0)
        assert np.all(phase_mask_inds(phases, ranges[:n]) == expected)
