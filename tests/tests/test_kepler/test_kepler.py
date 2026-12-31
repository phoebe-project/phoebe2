import numpy as np
import phoebe
from phoebe.dynamics.keplerian import _true_anomaly


def test_kepler_solver_many_cycles():
    for ecc in (0.1, 0.5, 0.9):
        for ncycles in (0, 100, 10000):
            M = np.linspace(-3, 3, 501)
            E, theta = _true_anomaly(M + 2*np.pi*ncycles, ecc)
            assert np.allclose(E - ecc*np.sin(E), M, rtol=0, atol=1e-9)
