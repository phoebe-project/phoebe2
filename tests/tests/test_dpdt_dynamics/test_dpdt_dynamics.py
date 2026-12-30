import numpy as np
import phoebe
from phoebe import u


def _dynamics(b, times):
    return phoebe.dynamics.keplerian.dynamics_from_bundle(b, np.atleast_1d(times), compute='phoebe01')


def test_dpdt_conjunctions_follow_ephemeris():
    b = phoebe.default_binary()
    b.set_value('dpdt', component='binary', value=1e-7*u.d/u.d)
    for cycle in (0, 100, 1000):
        t = b.to_time(cycle)
        _, xs, ys, zs, vxs, vys, vzs = _dynamics(b, t)
        # offset from conjunction in days
        assert abs(xs[0][0] / vxs[0][0]) < 1e-5


def test_dpdt_keplers_third_law():
    b = phoebe.default_binary()
    b.set_value('dpdt', component='binary', value=1e-4*u.d/u.d)
    _, xs, ys, zs, vxs, vys, vzs = _dynamics(b, 1000.)
    sep = np.sqrt((xs[0]-xs[1])**2 + (ys[0]-ys[1])**2 + (zs[0]-zs[1])**2)[0]
    assert np.isclose(sep, b.get_value('sma', component='binary', context='component') * 1.1**(2./3))
