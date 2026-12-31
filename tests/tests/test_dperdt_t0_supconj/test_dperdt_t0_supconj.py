import numpy as np
import phoebe
from phoebe import u


def test_conjunction_at_t0_supconj_with_apsidal_motion():
    b = phoebe.default_binary()
    b.set_value('period', component='binary', value=3.0)
    b.set_value('ecc', 0.3)
    b.set_value('per0', component='binary', value=300)
    b.set_value('dperdt', component='binary', value=100*u.deg/u.yr)
    _, xs, ys, zs, vxs, vys, vzs = phoebe.dynamics.keplerian.dynamics_from_bundle(b, np.array([0.]), compute='phoebe01')
    # offset from conjunction in days (was 2.4e-3)
    assert abs(xs[0][0] / vxs[0][0]) < 1e-6
