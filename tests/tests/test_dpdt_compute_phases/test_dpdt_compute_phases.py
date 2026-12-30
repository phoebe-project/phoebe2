import numpy as np
import phoebe
from phoebe import u


def test_compute_phases_constraint_agrees_with_to_time():
    b = phoebe.default_binary()
    b.set_value('period', component='binary', value=2.0)
    b.set_value('dpdt', component='binary', value=1e-6*u.d/u.d)
    phases = np.array([-0.25, 0., 0.25, 10.])
    b.add_dataset('lc', compute_phases=phases)
    times = b.get_value('compute_times', context='dataset')
    assert np.allclose(times, b.to_time(phases), rtol=0, atol=1e-6)

    b = phoebe.default_binary()
    b.set_value('period', component='binary', value=2.0)
    b.set_value('dpdt', component='binary', value=1e-6*u.d/u.d)
    b.add_dataset('lc', compute_times=[0., 0.5, 40.6])
    assert np.allclose(b.get_value('compute_phases', context='dataset'), b.to_phase([0., 0.5, 40.6]), rtol=0, atol=1e-6)
