import numpy as np
import phoebe


def test_pblum_methods_agree_for_spherical_stars():
    b = phoebe.default_binary()
    b.set_value('period', component='binary', value=30)
    b.set_value('sma', component='binary', context='component', value=50)
    b.add_dataset('lc', times=[0.25], passband='Johnson:V', pblum_mode='absolute')
    pblums = [b.compute_pblums(pblum_method=method, pblum_abs=True)['pblum_abs@primary@lc01'].to('W').value for method in ('phoebe', 'stefan-boltzmann')]
    assert np.isclose(pblums[0], pblums[1], rtol=1e-3)
