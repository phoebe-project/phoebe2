import numpy as np
import phoebe
import pytest
import shutil


@pytest.mark.skipif(shutil.which('jktebop') is None, reason='jktebop is not installed')
def test_flux_level_and_light_ratio():
    # times are within the primary eclipse and the (total) secondary eclipse only
    times = np.concatenate([np.linspace(-0.02, 0.02, 9), 1.65 + np.linspace(-0.02, 0.02, 9)])
    b = phoebe.default_binary()
    b.set_value('period', component='binary', value=3.3)
    b.set_value('sma', component='binary', context='component', value=12)
    b.set_value('requiv', component='secondary', context='component', value=0.6)
    b.set_value('teff', component='secondary', context='component', value=5000)
    b.add_dataset('lc', times=times, passband='Johnson:V')
    b.add_compute('jktebop', compute='jktebop01', pblum_method='phoebe', distortion_method='sphere', irrad_method='none')
    b.set_value_all('ld_mode', 'manual')
    b.set_value_all('ld_func', 'linear')
    b.set_value('ld_coeffs', component='primary', value=[0.3])
    b.set_value('ld_coeffs', component='secondary', value=[0.8])
    b.run_compute(compute='phoebe01', model='phoebe_model', irrad_method='none', distortion_method='sphere')
    b.run_compute(compute='jktebop01', model='jktebop_model')
    fluxes = [b.get_value('fluxes', model=model, context='model') for model in ('phoebe_model', 'jktebop_model')]
    assert np.allclose(fluxes[0], fluxes[1], rtol=3e-3, atol=0)
