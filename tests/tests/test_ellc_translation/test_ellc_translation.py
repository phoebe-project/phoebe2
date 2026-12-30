import numpy as np
import phoebe
from phoebe import u


import pytest
pytest.importorskip('ellc')


def _bundle(times, ld_func='linear', ld_coeffs=[0.5]):
    b = phoebe.default_binary()
    b.set_value('period', component='binary', value=3.3)
    b.set_value('sma', component='binary', context='component', value=12)
    b.set_value('incl', component='binary', value=88)
    b.set_value('requiv', component='secondary', context='component', value=0.6)
    b.add_dataset('lc', times=times, passband='Johnson:V')
    b.add_compute('ellc', compute='ellc01')
    b.set_value_all('ld_mode', 'manual')
    b.set_value_all('ld_func', ld_func)
    b.set_value_all('ld_coeffs', ld_coeffs)
    b.set_value_all('distortion_method', 'sphere')
    for compute in ('phoebe01', 'ellc01'):
        b.set_value('irrad_method', compute=compute, value='none')
    return b


def _fluxes(b, compute):
    b.run_compute(compute=compute, model=compute+'_model', overwrite=True)
    fluxes = b.get_value('fluxes', model=compute+'_model', context='model')
    return fluxes / fluxes.max()


def test_exptime_units():
    b = _bundle(np.linspace(-0.12, 0.12, 13))
    b.set_value('exptime', 0.05*u.d)
    b.set_value('fti_method', compute='ellc01', value='oversample')
    b.set_value('fti_oversample', compute='ellc01', value=51)
    expected = _fluxes(b, 'ellc01')
    b.set_value('fti_method', compute='ellc01', value='ellc')
    assert np.allclose(_fluxes(b, 'ellc01'), expected, rtol=0, atol=2e-3)


def test_power_law_limb_darkening():
    b = _bundle(np.linspace(-0.12, 0.12, 13), 'power', [0.5, -0.2, 0.6, -0.25])
    assert np.allclose(_fluxes(b, 'ellc01'), _fluxes(b, 'phoebe01'), rtol=0, atol=2e-3)


def test_spot_colatitude():
    for colat in (10, 90):
        b = _bundle(np.linspace(0.3, 1.4, 12))
        b.add_spot(component='primary', colat=colat, long=20, radius=20, relteff=0.8)
        assert np.isclose(np.ptp(_fluxes(b, 'ellc01')), np.ptp(_fluxes(b, 'phoebe01')), rtol=0, atol=0.02)


def test_yaw_direction():
    b = _bundle([0])
    b.remove_dataset('lc01')
    b.add_dataset('rv', times=np.linspace(-0.1, 0.1, 11), passband='Johnson:V')
    b.set_value_all('ld_mode', 'manual')
    b.set_value_all('ld_func', 'linear')
    b.set_value_all('ld_coeffs', [0.5])
    b.set_value_all('rv_method', compute='ellc01', value='flux-weighted')
    b.set_value('yaw', component='primary', context='component', value=40)
    rvs = []
    for compute in ('phoebe01', 'ellc01'):
        b.run_compute(compute=compute, model=compute+'_model')
        rvs.append(b.get_value('rvs', component='primary', model=compute+'_model', context='model'))
    assert np.allclose(rvs[0], rvs[1], rtol=0, atol=0.2)


def test_love_number():
    b = _bundle(np.linspace(-0.12, 0.12, 3))
    b.set_value_all('distortion_method', compute='ellc01', value='love')
    assert np.all(np.isfinite(_fluxes(b, 'ellc01')))
