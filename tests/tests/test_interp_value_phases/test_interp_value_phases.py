import numpy as np
import phoebe
from phoebe import u


def test_phase_interpolation_is_periodic_and_units():
    b = phoebe.default_binary()
    b.add_dataset('lc', compute_phases=np.linspace(0, 1, 11), passband='Johnson:V')
    b.run_compute(irrad_method='none', distortion_method='sphere', ntriangles=200)
    fluxes = b.get_parameter('fluxes', context='model')
    values = b.get_value('fluxes', context='model')
    # -0.45 is halfway between the phases 0.5 and 0.6 (=-0.4)
    assert np.isclose(fluxes.interp_value(phases=-0.45), (values[5] + values[6]) / 2)

    assert fluxes.interp_quantity(times=0.3).unit == u.W/u.m**2
    assert fluxes.interp_quantity(phases=0.3).unit == u.W/u.m**2
    assert np.isclose(fluxes.interp_value(times=0.3, unit='mW/m2'), 1000*fluxes.interp_value(times=0.3))
