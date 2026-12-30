import numpy as np
import phoebe
from phoebe import u


def test_distribution_in_other_units():
    b = phoebe.default_binary()
    b.add_distribution({'incl@binary': phoebe.uniform(1.40, 1.45, unit=u.rad), 'vgamma': phoebe.gaussian(10000, 100, unit=u.m/u.s)}, distribution='mydist')
    # this is how the samplers draw their initial positions (applied without units)
    dc, uniqueids, samples = b.sample_distribution_collection('mydist', sample_size=50, require_limits=True, return_dc_uniqueids_array=True)
    samples = {b.get_parameter(uniqueid=uniqueid).qualifier: values for uniqueid, values in zip(uniqueids, samples)}
    assert np.all((samples['incl'] >= np.degrees(1.40)) & (samples['incl'] <= np.degrees(1.45)))
    assert np.isclose(np.mean(samples['vgamma']), 10, atol=0.2)
