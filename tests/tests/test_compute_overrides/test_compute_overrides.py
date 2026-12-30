import numpy as np
import phoebe


def test_overrides_through_run_compute():
    b = phoebe.default_binary()
    b.set_value('q', 0.3)
    b.set_value('period', component='binary', value=8)
    b.set_value('sma', component='binary', context='component', value=20)
    b.add_dataset('rv', times=[0.1, 4], passband='Johnson:V')
    for qualifier, values in (('ltte', (True, False)), ('rv_method', ('flux-weighted', 'dynamical'))):
        rvs = {}
        for value in values:
            b.set_value_all(qualifier, value)
            b.run_compute(irrad_method='none', ntriangles=300)
            rvs[value] = b.get_value('rvs', component='secondary', context='model')
        assert not np.allclose(rvs[values[0]], rvs[values[1]])
        # the parameter is now at values[1]
        b.run_compute(irrad_method='none', ntriangles=300, **{qualifier: values[0]})
        assert np.allclose(b.get_value('rvs', component='secondary', context='model'), rvs[values[0]])
