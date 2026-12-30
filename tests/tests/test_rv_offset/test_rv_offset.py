import numpy as np
import phoebe


def test_rv_offset_only_applies_to_its_dataset():
    b = phoebe.default_binary()
    for dataset in ('rvA', 'rvB'):
        b.add_dataset('rv', times=[0., 0.25], dataset=dataset)
    b.set_value_all('rv_method', 'dynamical')
    b.run_compute(model='reference')
    b.add_feature('rv_offset', dataset='rvA', feature='offsetA')
    b.set_value('rv_offset', component='primary', feature='offsetA', context='feature', value=10)
    b.run_compute(model='offset')
    for dataset, expected in (('rvA', 10), ('rvB', 0)):
        diff = [b.get_value('rvs', component='primary', dataset=dataset, model=model, context='model') for model in ('offset', 'reference')]
        assert np.allclose(diff[0] - diff[1], expected)
