import numpy as np
import phoebe


def test_masks_do_not_leak_between_datasets():
    times = np.linspace(0, 1, 21)
    for mask1, mask2 in (([], [(-0.1, 0.1)]), ([(-0.1, 0.1)], [])):
        b = phoebe.default_binary()
        for dataset, mask in (('lc01', mask1), ('lc02', mask2)):
            b.add_dataset('lc', times=times, fluxes=np.full(21, 1.5), sigmas=np.full(21, 0.1), dataset=dataset, mask_phases=mask, passband='Johnson:V')
        b.run_compute(irrad_method='none', distortion_method='sphere', ntriangles=200)
        for func in (b.calculate_chi2, b.calculate_lnlikelihood):
            assert np.isclose(func(), func(dataset='lc01') + func(dataset='lc02'))
