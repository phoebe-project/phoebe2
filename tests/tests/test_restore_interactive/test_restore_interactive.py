import numpy as np
import pytest
import phoebe


def test_constraints_after_failed_solver_run():
    b = phoebe.default_binary()
    b.add_dataset('rv', times=[0, 0.25, 0.5], rvs={'primary': [0, 1, 2], 'secondary': [0, 1, 2]})
    b.add_solver('optimizer.differential_corrections', solver='dc', fit_parameters=['vgamma@system'])
    before = phoebe.conf.interactive_constraints, phoebe.conf.interactive_checks
    try:
        with pytest.raises(ValueError, match='sigmas'):
            b.run_solver('dc')
        assert (phoebe.conf.interactive_constraints, phoebe.conf.interactive_checks) == before
    finally:
        phoebe.interactive_constraints_on()
    b.set_value('period', component='binary', value=3)
    assert b.get_value('period', component='primary', context='component') == 3


def test_constraints_after_interrupted_compute(monkeypatch):
    b = phoebe.default_binary()
    b.add_dataset('lc', times=[0])

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(phoebe.backend.backends.PhoebeBackend, 'run', interrupt)
    before = phoebe.conf.interactive_constraints
    try:
        with pytest.raises(KeyboardInterrupt):
            b.run_compute()
        assert phoebe.conf.interactive_constraints == before
    finally:
        phoebe.interactive_constraints_on()
