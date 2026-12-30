"""
Regression tests for custom constraints with addition, subtraction,
multiplication, division, dimensional constants, and reversed operands (#1129).
"""

import numpy as np
import phoebe
from phoebe import u
import pytest


def test_custom_constraint_issue_1129_add_sub_mul_div():
    # Addition (issue #1129 reproducer)
    b = phoebe.default_binary()
    lhs = b.get_parameter(qualifier='teff', component='secondary')
    rhs = -1.0 * b.get_parameter(qualifier='teff', component='primary') + 12000 * u.K
    c = b.add_constraint(lhs, rhs).get_parameter()

    assert c.in_solar_units is False
    assert np.isclose(b.get_value('teff@secondary', context='component'), 6000.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 4000.0)
    assert np.isclose(b.get_value('teffratio', context='component'), 0.5)

    # Subtraction (issue #1129 reproducer)
    b = phoebe.default_binary()
    lhs = b.get_parameter(qualifier='teff', component='secondary')
    rhs = b.get_parameter(qualifier='teff', component='primary') - 1000 * u.K
    c = b.add_constraint(lhs, rhs).get_parameter()

    assert c.in_solar_units is False
    assert np.isclose(b.get_value('teff@secondary', context='component'), 5000.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 7000.0)
    assert np.isclose(b.get_value('teffratio', context='component'), 7000.0 / 8000.0)

    # Multiplication (issue #1129 reproducer)
    b = phoebe.default_binary()
    lhs = b.get_parameter(qualifier='teff', component='secondary')
    rhs = 0.5 * b.get_parameter(qualifier='teff', component='primary')
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 3000.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 4000.0)

    # Division (issue #1129 reproducer)
    b = phoebe.default_binary()
    lhs = b.get_parameter(qualifier='teff', component='secondary')
    rhs = b.get_parameter(qualifier='teff', component='primary') / 2.0
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 3000.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 4000.0)


def test_custom_constraint_reversed_operands_and_quantities():
    # Quantity - FloatParameter
    b = phoebe.default_binary()
    lhs = b.get_parameter('teff@secondary')
    rhs = 12000 * u.K - b.get_parameter('teff@primary')
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 6000.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 4000.0)

    # Quantity + FloatParameter
    b = phoebe.default_binary()
    lhs = b.get_parameter('teff@secondary')
    rhs = 1000 * u.K + b.get_parameter('teff@primary')
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 7000.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 9000.0)

    # scalar - ConstraintParameter (exercises ConstraintParameter.__rsub__)
    b = phoebe.default_binary()
    lhs = b.get_parameter('teff@secondary')
    rhs = 12000 - 0.5 * b.get_parameter('teff@primary')
    assert np.isclose(rhs.result.to_value(u.K), 9000.0)
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 9000.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 8000.0)

    # Quantity - ConstraintParameter
    b = phoebe.default_binary()
    lhs = b.get_parameter('teff@secondary')
    rhs = 12000 * u.K - 0.5 * b.get_parameter('teff@primary')
    assert np.isclose(rhs.result.to_value(u.K), 9000.0)
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 9000.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 8000.0)

    # NumPy scalar operands
    b = phoebe.default_binary()
    lhs = b.get_parameter('teff@secondary')
    rhs = np.float64(0.5) * b.get_parameter('teff@primary') + np.int64(1000)
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 4000.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 5000.0)


def test_custom_constraint_plain_scalars_and_unit_conversions():
    # Plain float on a solar-unit default_unit parameter (requiv in solRad)
    b = phoebe.default_binary()
    lhs = b.get_parameter('requiv@secondary')
    rhs = b.get_parameter('requiv@primary') + 0.5
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('requiv@secondary', context='component'), 1.5)
    b.set_value('requiv@primary', 1.2)
    assert np.isclose(b.get_value('requiv@secondary', context='component'), 1.7)

    # Cross-unit constants (kK, solTeff, meters)
    b = phoebe.default_binary()
    lhs = b.get_parameter('teff@secondary')
    rhs = b.get_parameter('teff@primary') + 1.0 * u.kK
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 7000.0)

    b = phoebe.default_binary()
    lhs = b.get_parameter('teff@secondary')
    rhs = b.get_parameter('teff@primary') + 1.0 * u.solTeff
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 6000.0 + (1.0 * u.solTeff).to_value(u.K))

    b = phoebe.default_binary()
    lhs = b.get_parameter('requiv@secondary')
    rhs = b.get_parameter('requiv@primary') + (0.25 * u.solRad).to(u.m)
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('requiv@secondary', context='component'), 1.25)

    # Nested compound expression with division and subtraction
    b = phoebe.default_binary()
    lhs = b.get_parameter('teff@secondary')
    rhs = (b.get_parameter('teff@primary') + 2000 * u.K) / 2.0 - 500 * u.K
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 3500.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 4500.0)


def test_custom_constraint_non_solar_unit_and_direct_parameter():
    # Flux unit (W / m2) has no solar-unit mapping in phoebe.u._physical_types_to_solar
    b = phoebe.default_binary()
    b.add_dataset('lc', dataset='lc01', times=[0.0])
    b.add_dataset('lc', dataset='lc02', times=[0.0])
    b.set_value('l3@lc01', 1.5)
    lhs = b.get_parameter('l3@lc02')
    rhs = b.get_parameter('l3@lc01') + 0.5 * u.W / u.m**2
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('l3@lc02', context='dataset'), 2.0)
    b.set_value('l3@lc01', 3.0)
    assert np.isclose(b.get_value('l3@lc02', context='dataset'), 3.5)

    # Direct FloatParameter rhs (teff@secondary = teff@primary)
    b = phoebe.default_binary()
    b.add_constraint(b.get_parameter('teff@secondary'), b.get_parameter('teff@primary'))
    b.set_value('teff@primary', 7500.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 7500.0)

    # String rhs passed explicitly to 'custom'
    b = phoebe.default_binary()
    b.add_constraint('custom', b.get_parameter('teff@secondary'), '{teff@primary@component} - 1000')
    assert np.isclose(b.get_value('teff@secondary', context='component'), 5000.0)
    b.set_value('teff@primary', 8000.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 7000.0)


def test_custom_constraint_save_open_and_delayed_mode(tmp_path):
    b = phoebe.default_binary()
    lhs = b.get_parameter('teff@secondary')
    rhs = -1.0 * b.get_parameter('teff@primary') + 12000 * u.K
    b.add_constraint(lhs, rhs)
    b.set_value('teff@primary', 7200.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 4800.0)

    bundle_path = tmp_path / 'custom_constraint.bundle'
    b.save(str(bundle_path))
    b2 = phoebe.open(str(bundle_path))
    assert b2.get_constraint('teff@secondary').in_solar_units is False
    assert np.isclose(b2.get_value('teff@secondary', context='component'), 4800.0)
    b2.set_value('teff@primary', 8500.0)
    assert np.isclose(b2.get_value('teff@secondary', context='component'), 3500.0)

    # Delayed constraints mode
    try:
        phoebe.interactive_constraints_off()
        b3 = phoebe.default_binary()
        b3.add_constraint(
            b3.get_parameter('teff@secondary'),
            b3.get_parameter('teff@primary') - 1000 * u.K,
        )
        b3.set_value('teff@primary', 8000.0)
        b3.run_delayed_constraints()
        assert np.isclose(b3.get_value('teff@secondary', context='component'), 7000.0)
    finally:
        phoebe.interactive_constraints_on()


def test_custom_constraint_solar_unit_propagation_and_mismatch_guard():
    b = phoebe.default_binary()
    # Existing built-in constraint uses solar units (mass@primary contains G in solar units)
    mass_c = b.get_constraint('mass@primary')
    assert mass_c.in_solar_units is True
    expected_mass = mass_c.result.to_value(u.solMass)

    derived = mass_c + 0.5 * u.solMass
    assert derived.in_solar_units is True
    assert np.isclose(derived.result.to_value(u.solMass), expected_mass + 0.5)

    # Combining a solar-unit ConstraintParameter with an SI ConstraintParameter must error
    si_expr = b.get_parameter('mass@secondary', context='component') + 0.5 * u.solMass
    assert si_expr.in_solar_units is False
    with pytest.raises(ValueError, match="different unit systems"):
        _ = mass_c + si_expr
    with pytest.raises(ValueError, match="different unit systems"):
        _ = si_expr + mass_c

    # FloatParameter + solar-unit ConstraintParameter propagates in_solar_units=True
    sum_mass = b.get_parameter('mass@secondary', context='component') + mass_c
    assert sum_mass.in_solar_units is True
    expected_sec = b.get_value('mass@secondary', context='component')
    assert np.isclose(sum_mass.result.to_value(u.solMass), expected_sec + expected_mass)

    # Attaching a derived solar-unit custom constraint preserves in_solar_units=True
    b.remove_constraint('mass@secondary')
    attached = b.add_constraint(
        b.get_parameter('mass@secondary', context='component'),
        derived,
    ).get_parameter()
    assert attached.in_solar_units is True
    assert np.isclose(b.get_value('mass@secondary', context='component'), expected_mass + 0.5)


def test_custom_constraint_with_math_function_and_addition():
    from phoebe.parameters import constraint as cmath

    b = phoebe.default_binary()
    b.set_value('incl@binary', 30.0)
    lhs = b.get_parameter('teff@secondary')
    rhs = b.get_parameter('teff@primary') + 1000 * u.K * cmath.sin(b.get_parameter('incl@binary'))
    b.add_constraint(lhs, rhs)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 6500.0)
    b.set_value('incl@binary', 90.0)
    assert np.isclose(b.get_value('teff@secondary', context='component'), 7000.0)
