"""
Regression tests for safe parsing and validation of FITS CONTENT headers
in Passband.load() and install_passband() (#1195).
"""

import os
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

import phoebe
from phoebe import u
from phoebe.atmospheres import models, passbands


TEST_DIR = os.path.dirname(__file__)


def _write_minimal_passband(path, content, pbset="Lab", pbname="Custom"):
    hdr = fits.Header()
    for key, val in [
        ("PHOEBEVN", "2.5.5"),
        ("VERSION", 1.0),
        ("TIMESTMP", "Mon Dec 14 2026"),
        ("PBSET", pbset),
        ("PBNAME", pbname),
        ("EFFWL", 5.5e-7),
        ("CALIBRTD", False),
        ("WLOVSMPL", 1),
        ("REFERENC", "lab filter curve"),
        ("PTFORDER", 3),
        ("PTFEAREA", 1.0),
        ("PTFPAREA", 1.0),
        ("CONTENT", content),
    ]:
        hdr[key] = val

    wl = np.linspace(5e-7, 6e-7, 50)
    ptf = fits.table_to_hdu(Table({"wl": wl, "fl": np.ones(50)}, meta={"extname": "PTFTABLE"}))
    fits.HDUList([fits.PrimaryHDU(header=hdr), ptf]).writeto(path, overwrite=True)


def test_load_rejects_code_injection_poc(tmp_path):
    marker = tmp_path / "poc_executed.txt"
    payload = (
        '[(B:=[c for c in ().__class__.__base__.__subclasses__() '
        'if c.__name__=="catch_warnings"][0]()._module.__builtins__),'
        f'B["open"]("{marker}", "w").write("executed"), []][2]'
    )
    fits_path = tmp_path / "malicious_poc.fits"
    _write_minimal_passband(fits_path, payload)

    with pytest.raises(ValueError, match="invalid CONTENT header"):
        passbands.Passband.load(str(fits_path), load_content=False)
    assert not marker.exists()

    with pytest.raises(ValueError, match="invalid CONTENT header"):
        passbands.Passband.load(str(fits_path), load_content=True)
    assert not marker.exists()


@pytest.mark.parametrize(
    "payload",
    [
        "__import__('os').system('true')",
        "[x for x in ()]",
        "'blackbody:' + 'Inorm'",
        "().__class__.__base__",
        "import os",
        "[1,",
        "",
        "   ",
        "[" * 1000 + "]" * 1000,
    ],
)
def test_load_rejects_non_literal_and_malformed_content(tmp_path, payload):
    fits_path = tmp_path / "bad_expr.fits"
    _write_minimal_passband(fits_path, payload)

    with pytest.raises(ValueError, match="invalid CONTENT header"):
        passbands.Passband.load(str(fits_path), load_content=False)


@pytest.mark.parametrize(
    "payload",
    [
        "{'a': 1}",
        "('blackbody:Inorm',)",
        "{'blackbody:Inorm'}",
        "'blackbody:Inorm'",
        "None",
        "True",
        "42",
        "[1, 2]",
        "['blackbody:Inorm', 123]",
        "['blackbody:Inorm', None]",
        "[True]",
        "[[]]",
        123,
        True,
        3.14,
    ],
)
def test_load_rejects_non_list_of_strings_content(tmp_path, payload):
    fits_path = tmp_path / "wrong_type.fits"
    _write_minimal_passband(fits_path, payload)

    with pytest.raises(ValueError, match="invalid CONTENT header"):
        passbands.Passband.load(str(fits_path), load_content=False)


def test_install_passband_rejects_malicious_without_persisting(tmp_path, monkeypatch):
    local_dir = tmp_path / "local_passbands"
    local_dir.mkdir()
    monkeypatch.setattr(passbands, "_pbdir_local", str(local_dir) + os.sep)
    monkeypatch.setattr(passbands, "_pbtable", dict(passbands._pbtable))

    marker = tmp_path / "install_poc.txt"
    payload = (
        '[(B:=[c for c in ().__class__.__base__.__subclasses__() '
        'if c.__name__=="catch_warnings"][0]()._module.__builtins__),'
        f'B["open"]("{marker}", "w").write("executed"), []][2]'
    )
    malicious_path = tmp_path / "malicious_install.fits"
    _write_minimal_passband(malicious_path, payload, pbset="SecTest", pbname="Bad")

    with pytest.raises(RuntimeError, match="failed to load passband") as excinfo:
        phoebe.install_passband(str(malicious_path), local=True)

    assert isinstance(excinfo.value.__cause__, ValueError)
    assert not marker.exists()
    assert not (local_dir / "malicious_install.fits").exists()
    assert "SecTest:Bad" not in passbands._pbtable

    with pytest.raises(RuntimeError, match="failed to load passband") as init_exc:
        passbands._init_passband(str(malicious_path))

    assert isinstance(init_exc.value.__cause__, ValueError)
    assert not marker.exists()
    assert "SecTest:Bad" not in passbands._pbtable


def test_install_and_uninstall_valid_passband_from_path(tmp_path, monkeypatch):
    local_dir = tmp_path / "local_passbands"
    local_dir.mkdir()
    monkeypatch.setattr(passbands, "_pbdir_local", str(local_dir) + os.sep)
    monkeypatch.setattr(passbands, "_pbtable", dict(passbands._pbtable))
    monkeypatch.setitem(os.environ, "PHOEBE_ENABLE_ONLINE_PASSBANDS", "FALSE")

    valid_path = tmp_path / "valid_install.fits"
    _write_minimal_passband(valid_path, "[]", pbset="SecTest", pbname="Good")

    phoebe.install_passband(str(valid_path), local=True)
    installed_path = local_dir / "valid_install.fits"
    assert installed_path.exists()
    assert "SecTest:Good" in passbands._pbtable
    assert passbands._pbtable["SecTest:Good"]["fname"] == str(installed_path)
    assert passbands._pbtable["SecTest:Good"]["local"] is True
    assert passbands._pbtable["SecTest:Good"]["content"] == []

    phoebe.uninstall_passband("SecTest:Good", local=True)
    assert not installed_path.exists()


def test_valid_passband_content_roundtrip_continue_card_and_shipped(tmp_path):
    # Empty content list
    empty_path = tmp_path / "empty_content.fits"
    _write_minimal_passband(empty_path, "[]")
    pb_empty = passbands.Passband.load(str(empty_path), load_content=False)
    assert pb_empty.content == []

    # Long CONTENT header (>200 chars) exercising FITS CONTINUE cards
    long_content = [f"atm{i}:Inorm" for i in range(25)]
    long_path = tmp_path / "long_content.fits"
    _write_minimal_passband(long_path, str(long_content))
    pb_long = passbands.Passband.load(str(long_path), load_content=False)
    assert pb_long.content == long_content

    # Full Passband.save() -> Passband.load() round-trip with blackbody tables
    pb = passbands.Passband(
        ptf=os.path.join(TEST_DIR, "test.ptf"),
        pbset="SecTest",
        pbname="RoundTrip",
        wlunits=u.nm,
        calibrated=True,
        reference="safe content roundtrip test",
        version=1.0,
    )
    pb.compute_intensities(
        atm=models.BlackbodyModelAtmosphere(),
        include_mus=False,
        include_ld=False,
    )
    rt_path = tmp_path / "roundtrip.fits"
    pb.save(str(rt_path))
    loaded = passbands.Passband.load(str(rt_path), load_content=True)
    assert loaded.content == ["blackbody:Inorm"]

    # Shipped global passbands load cleanly with list[str] content
    for fname in ("bolometric.fits", "johnson_v.fits"):
        shipped_path = os.path.join(passbands._pbdir_global, fname)
        pb_shipped = passbands.Passband.load(shipped_path, load_content=False)
        assert isinstance(pb_shipped.content, list)
        assert len(pb_shipped.content) > 0
        assert all(isinstance(entry, str) for entry in pb_shipped.content)
