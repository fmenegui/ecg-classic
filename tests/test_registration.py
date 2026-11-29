"""The beat registration across rows is off by default (Nov 29): it added a time shear on real pages
(LITFL 0002: I 24 ms late, III 32 ms early). `row_register=False` must read exactly as the measured
configuration (registration on with a threshold no shear reaches), and turning it on must still
change LITFL 0002."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "golden"))
import cases  # noqa: E402

from ecgdig import Config, digitize  # noqa: E402


def _read(**kw):
    r = digitize(cases.page(("litfl", "0002")), Config(**kw))
    return np.asarray(r["signals"], float)


def test_default_is_off():
    assert Config().row_register is False


def test_off_equals_measured_configuration_and_on_differs():
    off = _read()
    measured = _read(row_register=True, reg_min_shift_mm=99.0)
    on = _read(row_register=True)
    assert cases.digest(off) == cases.digest(measured)
    assert cases.digest(off) != cases.digest(on)
