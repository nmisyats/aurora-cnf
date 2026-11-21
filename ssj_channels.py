#!/usr/bin/env python3
"""
Energy channel constants of the DMSP SSJ5 instrument, from AFRL-RV-PS-TR-2014-0174,
"The DMSP Space Weather Sensors Data Archive Listing (1982-2013) and File Formats
Descriptions", Tables 22 to 28.

ENERGY_EV and DELTA_E_EV are the centre energies and the widths of the channels. The CDF
files carry CHANNEL_ENERGIES, which match ENERGY_EV exactly. They however do not carry the
channel widths.

ELECTRON_G and ION_G are the fixed geometric factors of the same report. They are not
used, and the dataset uses the per-day geometric factors of the CDF files instead.
"""

from __future__ import annotations

import numpy as np

# Slot 11 is a status word on SSJ5.
SSJ5_SLOTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "status", 12, 13, 14, 15, 16, 17, 18, 19, 20]
SSJ5_CHANNELS = [ch for ch in SSJ5_SLOTS if isinstance(ch, int)]

ENERGY_EV = {
    1: 30000.0,
    2: 20400.0,
    3: 13900.0,
    4: 9450.0,
    5: 6460.0,
    6: 4400.0,
    7: 3000.0,
    8: 2040.0,
    9: 1392.0,
    10: 949.0,
    11: 949.0,
    12: 646.0,
    13: 440.0,
    14: 300.0,
    15: 204.0,
    16: 139.0,
    17: 95.0,
    18: 65.0,
    19: 44.0,
    20: 30.0,
}

DELTA_E_EV = {
    1: 9600.0,
    2: 8050.0,
    3: 5475.0,
    4: 3720.0,
    5: 2525.0,
    6: 1730.0,
    7: 1180.0,
    8: 804.0,
    9: 545.5,
    10: 373.0,
    11: 373.0,
    12: 254.5,
    13: 173.0,
    14: 118.0,
    15: 80.5,
    16: 54.5,
    17: 37.0,
    18: 25.5,
    19: 17.5,
    20: 14.0,
}

# Fixed geometric factors of the report (not used).
ELECTRON_G = {
    "F16": [1.781, 1.477, 1.188, 0.935, 0.722, 0.551, 0.416, 0.306, 0.225, 0.166, np.nan, 0.123, 0.0876, 0.0613, 0.0429, 0.0289, 0.0182, 0.0113, 0.00621, 0.00307],
    "F17": [1.044, 0.808, 0.602, 0.458, 0.349, 0.262, 0.191, 0.142, 0.103, 0.0727, np.nan, 0.0541, 0.0394, 0.0276, 0.0188, 0.0134, 0.00901, 0.00645, 0.00445, 0.00294],
    "F18": [0.725, 0.534, 0.412, 0.315, 0.266, 0.199, 0.147, 0.107, 0.0803, 0.0562, np.nan, 0.041, 0.0296, 0.0203, 0.014, 0.0104, 0.00708, 0.00562, 0.00386, 0.00239],
}

ION_G = {
    "F16": [13.3, 8.51, 5.43, 3.43, 2.19, 1.4, 0.903, 0.575, 0.368, 0.244, np.nan, 0.162, 0.105, 0.0718, 0.0505, 0.0342, 0.023, 0.0157, 0.00745, 0.00394],
    "F17": [5.71, 3.81, 2.54, 1.7, 1.13, 0.715, 0.47, 0.306, 0.199, 0.122, np.nan, 0.0899, 0.0581, 0.0307, 0.017, 0.0101, 0.005, 0.00302, 0.00158, 0.000911],
    "F18": [10.6, 6.9, 4.51, 2.81, 1.82, 1.19, 0.774, 0.485, 0.296, 0.208, np.nan, 0.15, 0.105, 0.0725, 0.0448, 0.0324, 0.0215, 0.0113, 0.00448, 0.00182],
}


def ascending_energy_channels() -> list[int]:
    """Return the 19 measurement channels in order of increasing energy (30 eV to 30 keV)."""
    return sorted(SSJ5_CHANNELS, key=lambda ch: ENERGY_EV[ch])
