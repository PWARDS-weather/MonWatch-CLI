# =============================================================================
# rem_ingest — MonWatch-CLI remote sensing ingest package
#
# (C) 2025-2026 PWARDS-weather
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Licensed under the GNU General Public License v3.0 or later only.
# See LICENSE.txt. Official downloads are this GitHub repository and other
# files PWARDS-weather itself publishes:
# https://github.com/PWARDS-weather/MonWatch-CLI
# PWARDS-weather is not liable for modified files that were not downloaded
# from official PWARDS or that GitHub page, including harm from hacking
# or malware in those builds.
# =============================================================================
from . import common
from . import _rgb_corrections
from . import himawari
from . import gk2a
from . import goes
from . import mtg
from . import mtsat
from . import jpss_common
from . import jpss_class
from . import jpss_pds
from . import jpss


__all__ = [
    "common", "_rgb_corrections",
    "himawari", "gk2a", "goes", "mtg", "mtsat",
    "jpss_common", "jpss_class", "jpss_pds", "jpss",
]