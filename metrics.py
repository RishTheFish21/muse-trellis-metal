# SPDX-License-Identifier: Apache-2.0
"""Platform checks for this model."""
import re

CHIP = re.compile(r"Apple M[1-9][0-9]?(?: (?:Pro|Max|Ultra))?")
VERSION = re.compile(r"[0-9]{1,3}\.[0-9]{1,3}(?:\.[0-9]{1,5})?")
GIB = 1 << 30
MIB = 1 << 20
