import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def printed(value, paper, decimals):
    """True when ``value`` rounds to the printed ``paper`` number at ``decimals`` places."""
    return abs(value - paper) <= 0.5 * 10 ** (-decimals) + 1e-12


def sig(value, paper, digits):
    """True when ``value`` agrees with ``paper`` to the printed significant digits."""
    import math
    if paper == 0:
        return abs(value) < 1e-12
    e = math.floor(math.log10(abs(paper))) - digits + 1
    return abs(value - paper) <= 0.5 * 10 ** e + 1e-12 * abs(paper)
