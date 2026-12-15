"""Circle right-inverse error. Exact for polygonal lifts with rational vertices.
A lift is specified by ordered heights, including both endpoints of one period.
Horizontal spacing does not affect this error. The Euler formula uses libm.
"""
from fractions import Fraction as F
from math import sqrt, acos
import json


def polygon_error(values, period=1):
    p = F(period)
    a = [F(x) for x in values]
    if p <= 0 or len(a) < 2 or a[-1] - a[0] != p:
        raise ValueError("expected one period of a degree-one lift")
    # Append a translated period to include drops crossing the chosen cut.
    high = a[0]
    best = F(0)
    for v in a + [x + p for x in a[1:]]:
        high = max(high, v)
        best = max(best, high - v)
    return min(p, best) / 2


def euler_error(a):
    if not 0 <= a <= 2:
        raise ValueError("this example uses 0 <= a <= 2")
    return 0.0 if a <= 1 else sqrt(a * a - 1) - acos(1 / a)


if __name__ == "__main__":
    print(json.dumps({
        "Euler_radians_display_only": {str(a): euler_error(a) for a in (0, 1, 1.2, 1.6, 2)},
        "polygon_turns_exact": {
            "collapse": str(polygon_error([0, 0, 1])),
            "three_traversals": str(polygon_error([0, 1, 0, 1])),
            "across_cut": str(polygon_error([0, F(-1, 4), F(5, 4), 1]))
        }
    }, indent=2))
