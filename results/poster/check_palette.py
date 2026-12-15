#!/usr/bin/env python3
"""Colour check of the poster palette (Python port of the dataviz skill's validate_palette.js core checks:
CVD separation with Machado 2009 matrices, normal-vision floor, contrast on white). Prints PASS/WARN/FAIL.

  python results/poster/check_palette.py
"""

import numpy as np

from style import ACCENT, ACCENT_LIGHT, GREY, GREY_LIGHT

MACHADO = {'protan': [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
           'deutan': [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
           'tritan': [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]}
PAIRS = [('accent vs grey (model vs baseline)', ACCENT, GREY), ('accent vs light grey', ACCENT, GREY_LIGHT),
         ('accent vs light accent (train vs val)', ACCENT, ACCENT_LIGHT), ('grey vs light grey', GREY, GREY_LIGHT)]


def lin(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def oklab(rgb):
    m1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566],
                   [.0883024619, .2817188376, .6299787005]])
    m2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099],
                   [.0259040371, .7827717662, -.8086757660]])
    return m2 @ np.cbrt(m1 @ np.clip(rgb, 0, 1))


def contrast(h):
    y = lin(h) @ [.2126, .7152, .0722]
    return 1.05 / (y + .05)


for name, a, b in PAIRS:
    normal = 100 * np.linalg.norm(oklab(lin(a)) - oklab(lin(b)))
    cvd = min(100 * np.linalg.norm(oklab(np.array(M) @ lin(a)) - oklab(np.array(M) @ lin(b))) for M in MACHADO.values())
    state = 'PASS' if cvd >= 8 and normal >= 15 else 'WARN' if cvd >= 6 and normal >= 15 else 'FAIL'
    print(f'{state}  {name}: normal ΔE {normal:.1f} (>= 15), worst CVD ΔE {cvd:.1f} (target >= 8)')
for h in (ACCENT, GREY, ACCENT_LIGHT, GREY_LIGHT):
    print(f'contrast {h} on white: {contrast(h):.2f}:1' + ('' if contrast(h) >= 3 else '  (below 3:1: needs labels, not colour alone)'))
