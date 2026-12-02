# nanocrystal_builder/bonding.py
"""Classify a bulk crystal as ionic, covalent or metallic from its structure.

The passivation recipe depends on how the crystal bonds, not on which
material it is:

covalent
    Every species obeys the 8-N rule in the bulk, CN = 8 - N_v (N_v the
    s+p valence electrons): C/Si/Ge/alpha-Sn in diamond, 3C/hexagonal SiC,
    SiGe, Se/Te chains, black P.  Each atom then puts one electron into each
    bond, so no charge moves between atoms and a broken bond holds exactly
    one electron: one H completes it.  Charges are 0; dangling bonds are
    capped (covalent_capping).
metallic
    Every species is a metal (Pd, Au, Ag, Pt, beta-Sn) and the 8-N rule
    does not hold.  No charge balance and no caps: the dot stays bare.
ionic
    Anything else (CdSe, InP, PbS, CsPbBr3).  A tetrahedral III-V or II-VI
    atom puts N_v/4 electrons in each bond (Ga 3/4, As 5/4, Cd 1/2, Se 3/2),
    so its dangling bonds carry a net charge: the usual charge balance with
    the CIF/YAML charges and the Cl/Rb placeholders.

The electronegativity difference does not separate these (GaAs 0.37 is
below SiC 0.65); the electron count does.

For a covalent crystal with more than one species the facet code still needs
to tell the two {111} terminations apart (Si- vs C-terminated SiC).  It works
on signed charges, so covalent crystals hand it ``label_charges``: +1 for the
less electronegative species, -1 for the more electronegative one.  Those
labels only pick terminations; passivation uses charge 0 throughout.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

__all__ = ["BondingInfo", "classify_bonding", "resolve_passivation_mode", "PASSIVATION_MODES"]

PASSIVATION_MODES = ("auto", "ionic", "covalent", "bare")

_CN_SHELL = 1.10   # first shell: within 10 % of each site's nearest-neighbour distance


@dataclass
class BondingInfo:
    kind: str                                   # "ionic" | "covalent" | "metallic"
    cn: Dict[str, int] = field(default_factory=dict)
    valence: Dict[str, Optional[int]] = field(default_factory=dict)
    label_charges: Dict[str, int] = field(default_factory=dict)
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "cn": dict(self.cn),
            "valence_electrons": dict(self.valence),
            "label_charges": dict(self.label_charges),
            "reason": self.reason,
        }


def _valence_electrons(el) -> Optional[int]:
    """s+p valence electrons of a main-group element; None for d/f-block."""
    g = el.group
    if el.symbol == "H":
        return 1
    if g in (1, 2):
        return g
    if 13 <= g <= 18:
        return g - 10
    return None


def _site_cn(struct) -> Dict[str, int]:
    """First-shell coordination per species (max over its sites)."""
    out: Dict[str, int] = {}
    for site, nbrs in zip(struct, struct.get_all_neighbors(6.0)):
        if not nbrs:
            continue
        d = np.array(sorted(n.nn_distance for n in nbrs))
        cn = int(np.sum(d <= d[0] * _CN_SHELL))
        sym = site.specie.symbol
        out[sym] = max(out.get(sym, 0), cn)
    return out


def _label_charges(species, Element) -> Dict[str, int]:
    """+1 below, -1 above the mean electronegativity; 0 when all are equal."""
    x = {s: float(Element(s).X) for s in species}
    mean = sum(x.values()) / len(x)
    return {s: (0 if abs(v - mean) < 1e-6 else (1 if v < mean else -1)) for s, v in x.items()}


def classify_bonding(struct) -> BondingInfo:
    from pymatgen.core import Element

    species = sorted({site.specie.symbol for site in struct})
    els = {s: Element(s) for s in species}
    cn = _site_cn(struct)
    valence = {s: _valence_electrons(e) for s, e in els.items()}

    octet = all(valence[s] is not None and cn.get(s) == 8 - valence[s] for s in species)
    if octet:
        rule = ", ".join(f"{s} CN {cn[s]} = 8-{valence[s]}" for s in species)
        return BondingInfo(
            "covalent", cn, valence, _label_charges(species, Element),
            f"8-N rule holds ({rule}): one electron per dangling bond",
        )
    if all(e.is_metal for e in els.values()):
        return BondingInfo(
            "metallic", cn, valence, {s: 0 for s in species},
            "every species is a metal and the 8-N rule does not hold",
        )
    broken = ", ".join(
        f"{s} CN {cn.get(s)}" + ("" if valence[s] is None else f" vs 8-{valence[s]}={8 - valence[s]}")
        for s in species
    )
    return BondingInfo("ionic", cn, valence, {}, f"8-N rule fails ({broken})")


def resolve_passivation_mode(mode: str, info: BondingInfo) -> str:
    """Map passivation.mode (auto|ionic|covalent|bare) to ionic|covalent|bare."""
    mode = (mode or "auto").strip().lower()
    if mode not in PASSIVATION_MODES:
        raise ValueError(f"passivation.mode must be one of {PASSIVATION_MODES}, got {mode!r}")
    if mode != "auto":
        return mode
    return {"covalent": "covalent", "metallic": "bare"}.get(info.kind, "ionic")
