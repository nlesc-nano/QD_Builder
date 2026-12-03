# src/builder/lattice_units.py
"""
Grow a dot by whole neutral lattice units on the next layer's empty sites.

A unit is one cation and the q native anions that balance it, all placed on
empty sites of the bulk lattice (from the CIF) next to the dot: CsBr or PbBr2
on CsPbBr3, CdSe on CdSe. Each step adds the unit with the most new bonds
to the dot (cation-anion pairs within the calibrated cuts); ties go to the
site farthest from the units already added ("uniform"), or are drawn at
random ("random"). The order is deterministic, so the build with n + 1 units
contains the one with n.

The added atoms are native lattice atoms, so they count as core. This is the
+MX_q move of a lattice grid done inside the builder, and it is how k goes
up on a perovskite dot (CsBr), or m with k down (PbBr2).
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .analysis import _pair_cut_calibrated
from .ternary import empty_sites, lattice_sites_around


def unit_anion_count(cation: str, anion: str, charges: Dict[str, int]) -> Optional[int]:
    qc, qa = int(charges.get(cation, 0) or 0), int(charges.get(anion, 0) or 0)
    if qc <= 0 or qa >= 0 or qc % abs(qa):
        return None
    return qc // abs(qa)


def _bonded(x: NDArray[np.float64], sym: str, tree: Optional[cKDTree], P: NDArray[np.float64],
            syms: Sequence[str], idx: Sequence[int], pair_cuts) -> int:
    if tree is None or not len(idx):
        return 0
    rmax = max(_pair_cut_calibrated(sym, s, pair_cuts) for s in {syms[j] for j in idx})
    n = 0
    for k in tree.query_ball_point(x, rmax + 1e-6):
        j = idx[k]
        if float(np.linalg.norm(P[j] - x)) <= _pair_cut_calibrated(sym, syms[j], pair_cuts) + 1e-6:
            n += 1
    return n


def add_lattice_units(
    syms: List[str],
    pts: NDArray[np.float64],
    charges: Dict[str, int],
    cif_path: str,
    cation: str,
    anion: str,
    count: int,
    *,
    pair_cuts=None,
    distribution: str = "uniform",
    seed: int = 1337,
    min_new_bonds: int = 2,
    verbose: bool = True,
) -> Tuple[List[str], NDArray[np.float64], dict]:
    """
    Add `count` units of cation + q anions. Returns the structure and a ledger
    entry {formula, requested, placed, units: [{cation, anions, new_bonds}]}.
    `min_new_bonds`: a unit must make at least this many bonds to the dot.
    """
    q = unit_anion_count(cation, anion, charges)
    formula = f"{cation}{anion}{q if q and q != 1 else ''}"
    entry = {"formula": formula, "cation": cation, "anion": anion, "requested": int(count),
             "placed": 0, "units": []}
    if q is None:
        entry["error"] = f"{cation}/{anion} charges give no integer unit"
        print(f"  [warning] lattice units: {entry['error']}; skipped")
        return syms, pts, entry
    syms = list(syms)
    P = np.asarray(pts, float)
    rng = random.Random(seed)
    added_at: List[NDArray[np.float64]] = []
    for _ in range(int(count)):
        s_syms, s_pts = lattice_sites_around(cif_path, syms, P, {cation, anion}, pad=4.5)
        if not len(s_pts):
            entry["error"] = "the dot does not sit on the CIF lattice"
            print(f"  [warning] lattice units: {entry['error']}; stopped")
            break
        free = empty_sites(s_syms, s_pts, P)
        s_syms = np.asarray(s_syms)
        c_sites = s_pts[free & (s_syms == cation)]
        a_sites = s_pts[free & (s_syms == anion)]
        if not len(c_sites) or len(a_sites) < q:
            break
        an_idx = [i for i, s in enumerate(syms) if int(charges.get(s, 0) or 0) < 0]
        cat_idx = [i for i, s in enumerate(syms) if int(charges.get(s, 0) or 0) > 0]
        an_tree = cKDTree(P[an_idx]) if an_idx else None
        cat_tree = cKDTree(P[cat_idx]) if cat_idx else None
        a_tree = cKDTree(a_sites)
        r_ca = _pair_cut_calibrated(cation, anion, pair_cuts)
        centre = P.mean(0)
        a_bonds: Dict[int, int] = {}
        best = []
        for ci, x in enumerate(c_sites):
            b_c = _bonded(x, cation, an_tree, P, syms, an_idx, pair_cuts)
            if b_c < 1:
                continue
            near = [k for k in a_tree.query_ball_point(x, r_ca + 1e-6)
                    if float(np.linalg.norm(a_sites[k] - x)) <= r_ca + 1e-6]
            if len(near) < q:
                continue
            for k in near:
                if k not in a_bonds:
                    a_bonds[k] = _bonded(a_sites[k], anion, cat_tree, P, syms, cat_idx, pair_cuts)
            near.sort(key=lambda k: (-a_bonds[k], round(float(np.linalg.norm(a_sites[k] - centre)), 4),
                                     tuple(np.round(a_sites[k], 4))))
            chosen = near[:q]
            score = b_c + sum(a_bonds[k] for k in chosen)
            if score < min_new_bonds:
                continue
            best.append((score, ci, chosen))
        if not best:
            break
        top = max(b[0] for b in best)
        ties = [b for b in best if b[0] == top]
        if distribution == "random":
            score, ci, chosen = rng.choice(sorted(ties, key=lambda b: tuple(np.round(c_sites[b[1]], 4))))
        else:
            def key(b):
                x = c_sites[b[1]]
                spread = min((float(np.linalg.norm(x - y)) for y in added_at), default=float("inf"))
                return (-round(spread, 4), round(float(np.linalg.norm(x - centre)), 4), tuple(np.round(x, 4)))
            score, ci, chosen = min(ties, key=key)
        x = c_sites[ci]
        new = [x] + [a_sites[k] for k in chosen]
        syms += [cation] + [anion] * q
        P = np.vstack([P, np.asarray(new, float)])
        added_at.append(x)
        entry["units"].append({"cation": [round(float(v), 4) for v in x],
                               "anions": [[round(float(v), 4) for v in a_sites[k]] for k in chosen],
                               "new_bonds": int(score)})
        entry["placed"] += 1
    if verbose:
        print(f"  → lattice units: {entry['placed']}/{count} {formula} on empty lattice sites"
              + (f" (new bonds per unit {[u['new_bonds'] for u in entry['units']]})" if entry["units"] else ""))
    return syms, P, entry
