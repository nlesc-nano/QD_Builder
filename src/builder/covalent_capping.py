# nanocrystal_builder/covalent_capping.py
"""Cap the dangling bonds of a covalent (all charges 0) nanocrystal.

Charge balance has nothing to do for crystals such as diamond, Si or Ge:
every species carries charge 0, so no placeholder anion is ever added and
the cut keeps its dangling bonds.  This module terminates them instead:

1. atoms left with fewer than ``min_cn`` bulk bonds are removed (repeated
   until stable), so no CH3-like groups hang off corners;
2. every missing bulk bond of the remaining atoms gets one capping atom
   (H by default) on the bond direction, at the X-cap bond length;
3. caps on neighbouring atoms that point at each other (the ideal {100}
   dihydride, H-H about 0.7 Angstrom on diamond) are resolved as a 2x1
   dimer: both caps go, the two atoms move toward each other to a dimer
   bond and their remaining cap is re-pointed away from the three bonds.

The bond directions come from the CIF: for each bulk site the vectors to its
first-shell neighbours.  Each atom of the dot takes the site whose vector set
matches most of its present neighbours (diamond's two sublattices have
inverted tetrahedra, so one present bond is enough to tell them apart).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

__all__ = ["is_covalent", "cap_bond_length", "cap_dangling_bonds"]

# Cordero et al. (2008) covalent radii, Angstrom.
_COVALENT_RADIUS = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02,
    "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20,
    "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39,
}
# Measured X-cap bond lengths where the radius sum is off.
_BOND_LENGTH = {
    ("C", "H"): 1.09, ("Si", "H"): 1.48, ("Ge", "H"): 1.53, ("Sn", "H"): 1.71,
    ("B", "H"): 1.19, ("N", "H"): 1.01,
    ("C", "F"): 1.35, ("C", "Cl"): 1.77, ("Si", "F"): 1.60, ("Si", "Cl"): 2.02,
    ("Ge", "Cl"): 2.11,
}

_MATCH_TOL = 0.35        # Angstrom: a present neighbour sits on a bulk vector
_HH_CLASH = 1.5          # Angstrom: caps on different atoms closer than this clash
_DIMER_STRETCH = 1.05    # dimer bond = 1.05 x bulk bond (C 1.62, Si 2.47)


def is_covalent(species: Sequence[str], charges: Dict[str, float]) -> bool:
    """True when every native species of the crystal has charge 0."""
    species = list(species)
    return bool(species) and all(float(charges.get(s, 0)) == 0.0 for s in species)


def cap_bond_length(element: str, cap: str) -> float:
    if (element, cap) in _BOND_LENGTH:
        return _BOND_LENGTH[(element, cap)]
    try:
        return _COVALENT_RADIUS[element] + _COVALENT_RADIUS[cap]
    except KeyError as exc:
        raise ValueError(f"no covalent radius for {exc.args[0]}; cannot cap {element} with {cap}") from None


def _bulk_bond_vectors(struct) -> Tuple[float, Dict[str, List[NDArray[np.float64]]]]:
    """First-shell bond length and, per species, the bond-vector set of each site."""
    d_nn = min(
        min(n.nn_distance for n in nbrs)
        for nbrs in struct.get_all_neighbors(6.0)
        if nbrs
    )
    r_cut = d_nn * 1.15
    sets: Dict[str, List[NDArray[np.float64]]] = {}
    for site, nbrs in zip(struct, struct.get_all_neighbors(r_cut)):
        vecs = np.array([n.coords - site.coords for n in nbrs if n.nn_distance <= r_cut])
        vecs = vecs[np.lexsort(np.round(vecs, 3).T[::-1])]
        known = sets.setdefault(site.specie.symbol, [])
        if not any(len(k) == len(vecs) and np.allclose(k, vecs, atol=1e-3) for k in known):
            known.append(vecs)
    return d_nn, sets


def _neighbours(pts: NDArray[np.float64], r_cut: float) -> List[List[int]]:
    tree = cKDTree(pts)
    out = [sorted(j for j in tree.query_ball_point(p, r_cut) if j != i) for i, p in enumerate(pts)]
    return out


def _coord_key(p: NDArray[np.float64]) -> tuple:
    return tuple(np.round(p, 3).tolist())


def cap_dangling_bonds(
    syms: Sequence[str],
    pts: NDArray[np.float64],
    struct,
    cap: str = "H",
    *,
    min_cn: int = 2,
    dimerize: bool = True,
    verbose: bool = False,
) -> Tuple[List[str], NDArray[np.float64], dict]:
    """Return (symbols, coordinates, report) with every dangling bond capped.

    ``syms``/``pts`` must hold only native atoms (any ``cap`` atoms already
    present are dropped and placed again).
    """
    keep = [s != cap for s in syms]
    syms_n = [s for s, k in zip(syms, keep) if k]
    pts_n = np.asarray(pts, float)[keep]

    d_nn, vec_sets = _bulk_bond_vectors(struct)
    r_cut = d_nn * 1.15
    bulk_cn = {el: max(len(v) for v in vs) for el, vs in vec_sets.items()}

    # 1. prune under-coordinated atoms until stable
    n_pruned = 0
    while True:
        nb = _neighbours(pts_n, r_cut)
        low = [i for i, n in enumerate(nb) if len(n) < min_cn]
        if not low:
            break
        drop = set(low)
        syms_n = [s for i, s in enumerate(syms_n) if i not in drop]
        pts_n = pts_n[[i not in drop for i in range(len(pts_n))]]
        n_pruned += len(drop)

    tree = cKDTree(pts_n)
    nb = _neighbours(pts_n, r_cut)

    # 2. missing bond vectors of each atom
    missing: List[List[NDArray[np.float64]]] = []
    n_ambiguous = 0
    for i, (el, p) in enumerate(zip(syms_n, pts_n)):
        best, best_hits, tie = None, -1, False
        for vecs in vec_sets.get(el, []):
            hits = sum(1 for v in vecs if tree.query_ball_point(p + v, _MATCH_TOL))
            if hits > best_hits:
                best, best_hits, tie = vecs, hits, False
            elif hits == best_hits:
                tie = True
        if best is None:
            missing.append([])
            continue
        if tie:
            n_ambiguous += 1
        missing.append([v for v in best if not tree.query_ball_point(p + v, _MATCH_TOL)])

    # caps as (owner index, unit direction)
    caps: List[Tuple[int, NDArray[np.float64]]] = [
        (i, v / np.linalg.norm(v)) for i, vs in enumerate(missing) for v in vs
    ]

    def cap_pos(k: int) -> NDArray[np.float64]:
        i, u = caps[k]
        return pts_n[i] + u * cap_bond_length(syms_n[i], cap)

    # 3. resolve cap-cap clashes between different atoms as 2x1 dimers
    n_dimers = 0
    if dimerize and caps:
        cp = np.array([cap_pos(k) for k in range(len(caps))])
        pairs = []
        for a, b in sorted(cKDTree(cp).query_pairs(_HH_CLASH)):
            i, j = caps[a][0], caps[b][0]
            if i == j or j in nb[i]:
                continue
            d = float(np.linalg.norm(cp[a] - cp[b]))
            mid = (pts_n[i] + pts_n[j]) / 2
            pairs.append((round(d, 3), _coord_key(mid), a, b))
        pairs.sort()
        used_atoms, dropped = set(), set()
        moved: List[int] = []
        for _, _, a, b in pairs:
            i, j = caps[a][0], caps[b][0]
            if i in used_atoms or j in used_atoms:
                continue
            used_atoms.update((i, j))
            dropped.update((a, b))
            rij = pts_n[j] - pts_n[i]
            dist = float(np.linalg.norm(rij))
            target = _DIMER_STRETCH * d_nn
            if dist > target:
                shift = rij / dist * (dist - target) / 2
                pts_n[i] = pts_n[i] + shift
                pts_n[j] = pts_n[j] - shift
            nb[i].append(j)
            nb[j].append(i)
            moved.extend((i, j))
            n_dimers += 1
        caps = [c for k, c in enumerate(caps) if k not in dropped]
        # re-point a lone remaining cap away from its three bonds
        for i in moved:
            own = [k for k, c in enumerate(caps) if c[0] == i]
            if len(own) != 1:
                continue
            units = [(pts_n[j] - pts_n[i]) / np.linalg.norm(pts_n[j] - pts_n[i]) for j in nb[i]]
            u = -np.sum(units, axis=0)
            if np.linalg.norm(u) > 1e-6:
                caps[own[0]] = (i, u / np.linalg.norm(u))

    cap_pts = np.array([cap_pos(k) for k in range(len(caps))]).reshape(-1, 3)

    # 4. what is left: cap-cap and cap-atom contacts
    n_clash = 0
    min_cc = None
    if len(cap_pts) > 1:
        cc = cKDTree(cap_pts)
        d, _ = cc.query(cap_pts, k=2)
        min_cc = float(d[:, 1].min())
        n_clash = len(cc.query_pairs(_HH_CLASH * 0.8))

    out_syms = list(syms_n) + [cap] * len(cap_pts)
    out_pts = np.vstack([pts_n, cap_pts]) if len(cap_pts) else pts_n
    cn_hist: Dict[int, int] = {}
    for i in range(len(syms_n)):
        n_caps = sum(1 for c in caps if c[0] == i)
        if n_caps:
            cn_hist[n_caps] = cn_hist.get(n_caps, 0) + 1
    report = {
        "cap": cap,
        "bulk_bond_length": round(float(d_nn), 4),
        "bulk_cn": bulk_cn,
        "pruned": n_pruned,
        "caps": int(len(cap_pts)),
        "atoms_by_cap_count": {str(k): v for k, v in sorted(cn_hist.items())},
        "dimers": n_dimers,
        "ambiguous_sites": n_ambiguous,
        "close_cap_pairs": n_clash,
        "min_cap_cap": None if min_cc is None else round(min_cc, 3),
    }
    if verbose:
        print(
            f"    - Covalent capping with {cap}: pruned {n_pruned} atom(s) with CN<{min_cn}, "
            f"placed {report['caps']} {cap} ({report['atoms_by_cap_count']} atoms by caps), "
            f"{n_dimers} 2x1 dimer(s)"
        )
        if min_cc is not None:
            print(f"    - Closest {cap}-{cap} contact {min_cc:.2f} Å; {n_clash} pair(s) under {_HH_CLASH * 0.8:.2f} Å")
        if n_ambiguous:
            print(f"    - {n_ambiguous} atom(s) matched two bulk sites equally; took the first")
    return out_syms, out_pts, report
