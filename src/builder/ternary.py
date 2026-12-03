# src/builder/ternary.py
"""
Helpers for cores with more than one cation species of different charge
(ABX3 perovskites such as CsPbBr3: A = Cs+, B = Pb2+).

A binary core (one cation species: II-VI, III-V, IV-VI) never takes these
paths: every caller checks `multi_cation()` first, so the charge balance of
CdSe, InP or PbS is unchanged.

Terms
-----
framework cation : the highest-charge cation (Pb2+); its anion network holds
                   the lattice together.
A-site cation    : the lowest-charge cation (Cs+); it fills the cavities and
                   is the one charge balance removes (Q > 0) or fills in at
                   the cut (Q < 0).
relabel anion    : a native anion with the X-type placeholder's charge (Br-
                   with a Cl- placeholder); swapping it to the placeholder only
                   changes the element, never the charge.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .analysis import _pair_cut_calibrated


# ---------------------------------------------------------------- species ---
def cation_charges(symbols: Sequence[str], charges: Dict[str, int], ligand: Optional[str]) -> Dict[str, int]:
    """Charge of every cation species present (the ligand excluded)."""
    return {s: int(charges[s]) for s in set(symbols)
            if s != ligand and int(charges.get(s, 0) or 0) > 0}


def multi_cation(symbols: Sequence[str], charges: Dict[str, int], ligand: Optional[str]) -> bool:
    """True when the dot holds cations of at least two different charges."""
    return len(set(cation_charges(symbols, charges, ligand).values())) >= 2


def framework_cations(symbols: Sequence[str], charges: Dict[str, int], ligand: Optional[str]) -> Set[str]:
    cc = cation_charges(symbols, charges, ligand)
    if not cc:
        return set()
    qmax = max(cc.values())
    return {s for s, q in cc.items() if q == qmax}


def a_site_cations(symbols: Sequence[str], charges: Dict[str, int], ligand: Optional[str]) -> Set[str]:
    cc = cation_charges(symbols, charges, ligand)
    if not cc:
        return set()
    qmin = min(cc.values())
    return {s for s, q in cc.items() if q == qmin}


def relabel_anions(charges: Dict[str, int], ligand: Optional[str]) -> Set[str]:
    """Native anions whose charge equals the X-type placeholder's."""
    q_lig = int(charges.get(ligand, 0) or 0) if ligand else 0
    if q_lig >= 0:
        return set()
    return {el for el, q in charges.items() if el != ligand and int(q) == q_lig}


# ---------------------------------------------------------------- bonds -----
def _bond_lists(symbols: Sequence[str], pts: NDArray[np.float64], charges: Dict[str, int], pair_cuts,
                idx: Sequence[int], partners: Sequence[int]) -> List[List[int]]:
    """For each atom in `idx`, the atoms in `partners` of opposite charge within the pair cut."""
    P = np.asarray(pts, float)
    out: List[List[int]] = [[] for _ in idx]
    partners = list(partners)
    if not partners or not len(idx):
        return out
    tree = cKDTree(P[partners])
    # The cut depends on the pair; query with the largest cut of this atom's species.
    by_species: Dict[str, float] = {}
    partner_species = sorted({symbols[j] for j in partners})
    for a, i in enumerate(idx):
        si = symbols[i]
        if si not in by_species:
            by_species[si] = max((_pair_cut_calibrated(si, sj, pair_cuts) for sj in partner_species), default=0.0)
        r = by_species[si]
        if r <= 0:
            continue
        qi = int(charges.get(si, 0) or 0)
        for k in tree.query_ball_point(P[i], r + 1e-6):
            j = partners[k]
            sj = symbols[j]
            if j == i or qi * int(charges.get(sj, 0) or 0) >= 0:
                continue
            if float(np.linalg.norm(P[j] - P[i])) <= _pair_cut_calibrated(si, sj, pair_cuts) + 1e-6:
                out[a].append(j)
    return out


def orphan_relabel_anions(
    symbols: Sequence[str],
    pts: NDArray[np.float64],
    charges: Dict[str, int],
    ligand: Optional[str],
    pair_cuts,
    *,
    near: Optional[NDArray[np.float64]] = None,
    near_r: float = 4.5,
) -> List[int]:
    """
    Anions with the placeholder's charge (native relabel anions and the
    placeholder itself) left with no bond to a framework cation: a Br- held
    only by Cs+ after its Pb2+ went. With `near`, only anions within `near_r`
    of that point (the removed cation's old site).
    """
    if not multi_cation(symbols, charges, ligand):
        return []
    fw = framework_cations(symbols, charges, ligand)
    an_el = relabel_anions(charges, ligand) | ({ligand} if ligand else set())
    an = [i for i, s in enumerate(symbols) if s in an_el]
    if near is not None:
        P = np.asarray(pts, float)
        an = [i for i in an if float(np.linalg.norm(P[i] - near)) <= near_r]
    fw_idx = [i for i, s in enumerate(symbols) if s in fw]
    if not an:
        return []
    bonds = _bond_lists(symbols, pts, charges, pair_cuts, an, fw_idx)
    return [i for i, b in zip(an, bonds) if not b]


def drop_atoms(symbols: List[str], pts: NDArray[np.float64], idx: Sequence[int],
               atom_regions: Optional[List[int]] = None) -> Tuple[List[str], NDArray[np.float64]]:
    drop = set(int(i) for i in idx)
    keep = [i for i in range(len(symbols)) if i not in drop]
    if atom_regions is not None:
        atom_regions[:] = [atom_regions[i] for i in keep]
    return [symbols[i] for i in keep], np.asarray(pts, float)[keep]


# ---------------------------------------------------------- lattice sites ---
@lru_cache(maxsize=16)
def _cif_sites(cif_path: str, mtime: int) -> Tuple[NDArray[np.float64], Tuple[str, ...], NDArray[np.float64]]:
    from pymatgen.core import Structure
    st = Structure.from_file(cif_path)
    base = st.frac_coords @ st.lattice.matrix
    syms = tuple(site.specie.symbol for site in st.sites)
    return np.asarray(st.lattice.matrix, float), syms, np.asarray(base, float)


def cif_sites(cif_path: str):
    return _cif_sites(os.path.abspath(cif_path), os.stat(cif_path).st_mtime_ns)


def lattice_sites_around(
    cif_path: str,
    symbols: Sequence[str],
    pts: NDArray[np.float64],
    species: Optional[Set[str]] = None,
    *,
    pad: float = 6.0,
    tol: float = 0.25,
) -> Tuple[List[str], NDArray[np.float64]]:
    """
    The bulk lattice sites (from the CIF) within `pad` of the dot's bounding
    box, in the dot's own frame, restricted to `species`. The frame is found
    from the dot itself: the builder cuts the CIF's Cartesian lattice with a
    pure shift, so one native atom fixes the offset, and the offset is kept
    only if (almost) every native atom sits on a site of its species.
    Returns ([], empty) when the dot does not fit the CIF lattice (relaxed or
    foreign coordinates).
    """
    L, csyms, base = cif_sites(cif_path)
    P = np.asarray(pts, float)
    native = [i for i, s in enumerate(symbols) if s in set(csyms)]
    if not native:
        return [], np.zeros((0, 3))
    Linv = np.linalg.inv(L)
    lo, hi = P[native].min(0) - pad, P[native].max(0) + pad
    i0 = native[0]
    sample = native[:: max(1, len(native) // 40)]
    for k, s in enumerate(csyms):
        if s != symbols[i0]:
            continue
        shift = P[i0] - base[k]
        # every lattice site (all species) in the box
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        f = (corners - shift) @ Linv
        n_lo, n_hi = np.floor(f.min(0)) - 1, np.ceil(f.max(0)) + 1
        grid = np.array(np.meshgrid(*[np.arange(int(a), int(b) + 1) for a, b in zip(n_lo, n_hi)],
                                    indexing="ij")).reshape(3, -1).T @ L
        all_pts = (base[None, :, :] + grid[:, None, :]).reshape(-1, 3) + shift
        all_sym = np.tile(np.array(csyms), len(grid))
        tree = cKDTree(all_pts)
        d, j = tree.query(P[sample])
        ok = (d <= tol) & (all_sym[j] == np.array([symbols[i] for i in sample]))
        if ok.mean() < 0.95:
            continue
        inbox = np.all((all_pts >= lo) & (all_pts <= hi), axis=1)
        if species is not None:
            inbox &= np.isin(all_sym, sorted(species))
        return [str(x) for x in all_sym[inbox]], all_pts[inbox]
    return [], np.zeros((0, 3))


def empty_sites(site_syms: Sequence[str], site_pts: NDArray[np.float64], pts: NDArray[np.float64],
                tol: float = 0.6) -> NDArray[np.bool_]:
    """Lattice sites with no atom of the dot within `tol`."""
    if not len(site_pts):
        return np.zeros(0, bool)
    if not len(pts):
        return np.ones(len(site_pts), bool)
    d, _ = cKDTree(np.asarray(pts, float)).query(np.asarray(site_pts, float))
    return d > tol


# ------------------------------------------------------------ A-site fill ---
def fill_a_sites(
    symbols: List[str],
    pts: NDArray[np.float64],
    charges: Dict[str, int],
    ligand: Optional[str],
    pair_cuts,
    cif_path: str,
    *,
    min_cn: int = 3,
    verbose: bool = False,
    atom_regions: Optional[List[int]] = None,
) -> Tuple[List[str], NDArray[np.float64], int]:
    """
    Put an A-site cation on every empty A site of the lattice that would bond
    to at least `min_cn` anions of the dot. Used when a cut of a multi-cation
    core comes out negative: the dot then starts with Q >= 0 (or closer) and
    charge balance removes the excess A cations, so no halide is ever added.
    """
    if not multi_cation(symbols, charges, ligand):
        return symbols, pts, 0
    a_el = a_site_cations(symbols, charges, ligand)
    s_syms, s_pts = lattice_sites_around(cif_path, symbols, pts, a_el, pad=5.0)
    if not len(s_pts):
        if verbose:
            print("A-site fill: the dot does not sit on the CIF lattice; skipped")
        return symbols, pts, 0
    free = empty_sites(s_syms, s_pts, pts)
    an_idx = [i for i, s in enumerate(symbols) if int(charges.get(s, 0) or 0) < 0]
    if not an_idx:
        return symbols, pts, 0
    P = np.asarray(pts, float)
    tree = cKDTree(P[an_idx])
    an_species = sorted({symbols[j] for j in an_idx})
    new_syms, new_pts = [], []
    for s, x, f in zip(s_syms, s_pts, free):
        if not f:
            continue
        rmax = max(_pair_cut_calibrated(s, a, pair_cuts) for a in an_species)
        cn = 0
        for k in tree.query_ball_point(x, rmax + 1e-6):
            j = an_idx[k]
            if float(np.linalg.norm(P[j] - x)) <= _pair_cut_calibrated(s, symbols[j], pair_cuts) + 1e-6:
                cn += 1
        if cn >= min_cn:
            new_syms.append(s)
            new_pts.append(x)
    if not new_syms:
        return symbols, pts, 0
    if verbose:
        q = sum(int(charges.get(s, 0)) for s in new_syms)
        print(f"A-site fill: {len(new_syms)} {'/'.join(sorted(set(new_syms)))} on empty lattice sites "
              f"with CN >= {min_cn} (Q {q:+d})")
    if atom_regions is not None:
        atom_regions.extend([-1] * len(new_syms))
    return list(symbols) + new_syms, np.vstack([P, np.asarray(new_pts, float)]), len(new_syms)


# ------------------------------------------------------- Q < 0 fallback -----
def least_bound_relabel_anion(
    symbols: Sequence[str],
    pts: NDArray[np.float64],
    charges: Dict[str, int],
    ligand: Optional[str],
    pair_cuts,
    surface_mask: NDArray[np.bool_],
) -> Optional[int]:
    """
    For Q < 0 when no swap can move the charge (anion and placeholder of the
    same charge): the surface anion of that charge with the fewest bonds to
    framework cations, then fewest cation bonds in all, then outermost.
    Native relabel anions and placeholder atoms both count.
    """
    an_el = relabel_anions(charges, ligand) | ({ligand} if ligand else set())
    cand = [i for i, s in enumerate(symbols) if s in an_el and bool(surface_mask[i])]
    if not cand:
        return None
    fw = framework_cations(symbols, charges, ligand)
    cat = [i for i, s in enumerate(symbols) if int(charges.get(s, 0) or 0) > 0 and s != ligand]
    bonds = _bond_lists(symbols, pts, charges, pair_cuts, cand, cat)
    P = np.asarray(pts, float)
    centre = P.mean(0)
    best = min(
        zip(cand, bonds),
        key=lambda t: (sum(1 for j in t[1] if symbols[j] in fw), len(t[1]),
                       -round(float(np.linalg.norm(P[t[0]] - centre)), 4), t[0]),
    )
    return int(best[0])
