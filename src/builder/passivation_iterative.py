from __future__ import annotations

import itertools
import os
from collections import Counter, defaultdict
from typing import Callable, Collection, Dict, List, Tuple, Optional
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from . import _native
from .nc_types import Plane
from .analysis import (
    PairCuts,
    derive_pair_cuts_from_cif,
    pretty_print_pair_cuts,
    coord_numbers_bipartite,
    bulk_cn_opposite_by_interior,
    compute_strict_missing_bond_vectors,
    compute_cif_virtual_sites,
)
from .analysis import _ELEMENT_CODES
from .analysis import _pair_cut as pc
from .analysis import _pair_cut_calibrated
from .passivation import (
    prepass_surface_cleanup,
    collect_anion_candidates,
    _build_facet_frames,
    _plane_uv,
    _incident_facets,
    _incident_facets_all,
    _SCREEN_EPS,
    _record_uv_allfacets,
    _facet_memberships,
    _collect_cation_sites,
    _intersections_geometry,
    _role_by_geometry,
    role_planes,
    _atom_region_index,
    _try_q_neutral_cation_removal_bundle,
    atom_regions_from_masks,
    _tie,
    _bond_neighbor_indices,
)
from .io_utils import write_xyz, center_coords
from . import ternary as _tern

# Role ranks: 0=unique, 1=edge, 2=vertex
ROLE_ORDER_VEU = ["unique", "edge", "vertex"]
UVCache = Dict[Tuple[int, int], Tuple[float, float]]  # (facet_id, atom_idx) -> (u,v)


_BULK_CN_CACHE: Dict[tuple, Dict[str, int]] = {}


def derive_true_bulk_cn_from_cif(
    cif_path: str,
    charges: Dict[str, int],
    pair_cuts: Optional[PairCuts] = None,
) -> Dict[str, int]:
    # Called on every charge-balance pass; the CIF parse dominates, so memoise
    # per (file version, charges, cuts).
    try:
        st = os.stat(cif_path)
        key = (
            os.path.abspath(cif_path), st.st_mtime_ns, st.st_size,
            tuple(sorted(charges.items())),
            tuple(sorted(pair_cuts.rc.items())) if pair_cuts is not None else None,
        )
    except (OSError, TypeError):
        return _derive_true_bulk_cn_from_cif(cif_path, charges, pair_cuts)
    if key not in _BULK_CN_CACHE:
        _BULK_CN_CACHE[key] = _derive_true_bulk_cn_from_cif(cif_path, charges, pair_cuts)
    return dict(_BULK_CN_CACHE[key])


def _derive_true_bulk_cn_from_cif(
    cif_path: str,
    charges: Dict[str, int],
    pair_cuts: Optional[PairCuts] = None,
) -> Dict[str, int]:
    import re
    from pymatgen.core import Structure
    try:
        struct = Structure.from_file(cif_path)
        bulk_cn = {}
        for site in struct.sites:
            el = re.sub(r'[^a-zA-Z]', '', site.species_string)
            if el not in bulk_cn:
                neighs = struct.get_neighbors(site, r=4.5)
                cn_count = 0
                for n_site in neighs:
                    n_el = re.sub(r'[^a-zA-Z]', '', n_site.species_string)
                    if charges.get(el, 0) * charges.get(n_el, 0) < 0:
                        rc = _pair_cut_calibrated(el, n_el, pair_cuts)
                        if n_site.nn_distance <= rc + 0.15:
                            cn_count += 1
                bulk_cn[el] = max(bulk_cn.get(el, 0), cn_count)
        return bulk_cn
    except Exception:
        return {}


def _total_Q(symbols: List[str], charges: Dict[str, int]) -> int:
    return int(sum(int(charges.get(s, 0)) * n for s, n in Counter(symbols).items()))


def _surface_low_cn_cations_remain(
    symbols: List[str],
    pts: NDArray[np.float64],
    frames: List[Plane],
    cn_bi: NDArray[np.int_],
    charges: Dict[str, int],
    surf_tol: float,
    *,
    prepass_mode: str = "standard",
    prepass_min_cn_terrace: int = 2,
    prepass_min_cn_edge: int = 2,
    prepass_min_cn_vertex: int = 2,
    min_cn_by_species: Optional[Dict[str, Tuple[int, int, int]]] = None,
) -> bool:
    outer_thr = 0.35 * surf_tol
    edges_by_facet = verts_by_facet = None
    edge_tol = max(0.25 * surf_tol, 0.35)
    vertex_tol = max(0.75 * surf_tol, 0.75)
    if prepass_mode == "role-aware":
        try:
            edges_by_facet, verts_by_facet = _intersections_geometry(frames)
        except Exception:
            edges_by_facet = verts_by_facet = None
    inc_all = _incident_facets_all(pts, frames, surf_tol)
    for i in inc_all.rows:
        s = symbols[i]
        if charges.get(s, 0) <= 0:
            continue
        inc = inc_all[i]

        cation_cn = int(cn_bi[i])
        role = 0
        if prepass_mode == "role-aware":
            if edges_by_facet is not None and verts_by_facet is not None:
                fid_min = min(inc, key=lambda fid: _tie(frames[fid][1] - float(np.dot(pts[i], frames[fid][0]))))
                _role_name, role = _role_by_geometry(
                    i, fid_min, pts, frames, edges_by_facet, verts_by_facet, edge_tol, vertex_tol
                )
            else:
                m_count = len(inc)
                role = 0 if m_count == 1 else (1 if m_count == 2 else 2)
            if role == 0:
                min_cn = prepass_min_cn_terrace
            elif role == 1:
                min_cn = prepass_min_cn_edge
            else:
                min_cn = prepass_min_cn_vertex
        else:
            min_cn = 3
        if min_cn_by_species and s in min_cn_by_species:
            min_cn = min_cn_by_species[s][role]

        if cation_cn >= min_cn:
            continue

        depths = [frames[fid][1] - float(np.dot(pts[i], frames[fid][0])) for fid in inc]
        if min(depths) >= outer_thr:
            continue
        return True
    return False


def _min_ligand_ligand_spacing(
    symbols: List[str],
    pts: NDArray[np.float64],
    ligand: str,
) -> float:
    idx = [i for i, s in enumerate(symbols) if s == ligand]
    if len(idx) < 2:
        return 2.5
    
    ligand_pts = np.asarray(pts[idx], float)
    tree = cKDTree(ligand_pts)
    dists, _ = tree.query(ligand_pts, k=2)
    dmin = np.min(dists[:, 1])
    return 1.05 * dmin if np.isfinite(dmin) else 2.5


def _ligand_position_allowed(
    new_pos: NDArray[np.float64],
    symbols: List[str],
    pts: NDArray[np.float64],
    ligand: str,
) -> bool:
    idx = [i for i, s in enumerate(symbols) if s == ligand]
    if not idx:
        return True
    min_dist = _min_ligand_ligand_spacing(symbols, pts, ligand)
    return all(float(np.linalg.norm(new_pos - pts[i])) >= min_dist - 1e-6 for i in idx)


def _get_vacant_directions_for_site(
    j: int,
    symbols: List[str],
    pts: NDArray[np.float64],
    ref_struct,
    pt_tree: cKDTree,
) -> List[np.ndarray]:
    if ref_struct is None:
        return []
    try:
        f_coord = ref_struct.lattice.get_fractional_coords(pts[j])
        site_idx = int(np.argmin([
            float(np.linalg.norm((site.frac_coords - f_coord + 0.5) % 1 - 0.5))
            for site in ref_struct.sites
        ]))
        bulk_site = ref_struct.sites[site_idx]
        # The bulk shell depends only on the CIF site; memoise it on the
        # structure, keyed by its geometry so an edited structure misses.
        shells = ref_struct.__dict__.setdefault("_qdb_bulk_shells", {})
        shell_key = (site_idx, ref_struct.lattice.matrix.tobytes(), ref_struct.frac_coords.tobytes())
        if shell_key not in shells:
            shells[shell_key] = ref_struct.get_neighbors(bulk_site, r=4.5)
        all_neigh = shells[shell_key]
        if not all_neigh:
            return []
        min_dist = min(neigh.nn_distance for neigh in all_neigh)
        bulk_neighbors = [neigh for neigh in all_neigh if neigh.nn_distance <= 1.15 * min_dist]
        ideal_vectors = []
        for neigh in bulk_neighbors:
            vec = neigh.coords - bulk_site.coords
            ln = float(np.linalg.norm(vec))
            if ln > 1e-8:
                ideal_vectors.append(vec / ln)
        actual_vectors = []
        neighbor_ids = pt_tree.query_ball_point(pts[j], r=4.5)
        for act_idx in neighbor_ids:
            if act_idx == j:
                continue
            rc = pc(symbols[j], symbols[act_idx])
            if rc <= 0:
                continue
            if float(np.linalg.norm(pts[act_idx] - pts[j])) <= rc + 1e-12:
                vec = pts[act_idx] - pts[j]
                ln = float(np.linalg.norm(vec))
                if ln > 1e-8:
                    actual_vectors.append(vec / ln)
        vacant_vectors = []
        for t_k in ideal_vectors:
            is_occupied = False
            for v_a in actual_vectors:
                if float(np.dot(v_a, t_k)) > 0.90:
                    is_occupied = True
                    break
            if not is_occupied:
                vacant_vectors.append(t_k)
        return vacant_vectors
    except Exception:
        return []


def _trial_ligand_addition_score(
    symbols: List[str],
    pts: NDArray[np.float64],
    charges: Dict[str, int],
    ligand: str,
    pair_cuts: Optional[PairCuts],
    new_pos: NDArray[np.float64],
    *,
    host_idx: int,
    cn_before: NDArray[np.int_],
    pt_tree: cKDTree,
    bulk_map: Optional[Dict[str, int]] = None,
    max_search_cut: float = 5.0,
    ref_struct = None,
) -> Tuple[int, int, int, int]:
    """
    Score a proposed ligand placement by the local CN gain it creates on nearby
    positive cations. Returns:
      (score, host_gain, touched_cations, overcoord_penalty)
    """
    host_pos = pts[host_idx]
    local_cut = max(4.5, float(max_search_cut))

    score = 0
    host_gain = 0
    touched = 0
    over_penalty = 0
    neighbor_ids = pt_tree.query_ball_point(np.asarray(new_pos, float), r=local_cut)
    for j in neighbor_ids:
        sj = symbols[j]
        if charges.get(sj, 0) <= 0:
            continue
        dist = float(np.linalg.norm(pts[j] - new_pos))
        rc = _pair_cut_calibrated(sj, ligand, pair_cuts)
        if dist > rc:
            continue

        # Cone directional filter to prevent spillover/false overcoordination penalties on adjacent fully-coordinated cations
        if j != host_idx and ref_struct is not None:
            vacant_dirs = _get_vacant_directions_for_site(j, symbols, pts, ref_struct, pt_tree)
            u_j = (new_pos - pts[j]) / (dist + 1e-12)
            if not any(float(np.dot(u_j, t_k)) > 0.80 for t_k in vacant_dirs):
                continue

        before = int(cn_before[j])
        after = before + 1
        if after != before:
            touched += 1
        bulk_target = int(bulk_map.get(sj, after) if bulk_map is not None else after)
        before_clamped = min(before, bulk_target)
        after_clamped = min(after, bulk_target)
        gain = max(0, after_clamped - before_clamped)
        if j == host_idx:
            host_gain = gain
        score += 6 * gain
        if after > bulk_target:
            over = after - bulk_target
            over_penalty += over
            score -= 8 * over

    # Prefer placements that touch multiple nearby cations and do not just
    # rebalance the host atom in isolation.
    score += 2 * max(0, touched - 1)
    # Tiny bias toward staying close to the host when scores are otherwise equal.
    score += int(round(10.0 / max(1.0, float(np.linalg.norm(np.asarray(new_pos, float) - host_pos)))))
    return score, host_gain, touched, over_penalty


def _neighbors(i: int, symbols: List[str], pts: NDArray[np.float64], pt_tree: Optional[cKDTree] = None) -> List[int]:
    if pt_tree is None:
        pt_tree = cKDTree(pts)
    
    uniq = set(symbols)
    max_rc = max(pc(symbols[i], s) for s in uniq) if uniq else 0.0
    if max_rc <= 0:
        return []
        
    idxs = pt_tree.query_ball_point(pts[i], r=max_rc)
    out: List[int] = []
    for j in idxs:
        if j == i:
            continue
        rc = pc(symbols[i], symbols[j])
        if rc <= 0:
            continue
        if np.linalg.norm(pts[j] - pts[i]) <= rc + 1e-12:
            out.append(j)
    return out


def _rows_with_element(symbols: List[str], elements) -> List[int]:
    """Indices i with symbols[i] in `elements`, ascending."""
    if not elements:
        return []
    lut_codes = [_ELEMENT_CODES[el] for el in elements]
    codes = np.fromiter(map(_ELEMENT_CODES.__getitem__, symbols), dtype=np.int32, count=len(symbols))
    lut = np.zeros(len(_ELEMENT_CODES), dtype=bool)
    lut[lut_codes] = True
    return np.flatnonzero(lut[codes]).tolist()


class _LazyTree:
    """cKDTree over pts, built on the first query (most passes never query it)."""

    def __init__(self, pts: NDArray[np.float64]):
        self._pts = np.array(pts, dtype=float)
        self._tree: Optional[cKDTree] = None

    def query_ball_point(self, *args, **kwargs):
        if self._tree is None:
            self._tree = cKDTree(self._pts)
        return self._tree.query_ball_point(*args, **kwargs)


def _flatten_hits(hits_all) -> Tuple[NDArray[np.intp], NDArray[np.intp]]:
    """(query index, hit index) pairs from a batched query_ball_point result."""
    lengths = np.fromiter((len(h) for h in hits_all), dtype=np.intp, count=len(hits_all))
    flat = np.fromiter(itertools.chain.from_iterable(hits_all), dtype=np.intp, count=int(lengths.sum()))
    return np.repeat(np.arange(len(hits_all), dtype=np.intp), lengths), flat


def _within(pts: NDArray[np.float64], i: NDArray[np.intp], j: NDArray[np.intp], limit: NDArray[np.float64]) -> NDArray[np.bool_]:
    """np.linalg.norm(pts[j] - pts[i]) <= limit for each pair, as the scalar loop computed it."""
    d = np.sqrt(np.sum((pts[j] - pts[i]) ** 2, axis=1))
    ok = d <= limit
    for k in np.flatnonzero(np.abs(d - limit) < _SCREEN_EPS):
        ok[k] = np.linalg.norm(pts[j[k]] - pts[i[k]]) <= limit[k]
    return ok


def _any_within(
    pts: NDArray[np.float64],
    q_idx: NDArray[np.intp],
    q_type: NDArray[np.intp],
    r_idx: NDArray[np.intp],
    r_type: NDArray[np.intp],
    limits: NDArray[np.float64],
    max_r: float,
) -> NDArray[np.bool_]:
    """
    For each query atom q_idx[a]: does a ball query of radius max_r around it
    find a reference atom r_idx[b] with np.linalg.norm(pts[r] - pts[q]) <=
    limits[q_type[a], r_type[b]]? On the C++ kernel, pairs within EPS of their
    limit are settled with the same ball query and norm.
    """
    hit = np.zeros(len(q_idx), dtype=bool)
    if len(q_idx) == 0 or len(r_idx) == 0:
        return hit
    if _native.KERNELS is not None:
        counts, undecided = _native.KERNELS.cross_counts(
            np.ascontiguousarray(pts[q_idx]), np.ascontiguousarray(q_type, dtype=np.int32),
            np.ascontiguousarray(pts[r_idx]), np.ascontiguousarray(r_type, dtype=np.int32),
            np.ascontiguousarray(limits, dtype=np.float64), _native.EPS,
        )
        hit = counts > 0
        for a, b in undecided.tolist():
            if hit[a]:
                continue
            q, r = q_idx[a], r_idx[b]
            if (cKDTree(pts[[r]]).query_ball_point(pts[q], r=max_r)
                    and np.linalg.norm(pts[r] - pts[q]) <= limits[q_type[a], r_type[b]]):
                hit[a] = True
        return hit
    a, b = _flatten_hits(cKDTree(pts[r_idx]).query_ball_point(pts[q_idx], r=max_r))
    within = _within(pts, q_idx[a], r_idx[b], limits[q_type[a], r_type[b]])
    hit[a[within]] = True
    return hit


def _ligand_protected_cation_mask(
    symbols: List[str],
    pts: NDArray[np.float64],
    charges: Dict[str, int],
    ligand: str,
    pair_cuts: Optional[PairCuts],
    candidates: Optional[List[int]] = None,
) -> NDArray[np.bool_]:
    """
    Cations bound to a ligand. With `candidates`, only those atoms are
    evaluated (the rest stay False).
    """
    protected = np.zeros(len(symbols), dtype=bool)
    lig_idx = _rows_with_element(symbols, {ligand})
    if candidates is None:
        cat_idx = _rows_with_element(symbols, {el for el in set(symbols) if charges.get(el, 0) > 0})
    else:
        cat_idx = [i for i in candidates if charges.get(symbols[i], 0) > 0]
    if not lig_idx or not cat_idx:
        return protected

    # The query radius follows every cation species present, as before.
    cat_elems = sorted(el for el in set(symbols) if charges.get(el, 0) > 0)
    type_of = {el: k for k, el in enumerate(cat_elems)}
    limits = np.array([[_pair_cut_calibrated(el, ligand, pair_cuts) + 1e-6] for el in cat_elems], float)
    max_rc = max(_pair_cut_calibrated(el, ligand, pair_cuts) for el in cat_elems)
    cat_arr = np.asarray(cat_idx, dtype=np.intp)
    hit = _any_within(
        pts, cat_arr, np.array([type_of[symbols[i]] for i in cat_idx], dtype=np.intp),
        np.asarray(lig_idx, dtype=np.intp), np.zeros(len(lig_idx), dtype=np.intp),
        limits, max_rc + 1e-6,
    )
    protected[cat_arr[hit]] = True
    return protected


def _prune_orphan_ligands(
    symbols: List[str],
    pts: NDArray[np.float64],
    charges: Dict[str, int],
    ligand: str,
    pair_cuts: Optional[PairCuts],
    *,
    verbose: bool = True,
    atom_regions: Optional[List[int]] = None,
) -> Tuple[List[str], NDArray[np.float64], int]:
    lig_idx = _rows_with_element(symbols, {ligand})
    cat_idx = _rows_with_element(symbols, {el for el in set(symbols) if charges.get(el, 0) > 0})
    if not lig_idx or not cat_idx:
        orphan_idx = lig_idx
    else:
        cat_elems = sorted({symbols[i] for i in cat_idx})
        type_of = {el: k for k, el in enumerate(cat_elems)}
        limits = np.array([[_pair_cut_calibrated(ligand, el, pair_cuts) + 1e-6 for el in cat_elems]], float)
        max_rc = max(_pair_cut_calibrated(ligand, el, pair_cuts) for el in cat_elems)
        lig_arr = np.asarray(lig_idx, dtype=np.intp)
        has_host = _any_within(
            pts, lig_arr, np.zeros(len(lig_idx), dtype=np.intp),
            np.asarray(cat_idx, dtype=np.intp), np.array([type_of[symbols[j]] for j in cat_idx], dtype=np.intp),
            limits, max_rc + 1e-6,
        )
        orphan_idx = [int(i) for i in lig_arr[~has_host]]
    if not orphan_idx:
        return symbols, pts, 0

    keep = np.ones(len(symbols), dtype=bool)
    keep[orphan_idx] = False
    before = _total_Q(symbols, charges)
    symbols = [s for s, k in zip(symbols, keep) if k]
    pts = pts[keep]
    if atom_regions is not None:
        atom_regions[:] = [r for r, k in zip(atom_regions, keep) if k]
    after = _total_Q(symbols, charges)
    if verbose:
        print(f"prune orphan {ligand}: removed {len(orphan_idx)} unbound ligand(s) | Q:{before:+d}→{after:+d}")
    return symbols, pts, len(orphan_idx)


def _get_uv(frames: List[Plane], fid: int, idx: int, pts: NDArray[np.float64], cache: UVCache) -> Tuple[float, float]:
    key = (fid, int(idx))
    if key in cache:
        return cache[key]
    uv = _plane_uv(frames, fid, pts[int(idx)])
    cache[key] = uv
    return uv


def _drop_framework_orphans(
    symbols: List[str],
    pts: NDArray[np.float64],
    charges: Dict[str, int],
    ligand: str,
    pair_cuts: Optional[PairCuts],
    removed_elem: str,
    removed_at: NDArray[np.float64],
    *,
    verbose: bool = True,
    atom_regions: Optional[List[int]] = None,
) -> Tuple[List[str], NDArray[np.float64]]:
    """
    Multi-cation cores only (ABX3): after a framework cation (Pb2+) is
    removed, its anions of the placeholder's charge (Br-) that no longer bond
    to any framework cation go with it, so the removal takes out a neutral
    PbBr2-like unit instead of leaving Br- held only by Cs+. Binary cores
    return unchanged.
    """
    if not _tern.multi_cation(symbols + [removed_elem], charges, ligand):
        return symbols, pts
    if removed_elem not in _tern.framework_cations(symbols + [removed_elem], charges, ligand):
        return symbols, pts
    rc = max((_pair_cut_calibrated(removed_elem, a, pair_cuts)
              for a in _tern.relabel_anions(charges, ligand) | {ligand}), default=3.5)
    orph = _tern.orphan_relabel_anions(symbols, pts, charges, ligand, pair_cuts, near=removed_at, near_r=rc + 0.1)
    if not orph:
        return symbols, pts
    before = _total_Q(symbols, charges)
    gone = [symbols[j] for j in orph]
    symbols, pts = _tern.drop_atoms(symbols, pts, orph, atom_regions)
    if verbose:
        print(f"   ↳ removed {len(orph)} {'/'.join(sorted(set(gone)))} left without a {removed_elem} "
              f"| Q:{before:+d}→{_total_Q(symbols, charges):+d}")
    return symbols, pts


# ---------- PRIORITY 1: swap native surface anions with CN<=2 to ligand X- ----------
def _priority1_swap_undercoord_anions_once(
    symbols: List[str],
    pts: NDArray[np.float64],
    frames: List[Plane],
    mem: List[List[int]],
    cn_bi: NDArray[np.int_],
    charges: Dict[str, int],
    ligand: str,
    surf_tol: float,
    uv_cache: UVCache,
    *, verbose: bool = True,
    pt_tree: Optional[cKDTree] = None,
    lattice_substitution_ledger: Optional[List[dict]] = None,
) -> Tuple[bool, List[str], NDArray[np.float64]]:
    # Native anions only: not the ligand, and not of the ligand's charge (those
    # are already X-type terminators, so a swap would only change the element).
    swappable = {el for el, v in charges.items() if v < 0 and el != ligand and v != charges.get(ligand, 0)}
    for i in _rows_with_element(symbols, swappable):
        s = symbols[i]
        if int(cn_bi[i]) > 2:
            continue
        if not mem[i]:
            continue
        # avoid creating new CN<3 cations
        harmful = False
        for j in _neighbors(i, symbols, pts, pt_tree=pt_tree):
            if charges.get(symbols[j], 0) <= 0:
                continue
            if int(cn_bi[j]) <= 3:
                harmful = True
                break
        if harmful:
            continue
        before = _total_Q(symbols, charges)
        old = symbols[i]
        if lattice_substitution_ledger is not None:
            host_idx = [
                j for j in _neighbors(i, symbols, pts, pt_tree=pt_tree)
                if charges.get(symbols[j], 0) > 0
            ]
            lattice_substitution_ledger.append({
                "position": pts[i].tolist(),
                "symbol": ligand,
                "host_positions": [pts[j].tolist() for j in host_idx],
                "host_symbols": [symbols[j] for j in host_idx],
                "replaced_element": old,
                "mechanism": "charge_balance",
            })
        symbols[i] = ligand
        after = _total_Q(symbols, charges)
        if verbose:
            print(f"swap {old}#{i} (CN<=2) → {ligand} | Q:{before:+d}→{after:+d}")
        return True, symbols, pts  # single action per iteration
    return False, symbols, pts


# ---------- PRIORITY 2: remove surface cations with CN<=2 ----------
def _priority2_remove_low_cn_cation_once(
    symbols: List[str],
    pts: NDArray[np.float64],
    frames: List[Plane],
    mem: List[List[int]],
    cn_bi: NDArray[np.int_],
    charges: Dict[str, int],
    surf_tol: float,
    uv_taken: Dict[int, List[Tuple[float, float]]],
    edit_count_facet: Dict[int, int],
    uv_cache: UVCache,
    ligand: str,
    pair_cuts: Optional[PairCuts],
    *,
    verbose: bool = True,
    stack_passivation: bool = False,
    region_masks: Optional[List[NDArray[np.bool_]]] = None,
    region_removals: Optional[Dict[int, int]] = None,
    atom_regions: Optional[List[int]] = None,
    prepass_mode: str = "standard",
    prepass_min_cn_terrace: int = 2,
    prepass_min_cn_edge: int = 2,
    prepass_min_cn_vertex: int = 2,
    role_ignore_planes: Optional[Collection[int]] = None,
    lattice_substitution_ledger: Optional[List[dict]] = None,
    min_cn_by_species: Optional[Dict[str, Tuple[int, int, int]]] = None,
) -> Tuple[bool, List[str], NDArray[np.float64]]:
    use_stack = stack_passivation
    cands: List[Tuple] = []
    edges_by_facet = verts_by_facet = None
    edge_tol = max(0.25 * surf_tol, 0.35)
    vertex_tol = max(0.75 * surf_tol, 0.75)
    if prepass_mode == "role-aware":
        try:
            edges_by_facet, verts_by_facet = _intersections_geometry(frames)
        except Exception:
            edges_by_facet = verts_by_facet = None
    inc_all = _incident_facets_all(pts, frames, surf_tol)
    for i in inc_all.rows:
        s = symbols[i]
        if charges.get(s, 0) <= 0:
            continue

        inc = inc_all[i]

        cation_cn = int(cn_bi[i])
        role = 0
        if prepass_mode == "role-aware":
            # Planes of families with no Wulff face touch the dot only at edges and
            # corners; their degenerate faces give no role ({111} facets only).
            role_inc = role_planes(inc, role_ignore_planes, frames)
            fid_for_role = min(role_inc, key=lambda fid: _tie(frames[fid][1] - float(np.dot(pts[i], frames[fid][0]))))
            if edges_by_facet is not None and verts_by_facet is not None:
                _role_name, role = _role_by_geometry(
                    i, fid_for_role, pts, frames, edges_by_facet, verts_by_facet, edge_tol, vertex_tol
                )
            else:
                m_count = len(role_inc)
                role = 0 if m_count == 1 else (1 if m_count == 2 else 2)
            if role == 0:
                min_cn = prepass_min_cn_terrace
            elif role == 1:
                min_cn = prepass_min_cn_edge
            else:
                min_cn = prepass_min_cn_vertex
        else:
            min_cn = 3
        if min_cn_by_species and s in min_cn_by_species:
            min_cn = min_cn_by_species[s][role]

        if cation_cn >= min_cn:
            continue

        depths = [(fid, frames[fid][1] - float(np.dot(pts[i], frames[fid][0]))) for fid in inc]
        fid, depth = min(depths, key=lambda t: _tie(t[1]))
        inc_count = len(inc)
        role_rank = 2 if inc_count >= 3 else (1 if inc_count == 2 else 0)
        uv = _get_uv(frames, fid, i, pts, uv_cache)
        taken = uv_taken.get(fid, [])
        if taken:
            from math import hypot
            dmin = min(hypot(uv[0]-u, uv[1]-v) for (u, v) in taken)
        else:
            dmin = float("inf")
        if use_stack:
            reg = _atom_region_index(i, region_masks, atom_regions)
            reg_count = region_removals.get(reg, 0) if region_removals is not None else 0
            cands.append((reg_count, role_rank, -dmin, depth, fid, i))
        else:
            cands.append((role_rank, -dmin, depth, fid, i))

    if not cands:
        return False, symbols, pts

    if use_stack:
        cands.sort(key=lambda t: (t[0], -t[1], _tie(t[2]), _tie(t[3]), t[5]))
        _reg, role_rank, _negdmin, depth, fid, i = cands[0]
    else:
        cands.sort(key=lambda t: (-t[0], _tie(t[1]), _tie(t[2]), t[4]))
        role_rank, _negdmin, depth, fid, i = cands[0]

    q_cat = int(charges.get(symbols[i], 0))
    q_now = _total_Q(symbols, charges)
    if use_stack and q_cat > 0 and q_now - q_cat < 0:
        cn_now = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
        for _r, _rr, _nd, _dp, _f, alt_i in cands:
            ok, pts = _try_q_neutral_cation_removal_bundle(
                symbols, pts, frames, charges, ligand, surf_tol, pair_cuts,
                uv_taken, edit_count_facet, mem, cn_now, alt_i,
                region_masks=region_masks, region_removals=region_removals,
                atom_regions=atom_regions, verbose=verbose,
                lattice_substitution_ledger=lattice_substitution_ledger,
            )
            if ok:
                cn2 = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
                # A native anion with the ligand's charge (Cl in CsPbCl3 with a Br
                # placeholder) is already an X-type terminator: swapping it only
                # changes the element, so only higher-charge anions convert.
                native_anions = {el for el, v in charges.items()
                                 if v < 0 and el != ligand and v != charges.get(ligand, 0)}
                inc_now = _incident_facets_all(pts, frames, surf_tol)
                for j in _rows_with_element(symbols, native_anions):
                    if not inc_now[j]:
                        continue
                    if int(cn2[j]) < 3:
                        old = symbols[j]
                        if lattice_substitution_ledger is not None:
                            host_idx = [
                                h for h in _bond_neighbor_indices(j, symbols, pts, pair_cuts)
                                if charges.get(symbols[h], 0) > 0
                            ]
                            lattice_substitution_ledger.append({
                                "position": pts[j].tolist(),
                                "symbol": ligand,
                                "host_positions": [pts[h].tolist() for h in host_idx],
                                "host_symbols": [symbols[h] for h in host_idx],
                                "replaced_element": old,
                                "mechanism": "charge_balance",
                            })
                        symbols[j] = ligand
                        if verbose:
                            print(f"stabilize: swap {old}#{j} → {ligand} (neighbor CN<3)")
                return True, symbols, pts
        return False, symbols, pts

    before = _total_Q(symbols, charges)
    if verbose:
        print(f"remove {symbols[i]}#{i} (CN={int(cn_bi[i])}, role={ROLE_ORDER_VEU[role_rank]}, facet={fid}, depth={depth:.2f} Å)")
    _record_uv_allfacets(i, pts, frames, surf_tol, uv_taken, edit_count_facet)
    reg_removed = _atom_region_index(i, region_masks, atom_regions)
    removed_at = pts[i].copy()
    removed_elem = symbols.pop(i)
    pts = np.delete(pts, i, axis=0)
    if atom_regions is not None:
        atom_regions.pop(i)
    symbols, pts, _ = _prune_orphan_ligands(
        symbols, pts, charges, ligand, pair_cuts, verbose=verbose, atom_regions=atom_regions
    )
    symbols, pts = _drop_framework_orphans(
        symbols, pts, charges, ligand, pair_cuts, removed_elem, removed_at,
        verbose=verbose, atom_regions=atom_regions,
    )
    if use_stack and region_removals is not None:
        region_removals[reg_removed] = region_removals.get(reg_removed, 0) + 1
    after = _total_Q(symbols, charges)
    if verbose:
        print(f"   ↳ Q:{before:+d}→{after:+d} (removed {removed_elem})")

    # stabilization: convert native anions (not ligand) that dropped to CN<3 → ligand
    cn2 = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
    # A native anion with the ligand's charge (Cl in CsPbCl3 with a Br
    # placeholder) is already an X-type terminator: swapping it only
    # changes the element, so only higher-charge anions convert.
    native_anions = {el for el, v in charges.items()
                     if v < 0 and el != ligand and v != charges.get(ligand, 0)}
    inc_now = _incident_facets_all(pts, frames, surf_tol)
    for j in _rows_with_element(symbols, native_anions):
        if not inc_now[j]:
            continue
        if int(cn2[j]) < 3:
            old = symbols[j]
            bQ = _total_Q(symbols, charges)
            if lattice_substitution_ledger is not None:
                host_idx = [
                    h for h in _bond_neighbor_indices(j, symbols, pts, pair_cuts)
                    if charges.get(symbols[h], 0) > 0
                ]
                lattice_substitution_ledger.append({
                    "position": pts[j].tolist(),
                    "symbol": ligand,
                    "host_positions": [pts[h].tolist() for h in host_idx],
                    "host_symbols": [symbols[h] for h in host_idx],
                    "replaced_element": old,
                    "mechanism": "charge_balance",
                })
            symbols[j] = ligand
            aQ = _total_Q(symbols, charges)
            if verbose:
                print(f"stabilize: swap {old}#{j} → {ligand} (neighbor CN<3) | Q:{bQ:+d}→{aQ:+d}")
    return True, symbols, pts


# ---------- PRIORITY 3A: Q<0 — swap stable anions (CN>=3) using V→E→U + FPS ----------
def _collect_anion_candidates_flat(
    symbols: List[str],
    pts: NDArray[np.float64],
    planes: List[Plane],
    charges: Dict[str, int],
    ligand: str,
    surf_tol: float,
    pair_cuts: Optional[PairCuts],
    *,
    ignore_deficit: bool = False,
) -> List[dict]:
    outer, subl = collect_anion_candidates(
        symbols, pts, planes, charges, ligand, surf_tol, verbose=False,
        pair_cuts=pair_cuts, ignore_deficit=ignore_deficit,
    )
    return list(outer) if len(outer) > 0 else list(outer) + list(subl)


def _refresh_uv_spacing(
    lead: List[dict],
    frames: List[Plane],
    pts: NDArray[np.float64],
    uv_taken: Dict[int, List[Tuple[float, float]]],
    uv_cache: UVCache,
) -> None:
    """
    r["dmin_uv"]: in-plane distance from candidate r to the nearest site
    already taken on its facet (inf if none).  One array per facet gives the
    distances; candidates within 1e-9 Å of the largest spacing (the only ones
    that can win) get the exact math.hypot minimum, the rest keep the array
    value, which stays below the winner's.
    """
    from math import hypot
    by_fid: Dict[int, List[Tuple[dict, Tuple[float, float]]]] = defaultdict(list)
    for r in lead:
        fid = int(r.get("fid", -1))
        idx = int(r.get("idx", -1))
        if fid < 0 or idx < 0:
            continue
        uv = _get_uv(frames, fid, idx, pts, uv_cache)
        if uv_taken.get(fid):
            by_fid[fid].append((r, uv))
        else:
            r["dmin_uv"] = float("inf")
    rows = []
    for fid, items in by_fid.items():
        T = np.asarray(uv_taken[fid], float)
        U = np.asarray([uv for _r, uv in items], float)
        D = np.hypot(U[:, :1] - T[None, :, 0], U[:, 1:] - T[None, :, 1])
        rows.extend((r, uv, fid, dm, drow) for (r, uv), dm, drow in zip(items, D.min(axis=1).tolist(), D))
    if not rows:
        return
    # A candidate on a facet with nothing taken yet (inf) beats every finite one.
    top = max(dm for _r, _uv, _fid, dm, _d in rows)
    if any(r.get("dmin_uv") == float("inf") for r in lead):
        top = float("inf")
    for r, uv, fid, dm, drow in rows:
        if dm >= top - 1e-9:
            taken = uv_taken[fid]
            r["dmin_uv"] = min(hypot(uv[0] - taken[k][0], uv[1] - taken[k][1])
                               for k in np.flatnonzero(drow <= dm + 1e-9).tolist())
        else:
            r["dmin_uv"] = dm


def _priority3_balance_negative_q(
    symbols: List[str],
    pts: NDArray[np.float64],
    frames: List[Plane],
    planes_raw: List[Plane],
    mem: List[List[int]],
    cn_bi: NDArray[np.int_],
    charges: Dict[str, int],
    ligand: str,
    surf_tol: float,
    uv_taken: Dict[int, List[Tuple[float, float]]],
    edit_count_facet: Dict[int, int],
    uv_cache: UVCache,
    pair_cuts: Optional[PairCuts],
    *, verbose: bool = True,
    stack_passivation: bool = False,
    lattice_substitution_ledger: Optional[List[dict]] = None,
) -> Tuple[bool, List[str], NDArray[np.float64]]:
    cand = _collect_anion_candidates_flat(
        symbols, pts, planes_raw, charges, ligand, surf_tol, pair_cuts,
        ignore_deficit=stack_passivation,
    )
    # A native anion with the ligand's charge (Br- with a Cl- placeholder)
    # would only change element: the swap cannot move Q, so it is no move.
    relabel = _tern.relabel_anions(charges, ligand)
    if relabel:
        cand = [c for c in cand if symbols[int(c.get("idx", -1))] not in relabel]
    if not cand:
        return False, symbols, pts

    # prefer CN=3, then 4, then 5+
    for cn_target in (3, 4, 5, 6):
        subset = [c for c in cand if int(c.get("cn", 0)) == cn_target]
        if not subset:
            continue
        # role V->E->U (higher is better: vertex>edge>unique), then spacing,
        # then shallower; the first of equals (to 1e-6 Å, _tie) wins. Only the leading role
        # group can win, so the spacing is refreshed against the global
        # uv_taken for that group alone.
        top_role = max(int(r.get("role_rank", 0)) for r in subset)
        lead = [r for r in subset if int(r.get("role_rank", 0)) == top_role]
        _refresh_uv_spacing(lead, frames, pts, uv_taken, uv_cache)
        picked = max(lead, key=lambda r: (_tie(float(r.get("dmin_uv", 0.0))), -_tie(float(r.get("depth", 0.0)))))
        i = int(picked.get("idx", -1))
        fid = int(picked.get("fid", -1))
        if i < 0 or fid < 0:
            continue
        old = symbols[i]
        if old == ligand:
            continue
        before = _total_Q(symbols, charges)
        if lattice_substitution_ledger is not None:
            # Same convention as prepass_surface_cleanup's CN==2 swap.
            host_idx = [
                j for j in _bond_neighbor_indices(i, symbols, pts, pair_cuts)
                if charges.get(symbols[j], 0) > 0
            ]
            lattice_substitution_ledger.append({
                "position": pts[i].tolist(),
                "symbol": ligand,
                "host_positions": [pts[j].tolist() for j in host_idx],
                "host_symbols": [symbols[j] for j in host_idx],
                "replaced_element": old,
                "mechanism": "charge_balance",
            })
        symbols[i] = ligand
        after = _total_Q(symbols, charges)
        _record_uv_allfacets(i, pts, frames, surf_tol, uv_taken, edit_count_facet)
        if verbose:
            role_idx = int(picked.get("role_rank", 0))
            role_name = ROLE_ORDER_VEU[role_idx]
            depth = float(picked.get("depth", 0.0))
            print(f"swap {old}#{i} (CN={cn_target}, {role_name}, facet={fid}, depth={depth:.2f} Å) → {ligand} | Q:{before:+d}→{after:+d}")
        # single action per call
        return True, symbols, pts
    return False, symbols, pts


# ---------- PRIORITY 3B: Q>0 — remove cations (outer-only; V>E>U; CN tiers) ----------
def _priority3_balance_positive_q_remove(
    symbols: List[str],
    pts: NDArray[np.float64],
    frames: List[Plane],
    planes_raw: List[Plane],
    mem: List[List[int]],
    cn_bi: NDArray[np.int_],
    charges: Dict[str, int],
    surf_tol: float,
    uv_taken: Dict[int, List[Tuple[float, float]]],
    edit_count_facet: Dict[int, int],
    uv_cache: UVCache,
    ligand: str,
    pair_cuts: Optional[PairCuts],
    positive_q_strategy_selector: Optional[Callable[[int, str, NDArray[np.float64]], Optional[str]]] = None,
    *, verbose: bool = True,
    atom_regions: Optional[List[int]] = None,
    cif_path: Optional[str] = None,
    lattice_substitution_ledger: Optional[List[dict]] = None,
    a_site_only: bool = False,
    removed_xyz: Optional[List[NDArray[np.float64]]] = None,
) -> Tuple[bool, List[str], NDArray[np.float64]]:
    """
    `a_site_only` (multi-cation cores, ABX3): only outer cations of the lowest
    charge (Cs+) whose charge fits Q; nothing else. They go by site role
    (vertex, then edge, then facet), and within a role the one farthest from
    the A cations already removed (sum of 1/d in 3D over `removed_xyz`, which
    this call extends), then CN. Without it, the general order over all outer
    cations.
    """
    outer_thr = 0.35 * surf_tol
    true_bulk_cn = derive_true_bulk_cn_from_cif(cif_path, charges, pair_cuts=pair_cuts) if cif_path else None
    bulk_map = bulk_cn_opposite_by_interior(symbols, pts, planes_raw, surf_tol, charges, pair_cuts=pair_cuts, true_bulk_cn=true_bulk_cn)

    cands_by_cn: Dict[int, List[Tuple[int, float, float, int, int, int]]] = {}
    a_sites = _tern.a_site_cations(symbols, charges, ligand) if a_site_only else set()
    q_now = _total_Q(symbols, charges)
    inc_all = _incident_facets_all(pts, frames, surf_tol)
    surface_cations = [i for i in inc_all.rows if charges.get(symbols[i], 0) > 0]
    if a_site_only:
        surface_cations = [i for i in surface_cations
                           if symbols[i] in a_sites and int(charges[symbols[i]]) <= q_now]
    protected = _ligand_protected_cation_mask(symbols, pts, charges, ligand, pair_cuts, candidates=surface_cations)
    # ABX3: an A cation is outer when it sits on the dot's own envelope
    # (convex hull of every atom), not by its depth below the facet planes.
    # A Cs at a truncated tip sticks out beyond every Pb and halide yet lies
    # below the {111} planes; a Cs under a PbBr2-terminated face is inside
    # the hull and stays (that face takes added halide).
    hull_depth = None
    if a_site_only and surface_cations:
        try:
            from scipy.spatial import ConvexHull
            P_all = np.asarray(pts, float)
            eq = ConvexHull(P_all).equations
            hull_depth = {i: float(-np.max(eq[:, :3] @ P_all[i] + eq[:, 3])) for i in surface_cations}
        except Exception:
            hull_depth = None
    for i in surface_cations:
        s = symbols[i]
        if positive_q_strategy_selector is not None:
            if positive_q_strategy_selector(i, s, pts[i]) != "remove":
                continue
        if protected[i]:
            continue
        inc = inc_all[i]
        depths = [(fid, frames[fid][1] - float(np.dot(pts[i], frames[fid][0]))) for fid in inc]
        fid, depth = min(depths, key=lambda t: _tie(t[1]))
        if hull_depth is not None:
            depth = max(0.0, hull_depth[i])
        shell = "outer" if depth < outer_thr else "sublayer"
        if shell != "outer":
            continue
        ci = int(cn_bi[i])
        tgt = int(bulk_map.get(s, ci))
        deficit = tgt - ci
        inc_count = len(inc)
        role_rank = 2 if inc_count >= 3 else (1 if inc_count == 2 else 0)  # V>E>U for removal
        cands_by_cn.setdefault(ci, []).append((role_rank, 0.0, depth, fid, i, deficit))

    if not cands_by_cn:
        return False, symbols, pts

    if a_site_only:
        # Role first, then 3D spacing to the earlier removals: on a cube the
        # 24 edge Cs all tie on the facet-uv spacing below, and the index
        # tie-break then empties one edge.
        def repulsion(i: int) -> float:
            if not removed_xyz:
                return 0.0
            return float(sum(1.0 / max(float(np.linalg.norm(pts[i] - r)), 1e-6) for r in removed_xyz))
        flat = [(t, ci) for ci, lst in cands_by_cn.items() for t in lst]
        flat.sort(key=lambda tc: (-tc[0][0], round(repulsion(tc[0][4]), 4), tc[1], _tie(tc[0][2]), tc[0][4]))
        t0, ci0 = flat[0]
        cands_by_cn = {ci0: [t0]}

    def neg_dmin_of(t):
        """-(distance in facet uv to the nearest earlier edit), the spacing term."""
        _rr, _nd, _dp, fid, i, _df = t
        uv = _get_uv(frames, fid, i, pts, uv_cache)
        taken = uv_taken.get(fid, [])
        if taken:
            from math import hypot
            return -min(hypot(uv[0]-u, uv[1]-v) for (u, v) in taken)
        return -float("inf")

    for cn_tier in sorted(cands_by_cn.keys()):  # 1 -> 2 -> 3 -> ...
        lst = cands_by_cn[cn_tier]
        # Order: deficit desc, role desc, spacing desc, depth, index. The
        # spacing term is only needed for the leading deficit/role group.
        lead = max((t[5], t[0]) for t in lst)
        lst = [(t[0], neg_dmin_of(t)) + t[2:] for t in lst if (t[5], t[0]) == lead]
        lst.sort(key=lambda t: (-t[5], -t[0], _tie(t[1]), _tie(t[2]), t[4]))
        role_rank, neg_dmin, depth, fid, i, deficit = lst[0]

        before = _total_Q(symbols, charges)
        role_name = ROLE_ORDER_VEU[role_rank]
        if verbose:
            print(f"remove {symbols[i]}#{i} (CN={cn_tier}, role={role_name}, facet={fid}, shell=outer, depth={depth:.2f} Å, deficit={deficit})")
        _record_uv_allfacets(i, pts, frames, surf_tol, uv_taken, edit_count_facet)
        removed_at = pts[i].copy()
        if removed_xyz is not None:
            removed_xyz.append(removed_at)
        removed_elem = symbols.pop(i)
        pts = np.delete(pts, i, axis=0)
        if atom_regions is not None:
            atom_regions.pop(i)
        symbols, pts, _ = _prune_orphan_ligands(
            symbols, pts, charges, ligand, pair_cuts, verbose=verbose, atom_regions=atom_regions
        )
        symbols, pts = _drop_framework_orphans(
            symbols, pts, charges, ligand, pair_cuts, removed_elem, removed_at,
            verbose=verbose, atom_regions=atom_regions,
        )
        after = _total_Q(symbols, charges)
        if verbose:
            print(f"   ↳ Q:{before:+d}→{after:+d} (removed {removed_elem})")

        # Post-stabilization: native anions (not ligand) that dropped to CN<3 → ligand
        cn2 = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
        # A native anion with the ligand's charge (Cl in CsPbCl3 with a Br
        # placeholder) is already an X-type terminator: swapping it only
        # changes the element, so only higher-charge anions convert.
        native_anions = {el for el, v in charges.items()
                         if v < 0 and el != ligand and v != charges.get(ligand, 0)}
        inc_now = _incident_facets_all(pts, frames, surf_tol)
        for j in _rows_with_element(symbols, native_anions):
            if not inc_now[j]:
                continue
            if int(cn2[j]) < 3:
                old = symbols[j]
                bQ = _total_Q(symbols, charges)
                if lattice_substitution_ledger is not None:
                    # Same convention as prepass_surface_cleanup's CN==2 swap.
                    host_idx = [
                        h for h in _bond_neighbor_indices(j, symbols, pts, pair_cuts)
                        if charges.get(symbols[h], 0) > 0
                    ]
                    lattice_substitution_ledger.append({
                        "position": pts[j].tolist(),
                        "symbol": ligand,
                        "host_positions": [pts[h].tolist() for h in host_idx],
                        "host_symbols": [symbols[h] for h in host_idx],
                        "replaced_element": old,
                        "mechanism": "charge_balance",
                    })
                symbols[j] = ligand
                aQ = _total_Q(symbols, charges)
                if verbose:
                    print(f"stabilize: swap {old}#{j} → {ligand} (neighbor CN<3) | Q:{bQ:+d}→{aQ:+d}")
        return True, symbols, pts

    return False, symbols, pts


# ---------- PRIORITY 3C: Q>0 — add anion ligands (outer-only; UNIQUE>EDGE>VERTEX) ----------
def _scaffold_planes(
    symbols: List[str],
    pts: NDArray[np.float64],
    planes: List[Plane],
    ligand: str,
) -> Optional[List[Plane]]:
    """
    The facet planes refit through the outermost native atoms, ignoring the
    passivating ligand. None when no ligand sits outside the native scaffold
    (the planes would not move).

    After the prepass has swapped an outer anion layer to ligand, the planes
    pass through those ligand atoms and the cations under them lie a full
    layer below the surface, out of reach of the outer-shell gates.
    """
    mask = np.array([s != ligand for s in symbols], dtype=bool)
    if not mask.any() or mask.all():
        return None
    scaffold = np.asarray(pts, float)[mask]
    refit = [(n, float(np.max(scaffold @ n) + 1e-5)) for n, _d in planes]
    if all(abs(d_new - float(d_old)) < 1e-3 for (_n, d_new), (_m, d_old) in zip(refit, planes)):
        return None
    return refit


def _scaffold_positive_q_add_once(
    symbols: List[str],
    pts: NDArray[np.float64],
    planes: List[Plane],
    charges: Dict[str, int],
    ligand: str,
    surf_tol: float,
    uv_taken: Dict[int, List[Tuple[float, float]]],
    edit_count_facet: Dict[int, int],
    add_count_facet: Dict[int, int],
    host_taken: Dict[int, int],
    pair_cuts: Optional[PairCuts],
    *,
    verbose: bool,
    include_sublayer: bool,
    stack_passivation: bool,
    atom_regions: Optional[List[int]],
    region_masks: Optional[List[NDArray[np.bool_]]],
    cif_path: Optional[str],
    positive_q_strategy_selector: Optional[Callable[[int, str, NDArray[np.float64]], Optional[str]]] = None,
    ledger: Optional[List[dict]] = None,
) -> Tuple[bool, List[str], NDArray[np.float64]]:
    """
    Q>0 with every remove/add candidate exhausted: retry the ligand addition
    with the planes refit to the native scaffold, so the under-coordinated
    cations under a ligand layer (zinc-blende {100} cube edges after the
    prepass turned the outer anions into ligand) count as outer sites.
    Only reached where the build would otherwise halt charged.
    """
    refit = _scaffold_planes(symbols, pts, planes, ligand)
    if refit is None:
        return False, symbols, pts
    if verbose:
        print("[strategy] Q>0 exhausted → retry ligand addition on planes refit to the native scaffold")
    return _priority3_balance_positive_q_add(
        symbols, pts, _build_facet_frames(refit), refit, _facet_memberships(pts, refit, surf_tol),
        coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts), charges, ligand, surf_tol,
        uv_taken, edit_count_facet, add_count_facet, host_taken, {}, pair_cuts,
        positive_q_strategy_selector=positive_q_strategy_selector,
        verbose=verbose,
        include_sublayer=include_sublayer,
        stack_passivation=stack_passivation,
        atom_regions=atom_regions,
        region_masks=region_masks,
        cif_path=cif_path,
        ledger=ledger,
    )


def _priority3_balance_positive_q_add(
    symbols: List[str],
    pts: NDArray[np.float64],
    frames: List[Plane],
    planes_raw: List[Plane],
    mem: List[List[int]],
    cn_bi: NDArray[np.int_],
    charges: Dict[str, int],
    ligand: str,
    surf_tol: float,
    uv_taken: Dict[int, List[Tuple[float, float]]],
    edit_count_facet: Dict[int, int],
    add_count_facet: Dict[int, int],
    host_taken: Dict[int, int],
    uv_cache: UVCache,
    pair_cuts: Optional[PairCuts],
    positive_q_strategy_selector: Optional[Callable[[int, str, NDArray[np.float64]], Optional[str]]] = None,
    *, verbose: bool = True,
    include_sublayer: bool = False,
    stack_passivation: bool = False,
    atom_regions: Optional[List[int]] = None,
    region_masks: Optional[List[NDArray[np.bool_]]] = None,
    cif_path: Optional[str] = None,
    ledger: Optional[List[dict]] = None,
) -> Tuple[bool, List[str], NDArray[np.float64]]:
    # gather candidates; include_sublayer=True expands search to sublayer atoms
    true_bulk_cn = derive_true_bulk_cn_from_cif(cif_path, charges, pair_cuts=pair_cuts) if cif_path else None
    bulk_map = bulk_cn_opposite_by_interior(symbols, pts, planes_raw, surf_tol, charges, pair_cuts=pair_cuts, true_bulk_cn=true_bulk_cn)
    pt_tree = cKDTree(np.asarray(pts, float))
    ref_struct = None
    if cif_path:
        try:
            from pymatgen.core import Structure
            ref_struct = Structure.from_file(cif_path)
        except Exception as e:
            if verbose:
                print(f"[debug:add] Reference CIF load failed for template directions: {e}. Using outward normals only.")
    # Binary zinc-blende (II-VI / III-V) single-material dots get the
    # zinc-blende site policy (mu3/mu2/mu1); every material uses the
    # deterministic, facet-balanced selection when lattice sites exist.
    zb_pair = None
    if ref_struct is not None and not stack_passivation:
        from .facet_reconstruction import _zincblende_binary
        zb_pair = _zincblende_binary(ref_struct, charges, ligand)
        if zb_pair is not None and {sym for sym in symbols if sym != ligand} != set(zb_pair):
            zb_pair = None
    edges_by_facet = verts_by_facet = None
    edge_tol = max(0.25 * surf_tol, 0.35)
    vertex_tol = max(0.75 * surf_tol, 0.75)
    try:
        edges_by_facet, verts_by_facet = _intersections_geometry(frames)
    except Exception:
        edges_by_facet = verts_by_facet = None
    sites = _collect_cation_sites(
        symbols, pts, planes_raw, charges, surf_tol, pair_cuts=pair_cuts,
        outer_only=not include_sublayer, allow_shared=True,
        include_sublayer=include_sublayer,
        cn_bi=cn_bi,
        bulk_cn=bulk_map,
        frames=frames if edges_by_facet is not None and verts_by_facet is not None else None,
        edges_by_facet=edges_by_facet,
        verts_by_facet=verts_by_facet,
        edge_tol=edge_tol,
        vertex_tol=vertex_tol,
    )
    if positive_q_strategy_selector is not None:
        sites = [
            rec for rec in sites
            if positive_q_strategy_selector(rec[0], symbols[rec[0]], pts[rec[0]]) == "add"
        ]
    total_sites = len(sites)
    if verbose:
        d1 = sum(1 for rec in sites if rec[3] == 1)
        u = sum(1 for rec in sites if rec[4] == 0)
        e = sum(1 for rec in sites if rec[4] == 1)
        v = sum(1 for rec in sites if rec[4] == 2)
        facets = len(set(rec[5] for rec in sites))
        print(f"[summary:add] sites={total_sites} | def1={d1}, def>1={total_sites-d1} | U/E/V={u}/{e}/{v} | facets={facets}")
    if not sites:
        return False, symbols, pts

    # Partition by deficit (support any positive integer). Build ordered deficit tiers: [1] + sorted(>1)
    by_def: Dict[int, List[Tuple[int, np.ndarray, float, int, int, int]]] = defaultdict(list)
    for (i, n_out, depth_min, dft, role_rank, fid) in sites:
        if dft >= 1:
            by_def[dft].append((i, n_out, depth_min, dft, role_rank, fid))
    if not by_def:
        return False, symbols, pts
    # Prioritize largest deficit first for physical structural stability
    # Shared ligand-site selector (builder.ligand_sites): one set of rules for
    # every material and for the reconstruction; lowest CN first is handled
    # inside, so all under-coordinated hosts are passed at once.
    if ref_struct is not None:
        from .ligand_sites import select_ligand_sites

        q_now = _total_Q(symbols, charges)
        n_max = max(1, int(q_now // abs(charges.get(ligand, 1))))
        position_ok = None
        if stack_passivation and not include_sublayer:
            position_ok = lambda pos: _ligand_position_allowed(pos, symbols, pts, ligand)
        rec_of = {rec[0]: rec for rec in sites}
        picks = select_ligand_sites(
            symbols, pts,
            host_deficit={i: int(rec[3]) for i, rec in rec_of.items()},
            n_needed=n_max, struct=ref_struct, charges=charges, ligand=ligand,
            pair_cuts=pair_cuts, planes=planes_raw, surf_tol=surf_tol, zb_pair=zb_pair,
            bulk_map=bulk_map, position_ok=position_ok,
            min_ligand_dist=1.8 if include_sublayer else 3.0,
        )
        if picks:
            mu_count: Dict[int, int] = defaultdict(int)
            for rank_num, c in enumerate(picks, start=1):
                primary_host = c["hosts"][0]
                cn_before = int(cn_bi[primary_host])
                new_idx = len(symbols)
                symbols.append(ligand)
                pts = np.vstack([pts, c["pos"]])
                if ledger is not None:
                    ledger.append({
                        "atom_indices": [new_idx],
                        "anchor_local_idx": 0,
                        "host_env_indices": list(c["hosts"]),
                        "position": pts[new_idx].tolist(),
                        "symbol": ligand,
                        "host_positions": [pts[h].tolist() for h in c["hosts"]],
                        "host_symbols": [symbols[h] for h in c["hosts"]],
                        "mechanism": "charge_balance",
                    })
                if atom_regions is not None:
                    atom_regions.append(_atom_region_index(primary_host, region_masks, atom_regions))
                _record_uv_allfacets(primary_host, pts, frames, surf_tol, uv_taken, edit_count_facet)
                inc = _incident_facets(primary_host, pts, frames, surf_tol) or [rec_of[primary_host][5]]
                for add_fid in inc:
                    add_count_facet[add_fid] = add_count_facet.get(add_fid, 0) + 1
                for h in c["hosts"]:
                    host_taken[h] = host_taken.get(h, 0) + 1
                mu_count[c["mu"]] += 1
                if verbose:
                    print(
                        f"  [batch:add] rank #{rank_num}: place {ligand} mu{c['mu']} on "
                        f"{symbols[primary_host]}#{primary_host} (CN={cn_before}, facet={c['facet']}, "
                        f"deficit={rec_of[primary_host][3]})"
                    )
            mu_txt = ", ".join(f"mu{k}={v}" for k, v in sorted(mu_count.items(), reverse=True))
            print(
                f"[batch:add] Added {len(picks)} '{ligand}' ligand(s) in this pass ({mu_txt}) | "
                f"Q: {q_now:+d} → {_total_Q(symbols, charges):+d}"
            )
            return True, symbols, pts

    ordered_defs = sorted(by_def.keys(), reverse=True)

    # Try deficits in descending order; within each, try roles VERTEX(2)→EDGE(1)→UNIQUE(0)
    for def_tier in ordered_defs:
        pool = by_def.get(def_tier, [])
        if not pool:
            continue
        if verbose:
            print(f"[summary:add:pick] chosen_deficit={def_tier} | pool={len(pool)}")

        # Eligibility must follow the current CN deficit. A CN=2 edge/vertex
        # that already received one ligand can still be CN=3 and legitimately
        # need one more ligand; comparing previous additions against the
        # recomputed deficit incorrectly suppresses that second repair.
        sub = list(pool)
        if not sub:
            continue

        # Score each host by its best physically allowed ligand placement.
        # 1. Pre-compute strict missing bond vectors for hosts in this tier
        sub_mask = np.zeros(len(symbols), dtype=bool)
        for (i, n_out, depth_min, dft, role_rank, fid) in sub:
            sub_mask[i] = True

        strict_missing = {}
        if ref_struct is not None:
            try:
                strict_missing = compute_strict_missing_bond_vectors(
                    symbols,
                    pts,
                    charges,
                    pair_cuts,
                    ref_struct,
                    sub_mask,
                    planes_raw,
                    surf_tol,
                )
            except Exception as e:
                if verbose:
                    print(f"[debug:add] compute_strict_missing_bond_vectors failed for host tier: {e}. Falling back to outward normal.")

        # 2. Pre-compute unified CIF-Intersection virtual sites for this tier
        sub_records = {rec[0]: rec for rec in sub}
        host_candidates_map = defaultdict(list)

        merged_cif_sites = []
        if ref_struct is not None:
            try:
                merged_cif_sites = compute_cif_virtual_sites(
                    symbols,
                    pts,
                    charges,
                    pair_cuts,
                    ref_struct,
                    sub_mask,
                    planes_raw,
                    surf_tol,
                )
            except Exception as e:
                if verbose:
                    print(f"[debug:add] compute_cif_virtual_sites failed for host tier: {e}. Falling back to standard normal.")

        if merged_cif_sites:
            # We have exact crystallographic virtual sites (single and bridges)
            for site in merged_cif_sites:
                new_pos = site["pos"]
                hosts = site["hosts"]
                multiplicity = site["multiplicity"]
                # Use the first host as the primary scoring host
                primary_host = hosts[0]
                rec = sub_records.get(primary_host)
                if rec is None:
                    continue
                u_vec = site["u_vecs"][primary_host]
                
                host_candidates_map[primary_host].append({
                    "pos": new_pos,
                    "u_vec": u_vec,
                    "placed_via_bulk": True,
                    "is_bridge": (multiplicity >= 2),
                    "record": rec,
                })
        else:
            # Fallback to standard host-centered candidates along outward normal
            for (i, n_out, depth_min, dft, role_rank, fid) in sub:
                try:
                    rc = pc(symbols[i], ligand)
                    offset = (0.95 * rc) if rc > 0 else 2.5
                except Exception:
                    offset = 2.5
                
                u_vec = n_out / (float(np.linalg.norm(n_out)) + 1e-12)
                pos = pts[i] + u_vec * offset
                
                host_candidates_map[i].append({
                    "pos": pos,
                    "u_vec": u_vec,
                    "placed_via_bulk": False,
                    "is_bridge": False,
                    "record": (i, n_out, depth_min, dft, role_rank, fid),
                    "offset": offset,
                })

        # 3. Evaluate all candidates from all hosts in sub
        all_valid_candidates = []
        for primary_host, cands in host_candidates_map.items():
            for cand in cands:
                new_pos = cand["pos"]
                u_vec = cand["u_vec"]
                placed_via_bulk = cand["placed_via_bulk"]
                is_bridge = cand["is_bridge"]
                (i_rec, n_out, depth_min, dft, role_rank, fid) = cand["record"]
                offset = cand.get("offset", float(np.linalg.norm(new_pos - pts[primary_host])))

                if stack_passivation and not include_sublayer and not _ligand_position_allowed(new_pos, symbols, pts, ligand):
                    continue

                score, host_gain, touched, over_penalty = _trial_ligand_addition_score(
                    symbols,
                    pts,
                    charges,
                    ligand,
                    pair_cuts,
                    new_pos,
                    host_idx=primary_host,
                    cn_before=cn_bi,
                    pt_tree=pt_tree,
                    bulk_map=bulk_map,
                    max_search_cut=max(4.5, abs(_pair_cut_calibrated(symbols[primary_host], ligand, pair_cuts)) + 1.0),
                    ref_struct=ref_struct,
                )

                # Multi-cation repair bonus
                cn3_repaired = 0
                local_cut = max(4.5, float(abs(_pair_cut_calibrated(symbols[primary_host], ligand, pair_cuts)) + 1.0))
                neighbor_ids = pt_tree.query_ball_point(np.asarray(new_pos, float), r=local_cut)
                for j in neighbor_ids:
                    sj = symbols[j]
                    if charges.get(sj, 0) <= 0:
                        continue
                    dist = float(np.linalg.norm(pts[j] - new_pos))
                    rc = _pair_cut_calibrated(sj, ligand, pair_cuts)
                    if dist > rc:
                        continue
                    before = int(cn_bi[j])
                    bulk_target = int(bulk_map.get(sj, before + 1) if bulk_map is not None else before + 1)
                    if before == bulk_target - 1:
                        cn3_repaired += 1
                
                if cn3_repaired >= 2:
                    score += 20 * (cn3_repaired - 1)

                inc_facets = _incident_facets(primary_host, pts, frames, surf_tol)
                add_side_count = (
                    float(np.mean([add_count_facet.get(f, 0) for f in inc_facets]))
                    if inc_facets else 0.0
                )
                edit_side_count = (
                    float(np.mean([edit_count_facet.get(f, 0) for f in inc_facets]))
                    if inc_facets else 0.0
                )
                side_balance = -(add_side_count + 0.25 * edit_side_count)

                uv = _get_uv(frames, fid, primary_host, pts, uv_cache)
                repair_rank = max(int(cn3_repaired), int(touched))
                cand_rec = {
                    "repair_rank": repair_rank,
                    "score": score,
                    "host_gain": host_gain,
                    "touched": touched,
                    "role_rank": role_rank,
                    "side_balance": side_balance,
                    "fid": fid,
                    "pos": new_pos,
                    "u_vec": u_vec,
                    "placed_via_bulk": placed_via_bulk,
                    "inc_facets_key": tuple(sorted(inc_facets)),
                    "add_side_count": add_side_count,
                    "edit_side_count": edit_side_count,
                    "offset": offset,
                    "dft_val": dft,
                    "primary_host": primary_host,
                    "depth_min": depth_min
                }
                all_valid_candidates.append(cand_rec)

        if not all_valid_candidates:
            continue

        # Dynamic 3D Farthest Point Sampling (FPS) Min-Max Batch Selection
        q_initial = _total_Q(symbols, charges)
        ligand_q_change = abs(charges.get(ligand, 1))
        max_to_add = max(1, int(q_initial // ligand_q_change))

        # 1. Identify pre-existing ligand positions to calculate distance to
        ligand_indices = [idx for idx, s in enumerate(symbols) if s == ligand]
        existing_ligand_pts = pts[ligand_indices] if ligand_indices else np.zeros((0, 3))

        committed_positions = []
        committed_hosts = set()
        batch_to_place = []

        d_exclude = 1.8 if include_sublayer else 3.0

        # Group candidates by (repair_rank, score) to prioritize structural deficits and chemical scores,
        # allowing different roles (vertex, edge, unique) with the same score to be evaluated together on equal footing
        tiers = defaultdict(list)
        for c in all_valid_candidates:
            tiers[(c["repair_rank"], c["score"])].append(c)

        # Process tiers in descending order (highest repair_rank, highest score first)
        sorted_tier_keys = sorted(tiers.keys(), reverse=True)

        for rep_rank, scr in sorted_tier_keys:
            candidates = tiers[(rep_rank, scr)]

            # Seeded shuffle of candidates in this tier to break absolute coordination ties uniformly
            import random
            random.Random(42).shuffle(candidates)

            # Initialize dynamic 3D dmin for each candidate relative to existing and already committed ligands
            for c in candidates:
                pos = c["pos"]
                dmin_val = float("inf")
                if len(existing_ligand_pts) > 0:
                    dmin_val = min(dmin_val, float(np.min(np.linalg.norm(existing_ligand_pts - pos, axis=1))))
                if committed_positions:
                    dmin_val = min(dmin_val, float(np.min(np.linalg.norm(np.asarray(committed_positions) - pos, axis=1))))
                c["dmin_3d"] = dmin_val

            # Greedy Min-Max Farthest Point Selection Loop
            while candidates:
                if len(batch_to_place) >= max_to_add:
                    break

                # Pick candidate: if it is the very first one in the batch, pick a random safe candidate
                # to avoid absolute center clustering bias, otherwise pick the one with maximum dmin_3d
                if len(committed_positions) == 0:
                    best_idx = None
                    for idx, c in enumerate(candidates):
                        if c["dmin_3d"] >= d_exclude:
                            best_idx = idx
                            break
                    if best_idx is None:
                        # No candidate is safe from steric exclusion
                        break
                else:
                    best_idx = max(range(len(candidates)), key=lambda idx: _tie(candidates[idx]["dmin_3d"]))
                
                best_cand = candidates[best_idx]

                # Steric exclusion limit: stop if the best available site is too close to placed ligands
                if best_cand["dmin_3d"] < d_exclude:
                    break

                # Commit!
                new_pos = best_cand["pos"]
                primary_host = best_cand["primary_host"]

                committed_positions.append(new_pos)
                committed_hosts.add(primary_host)
                
                # Store candidate along with its global batch order rank
                batch_to_place.append((len(batch_to_place) + 1, best_cand))
                candidates.pop(best_idx)

                # Dynamically update dmin_3d for all remaining candidates in this tier
                for c in candidates:
                    dist_to_new = float(np.linalg.norm(c["pos"] - new_pos))
                    c["dmin_3d"] = min(c["dmin_3d"], dist_to_new)

        if not batch_to_place:
            continue

        q_initial = _total_Q(symbols, charges)
        num_added = len(batch_to_place)

        for rank_num, best_cand in batch_to_place:
            primary_host = best_cand["primary_host"]
            new_pos = best_cand["pos"]
            fid = best_cand["fid"]
            inc_facets_key = best_cand["inc_facets_key"]
            role_rank = best_cand["role_rank"]
            dft_val = best_cand["dft_val"]
            score = best_cand["score"]
            offset = best_cand["offset"]
            dmin_3d = best_cand["dmin_3d"]
            depth_min = best_cand["depth_min"]

            host_elem = symbols[primary_host]
            cn_before = int(cn_bi[primary_host])

            new_idx = len(symbols)
            symbols.append(ligand)
            pts = np.vstack([pts, new_pos])
            if ledger is not None:
                ledger.append({
                    "atom_indices": [new_idx],
                    "anchor_local_idx": 0,
                    "host_env_indices": [primary_host],
                    "position": pts[new_idx].tolist(),
                    "symbol": ligand,
                    "host_positions": [pts[primary_host].tolist()],
                    "host_symbols": [symbols[primary_host]],
                    "mechanism": "charge_balance",
                })
            if atom_regions is not None:
                atom_regions.append(_atom_region_index(primary_host, region_masks, atom_regions))

            _record_uv_allfacets(primary_host, pts, frames, surf_tol, uv_taken, edit_count_facet)
            for add_fid in inc_facets_key:
                add_count_facet[add_fid] = add_count_facet.get(add_fid, 0) + 1
            if not inc_facets_key:
                add_count_facet[fid] = add_count_facet.get(fid, 0) + 1
            host_taken[primary_host] = host_taken.get(primary_host, 0) + 1

            if verbose:
                role_name = ROLE_ORDER_VEU[role_rank]
                print(
                    f"  [batch:add] rank #{rank_num}: place {ligand} on {host_elem}#{primary_host} "
                    f"(CN={cn_before}, role={role_name}, facet={fid}, deficit={dft_val}, score={score:.1f}, dmin_3d={dmin_3d:.2f}) at +{offset:.2f} Å"
                )

        q_final = _total_Q(symbols, charges)
        print(f"[batch:add] Added {num_added} '{ligand}' ligand(s) in this pass | Q: {q_initial:+d} → {q_final:+d}")
        return True, symbols, pts

    # If we reach here, we found no acceptable candidate in any tier
    return False, symbols, pts


def _experimental_exhausted_positive_q_fallback_once(
    symbols: List[str],
    pts: NDArray[np.float64],
    frames: List[Plane],
    planes_raw: List[Plane],
    cn_bi: NDArray[np.int_],
    charges: Dict[str, int],
    ligand: str,
    surf_tol: float,
    pair_cuts: Optional[PairCuts],
    *,
    verbose: bool = True,
    lattice_substitution_ledger: Optional[List[dict]] = None,
) -> Tuple[bool, List[str], NDArray[np.float64]]:
    """
    Last-resort experimental Q>0 move. It is intentionally separate from the
    normal priority stack and should only be called after existing remove/add
    candidates are exhausted.
    """
    q_before = _total_Q(symbols, charges)
    positive_charges = sorted({int(v) for v in charges.values() if int(v) > 0})
    max_cation_q = max(positive_charges) if positive_charges else 1
    if q_before > max_cation_q:
        if verbose:
            print(
                "[experimental] skip fallback: residual positive charge is too large "
                f"for a single cation/orphan-ligand cleanup (Q={q_before:+d})."
            )
        return False, symbols, pts

    def simulate_remove(idx: int):
        trial_symbols = list(symbols)
        trial_pts = pts.copy()
        removed = trial_symbols.pop(idx)
        trial_pts = np.delete(trial_pts, idx, axis=0)
        trial_symbols, trial_pts, n_orphan = _prune_orphan_ligands(
            trial_symbols, trial_pts, charges, ligand, pair_cuts, verbose=False
        )
        native_anions = {el for el, val in charges.items() if val < 0 and el != ligand}
        cn_after = coord_numbers_bipartite(trial_symbols, trial_pts, charges, pair_cuts=pair_cuts)
        swapped = 0
        swapped_logs: List[Tuple[int, str, int]] = []
        for j, sj in enumerate(list(trial_symbols)):
            if sj not in native_anions:
                continue
            cnj = int(cn_after[j])
            if cnj >= 3:
                continue
            old = trial_symbols[j]
            trial_symbols[j] = ligand
            swapped += 1
            swapped_logs.append((j, old, cnj))
        return removed, trial_symbols, trial_pts, n_orphan, swapped, swapped_logs

    cands = []
    edges_by_facet = verts_by_facet = None
    edge_tol = max(0.25 * surf_tol, 0.35)
    vertex_tol = max(0.75 * surf_tol, 0.75)
    try:
        edges_by_facet, verts_by_facet = _intersections_geometry(frames)
    except Exception:
        edges_by_facet = verts_by_facet = None
    inc_all = _incident_facets_all(pts, frames, surf_tol)
    for i in inc_all.rows:
        s = symbols[i]
        if charges.get(s, 0) <= 0:
            continue
        inc = inc_all[i]
        ci = int(cn_bi[i])
        if ci not in (3, 4):
            continue
        depths = [(fid, frames[fid][1] - float(np.dot(pts[i], frames[fid][0]))) for fid in inc]
        fid_min, depth = min(depths, key=lambda t: _tie(t[1]))
        inc_count = len(inc)
        role_rank = 2 if inc_count >= 3 else (1 if inc_count == 2 else 0)
        if edges_by_facet is not None and verts_by_facet is not None:
            _role_name, role_rank = _role_by_geometry(
                i, fid_min, pts, frames, edges_by_facet, verts_by_facet, edge_tol, vertex_tol
            )
        removed, trial_symbols, trial_pts, n_orphan, swapped, swapped_logs = simulate_remove(i)
        after = _total_Q(trial_symbols, charges)
        if after < 0:
            continue
        if abs(after) >= abs(q_before):
            continue
        cands.append((
            after,
            abs(after),
            -n_orphan,
            ci,
            -role_rank,
            depth,
            i,
            fid_min,
            tuple(sorted(inc)),
            removed,
            trial_symbols,
            trial_pts,
            n_orphan,
            swapped,
            swapped_logs,
        ))

    if not cands:
        return False, symbols, pts

    before = q_before
    cands.sort(key=lambda t: (t[1], t[0], t[3], t[4], t[5], t[6]))
    (
        after,
        _abs_after,
        _neg_n_orphan,
        cn_removed,
        _neg_role,
        depth,
        idx,
        fid_min,
        inc_key,
        removed,
        trial_symbols,
        trial_pts,
        n_orphan,
        swapped,
        swapped_logs,
    ) = cands[0]
    if verbose:
        print(
            "[experimental] Existing Q>0 balancing exhausted; "
            f"remove surface {removed}#{idx} "
            f"(CN={cn_removed}, role={ROLE_ORDER_VEU[-_neg_role]}, facet={fid_min}, "
            f"inc={list(inc_key)}, depth={depth:.2f} Å), "
            f"then remove {n_orphan} orphan {ligand} ligand(s)."
        )

    for j, old, cnj in swapped_logs:
        if verbose:
            print(f"[experimental] stabilize: swap {old}#{j} (CN={cnj}) → {ligand}")
        if lattice_substitution_ledger is not None:
            host_idx = [
                h for h in _bond_neighbor_indices(j, trial_symbols, trial_pts, pair_cuts)
                if charges.get(trial_symbols[h], 0) > 0
            ]
            lattice_substitution_ledger.append({
                "position": trial_pts[j].tolist(),
                "symbol": ligand,
                "host_positions": [trial_pts[h].tolist() for h in host_idx],
                "host_symbols": [trial_symbols[h] for h in host_idx],
                "replaced_element": old,
                "mechanism": "charge_balance",
            })

    if verbose:
        print(
            "[experimental] fallback move complete "
            f"| Q:{before:+d}→{after:+d}, orphan_ligands_removed={n_orphan}, "
            f"native_anions_swapped={swapped}"
        )
    return True, trial_symbols, trial_pts


def _optimize_ligand_distribution_at_neutrality(
    symbols: List[str],
    pts: NDArray[np.float64],
    frames: List[Plane],
    planes: List[Plane],
    cn_bi: NDArray[np.int_],
    charges: Dict[str, int],
    ligand: str,
    surf_tol: float,
    pair_cuts: Optional[PairCuts],
    *,
    verbose: bool = True,
    cif_path: Optional[str] = None,
    atom_regions: Optional[List[int]] = None,
    lattice_substitution_ledger: Optional[List[dict]] = None,
) -> Tuple[List[str], NDArray[np.float64]]:
    """
    Safely migrates existing ligands from fully-coordinated donor cations (CN >= T - 1 after removal)
    to highly undercoordinated acceptor cations (CN <= T - 2 before migration) to optimize overall surface stability.
    """
    true_bulk_cn = derive_true_bulk_cn_from_cif(cif_path, charges, pair_cuts=pair_cuts) if cif_path else None
    bulk_map = bulk_cn_opposite_by_interior(symbols, pts, planes, surf_tol, charges, pair_cuts=pair_cuts, true_bulk_cn=true_bulk_cn)
    
    ref_struct = None
    if cif_path:
        try:
            from pymatgen.core import Structure
            ref_struct = Structure.from_file(cif_path)
        except Exception as e:
            if verbose:
                print(f"[debug:migrate] Reference CIF load failed: {e}. Using outward normals.")

    def fitness_term(a: int, c: int) -> int:
        """Contribution of cation a with coordination c to the surface fitness."""
        T_a = int(bulk_map.get(symbols[a], 4))
        if c >= T_a:
            return 0
        return -1 if c == T_a - 1 else -10

    migration_count = 0

    while True:
        cn_current = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
        pt_tree = cKDTree(np.asarray(pts, float))
        min_spacing = _min_ligand_ligand_spacing(symbols, pts, ligand)

        acceptors = []
        for i, s in enumerate(symbols):
            if charges.get(s, 0) <= 0:
                continue
            T_i = int(bulk_map.get(s, 4))
            if int(cn_current[i]) <= T_i - 2:
                acceptors.append(i)

        if not acceptors:
            break

        ligand_indices = [idx for idx, s in enumerate(symbols) if s == ligand]
        if not ligand_indices:
            break

        # Everything below depends on the current structure only, not on
        # which ligand is tried, so it is computed once per pass:
        #   - each acceptor's single-host sites (recomputed for a ligand that
        #     is one of the acceptor's bonded neighbours, which the bond-
        #     direction test leaves out),
        #   - per site: the other ligands closer than the spacing limit and
        #     the cations that would gain a bond,
        # and a candidate's fitness change is summed over the atoms whose
        # coordination it changes (donor hosts and gaining cations).
        cation_elems = {el for el in set(symbols) if charges.get(el, 0) > 0}
        host_radius = max((_pair_cut_calibrated(el, ligand, pair_cuts) for el in cation_elems), default=0.0) + 1e-6
        lig_tree = cKDTree(np.asarray(pts[ligand_indices], float))
        n_unit = []
        for (n_f, d_f) in planes:
            ln_f = np.linalg.norm(n_f) + 1e-12
            n_unit.append(np.asarray(n_f, float) / ln_f)
        bulk_shell: Dict[int, object] = {}
        vacant_dirs_of: Dict[int, List[np.ndarray]] = {}

        def single_host_sites(i: int, exclude: int):
            """(sites of acceptor i, its bonded neighbours), as the per-ligand loop built them."""
            try:
                rc = pc(symbols[i], ligand)
                offset = (0.95 * rc) if rc > 0 else 2.5
            except Exception:
                offset = 2.5

            inc = _incident_facets(i, pts, frames, surf_tol)
            if not inc:
                # Deeper than surf_tol under every facet: not a surface
                # host, and no outward direction to place a ligand along.
                return [], set()

            vec = np.zeros(3, float)
            for fid in inc:
                vec += n_unit[fid]
            ln = np.linalg.norm(vec)
            n_out = n_unit[inc[0]] if ln < 1e-8 else (vec / ln)

            placed_via_bulk = False
            direction_pool = [n_out]
            bonded = set()
            if ref_struct is not None:
                try:
                    f_coord = ref_struct.lattice.get_fractional_coords(pts[i])
                    site_idx = int(np.argmin([
                        float(np.linalg.norm((site.frac_coords - f_coord + 0.5) % 1 - 0.5))
                        for site in ref_struct.sites
                    ]))
                    bulk_site = ref_struct.sites[site_idx]
                    if site_idx not in bulk_shell:
                        bulk_shell[site_idx] = ref_struct.get_neighbors(bulk_site, r=4.5)
                    all_neigh = bulk_shell[site_idx]
                    if all_neigh:
                        min_dist = min(neigh.nn_distance for neigh in all_neigh)
                        bulk_neighbors = [neigh for neigh in all_neigh if neigh.nn_distance <= 1.15 * min_dist]
                        ideal_vectors = []
                        for neigh in bulk_neighbors:
                            vec_ideal = neigh.coords - bulk_site.coords
                            ln_ideal = float(np.linalg.norm(vec_ideal))
                            if ln_ideal > 1e-8:
                                ideal_vectors.append(vec_ideal / ln_ideal)

                        actual_vectors = []
                        neighbor_ids = pt_tree.query_ball_point(pts[i], r=4.5)
                        for act_idx in neighbor_ids:
                            if act_idx == i:
                                continue
                            rc_neigh = pc(symbols[i], symbols[act_idx])
                            if rc_neigh <= 0:
                                continue
                            if float(np.linalg.norm(pts[act_idx] - pts[i])) <= rc_neigh + 1e-12:
                                bonded.add(act_idx)
                                if act_idx == exclude:
                                    continue
                                vec_act = pts[act_idx] - pts[i]
                                ln_act = float(np.linalg.norm(vec_act))
                                if ln_act > 1e-8:
                                    actual_vectors.append(vec_act / ln_act)

                        vacant_vectors = []
                        for t_k in ideal_vectors:
                            is_occupied = False
                            for v_a in actual_vectors:
                                if float(np.dot(v_a, t_k)) > 0.90:
                                    is_occupied = True
                                    break
                            if not is_occupied:
                                vacant_vectors.append(t_k)

                        if vacant_vectors:
                            direction_pool = vacant_vectors
                            placed_via_bulk = True
                except Exception:
                    pass

            sites = []
            for vec in direction_pool:
                ln_v = float(np.linalg.norm(vec))
                if ln_v > 1e-8:
                    sites.append({
                        "pos": pts[i] + (vec / ln_v) * offset,
                        "placed_via_bulk": placed_via_bulk,
                        "hosts": [i]
                    })
            return sites, bonded

        # acceptor pairs close enough to share a bridging site, in loop order
        acc_pts = np.asarray(pts[acceptors], float)
        near_pairs = sorted(cKDTree(acc_pts).query_pairs(4.5 + 1e-6)) if len(acceptors) > 1 else []
        near_pairs = [(a, b) for a, b in near_pairs
                      if not float(np.linalg.norm(pts[acceptors[a]] - pts[acceptors[b]])) > 4.5]

        def candidate_list(single):
            """Single-host sites in acceptor order, then the bridging sites."""
            out = [c for i in acceptors for c in single[i]]
            for a, b in near_pairs:
                i1, i2 = acceptors[a], acceptors[b]
                rc1 = pc(symbols[i1], ligand)
                rc2 = pc(symbols[i2], ligand)
                for c1 in single[i1]:
                    for c2 in single[i2]:
                        if float(np.linalg.norm(c1["pos"] - c2["pos"])) < 1.8:
                            p_bridge = (c1["pos"] + c2["pos"]) / 2.0
                            if float(np.linalg.norm(p_bridge - pts[i1])) <= rc1 + 0.15 and \
                               float(np.linalg.norm(p_bridge - pts[i2])) <= rc2 + 0.15:
                                out.append({
                                    "pos": p_bridge,
                                    "placed_via_bulk": c1["placed_via_bulk"] or c2["placed_via_bulk"],
                                    "hosts": [i1, i2]
                                })
            return out

        base_single = {}
        bonded_of = {}
        for i in acceptors:
            base_single[i], bonded_of[i] = single_host_sites(i, exclude=-1)
        base_candidates = candidate_list(base_single)

        def site_effect(cand):
            """(ligands too close to the site, cations that would gain a bond there)."""
            eff = cand.get("_effect")
            if eff is not None:
                return eff
            new_pos = cand["pos"]
            close = set()
            for k in lig_tree.query_ball_point(np.asarray(new_pos, float), r=min_spacing + 1e-6):
                other_l = ligand_indices[k]
                if float(np.linalg.norm(new_pos - pts[other_l])) < min_spacing - 1e-6:
                    close.add(other_l)
            gain = []
            local_cut = 5.0
            neighbor_ids = pt_tree.query_ball_point(np.asarray(new_pos, float), r=local_cut)
            for j in neighbor_ids:
                sj = symbols[j]
                if charges.get(sj, 0) <= 0:
                    continue
                dist = float(np.linalg.norm(pts[j] - new_pos))
                rc = _pair_cut_calibrated(sj, ligand, pair_cuts)
                if dist <= rc:
                    if ref_struct is not None:
                        if j not in vacant_dirs_of:
                            vacant_dirs_of[j] = _get_vacant_directions_for_site(j, symbols, pts, ref_struct, pt_tree)
                        vacant_dirs = vacant_dirs_of[j]
                        u_j = (new_pos - pts[j]) / (dist + 1e-12)
                        if not any(float(np.dot(u_j, t_k)) > 0.80 for t_k in vacant_dirs):
                            continue
                    gain.append(j)
            cand["_effect"] = eff = (close, gain)
            return eff

        best_migration = None
        best_delta_fit = 0

        for l_idx in ligand_indices:
            hosts = []
            for i in sorted(pt_tree.query_ball_point(pts[l_idx], r=host_radius)):
                s = symbols[i]
                if charges.get(s, 0) <= 0:
                    continue
                rc = _pair_cut_calibrated(s, ligand, pair_cuts)
                if float(np.linalg.norm(pts[i] - pts[l_idx])) <= rc + 1e-12:
                    hosts.append(i)

            if not hosts:
                continue

            safe_donor = True
            for h in hosts:
                T_h = int(bulk_map.get(symbols[h], 4))
                if int(cn_current[h]) - 1 < T_h - 1:
                    safe_donor = False
                    break

            if not safe_donor:
                continue

            touched = [i for i in acceptors if l_idx in bonded_of[i]]
            if touched:
                single = dict(base_single)
                for i in touched:
                    single[i] = single_host_sites(i, exclude=l_idx)[0]
                candidate_positions = candidate_list(single)
            else:
                candidate_positions = base_candidates

            for cand in candidate_positions:
                new_pos = cand["pos"]
                close, gain = site_effect(cand)
                if close - {l_idx}:
                    continue

                change: Dict[int, int] = defaultdict(int)
                for h in hosts:
                    change[h] -= 1
                for j in gain:
                    change[j] += 1
                delta_fit = 0
                for a, dc in change.items():
                    if dc:
                        c0 = int(cn_current[a])
                        delta_fit += fitness_term(a, c0 + dc) - fitness_term(a, c0)
                if delta_fit > best_delta_fit:
                    best_delta_fit = delta_fit
                    best_migration = (delta_fit, l_idx, new_pos, cand["hosts"], hosts)

        if best_migration is not None:
            delta_fit, l_idx, new_pos, host_list, donor_hosts = best_migration
            if verbose:
                donors_str = ", ".join(f"{symbols[d]}#{d} (CN={int(cn_current[d])})" for d in donor_hosts)
                acceptors_str = ", ".join(f"{symbols[a]}#{a} (CN={int(cn_current[a])})" for a in host_list)
                print(f"[passivation:migrate] Migrated ligand {ligand}#{l_idx} binding {donors_str} → {acceptors_str} (Delta Fitness: +{delta_fit})")
            pts[l_idx] = new_pos
            if lattice_substitution_ledger is not None:
                lattice_substitution_ledger.append({
                    "position": new_pos.tolist() if hasattr(new_pos, "tolist") else list(new_pos),
                    "symbol": symbols[l_idx],
                    "host_positions": [pts[h].tolist() for h in host_list],
                    "host_symbols": [symbols[h] for h in host_list],
                    "mechanism": "charge_balance",
                    "neutrality_redistributed": True,
                })
            migration_count += 1
        else:
            break

    if verbose and migration_count > 0:
        print(f"[passivation:migrate] Completed {migration_count} ligand migrations successfully.")
    
    return symbols, pts


# ---------- MASTER CONTROLLER ----------
def charge_balance_iterative(
    symbols: List[str],
    pts: NDArray[np.float64],
    charges: Dict[str, int],
    ligand: str,
    verbose: bool,
    planes: List[Plane],
    surf_tol: float,
    cif_path: str,
    *,
    positive_q_strategy: str = "remove",
    write_all: bool = False,
    prefix: str = "nc",
    include_sublayer: bool = False,
    experimental_exhausted_positive_q_fallback: bool = False,
    pair_cuts_override: Optional[PairCuts] = None,
    positive_q_strategy_by_z: Optional[Tuple[float, str, str]] = None,
    region_masks: Optional[List[NDArray[np.bool_]]] = None,
    stack_passivation: bool = False,
    prepass_mode: str = "standard",
    prepass_min_cn_terrace: int = 2,
    prepass_min_cn_edge: int = 2,
    prepass_min_cn_vertex: int = 2,
    prepass_role_ignore_planes: Optional[Collection[int]] = None,
    ledger: Optional[List[dict]] = None,
    lattice_substitution_ledger: Optional[List[dict]] = None,
    prepass_cn_mode: str = "absolute",
    prepass_min_cn_by_species: Optional[Dict[str, Tuple[int, int, int]]] = None,
    prepass_min_corners_by_species: Optional[Dict[str, Tuple[int, int, int]]] = None,
) -> Tuple[List[str], NDArray[np.float64]]:
    # Calibrate pair cuts from CIF once (robust bipartite ruler everywhere)
    pair_cuts = (
        pair_cuts_override
        if pair_cuts_override is not None
        else derive_pair_cuts_from_cif(cif_path, charges, safety=1.00)
    )
    # prepass_cn_mode "fraction": the three thresholds are fractions of each
    # cation's bulk CN from the CIF (Pb 6, Cs 12 in CsPbBr3), rounded up.
    min_cn_by_species = None
    if str(prepass_cn_mode).strip().lower() == "fraction":
        import math
        bulk = derive_true_bulk_cn_from_cif(cif_path, charges, pair_cuts=pair_cuts)
        fr = (float(prepass_min_cn_terrace), float(prepass_min_cn_edge), float(prepass_min_cn_vertex))
        if any(not (0.0 <= f <= 1.0) for f in fr):
            raise ValueError("prepass_cn_mode 'fraction' needs prepass_min_cn_* between 0 and 1")
        min_cn_by_species = {
            el: tuple(int(math.ceil(f * n - 1e-9)) for f in fr)
            for el, n in bulk.items() if charges.get(el, 0) > 0 and n > 0
        }
        if verbose:
            print("prepass CN thresholds (terrace/edge/vertex) from bulk fractions: "
                  + ", ".join(f"{el} {t}/{e}/{v}" for el, (t, e, v) in sorted(min_cn_by_species.items())))
    # Multi-cation cores (ABX3): the framework cation (Pb) keeps at least 3
    # halides (half an octahedron) at every site type, whatever the generic
    # terrace/edge/vertex thresholds (written for tetrahedral cations) say.
    # A recipe's prepass_min_cn_by_species overrides it.
    if _tern.multi_cation(symbols, charges, ligand) and prepass_mode != "none":
        min_cn_by_species = {**{el: (3, 3, 3) for el in _tern.framework_cations(symbols, charges, ligand)},
                             **(min_cn_by_species or {})}
    if prepass_min_cn_by_species:
        min_cn_by_species = {**(min_cn_by_species or {}),
                             **{el: tuple(int(x) for x in v) for el, v in prepass_min_cn_by_species.items()}}
    if min_cn_by_species:
        if verbose:
            print("prepass CN thresholds (terrace/edge/vertex) by species: "
                  + ", ".join(f"{el} {t}/{e}/{v}" for el, (t, e, v) in sorted(min_cn_by_species.items())))
    # Multi-cation cores (ABX3): every framework cation (Pb) shares at least
    # 3 corners of its octahedron with other framework cations (half an
    # octahedron anchored). Edge PbX2/PbX3 hanging on two corners and the
    # tips left on one go in the prepass. A cube corner shares exactly 3.
    min_corners_by_species = None
    corner_bulk_cn: Dict[str, int] = {}
    if _tern.multi_cation(symbols, charges, ligand) and prepass_mode != "none":
        fw = _tern.framework_cations(symbols, charges, ligand)
        min_corners_by_species = {el: (3, 3, 3) for el in fw}
        if prepass_min_corners_by_species:
            min_corners_by_species.update({el: tuple(int(x) for x in v)
                                           for el, v in prepass_min_corners_by_species.items()})
        min_corners_by_species = {el: v for el, v in min_corners_by_species.items() if any(v)} or None
        if min_corners_by_species:
            try:
                bulk = derive_true_bulk_cn_from_cif(cif_path, charges, pair_cuts=pair_cuts)
                corner_bulk_cn = {el: int(bulk.get(el, 0)) for el in min_corners_by_species}
            except Exception:
                corner_bulk_cn = {}
            if verbose:
                print("prepass shared-corner minimum (terrace/edge/vertex): "
                      + ", ".join(f"{el} {t}/{e}/{v}" for el, (t, e, v) in sorted(min_corners_by_species.items())))
    a_removed_xyz: List[NDArray[np.float64]] = []
    if verbose:
        # print a few key pairs if possible
        elems = sorted(set(symbols))
        hints = []
        for a in elems:
            for b in elems:
                if charges.get(a, 0) * charges.get(b, 0) < 0:
                    hints.append((a, b))
                    if len(hints) >= 4:
                        break
            if len(hints) >= 4:
                break
        pretty_print_pair_cuts(pair_cuts, pairs_hint=hints)
    # SAVE 1: Before Pre-Pass
    if write_all:
        write_xyz(f"{prefix}_01_before_prepass.xyz", symbols, center_coords(pts))

    region_removals: Dict[int, int] = defaultdict(int)
    atom_regions: Optional[List[int]] = None
    if stack_passivation and region_masks is not None:
        atom_regions = atom_regions_from_masks(len(symbols), region_masks)

    # Prepass cleanup (prints its own actions)
    n_cut = len(symbols)
    cut_state = (list(symbols), np.array(pts, float, copy=True),
                 list(atom_regions) if atom_regions is not None else None, dict(region_removals))
    symbols, pts, uv_taken, edit_count_facet = prepass_surface_cleanup(
        symbols, pts, planes, charges, ligand, surf_tol, pair_cuts=pair_cuts, verbose=verbose,
        stack_passivation=stack_passivation,
        region_masks=region_masks if stack_passivation else None,
        region_removals=region_removals if stack_passivation else None,
        atom_regions=atom_regions,
        prepass_mode=prepass_mode,
        prepass_min_cn_terrace=prepass_min_cn_terrace,
        prepass_min_cn_edge=prepass_min_cn_edge,
        prepass_min_cn_vertex=prepass_min_cn_vertex,
        role_ignore_planes=prepass_role_ignore_planes,
        lattice_substitution_ledger=lattice_substitution_ledger,
        min_cn_by_species=min_cn_by_species,
        min_corners_by_species=min_corners_by_species,
        corner_bulk_cn=corner_bulk_cn,
    )
    if min_corners_by_species and not any(s in min_corners_by_species for s in symbols):
        # Cuts this small (every Pb on the surface) have no framework left
        # under the shared-corner rule: run the prepass again without it.
        if verbose:
            print("prepass: the shared-corner rule would remove every "
                  f"{'/'.join(sorted(min_corners_by_species))}; rerun without it (cut too small for the rule)")
        symbols, pts = list(cut_state[0]), cut_state[1].copy()
        if atom_regions is not None:
            atom_regions[:] = cut_state[2]
        region_removals.clear(); region_removals.update(cut_state[3])
        symbols, pts, uv_taken, edit_count_facet = prepass_surface_cleanup(
            symbols, pts, planes, charges, ligand, surf_tol, pair_cuts=pair_cuts, verbose=verbose,
            stack_passivation=stack_passivation,
            region_masks=region_masks if stack_passivation else None,
            region_removals=region_removals if stack_passivation else None,
            atom_regions=atom_regions,
            prepass_mode=prepass_mode,
            prepass_min_cn_terrace=prepass_min_cn_terrace,
            prepass_min_cn_edge=prepass_min_cn_edge,
            prepass_min_cn_vertex=prepass_min_cn_vertex,
            role_ignore_planes=prepass_role_ignore_planes,
            lattice_substitution_ledger=lattice_substitution_ledger,
            min_cn_by_species=min_cn_by_species,
        )
    symbols, pts, _ = _prune_orphan_ligands(
        symbols, pts, charges, ligand, pair_cuts, verbose=verbose, atom_regions=atom_regions
    )
    # Multi-cation cores (ABX3) that come out of the cut negative: fill the
    # empty A sites next to the dot's anions, so charge balance reaches Q = 0
    # by removing A cations and never by adding halide. Binary cores skip.
    if (_tern.multi_cation(symbols, charges, ligand) and _total_Q(symbols, charges) < 0
            and prepass_mode != "none" and not stack_passivation):
        a_el = _tern.a_site_cations(symbols, charges, ligand)
        fill_cn = 3 if prepass_mode != "role-aware" else int(prepass_min_cn_terrace)
        if min_cn_by_species:
            fill_cn = max(min_cn_by_species.get(e, (fill_cn,))[0] for e in a_el)
        symbols, pts, _n_fill = _tern.fill_a_sites(
            symbols, pts, charges, ligand, pair_cuts, cif_path,
            min_cn=max(1, int(fill_cn)), verbose=verbose, atom_regions=atom_regions,
        )
    if not any(s != ligand for s in symbols):
        raise ValueError(
            f"surface prepass removed every native atom of the {n_cut}-atom cut "
            "(too small for these facets; no core left to passivate)"
        )
    # Update planes to reflect the new shrunk boundary of the nanocrystal after prepass
    # In rebalancing mode (prepass_mode == "none"), exclude passivating ligand atoms
    # from determining the boundary because they lie outside the scaffold.
    if prepass_mode == "none":
        scaffold_mask = np.array(symbols) != ligand
        scaffold_pts = pts[scaffold_mask] if np.any(scaffold_mask) else pts
    else:
        scaffold_pts = pts

    new_planes = []
    for n, d in planes:
        d_new = float(np.max(scaffold_pts @ n) + 1e-5)
        new_planes.append((n, d_new))
    planes = new_planes

    if write_all:
        write_xyz(f"{prefix}_02_after_prepass.xyz", symbols, center_coords(pts))

    add_count_facet: Dict[int, int] = defaultdict(int)
    host_taken: Dict[int, int] = {}
    positive_q_strategy_selector = None
    if positive_q_strategy_by_z is not None:
        z_cut, core_strategy, shell_strategy = positive_q_strategy_by_z
        core_strategy = str(core_strategy).strip().lower()
        shell_strategy = str(shell_strategy).strip().lower()
        valid = {"remove", "add", "skip", "none"}
        if core_strategy not in valid or shell_strategy not in valid:
            raise ValueError("positive_q_strategy_by_z strategies must be remove, add, skip, or none")

        def _selector(_idx: int, _sym: str, xyz: NDArray[np.float64]) -> Optional[str]:
            mode = core_strategy if float(xyz[2]) <= float(z_cut) else shell_strategy
            return None if mode in {"skip", "none"} else mode

        positive_q_strategy_selector = _selector

    has_saved_stabilized = False

    def _finish(
        symbols: List[str],
        pts: NDArray[np.float64],
    ) -> Tuple[List[str], NDArray[np.float64]]:
        symbols, pts, _ = _prune_orphan_ligands(
            symbols, pts, charges, ligand, pair_cuts, verbose=verbose, atom_regions=atom_regions
        )
        return symbols, pts

    # Cycle guard: the same (Q, atom count, ligand count) state recurring means
    # moves are being undone (e.g. added ligands pruned as orphans).
    seen_states: Dict[Tuple[int, int, int], int] = defaultdict(int)

    while True:
        # Shared per-iteration state (with robust bipartite CN)
        frames = _build_facet_frames(planes)
        mem = _facet_memberships(pts, planes, surf_tol)
        cn_bi = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
        pt_tree = _LazyTree(pts)
        uv_cache: UVCache = {}

        Q = _total_Q(symbols, charges)
        state = (Q, len(symbols), symbols.count(ligand))
        seen_states[state] += 1
        if seen_states[state] > 5:
            print(
                f"[halt] charge balance is cycling (Q={Q:+d}, {len(symbols)} atoms seen "
                f"{seen_states[state]} times); stopping. Check ligand/cation bond cutoffs."
            )
            return _finish(symbols, pts)
        if verbose:
            print(f"\n[loop] Q={Q:+d} — reassessing priorities...")

        # Priority 1
        progressed, symbols, pts = _priority1_swap_undercoord_anions_once(
            symbols, pts, frames, mem, cn_bi, charges, ligand, surf_tol, uv_cache, verbose=verbose,
            pt_tree=pt_tree,
            lattice_substitution_ledger=lattice_substitution_ledger,
        )
        if progressed:
            continue

        # Priority 2
        progressed, symbols, pts = _priority2_remove_low_cn_cation_once(
            symbols, pts, frames, mem, cn_bi, charges, surf_tol, uv_taken, edit_count_facet, uv_cache, ligand, pair_cuts, verbose=verbose,
            stack_passivation=stack_passivation,
            region_masks=region_masks if stack_passivation else None,
            region_removals=region_removals if stack_passivation else None,
            atom_regions=atom_regions,
            prepass_mode=prepass_mode,
            prepass_min_cn_terrace=prepass_min_cn_terrace,
            prepass_min_cn_edge=prepass_min_cn_edge,
            prepass_min_cn_vertex=prepass_min_cn_vertex,
            role_ignore_planes=prepass_role_ignore_planes,
            lattice_substitution_ledger=lattice_substitution_ledger,
            min_cn_by_species=min_cn_by_species,
        )
        if progressed:
            continue

        # ---> SAVE 3: Structurally Stabilized, Before Electrical Balancing <---
        if write_all and not has_saved_stabilized:
            write_xyz(f"{prefix}_03_stabilized_pre_Q.xyz", symbols, center_coords(pts))
            has_saved_stabilized = True

        # Electrical
        Q = _total_Q(symbols, charges)
        if Q == 0:
            symbols, pts, n_orphan = _prune_orphan_ligands(
                symbols, pts, charges, ligand, pair_cuts, verbose=verbose, atom_regions=atom_regions
            )
            if n_orphan:
                continue

            # Post-passivation ligand migration/redistribution to resolve highly undercoordinated sites
            symbols, pts = _optimize_ligand_distribution_at_neutrality(
                symbols, pts, frames, planes, cn_bi, charges, ligand, surf_tol, pair_cuts,
                verbose=verbose, cif_path=cif_path, atom_regions=atom_regions,
                lattice_substitution_ledger=lattice_substitution_ledger,
            )

            if stack_passivation:
                cn_check = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
                if _surface_low_cn_cations_remain(
                    symbols, pts, frames, cn_check, charges, surf_tol,
                    prepass_mode=prepass_mode,
                    prepass_min_cn_terrace=prepass_min_cn_terrace,
                    prepass_min_cn_edge=prepass_min_cn_edge,
                    prepass_min_cn_vertex=prepass_min_cn_vertex,
                    min_cn_by_species=min_cn_by_species,
                ):
                    if verbose:
                        print("[loop] Q=0 but surface low CN cations remain — continuing structural cleanup...")
                    continue
            if verbose:
                print("[done] Structural + electrical stability reached (Q=0, no CN≤2 on surface).")
            return _finish(symbols, pts)

        if Q < 0:
            if verbose:
                print("[strategy] Q<0 → swap stable anions (CN=3→4→5), V→E→U + FPS")
            progressed, symbols, pts = _priority3_balance_negative_q(
                symbols, pts, frames, planes, mem, cn_bi, charges, ligand, surf_tol, uv_taken, edit_count_facet, uv_cache,
                pair_cuts, verbose=verbose, stack_passivation=stack_passivation,
                lattice_substitution_ledger=lattice_substitution_ledger,
            )
            if progressed:
                continue
            # Fallback additions are only valid if the ligand charge moves Q
            # toward zero. For the common anion-ligand case, adding ligand
            # under Q<0 would make the structure more negative.
            if charges.get(ligand, 0) > 0:
                progressed, symbols, pts = _priority3_balance_positive_q_add(
                    symbols, pts, frames, planes, mem, cn_bi, charges, ligand, surf_tol,
                    uv_taken, edit_count_facet, add_count_facet, host_taken, uv_cache, pair_cuts, verbose=verbose,
                    include_sublayer=include_sublayer,
                    stack_passivation=stack_passivation,
                    atom_regions=atom_regions,
                    region_masks=region_masks if stack_passivation else None,
                    cif_path=cif_path,
                    ledger=ledger,
                )
                if progressed:
                    continue
            # Native anions of the ligand's charge (Br- with a Cl- placeholder)
            # cannot be swapped to move Q: remove the least-bound one, the one
            # with fewest framework bonds first. Cores whose anions differ in
            # charge from the ligand (II-VI, III-V) never get here with one.
            if _tern.relabel_anions(charges, ligand) & set(symbols) or (
                    _tern.multi_cation(symbols, charges, ligand) and ligand in symbols):
                surf = np.array([len(m) > 0 for m in mem], bool)
                j = _tern.least_bound_relabel_anion(symbols, pts, charges, ligand, pair_cuts, surf)
                if j is not None:
                    bQ = Q
                    gone = symbols[j]
                    symbols, pts = _tern.drop_atoms(symbols, pts, [j], atom_regions)
                    if verbose:
                        print(f"remove least-bound {gone}#{j} (same charge as {ligand}, no swap can move Q) "
                              f"| Q:{bQ:+d}→{_total_Q(symbols, charges):+d}")
                    continue
            if verbose:
                print("[halt] Q<0 but no valid swaps/additions remain. Consider revising facet energies or inputs.")
            return _finish(symbols, pts)

        # Q > 0
        if positive_q_strategy_selector is not None:
            if verbose:
                print("[strategy] Q>0 → region-aware positive_q_strategy (core/shell by interface z)")
            progressed, symbols, pts = _priority3_balance_positive_q_remove(
                symbols, pts, frames, planes, mem, cn_bi, charges, surf_tol,
                uv_taken, edit_count_facet, uv_cache, ligand, pair_cuts,
                positive_q_strategy_selector=positive_q_strategy_selector,
                verbose=verbose,
                cif_path=cif_path,
                lattice_substitution_ledger=lattice_substitution_ledger,
            )
            if progressed:
                continue
            progressed, symbols, pts = _priority3_balance_positive_q_add(
                symbols, pts, frames, planes, mem, cn_bi, charges, ligand, surf_tol,
                uv_taken, edit_count_facet, add_count_facet, host_taken, uv_cache, pair_cuts,
                positive_q_strategy_selector=positive_q_strategy_selector,
                verbose=verbose,
                include_sublayer=include_sublayer,
                stack_passivation=stack_passivation,
                atom_regions=atom_regions,
                region_masks=region_masks if stack_passivation else None,
                cif_path=cif_path,
                ledger=ledger,
            )
            if progressed:
                continue
            if experimental_exhausted_positive_q_fallback:
                progressed, symbols, pts = _experimental_exhausted_positive_q_fallback_once(
                    symbols,
                    pts,
                    frames,
                    planes,
                    cn_bi,
                    charges,
                    ligand,
                    surf_tol,
                    pair_cuts,
                    verbose=verbose,
                    lattice_substitution_ledger=lattice_substitution_ledger,
                )
                if progressed:
                    continue
            progressed, symbols, pts = _scaffold_positive_q_add_once(
                symbols, pts, planes, charges, ligand, surf_tol,
                uv_taken, edit_count_facet, add_count_facet, host_taken, pair_cuts,
                verbose=verbose,
                include_sublayer=include_sublayer,
                stack_passivation=stack_passivation,
                atom_regions=atom_regions,
                region_masks=region_masks if stack_passivation else None,
                cif_path=cif_path,
                positive_q_strategy_selector=positive_q_strategy_selector,
                ledger=ledger,
            )
            if progressed:
                continue
            if verbose:
                print("[halt] Q>0 and no region-allowed remove/add candidates remain.")
            return _finish(symbols, pts)

        if verbose:
            print(f"[strategy] Q>0 → positive_q_strategy='{positive_q_strategy}' (remove cations or add anions)")
        if positive_q_strategy == "remove" and _tern.multi_cation(symbols, charges, ligand):
            # Multi-cation cores (ABX3): charge balance removes outer A
            # cations (Cs+) only. With none left in the outer shell the
            # positive charge goes to added halide on the open octahedral
            # sites of the framework cations (lattice sites), so no Pb and no
            # buried Cs is taken. The general order below is the last resort.
            progressed, symbols, pts = _priority3_balance_positive_q_remove(
                symbols, pts, frames, planes, mem, cn_bi, charges, surf_tol,
                uv_taken, edit_count_facet, uv_cache, ligand, pair_cuts, verbose=verbose,
                cif_path=cif_path,
                lattice_substitution_ledger=lattice_substitution_ledger,
                a_site_only=True, removed_xyz=a_removed_xyz,
            )
            if progressed:
                continue
            if verbose:
                print("[strategy] no outer A cation fits Q → add halide on open framework sites")
            progressed, symbols, pts = _priority3_balance_positive_q_add(
                symbols, pts, frames, planes, mem, cn_bi, charges, ligand, surf_tol,
                uv_taken, edit_count_facet, add_count_facet, host_taken, uv_cache, pair_cuts, verbose=verbose,
                include_sublayer=include_sublayer,
                stack_passivation=stack_passivation,
                atom_regions=atom_regions,
                region_masks=region_masks if stack_passivation else None,
                cif_path=cif_path,
                ledger=ledger,
            )
            if progressed:
                continue
        if positive_q_strategy == "remove":
            # --- transactional remove with rollback if we overshoot below zero ---
            _sym0, _pts0 = list(symbols), pts.copy()
            _Q_before = _total_Q(symbols, charges)
            progressed, symbols, pts = _priority3_balance_positive_q_remove(
                symbols, pts, frames, planes, mem, cn_bi, charges, surf_tol,
                uv_taken, edit_count_facet, uv_cache, ligand, pair_cuts, verbose=verbose,
                cif_path=cif_path,
                lattice_substitution_ledger=lattice_substitution_ledger,
            )
            if progressed:
                _Q_after = _total_Q(symbols, charges)
                if _Q_after < 0:
                    # Revert the last cation removal and finish by adding ligands to reach Q=0
                    if verbose:
                        print("[rollback] Removal would flip Q positive→negative. Reverting and adding ligands to hit Q=0…")
                    symbols, pts = _sym0, _pts0
                    q_lig = abs(int(charges.get(ligand, -1))) or 1
                    need = (_Q_before + q_lig - 1) // q_lig
                    _added_any = False
                    for _ in range(int(need)):
                        ok, symbols, pts = _priority3_balance_positive_q_add(
                            symbols, pts, frames, planes, mem, cn_bi, charges, ligand, surf_tol,
                            uv_taken, edit_count_facet, add_count_facet, host_taken, uv_cache, pair_cuts, verbose=verbose,
                            include_sublayer=include_sublayer,
                            atom_regions=atom_regions,
                            region_masks=region_masks,
                            cif_path=cif_path,
                            ledger=ledger,
                        )
                        if not ok:
                            break
                        _added_any = True
                        if _total_Q(symbols, charges) == 0:
                            break
                    if _total_Q(symbols, charges) == 0:
                        # Achieved neutrality; continue outer loop
                        continue
                    # If we couldn't add enough ligands, try one final add move below.
                    if _added_any:
                        continue
                else:
                    continue
            # Final add-ligand fallback.
            progressed, symbols, pts = _priority3_balance_positive_q_add(
                symbols, pts, frames, planes, mem, cn_bi, charges, ligand, surf_tol,
                uv_taken, edit_count_facet, add_count_facet, host_taken, uv_cache, pair_cuts, verbose=verbose,
                include_sublayer=include_sublayer,
                stack_passivation=stack_passivation,
                atom_regions=atom_regions,
                region_masks=region_masks if stack_passivation else None,
                cif_path=cif_path,
                ledger=ledger,
            )
            if progressed:
                continue
            if experimental_exhausted_positive_q_fallback:
                progressed, symbols, pts = _experimental_exhausted_positive_q_fallback_once(
                    symbols,
                    pts,
                    frames,
                    planes,
                    cn_bi,
                    charges,
                    ligand,
                    surf_tol,
                    pair_cuts,
                    verbose=verbose,
                    lattice_substitution_ledger=lattice_substitution_ledger,
                )
                if progressed:
                    continue
            progressed, symbols, pts = _scaffold_positive_q_add_once(
                symbols, pts, planes, charges, ligand, surf_tol,
                uv_taken, edit_count_facet, add_count_facet, host_taken, pair_cuts,
                verbose=verbose,
                include_sublayer=include_sublayer,
                stack_passivation=stack_passivation,
                atom_regions=atom_regions,
                region_masks=region_masks if stack_passivation else None,
                cif_path=cif_path,
                ledger=ledger,
            )
            if progressed:
                continue
            if verbose:
                print("[halt] Q>0 but no removable cations/additions available. Consider revising facet energies.")
            return _finish(symbols, pts)
        else:
            # positive_q_strategy == "add"
            progressed, symbols, pts = _priority3_balance_positive_q_add(
                symbols, pts, frames, planes, mem, cn_bi, charges, ligand, surf_tol,
                uv_taken, edit_count_facet, add_count_facet, host_taken, uv_cache, pair_cuts, verbose=verbose,
                include_sublayer=include_sublayer,
                stack_passivation=stack_passivation,
                atom_regions=atom_regions,
                region_masks=region_masks if stack_passivation else None,
                cif_path=cif_path,
                ledger=ledger,
            )
            if progressed:
                continue
            if experimental_exhausted_positive_q_fallback:
                progressed, symbols, pts = _experimental_exhausted_positive_q_fallback_once(
                    symbols,
                    pts,
                    frames,
                    planes,
                    cn_bi,
                    charges,
                    ligand,
                    surf_tol,
                    pair_cuts,
                    verbose=verbose,
                    lattice_substitution_ledger=lattice_substitution_ledger,
                )
                if progressed:
                    continue
            progressed, symbols, pts = _scaffold_positive_q_add_once(
                symbols, pts, planes, charges, ligand, surf_tol,
                uv_taken, edit_count_facet, add_count_facet, host_taken, pair_cuts,
                verbose=verbose,
                include_sublayer=include_sublayer,
                stack_passivation=stack_passivation,
                atom_regions=atom_regions,
                region_masks=region_masks if stack_passivation else None,
                cif_path=cif_path,
                ledger=ledger,
            )
            if progressed:
                continue
            if verbose:
                print("[halt] Q>0 and cannot add more ligands — likely surface fully saturated.")
            return _finish(symbols, pts)
