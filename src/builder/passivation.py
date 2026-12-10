# nanocrystal_builder/passivation.py
from __future__ import annotations
import math
from collections import OrderedDict, defaultdict
from typing import Collection, Dict, List, Tuple, Optional, Sequence, Set
import numpy as np
import numpy.linalg as LA
from numpy.typing import NDArray

from .nc_types import Plane, Facet
from .analysis import coord_numbers_bipartite, bulk_cn_opposite_by_interior, PairCuts

__all__ = ["collect_anion_candidates"]

# One-entry memos for the geometry the charge-balance loop asks for on every
# iteration while only the symbols change.  Keys are the exact input bytes;
# the results are read-only for every caller.
_MEMO: Dict[str, tuple] = {}


def _memo(name: str, key: tuple, compute):
    hit = _MEMO.get(name)
    if hit is not None and hit[0] == key:
        return hit[1]
    value = compute()
    _MEMO[name] = (key, value)
    return value


def _planes_key(planes) -> bytes:
    return b"".join(np.asarray(p[0], float).tobytes() + np.float64(p[1]).tobytes() for p in planes)


def _tie(x: float) -> float:
    """
    x (Å) rounded to 1e-6 for ranking sites.  Symmetry-equivalent sites get
    depths and spacings that differ only in the last bits, and those bits
    depend on the numpy/BLAS build (L0198 of the CdSe Wulff scan: 2 ulp in an
    in-plane spacing picked a different Se on numpy 2.5 than on 2.2).  Ranked
    on this key they tie, and the caller's own order decides.
    """
    return round(x, 6) if math.isfinite(x) else x


def _pts_key(pts) -> tuple:
    P = np.ascontiguousarray(pts, float)
    return P.shape, P.tobytes()


def _build_facet_frames(planes: List[Plane]):
    """Return list of tuples (n̂, d̂, u, v, x0) with normalized plane normals."""
    return _memo("frames", (len(planes), _planes_key(planes)), lambda: _build_facet_frames_uncached(planes))


def _build_facet_frames_uncached(planes: List[Plane]):
    frames = []
    for (n, d) in planes:
        n = np.asarray(n, float); ln = LA.norm(n) + 1e-12
        n = n / ln; d = float(d) / ln
        a = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(a, n)) > 0.9: a = np.array([0.0, 1.0, 0.0])
        u = np.cross(n, a); u /= (LA.norm(u) + 1e-12)
        v = np.cross(n, u); v /= (LA.norm(v) + 1e-12)
        x0 = d * n
        frames.append((n, d, u, v, x0))
    return frames

def _unit_planes_from_frames(frames: List[tuple]) -> List[Tuple[np.ndarray, float]]:
    """Return (n̂, d̂) list from frames."""
    return [(n, d) for (n, d, *_rest) in frames]

def _plane_uv(frames, fid: int, x: NDArray[np.float64]) -> Tuple[float, float]:
    """Project 3D point x to facet fid's (u,v) coordinates."""
    n, d, u, v, x0 = frames[fid]
    xproj = x - (np.dot(x, n) - d) * n  # orthogonal projection
    return float(np.dot(xproj - x0, u)), float(np.dot(xproj - x0, v))

def _incident_facets(idx: int, pts: NDArray[np.float64], frames: List[tuple], surf_tol: float) -> List[int]:
    out = []
    xi = pts[idx]
    for fid, (n, d, *_rest) in enumerate(frames):
        depth = d - float(np.dot(xi, n))  # positive if inside
        if depth < surf_tol:
            out.append(fid)
    return out

# Vectorised screens are widened by this much and every hit is re-checked with
# the scalar expression, so results match the per-atom code bit for bit.
_SCREEN_EPS = 1e-6

class _IncidentLists(list):
    """Per-atom facet lists; `rows` holds, ascending, the atoms on some facet."""
    rows: List[int]


def _incident_facets_all(pts: NDArray[np.float64], frames: List[tuple], surf_tol: float) -> List[Sequence[int]]:
    """
    _incident_facets(i, ...) for every atom i, in one pass. Atoms on no facet
    share one empty tuple; read the result, do not mutate it.
    """
    key = (_pts_key(pts), len(frames), _planes_key(frames), float(surf_tol))
    return _memo("incident", key, lambda: _incident_facets_all_uncached(pts, frames, surf_tol))


def _incident_facets_all_uncached(pts: NDArray[np.float64], frames: List[tuple], surf_tol: float) -> List[Sequence[int]]:
    n_atoms = len(pts)
    out = _IncidentLists([()] * n_atoms)
    out.rows = []
    if n_atoms == 0 or not frames:
        return out
    normals = np.array([f[0] for f in frames], float)
    offsets = np.array([f[1] for f in frames], float)
    depth = offsets[None, :] - np.asarray(pts, float) @ normals.T
    rows, cols = np.nonzero(depth < surf_tol + _SCREEN_EPS)
    keep = depth[rows, cols] < surf_tol
    # Re-check hits close to the threshold with the per-atom expression.
    for k in np.flatnonzero(np.abs(depth[rows, cols] - surf_tol) < _SCREEN_EPS):
        n, d = frames[cols[k]][0], frames[cols[k]][1]
        keep[k] = d - float(np.dot(pts[rows[k]], n)) < surf_tol
    rows, cols = rows[keep], cols[keep]
    if len(rows):
        starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        ends = np.r_[starts[1:], len(rows)]
        fids = cols.tolist()
        out.rows = rows[starts].tolist()
        for i, a, b in zip(out.rows, starts.tolist(), ends.tolist()):
            out[i] = fids[a:b]
    return out

def _record_uv_allfacets(idx: int,
                         pts: NDArray[np.float64],
                         frames: List[tuple],
                         surf_tol: float,
                         uv_taken: Dict[int, List[Tuple[float, float]]],
                         edit_count_facet: Dict[int, int]) -> None:
    for fid in _incident_facets(idx, pts, frames, surf_tol):
        uv = _plane_uv(frames, fid, pts[idx])
        uv_taken.setdefault(fid, []).append(uv)
        edit_count_facet[fid] = edit_count_facet.get(fid, 0) + 1

def _facet_memberships(pts: NDArray[np.float64], planes: List[Plane], surf_tol: float) -> List[List[int]]:
    """List facet-IDs each atom belongs to (within surf_tol). Atoms on no facet share one empty tuple.
    Read the result, do not mutate it."""
    key = (_pts_key(pts), len(planes), _planes_key(planes), float(surf_tol))
    return _memo("memberships", key, lambda: _facet_memberships_uncached(pts, planes, surf_tol))


def _facet_memberships_uncached(pts: NDArray[np.float64], planes: List[Plane], surf_tol: float) -> List[List[int]]:
    n_atoms = len(pts)
    mem: List = [()] * n_atoms
    if n_atoms == 0 or not planes:
        return mem
    P = np.asarray(pts, float)
    normals = np.array([np.asarray(n, float) for n, _d in planes])
    offsets = np.array([float(d) for _n, d in planes])
    depth = offsets[None, :] - P @ normals.T
    rows, cols = np.nonzero(depth < surf_tol + _SCREEN_EPS)
    keep = depth[rows, cols] < surf_tol
    # Hits close to the threshold: the per-plane expression decides.
    band = np.flatnonzero(np.abs(depth[rows, cols] - surf_tol) < _SCREEN_EPS)
    for fid in np.unique(cols[band]).tolist():
        n, d = planes[fid]
        exact = (d - P @ n) < surf_tol
        sel = band[cols[band] == fid]
        keep[sel] = exact[rows[sel]]
    rows, cols = rows[keep], cols[keep]
    if len(rows):
        starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        ends = np.r_[starts[1:], len(rows)]
        fids = cols.tolist()
        for i, a, b in zip(rows[starts].tolist(), starts.tolist(), ends.tolist()):
            mem[i] = fids[a:b]
    return mem

# ---------- Geometry-driven role classification ----------

class _FacetGeometry:
    """
    Corners and edges of every face of the clipped polyhedron n.x <= d
    (polyhedron.clip, the geometry the manifest's facet roles use), with a
    memo of atom roles. Built once per plane set by _intersections_geometry
    (the planes do not change during a charge-balance run, only the atoms).

      verts[fid]  -> (V,3) corners of face fid
      edges[fid]  -> (A (E,3), B (E,3)) end points of the edges face fid
                     shares with a neighbouring face
    A plane that clips to no face (it only touches a corner or misses the
    solid) has neither, so atoms near it count as "unique" on it.
    """

    def __init__(self, frames: List[tuple]):
        from .polyhedron import clip

        planes = _unit_planes_from_frames(frames)
        N = len(planes)
        self.verts: Dict[int, np.ndarray] = {k: np.zeros((0, 3)) for k in range(N)}
        self.edges: Dict[int, Tuple[np.ndarray, np.ndarray]] = {k: (np.zeros((0, 3)), np.zeros((0, 3))) for k in range(N)}
        try:
            poly = clip(planes, [""] * N)
        except ValueError:
            poly = None           # planes enclose no volume: no corners or edges
        if poly is not None:
            for k, ids in poly.faces.items():
                self.verts[k] = poly.verts[ids]
            ends: Dict[int, Tuple[list, list]] = {}
            for a, b, v0, v1 in poly.edges:
                for k in (a, b):
                    ends.setdefault(k, ([], []))
                    ends[k][0].append(poly.verts[v0])
                    ends[k][1].append(poly.verts[v1])
            for k, (A, B) in ends.items():
                self.edges[k] = (np.array(A, float), np.array(B, float))
        self._roles: Dict[tuple, Tuple[str, int]] = {}

    def role(self, x: NDArray[np.float64], fid: int, edge_tol: float, vertex_tol: float) -> Tuple[str, int]:
        key = (x.tobytes(), fid, edge_tol, vertex_tol)
        hit = self._roles.get(key)
        if hit is None:
            hit = self._roles[key] = self._classify(x, fid, edge_tol, vertex_tol)
        return hit

    def _classify(self, x: NDArray[np.float64], fid: int, edge_tol: float, vertex_tol: float) -> Tuple[str, int]:
        V = self.verts.get(fid)
        if V is not None and len(V) and float(np.min(np.linalg.norm(x - V, axis=1))) < vertex_tol:
            return "vertex", 2
        A, B = self.edges.get(fid, (np.zeros((0, 3)), np.zeros((0, 3))))
        if len(A):
            AB = B - A
            t = np.clip(np.einsum("ij,ij->i", x - A, AB) / np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-12), 0.0, 1.0)
            if float(np.min(np.linalg.norm(x - (A + t[:, None] * AB), axis=1))) < edge_tol:
                return "edge", 1
        return "unique", 0


class _GeometryView(dict):
    """Per-facet mapping returned by _intersections_geometry; `.geom` is the owner."""
    geom: _FacetGeometry


_GEOMETRY_CACHE: "OrderedDict[bytes, _FacetGeometry]" = OrderedDict()
_GEOMETRY_CACHE_SIZE = 2


def _intersections_geometry(frames: List[tuple]):
    """
    From unit planes (frames), build the clipped polyhedron's
      - edges_by_facet[fid] -> (A, B) end points of facet fid's edges
      - verts_by_facet[fid] -> (V,3) corners of facet fid
    Cached per plane set.
    """
    key = b"".join(np.asarray(n, float).tobytes() + np.float64(d).tobytes() for (n, d, *_rest) in frames)
    geom = _GEOMETRY_CACHE.get(key)
    if geom is None:
        geom = _FacetGeometry(frames)
        _GEOMETRY_CACHE[key] = geom
        while len(_GEOMETRY_CACHE) > _GEOMETRY_CACHE_SIZE:
            _GEOMETRY_CACHE.popitem(last=False)
    else:
        _GEOMETRY_CACHE.move_to_end(key)
    edges_by_facet, verts_by_facet = _GeometryView(geom.edges), _GeometryView(geom.verts)
    edges_by_facet.geom = verts_by_facet.geom = geom
    return edges_by_facet, verts_by_facet


def _role_by_geometry(i: int, fid: int,
                      pts: NDArray[np.float64],
                      frames: List[tuple],
                      edges_by_facet: Dict[int, Tuple[np.ndarray, np.ndarray]],
                      verts_by_facet: Dict[int, np.ndarray],
                      edge_tol: float,
                      vertex_tol: float) -> Tuple[str, int]:
    """
    Decide 'vertex'/'edge'/'unique' for atom i on facet fid by geometric proximity.
      - vertex if within vertex_tol of a corner of face fid
      - else edge if within edge_tol of one of its edges (segments)
      - else unique
    Corners and edges are those of the clipped polyhedron.
    Returns (role_name, role_rank) with ranks: unique=0, edge=1, vertex=2.
    edges_by_facet / verts_by_facet come from _intersections_geometry.
    """
    return verts_by_facet.geom.role(np.asarray(pts[i], float), fid, edge_tol, vertex_tol)

# --------------------------------------
# Candidate collection (no mutation)
# --------------------------------------

# --------------------------------------
# Region / charge-neutral bundle helpers
# --------------------------------------

def _atom_region_index(
    i: int,
    region_masks: Optional[List[NDArray[np.bool_]]] = None,
    atom_regions: Optional[List[int]] = None,
) -> int:
    if atom_regions is not None and 0 <= i < len(atom_regions):
        reg = int(atom_regions[i])
        if reg >= 0:
            return reg
    if region_masks is None:
        return 0
    for k, mask in enumerate(region_masks):
        if i < len(mask) and bool(mask[i]):
            return k
    return max(0, len(region_masks) - 1)


def atom_regions_from_masks(
    n_atoms: int,
    region_masks: List[NDArray[np.bool_]],
) -> List[int]:
    out = [-1] * n_atoms
    for k, mask in enumerate(region_masks):
        for i in range(n_atoms):
            if i < len(mask) and bool(mask[i]):
                out[i] = k
    return out


def _native_anion_elements(charges: Dict[str, int], ligand: str) -> Set[str]:
    return {el for el, q in charges.items() if q < 0 and el != ligand}


def _bond_neighbor_indices(
    i: int,
    symbols: List[str],
    pts: NDArray[np.float64],
    pair_cuts: PairCuts | None = None,
) -> List[int]:
    from .analysis import _pair_cut, _pair_cut_calibrated
    xi = pts[i]
    out: List[int] = []
    for j, sj in enumerate(symbols):
        if j == i:
            continue
        rc = _pair_cut_calibrated(symbols[i], sj, pair_cuts) if pair_cuts is not None else _pair_cut(symbols[i], sj)
        if rc <= 0:
            continue
        if float(np.linalg.norm(pts[j] - xi)) <= rc + 1e-12:
            out.append(j)
    return out


def _pick_bundle_anion_indices(
    symbols: List[str],
    pts: NDArray[np.float64],
    cn: NDArray[np.int_],
    charges: Dict[str, int],
    ligand: str,
    mem: List[List[int]],
    cation_idx: int,
    *,
    need: int = 2,
    pair_cuts: PairCuts | None = None,
) -> List[int]:
    """Pick surface native anions whose swap to ligand balances removing one +2 cation."""
    native = _native_anion_elements(charges, ligand)
    picked: List[int] = []
    seen: set[int] = set()

    def _try_add(idx: int, priority: int, bucket: List[Tuple[int, int, int]]) -> None:
        if idx in seen or idx == cation_idx:
            return
        if symbols[idx] not in native:
            return
        if int(cn[idx]) > 3:
            return
        if not mem[idx]:
            return
        bucket.append((priority, int(cn[idx]), idx))

    bucket: List[Tuple[int, int, int]] = []
    for j in _bond_neighbor_indices(cation_idx, symbols, pts, pair_cuts):
        _try_add(j, 0, bucket)
    for i, s in enumerate(symbols):
        _try_add(i, 1, bucket)

    bucket.sort(key=lambda t: (t[0], t[1], t[2]))
    for _prio, _cnv, idx in bucket:
        if len(picked) >= need:
            break
        picked.append(idx)
        seen.add(idx)
    return picked


def _try_q_neutral_cation_removal_bundle(
    symbols: List[str],
    pts: NDArray[np.float64],
    frames: List[tuple],
    charges: Dict[str, int],
    ligand: str,
    surf_tol: float,
    pair_cuts: PairCuts | None,
    uv_taken: Dict[int, List[Tuple[float, float]]],
    edit_count_facet: Dict[int, int],
    mem: List[List[int]],
    cn: NDArray[np.int_],
    cation_idx: int,
    *,
    region_masks: Optional[List[NDArray[np.bool_]]] = None,
    region_removals: Optional[Dict[int, int]] = None,
    atom_regions: Optional[List[int]] = None,
    verbose: bool = False,
    lattice_substitution_ledger: Optional[List[dict]] = None,
) -> Tuple[bool, NDArray[np.float64]]:
    """
    Remove one surface CN<=2 cation and swap two surface anions to ligand (net Q=0).
    """
    q_cat = int(charges.get(symbols[cation_idx], 0))
    if q_cat <= 0:
        return False, pts
    # Two anion swaps (+2 for -2→-1) balance one +2 cation removal.
    anion_swaps = _pick_bundle_anion_indices(
        symbols, pts, cn, charges, ligand, mem, cation_idx, need=2, pair_cuts=pair_cuts,
    )
    if len(anion_swaps) < 2:
        return False, pts

    reg_removed = _atom_region_index(cation_idx, region_masks, atom_regions)
    before = int(sum(int(charges.get(s, 0)) for s in symbols))
    for ai in anion_swaps:
        old = symbols[ai]
        if verbose:
            print(
                f"bundle: swap anion {old}#{ai} (CN={int(cn[ai])}) → {ligand} "
                f"(companion to cation removal #{cation_idx})"
            )
        if lattice_substitution_ledger is not None:
            host_idx = [
                j for j in _bond_neighbor_indices(ai, symbols, pts, pair_cuts)
                if charges.get(symbols[j], 0) > 0
            ]
            lattice_substitution_ledger.append({
                "position": pts[ai].tolist(),
                "symbol": ligand,
                "host_positions": [pts[j].tolist() for j in host_idx],
                "host_symbols": [symbols[j] for j in host_idx],
                "replaced_element": old,
                "mechanism": "charge_balance",
            })
        symbols[ai] = ligand
        _record_uv_allfacets(ai, pts, frames, surf_tol, uv_taken, edit_count_facet)

    cat_el = symbols[cation_idx]
    if verbose:
        print(f"bundle: remove cation {cat_el}#{cation_idx} (CN={int(cn[cation_idx])})")
    _record_uv_allfacets(cation_idx, pts, frames, surf_tol, uv_taken, edit_count_facet)
    symbols.pop(cation_idx)
    pts = np.delete(pts, cation_idx, axis=0)
    if atom_regions is not None:
        atom_regions.pop(cation_idx)

    after = int(sum(int(charges.get(s, 0)) for s in symbols))
    if verbose and after != before:
        print(f"   ↳ bundle Q:{before:+d}→{after:+d} (expected unchanged)")

    if region_removals is not None:
        region_removals[reg_removed] = region_removals.get(reg_removed, 0) + 1
    return True, pts


def role_planes(fids: Sequence[int], ignore: Optional[Collection[int]], planes: Sequence[tuple]) -> Sequence[int]:
    """
    The planes that decide an atom's site role: `fids` without the `ignore`
    planes (families with no Wulff face, laid by atom fitting onto edges and
    corners), but only when every plane left is a {111} one (either orbit).
    Otherwise `fids` unchanged, so e.g. cube corners keep the terrace rule.
    """
    if not ignore:
        return fids
    real = [fid for fid in fids if fid not in ignore]
    if not real or len(real) == len(fids):
        return fids
    for fid in real:
        a = np.sort(np.abs(np.asarray(planes[fid][0], float)))
        if a[0] < 1e-6 or a[2] - a[0] > 1e-4 * a[2]:
            return fids
    return real


def _shared_corners(
    symbols: Sequence[str],
    pts: NDArray[np.float64],
    charges: Dict[str, int],
    pair_cuts,
    species: Dict[str, Tuple[int, int, int]],
) -> Dict[int, int]:
    """For each cation of a species in `species`: the number of its bonded
    anions that also bond to another cation of those species (corners shared
    between octahedra: PbX6 linked through X to other Pb)."""
    from .ternary import _bond_lists
    fw = [i for i, s in enumerate(symbols) if s in species]
    an = [i for i, s in enumerate(symbols) if int(charges.get(s, 0) or 0) < 0]
    if not fw or not an:
        return {}
    bonds = _bond_lists(symbols, pts, charges, pair_cuts, fw, an)
    n_fw: Dict[int, int] = defaultdict(int)
    for b in bonds:
        for j in b:
            n_fw[j] += 1
    return {i: sum(1 for j in b if n_fw[j] >= 2) for i, b in zip(fw, bonds)}


def prepass_surface_cleanup(
    symbols: List[str],
    pts: NDArray[np.float64],
    planes: List[Plane],
    charges: Dict[str, int],
    anion_ligand: str,
    surf_tol: float,
    pair_cuts: PairCuts | None = None,
    *,
    verbose: bool = False,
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
    min_corners_by_species: Optional[Dict[str, Tuple[int, int, int]]] = None,
    corner_bulk_cn: Optional[Dict[str, int]] = None,
) -> Tuple[List[str], NDArray[np.float64], Dict[int, List[Tuple[float, float]]], Dict[int, int]]:
    """
    Always run before charge balancing:
      • swap all surface anions with CN<=min_cn to the anion ligand (e.g., Se2- -> Cl-)
      • remove all surface cations with CN<min_cn (spacing-aware)
    `role_ignore_planes` (role-aware mode): planes of the facet families the
    Wulff shape does not expose, left out of the role of atoms on {111} facets
    only (see role_planes). Without it a tetrahedron's edge Cd, also on a
    zero-area {100} plane, would count as a heterogeneous {111}|{100}
    intersection and be held to the terrace CN.
    `min_corners_by_species` (multi-cation cores): element -> (terrace, edge,
    vertex) minimum number of shared corners, i.e. bonded anions that also
    bond to another cation of a species in the map (Pb sharing octahedron
    corners with Pb). A cation below it is removed with the low-CN ones; at a
    vertex, a cation with its bulk CN (`corner_bulk_cn`) is held to the
    terrace value, so the corners of a cube keep their full octahedra.
    Returns (symbols, pts, uv_taken, edit_count_facet) to seed spacing state.

    `lattice_substitution_ledger`, if given, is filled with one position-
    captured entry (see builder.facet_reconstruction._record_substitution --
    same shape, same position-based resolution via
    builder.surface_metadata._resolve_lattice_substitutions) per anion swapped
    to `anion_ligand` below -- this is the same "native atom converted in
    place to the ligand species" case, just reached by the baseline prepass
    instead of polar facet reconstruction.
    """
    from .analysis import coord_numbers_bipartite

    frames = _build_facet_frames(planes)
    uv_taken: Dict[int, List[Tuple[float, float]]] = {}
    edit_count_facet: Dict[int, int] = {}

    def _is_homogeneous_intersection(fids: List[int], planes_list: List[Plane]) -> bool:
        if len(fids) <= 1:
            return True
        sigs = []
        for fid in fids:
            n, d = planes_list[fid]
            sig = tuple(np.round(sorted(np.abs(n)), 4))
            sigs.append(sig)
        return all(s == sigs[0] for s in sigs)

    def _facet_members() -> List[List[int]]:
        # a copy: the loop below pops from it, and the memoised list is shared
        return list(_facet_memberships(pts, planes, surf_tol))

    def _is_surface(i: int, mem: List[List[int]]) -> bool:
        return len(mem[i]) > 0

    edges_by_facet = verts_by_facet = None
    edge_tol = max(0.25 * surf_tol, 0.35)
    vertex_tol = max(0.75 * surf_tol, 0.75)
    if prepass_mode == "role-aware":
        try:
            edges_by_facet, verts_by_facet = _intersections_geometry(frames)
        except Exception:
            edges_by_facet = verts_by_facet = None

    mem = _facet_members()
    # Run prepass surface cleanup exactly once (non-cascading) to prevent crystal erosion
    if True:
        # B. remove all cation CN<min_cn (spacing-aware) until converged
        while True:
            cn  = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
            corners = _shared_corners(symbols, pts, charges, pair_cuts, min_corners_by_species) if min_corners_by_species else {}
            cands = []
            for i, s in enumerate(symbols):
                if charges.get(s, 0) <= 0: continue
                if not _is_surface(i, mem):
                    # A framework cation short of shared corners is exposed
                    # even below the cut planes (the tip of a {111} dot once
                    # its edge Pb went): removed at the terrace value, on the
                    # nearest plane.
                    if i in corners and corners[i] < min_corners_by_species[s][0]:
                        depths = [frames[fid][1] - float(np.dot(pts[i], frames[fid][0])) for fid in range(len(frames))]
                        fid = int(np.argmin(depths))
                        uv = _plane_uv(frames, fid, pts[i])
                        taken = uv_taken.get(fid, [])
                        dmin = float("inf") if not taken else min(math.hypot(uv[0] - x, uv[1] - y) for (x, y) in taken)
                        cands.append((_tie(dmin), -_tie(depths[fid]), -i, i, s, fid, 0))
                    continue

                cation_cn = int(round(cn[i]))
                role = 0
                if prepass_mode == "role-aware":
                    role_fids = role_planes(mem[i], role_ignore_planes, planes)
                    fid_for_role = min(
                        role_fids,
                        key=lambda fid: _tie(frames[fid][1] - float(np.dot(pts[i], frames[fid][0]))),
                    )
                    if edges_by_facet is not None and verts_by_facet is not None:
                        _role_name, role = _role_by_geometry(
                            i, fid_for_role, pts, frames,
                            edges_by_facet, verts_by_facet, edge_tol, vertex_tol,
                        )
                    else:
                        m_count = len(role_fids)
                        role = 0 if m_count == 1 else (1 if m_count == 2 else 2)
                    
                    # Demote heterogeneous intersections to terrace
                    if role in {1, 2}:
                        if not _is_homogeneous_intersection(role_fids, planes):
                            role = 0
                            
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

                corner_low = False
                if i in corners:
                    need = min_corners_by_species[s][role]
                    if role == 2 and corner_bulk_cn and cation_cn >= int(corner_bulk_cn.get(s, 0) or 99):
                        need = min(need, min_corners_by_species[s][0])
                    corner_low = corners[i] < need
                if cation_cn >= min_cn and not corner_low: continue

                best = None
                for fid in mem[i]:
                    n, d, *_rest = frames[fid]
                    depth = d - float(np.dot(pts[i], n))
                    if depth < surf_tol:
                        if best is None or _tie(depth) < _tie(best[0]):
                            best = (depth, fid)
                if best is None: continue
                depth, fid = best
                uv = _plane_uv(frames, fid, pts[i])
                from math import hypot
                taken = uv_taken.get(fid, [])
                dmin = float("inf") if not taken else min(hypot(uv[0]-x, uv[1]-y) for (x,y) in taken)
                cands.append((_tie(dmin), -_tie(depth), -i, i, s, fid, role))
            if not cands: break
            if stack_passivation:
                cands.sort(key=lambda t: (
                    region_removals.get(_atom_region_index(t[3], region_masks, atom_regions), 0) if region_removals is not None else 0,
                    -t[0], -t[1],
                ))
                _, _, _, i, s, _fid, role = cands[0]
            else:
                cands.sort(reverse=True)
                if verbose:
                    print(f"prepass: remove {len(cands)} low-CN cation(s) in batch"
                          + (" (framework cations short of shared corners included)" if corners else ""))
                remove_idxs = sorted({t[3] for t in cands}, reverse=True)
                for t in cands:
                    _dmin, _neg_depth, _neg_i, i_rec, _s_rec, _fid_rec, _role_rec = t
                    _record_uv_allfacets(i_rec, pts, frames, surf_tol, uv_taken, edit_count_facet)
                for i_rm in remove_idxs:
                    symbols.pop(i_rm)
                    pts = np.delete(pts, i_rm, axis=0)
                    mem.pop(i_rm)
                    if atom_regions is not None:
                        atom_regions.pop(i_rm)
                changed = True
                continue
            q_cat = int(charges.get(s, 0))
            q_now = int(sum(int(charges.get(sym, 0)) for sym in symbols))
            if stack_passivation and q_cat > 0 and q_now - q_cat < 0:
                ok, pts = _try_q_neutral_cation_removal_bundle(
                    symbols, pts, frames, charges, anion_ligand, surf_tol, pair_cuts,
                    uv_taken, edit_count_facet, mem, cn, i,
                    region_masks=region_masks, region_removals=region_removals,
                    atom_regions=atom_regions, verbose=verbose,
                    lattice_substitution_ledger=lattice_substitution_ledger,
                )
                if ok:
                    mem = _facet_members()
                    changed = True
                    break
                # try next candidate in another region
                progressed_bundle = False
                for _, _, _, alt_i, alt_s, _, _ in cands[1:]:
                    ok, pts = _try_q_neutral_cation_removal_bundle(
                        symbols, pts, frames, charges, anion_ligand, surf_tol, pair_cuts,
                        uv_taken, edit_count_facet, mem, cn, alt_i,
                        region_masks=region_masks, region_removals=region_removals,
                        atom_regions=atom_regions, verbose=verbose,
                        lattice_substitution_ledger=lattice_substitution_ledger,
                    )
                    if ok:
                        mem = _facet_members()
                        changed = True
                        progressed_bundle = True
                        break
                if progressed_bundle:
                    break
                break
            if verbose:
                role_str = f" (role={'terrace' if role == 0 else ('edge' if role == 1 else 'vertex')})" if prepass_mode == "role-aware" else ""
                print(f"prepass: remove cation {s}#{i} (CN={int(round(cn[i]))}{role_str})")
            _record_uv_allfacets(i, pts, frames, surf_tol, uv_taken, edit_count_facet)
            reg_removed = _atom_region_index(i, region_masks, atom_regions)
            symbols.pop(i)
            pts = np.delete(pts, i, axis=0)
            mem.pop(i)
            if atom_regions is not None:
                atom_regions.pop(i)
            if stack_passivation and region_removals is not None:
                region_removals[reg_removed] = region_removals.get(reg_removed, 0) + 1
            changed = True

        # Multi-cation cores (ABX3): anions of the ligand's charge that lost
        # every framework cation (Br- held only by Cs+ after its Pb2+ went)
        # leave with it. Binary cores have no such anions here.
        from . import ternary as _tern
        orph = _tern.orphan_relabel_anions(symbols, pts, charges, anion_ligand, pair_cuts)
        if orph:
            if verbose:
                print(f"prepass: remove {len(orph)} anion(s) left without a framework cation")
            symbols, pts = _tern.drop_atoms(symbols, pts, orph, atom_regions)
            # A cations left with no anion at all go too: the vertex Cs of a
            # Cs-centred {111} cut whose three Br left with their Pb (it
            # would sit bare on the Cs below).
            cn_a = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
            bare = [i for i, sym in enumerate(symbols)
                    if int(charges.get(sym, 0) or 0) > 0 and sym != anion_ligand and int(round(cn_a[i])) == 0]
            if bare:
                if verbose:
                    print(f"prepass: remove {len(bare)} cation(s) left without an anion")
                symbols, pts = _tern.drop_atoms(symbols, pts, bare, atom_regions)
            mem = _facet_members()

        # A. remove highly undercoordinated surface anions CN<=1, swap CN==2 to anion_ligand
        # (a native anion with the ligand's charge is already an X-type
        # terminator: the swap would only change the element, so it stays)
        relabel = _tern.relabel_anions(charges, anion_ligand)
        fw_el = (_tern.framework_cations(symbols, charges, anion_ligand)
                 if _tern.multi_cation(symbols, charges, anion_ligand) else set())
        cn  = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
        to_remove = []
        changed_swap = False
        for i, s in enumerate(symbols):
            if not _is_surface(i, mem):
                continue
            if charges.get(s, 0) >= 0:
                continue
            if s == anion_ligand:
                continue
            
            anion_cn = int(round(cn[i]))
            if anion_cn == 1 and fw_el and any(
                    symbols[j] in fw_el for j in _bond_neighbor_indices(i, symbols, pts, pair_cuts)):
                # ABX3: a halide on one Pb is a terminal vertex of its
                # octahedron (the site an added halide would take), not a
                # dangling anion; a negative cut is fixed by A-site fill.
                continue
            if anion_cn <= 1:
                to_remove.append(i)
            elif anion_cn == 2 and s not in relabel:
                if verbose:
                    print(f"prepass: swap anion {s}#{i} (CN={anion_cn}) → {anion_ligand}")
                if lattice_substitution_ledger is not None:
                    host_idx = [
                        j for j in _bond_neighbor_indices(i, symbols, pts, pair_cuts)
                        if charges.get(symbols[j], 0) > 0
                    ]
                    lattice_substitution_ledger.append({
                        "position": pts[i].tolist(),
                        "symbol": anion_ligand,
                        "host_positions": [pts[j].tolist() for j in host_idx],
                        "host_symbols": [symbols[j] for j in host_idx],
                        "replaced_element": s,
                        "mechanism": "charge_balance",
                    })
                symbols[i] = anion_ligand
                _record_uv_allfacets(i, pts, frames, surf_tol, uv_taken, edit_count_facet)
                changed_swap = True
        
        if to_remove:
            if verbose:
                for idx in to_remove:
                    print(f"prepass: remove unstable surface anion {symbols[idx]}#{idx} (CN={int(cn[idx])})")
            
            keep_mask = np.ones(len(symbols), dtype=bool)
            keep_mask[to_remove] = False
            
            symbols = [symbols[j] for j in range(len(symbols)) if keep_mask[j]]
            pts = pts[keep_mask]
            
            mem = _facet_members()
            cn = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
        elif changed_swap:
            mem = _facet_members()
            cn = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)

    return symbols, pts, uv_taken, edit_count_facet

def collect_anion_candidates(
    symbols: List[str],
    pts: NDArray[np.float64],
    planes: List[Plane],
    charges: Dict[str, int],
    ligand: str,
    surf_tol: float,
    verbose: bool,
    pair_cuts: Optional[PairCuts] = None,
    *,
    ignore_deficit: bool = False,
    true_bulk_cn: Dict[str, int] | None = None,
) -> Tuple[List[dict], List[dict]]:
    """
    Builds lists of anion candidates for swapping. Does NOT mutate 'symbols'.

    This function identifies surface anions that are potential candidates for being
    swapped with a ligand. The key filtering logic is based on a coordination
    "deficit," which can be optionally ignored for more aggressive cleanup steps.

    Args:
        symbols: List of atomic symbols.
        pts: Numpy array of atomic coordinates.
        planes: List of facet planes defining the nanocrystal shape.
        charges: Dictionary mapping symbols to integer charges.
        ligand: The symbol of the anion ligand (e.g., 'Cl').
        surf_tol: Thickness (in Angstroms) of the surface shell.
        verbose: If True, prints detailed candidate counts.
        ignore_deficit: If True, the coordination deficit check is skipped,
            and all under-coordinated native anions are collected.
        true_bulk_cn: An optional dictionary of ideal coordination numbers
            calculated from the pristine bulk CIF file.

    Returns:
        A tuple containing two lists of dictionaries: (outer_candidates, sublayer_candidates).
        Each dictionary represents a candidate atom and its properties.
    """
    pts = np.asarray(pts, float)
    from .analysis import coord_numbers_bipartite, bulk_cn_opposite_by_interior
    
    # Calculate current coordination numbers for all atoms.
    cn = coord_numbers_bipartite(symbols, pts, charges, pair_cuts=pair_cuts)
    
    # Determine the target bulk coordination numbers. If true_bulk_cn is provided,
    # it uses those ideal values; otherwise, it estimates from the nanocrystal interior.
    bulk_cn = bulk_cn_opposite_by_interior(
        symbols, pts, planes, surf_tol, charges, true_bulk_cn=true_bulk_cn, pair_cuts=pair_cuts
    )

    # Define which elements are native anions (negative charge, not the ligand).
    anions = {el for el, q in charges.items() if q < 0 and el != ligand}

    memberships = _facet_memberships(pts, planes, surf_tol)

    # Define depth thresholds for classifying atoms as "outer" or "sublayer".
    outer_thr = 0.35 * surf_tol
    subl_thr  = 1.20 * surf_tol

    outer: List[dict] = []
    subl:  List[dict] = []

    # Iterate through each facet plane to find surface atoms.
    for fid, (n, d) in enumerate(planes):
        shell_indices = np.where((d - pts @ n) < surf_tol)[0]
        for i in shell_indices:
            s = symbols[i]
            # Skip atoms that are not native anions.
            if s not in anions:
                continue
            
            # The deficit check is now optional. For post-polish rebalancing,
            # we ignore it to find all structurally unstable anions.
            deficit = max(0, int(bulk_cn.get(s, cn[i])) - int(cn[i]))
            if not ignore_deficit:
                if deficit <= 0:
                    continue

            depth = d - float(np.dot(pts[i], n))
            
            # Determine the atom's role based on how many facets it belongs to.
            m = len(memberships[i])
            role = "unique" if m == 1 else ("edge" if m == 2 else "vertex")
            role_rank = 0 if m == 1 else (1 if m == 2 else 2)
            
            # Compile a record for the candidate atom.
            rec = {
                "idx": i, 
                "elem": s, 
                "cn": int(cn[i]), 
                "bulk_cn": int(bulk_cn.get(s, cn[i])),
                "deficit": int(deficit), 
                "depth": depth,
                "role": role, 
                "role_rank": role_rank, 
                "fid": fid
            }
            
            # Classify the candidate as outer or sublayer based on its depth.
            if depth < outer_thr:
                outer.append(rec)
            elif depth < subl_thr:
                subl.append(rec)

    if verbose:
        print(f"    - Outer anion candidates: {len(outer)}")
        if outer:
            d_hist: Dict[int,int] = {}
            for r in outer: d_hist[r["deficit"]] = d_hist.get(r["deficit"], 0) + 1
            print(f"      • deficit counts (outer): {dict(sorted(d_hist.items(), reverse=True))}")
        print(f"    - Sublayer anion candidates: {len(subl)}")

    return outer, subl

# --------------------------------------
# Cation-site collection for additions (geometry-aware)
# --------------------------------------

def _collect_cation_sites(
    symbols: List[str],
    pts: NDArray[np.float64],
    planes: List[Plane],
    charges: Dict[str, int],
    surf_tol: float,
    pair_cuts: Optional[PairCuts] = None,
    *,
    outer_only: bool = True,
    allow_shared: bool = True,         # ignored if geometry classifier used; we still gate by role_rank==0
    include_sublayer: bool = False,
    allowed_facets: Optional[Set[int]] = None,
    cn_bi: Optional[NDArray[np.int_]] = None,
    bulk_cn: Optional[Dict[str, int]] = None,
    # geometry classifiers (optional; pass from a higher-level passivation policy if available)
    frames: Optional[List[tuple]] = None,
    edges_by_facet: Optional[Dict[int, List[Tuple[np.ndarray, np.ndarray]]]] = None,
    verts_by_facet: Optional[Dict[int, List[np.ndarray]]] = None,
    edge_tol: Optional[float] = None,
    vertex_tol: Optional[float] = None,
) -> List[Tuple[int, NDArray[np.float64], float, int, int, int]]:
    """
    One candidate per cation atom:
      (idx, n_out, depth_min, deficit, role_rank, fid_star)

    - deficit uses bipartite CNs: bulk_cn_opposite_by_interior(...) - coord_numbers_bipartite(..., pair_cuts=pair_cuts)
    - n_out is weighted average of incident facet normals
    - role_rank uses geometry if frames/edges/verts given, else membership count
    """
    from .analysis import coord_numbers_bipartite

    ptsA = np.asarray(pts, float)
    N = len(symbols)
    cations = {el for el, q in charges.items() if q > 0}

    # normalized facet normals + d (unit planes)
    n_unit, d_unit = [], []
    for (n, d) in planes:
        n = np.asarray(n, float)
        ln = LA.norm(n) + 1e-12
        n_unit.append(n / ln)
        d_unit.append(float(d) / ln)
    n_unit = np.stack(n_unit, axis=0) if planes else np.zeros((0, 3))
    d_unit = np.array(d_unit, float) if planes else np.zeros((0,))

    # incident facets + depths
    mem = [[] for _ in range(N)]
    depths = [[] for _ in range(N)]
    for fid, (nu, du) in enumerate(zip(n_unit, d_unit)):
        if allowed_facets is not None and fid not in allowed_facets:
            continue
        t = du - ptsA @ nu
        shell = np.where(t < surf_tol)[0]
        for i in shell:
            mem[i].append(fid)
            depths[i].append(float(t[i]))

    # bipartite CNs and bulk targets
    if cn_bi is None:
        cn_bi = coord_numbers_bipartite(symbols, ptsA, charges, pair_cuts=pair_cuts)
    if bulk_cn is None:
        interior = np.ones(N, dtype=bool)
        for n, d in planes:
            interior &= ~((float(d) - ptsA @ np.asarray(n, float)) < surf_tol)
        arr_sym = np.array(symbols, dtype=object)
        bulk_cn = {}
        for el in set(symbols):
            vals = cn_bi[(arr_sym == el) & interior]
            if vals.size == 0:
                vals = cn_bi[arr_sym == el]
            bulk_cn[el] = int(np.bincount(vals.astype(int)).argmax()) if vals.size else 0

    outer_thr = 0.35 * surf_tol
    subl_thr  = 1.20 * surf_tol

    out: List[Tuple[int, NDArray[np.float64], float, int, int, int]] = []
    use_geom = (frames is not None and edges_by_facet is not None and
                verts_by_facet is not None and edge_tol is not None and vertex_tol is not None)

    for i, s in enumerate(symbols):
        if s not in cations: continue
        if not mem[i]: continue

        # shallowest facet
        dlist = depths[i]
        depth_min = min(dlist)
        fid_star  = mem[i][min(range(len(dlist)), key=lambda k: _tie(float(dlist[k])))]

        # outer/sublayer gating
        if outer_only:
            if not (depth_min < outer_thr): continue
        else:
            if include_sublayer:
                if not (depth_min < subl_thr): continue
            else:
                if depth_min >= outer_thr: continue

        # deficit (bipartite)
        tgt = int(bulk_cn.get(s, int(round(cn_bi[i]))))
        dft = int(max(0, tgt - int(round(cn_bi[i]))))
        if dft <= 0: continue

        # role by geometry if available, else by membership count
        if use_geom:
            _role, role_rank = _role_by_geometry(i, fid_star, ptsA, frames,
                                                 edges_by_facet, verts_by_facet,
                                                 edge_tol, vertex_tol)
        else:
            m = len(mem[i])
            role_rank = 0 if m == 1 else (1 if m == 2 else 2)

        if not allow_shared and role_rank != 0:
            continue

        # averaged outward normal (weights: shallower facets more)
        vec = np.zeros(3, float)
        for fid, dep in zip(mem[i], dlist):
            w = 1.0 / (dep + 1e-6)
            vec += w * n_unit[fid]
        ln = LA.norm(vec)
        n_out = n_unit[fid_star] if ln < 1e-8 else (vec / ln)

        out.append((i, n_out, depth_min, dft, role_rank, fid_star))

    out.sort(key=lambda t: (-t[3], t[2], t[4], t[0]))  # deficit desc, shallower, role, idx
    return out
