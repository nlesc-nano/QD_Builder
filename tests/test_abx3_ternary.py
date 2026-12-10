"""
Multi-cation cores (ABX3, CsPbBr3 cubic): charge balance by removing Cs only,
no halide added, no Br relabelled to the placeholder, the (m, k) composition,
z_type_target in both directions, lattice units, max_per_host and the
fraction-of-bulk-CN prepass thresholds.
"""
import copy
from pathlib import Path

import pytest

from builder.config import _parse_post_treatment, parse_yaml_config
from builder.scripts.generate_library import _build

ROOT = Path(__file__).resolve().parents[1]
CIF = str(ROOT / "examples/library/cifs/CsPbBr3_cubic.cif")
A = 5.94863082
PRESET = {
    "charges": {"Cs": 1, "Pb": 2, "Br": -1, "Cl": -1},
    "passivation": {"ligand": "Cl", "surf_tol": 2.0, "prepass_mode": "role-aware",
                    "prepass_min_cn_terrace": 3, "prepass_min_cn_edge": 2, "prepass_min_cn_vertex": 1},
    "symmetry": {"proper_rotations_only": True},
}
Q = {"Cs": 1, "Pb": 2, "Br": -1, "Cl": -1}
KW = dict(pass_cfg={}, charges=Q, default_ligand="Cl", legacy_recon_raw=None)


def _cube(centre, level, **extra):
    r = copy.deepcopy(PRESET)
    r.update(facet_distances={"100": round(level * A / 2 + 0.3, 4)},
             construction_origin={"center_on_species": centre})
    r.update(extra)
    return r


def _run(recipe, tmp_path, name):
    res = _build(CIF, recipe, "remove", tmp_path / name)
    assert res is not None and "error" not in res, (res or {}).get("log", "")[-2000:]
    syms = list(res["symbols"])
    counts = {e: syms.count(e) for e in ("Cs", "Pb", "Br", "Cl")}
    counts["Q"] = sum(Q.get(s, 0) for s in syms)
    return counts, res["manifest"].get("composition") or {}, res


def _x_on_lattice(res):
    """Every placeholder sits on an open octahedral site: a/2 from its Pb."""
    import numpy as np
    s = np.array(res["symbols"]); P = np.asarray(res["pts"], float)
    cl, pb = P[s == "Cl"], P[s == "Pb"]
    if not len(cl):
        return True
    d = np.linalg.norm(cl[:, None] - pb[None], axis=2).min(1)
    return bool(np.all(np.abs(d - A / 2) < 0.05))


def test_pbbr2_terminated_cube_adds_halide_not_removes_pb(tmp_path):
    # Cs-centred level-3 {100} cube: Q = +11 with every Cs one layer below the
    # PbBr2 faces. No outer Cs, so the charge goes to 11 halides on open Pb
    # octahedral sites; every Pb and every (buried) Cs stays.
    c, comp, res = _run(_cube("Cs", 3), tmp_path, "cs3")
    assert (c["Cs"], c["Pb"], c["Br"], c["Cl"], c["Q"]) == (27, 64, 144, 11, 0)
    assert _x_on_lattice(res)
    assert (comp["m"], comp["k"]) == (64, -37)
    assert comp["formula"] == "[CsPbBr3]_64(CsBr)_-37"


@pytest.mark.parametrize("centre,fd", [
    ("Pb", {"100": 6.2486, "110": 14.413, "111": 7.1689}),
    ("Cs", {"100": 13.286, "110": 6.6095, "111": 13.286}),
])
def test_negative_cuts_reach_neutral_without_placeholder(tmp_path, centre, fd):
    # These cuts came out Q = -8 / -13 with 24 Cl: Br-only terminations the
    # swap step could not fix (Br -> Cl does not move Q).
    r = copy.deepcopy(PRESET)
    r.update(facet_distances=fd, construction_origin={"center_on_species": centre})
    c, _comp, res = _run(r, tmp_path, f"neg_{centre}")
    assert c["Q"] == 0 and _x_on_lattice(res)


def test_csbr_terminated_cube_composition(tmp_path):
    c, comp, _ = _run(_cube("Pb", 3), tmp_path, "pb3")
    assert (c["Cs"], c["Pb"], c["Br"], c["Q"]) == (54, 27, 108, 0)
    assert (comp["m"], comp["k"], comp["mx_unit"], comp["b_unit"]) == (27, 27, "CsBr", "PbBr2")


def test_z_type_target_ternary_both_directions(tmp_path):
    c, comp, _ = _run(_cube("Pb", 3, post_treatment={"z_type_target": {"target_total": 10}}), tmp_path, "t10")
    assert (comp["m"], comp["k"], c["Q"]) == (27, 10, 0)
    # (23, -15) up to -5 by removing PbBr2 units: m drops with k rising
    c, comp, _ = _run(_cube("Pb", 2, post_treatment={"z_type_target": {"target_total": -5, "complex": "PbBr2"}}),
                      tmp_path, "tm5")
    assert (comp["m"], comp["k"], c["Q"]) == (13, -5, 0)


def test_lattice_units_add_neutral_units(tmp_path):
    rec = _cube("Pb", 3, post_treatment={"lattice_units": {"passes": [{"cation": "Pb", "anion": "Br", "count": 3}]}})
    c, comp, res = _run(rec, tmp_path, "lu")
    assert (comp["m"], comp["k"], c["Q"]) == (30, 24, 0)
    led = res["manifest"].get("lattice_unit_ledger") or []
    assert led and led[0]["placed"] == 3 and all(u["new_bonds"] >= 2 for u in led[0]["units"])


def test_parse_max_per_host_and_lattice_units():
    pt = _parse_post_treatment({"neutral_ligands": {"enabled": True, "passes": [
        {"target": "cation", "smiles": "CCP(=O)(CC)CC", "max_per_host": 3}]},
        "lattice_units": {"passes": [{"cation": "Cs", "anion": "Br", "count": 2}]}}, **KW)
    assert pt.neutral_ligands.passes[0].max_per_host == 3
    assert pt.lattice_units.enabled and pt.lattice_units.passes[0].count == 2
    with pytest.raises(ValueError):
        _parse_post_treatment({"lattice_units": {"passes": [{"cation": "Br", "anion": "Cs"}]}}, **KW)


def test_fraction_thresholds(tmp_path):
    y = tmp_path / "f.yaml"
    y.write_text("charges: {Cs: 1, Pb: 2, Br: -1, Cl: -1}\n"
                 "passivation: {ligand: Cl, prepass_mode: role-aware, prepass_cn_mode: fraction,\n"
                 "  prepass_min_cn_terrace: 0.5, prepass_min_cn_edge: 0.34, prepass_min_cn_vertex: 0.17}\n"
                 "facets: [{hkl: '100', gamma: 1.0}]\n")
    cfg = parse_yaml_config(str(y))
    assert cfg.passivation.prepass_cn_mode == "fraction"
    assert cfg.passivation.prepass_min_cn_terrace == 0.5
    y.write_text(y.read_text().replace("0.5", "3"))
    with pytest.raises(ValueError):
        parse_yaml_config(str(y))


def _a_sites(res):
    """Cs positions in units of a/2 from the Pb centre, and the outer-shell radius."""
    import numpy as np
    s = np.array(res["symbols"]); P = np.asarray(res["pts"], float)
    c = P[s == "Pb"].mean(0)
    cs = np.round((P[s == "Cs"] - c) / (A / 2)).astype(int)
    return {tuple(v) for v in cs}, int(np.abs(cs).max())


def _empty_edges(sites, r):
    import itertools
    n = 0
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        for sg in itertools.product((-r, r), repeat=2):
            line = []
            for v in range(-r + 2, r, 2):
                p = [0, 0, 0]
                p[o[0]], p[o[1]], p[ax] = sg[0], sg[1], v
                line.append(tuple(p) in sites)
            n += not any(line)
    return n


def test_charge_balance_spreads_cs_removal(tmp_path):
    # Pb-centred level-3 cube: Q = +10 takes the 8 vertex Cs, then 2 edge Cs.
    # The two edge Cs come from different edges (index ties emptied one edge).
    c, comp, res = _run(_cube("Pb", 3), tmp_path, "pb3s")
    sites, r = _a_sites(res)
    n_vertex = sum(1 for p in sites if all(abs(x) == r for x in p))
    assert (comp["m"], comp["k"], n_vertex) == (27, 27, 0)
    assert _empty_edges(sites, r) == 0


def test_z_type_target_removes_by_role_and_spreads(tmp_path):
    # (27, 27) -> (27, 13): 14 more edge CsBr. Every face Cs stays and only 4
    # edges lose both Cs, the fewest possible (22 edge Cs, 8 kept on 12 edges).
    c, comp, res = _run(_cube("Pb", 3, post_treatment={"z_type_target": {"target_total": 13}}), tmp_path, "t13")
    sites, r = _a_sites(res)
    n_face = sum(1 for p in sites if sum(abs(x) == r for x in p) == 1)
    assert (comp["m"], comp["k"], c["Q"]) == (27, 13, 0)
    assert n_face == 24 and _empty_edges(sites, r) == 4


def test_pb_min_cn_by_species(tmp_path):
    # A {111}-carved Pb-centred cut leaves Pb with 2 Br at the default
    # thresholds; Pb 3/3/3 drops them in the prepass.
    import numpy as np
    fd = {"100": 17.897, "110": 17.897, "111": 7.1689}
    base = copy.deepcopy(PRESET)
    base.update(facet_distances=fd, construction_origin={"center_on_species": "Pb"})
    # CN thresholds alone: the shared-corner rule (which also drops these Pb)
    # off, and Pb held to the generic 3/2/1 instead of the ABX3 default 3/3/3
    base["passivation"]["prepass_min_corners_by_species"] = {"Pb": [0, 0, 0]}
    base["passivation"]["prepass_min_cn_by_species"] = {"Pb": [3, 2, 1]}
    thr = copy.deepcopy(base)
    thr["passivation"]["prepass_min_cn_by_species"] = {"Pb": [3, 3, 3]}
    for rec, name, low in ((base, "d", True), (thr, "t", False)):
        c, _comp, res = _run(rec, tmp_path, name)
        s = np.array(res["symbols"]); P = np.asarray(res["pts"], float)
        hal = (s == "Br") | (s == "Cl")
        cn = (np.linalg.norm(P[s == "Pb"][:, None] - P[hal][None], axis=2) < 3.6).sum(1)
        assert c["Q"] == 0 and bool((cn < 3).any()) == low


def test_parse_min_cn_by_species(tmp_path):
    y = tmp_path / "s.yaml"
    y.write_text("charges: {Cs: 1, Pb: 2, Br: -1, Cl: -1}\n"
                 "passivation: {ligand: Cl, prepass_mode: role-aware, prepass_min_cn_by_species: {Pb: [3, 3, 3]}}\n"
                 "facets: [{hkl: '100', gamma: 1.0}]\n")
    assert parse_yaml_config(str(y)).passivation.prepass_min_cn_by_species == {"Pb": (3, 3, 3)}
    y.write_text(y.read_text().replace("[3, 3, 3]", "[3, 3]"))
    with pytest.raises(ValueError):
        parse_yaml_config(str(y))


def test_pb_shared_corner_rule(tmp_path):
    # Pb-centred {111} cut: Pb on the edges hang on two shared corners and the
    # tips on one. By default every Pb shares >= 3 corners with other Pb; the
    # added halides sit on Pb, at most one per Cs. Off: they stay.
    import numpy as np
    fd = {"100": 40.0, "110": 40.0, "111": 13.0}
    base = copy.deepcopy(PRESET)
    base.update(facet_distances=fd, construction_origin={"center_on_species": "Pb"})
    off = copy.deepcopy(base)
    off["passivation"]["prepass_min_corners_by_species"] = {"Pb": [0, 0, 0]}

    def corners(res):
        s = np.array(res["symbols"]); P = np.asarray(res["pts"], float)
        pb = np.where(s == "Pb")[0]; hal = np.where((s == "Br") | (s == "Cl"))[0]
        b = np.linalg.norm(P[pb][:, None] - P[hal][None], axis=2) < 3.6
        shared = b.sum(0) >= 2
        return (b & shared[None]).sum(1)

    c_on, _, r_on = _run(base, tmp_path, "on")
    c_off, _, r_off = _run(off, tmp_path, "off")
    assert c_on["Q"] == 0 and c_off["Q"] == 0
    assert corners(r_on).min() >= 3
    assert corners(r_off).min() < 3
    assert c_on["Pb"] < c_off["Pb"]
    s = np.array(r_on["symbols"]); P = np.asarray(r_on["pts"], float)
    cl, cs, pb = P[s == "Cl"], P[s == "Cs"], P[s == "Pb"]
    if len(cl):
        assert (np.linalg.norm(cl[:, None] - pb[None], axis=2) < 3.2).any(1).all()
        per_cs = (np.linalg.norm(cs[:, None] - cl[None], axis=2) < 4.5).sum(1)
        assert per_cs.max() <= 1


def test_pb_shared_corner_rule_too_small(tmp_path):
    # A 25-Pb {111} octahedron has no Pb sharing 3 corners once its edges go
    # (the removal cascades to the centre): the rule is skipped for it, and
    # the Pb with fewer than 3 halides go by the CN threshold alone.
    r = copy.deepcopy(PRESET)
    r.update(facet_distances={"100": 17.897, "110": 17.897, "111": 7.1689},
             construction_origin={"center_on_species": "Pb"})
    c, _comp, res = _run(r, tmp_path, "small")
    assert c["Q"] == 0 and 0 < c["Pb"] < 25


def test_no_bare_a_cation_after_orphan_anions(tmp_path):
    # Cs-centred {111} cut (3 cells): the vertex Cs lose their three Br with
    # the Pb under them; no Cs may be left without a halide.
    import numpy as np
    r = copy.deepcopy(PRESET)
    r.update(size_unit_cells=[3, 3, 3], construction_origin={"center_on_species": "Cs"})
    r.pop("facet_distances", None)
    r["facets"] = [{"hkl": "111", "scope": "family", "gamma": 1.0, "termination": "cation_rich"}]
    c, _comp, res = _run(r, tmp_path, "cs111")
    s = np.array(res["symbols"]); P = np.asarray(res["pts"], float)
    cs, hal = P[s == "Cs"], P[(s == "Br") | (s == "Cl")]
    cn = (np.linalg.norm(cs[:, None] - hal[None], axis=2) < 4.5).sum(1)
    assert c["Q"] == 0 and cn.min() >= 1


def test_pb_default_min_cn_and_cis_first(tmp_path):
    # Pb-centred {111} cut of 1.2 cells: Pb with 1-2 halides go by default
    # (ABX3 Pb 3/3/3); no Pb is left linear or mer while a cis site was free.
    import numpy as np
    r = copy.deepcopy(PRESET)
    r.update(size_unit_cells=[1.2, 1.2, 1.2], construction_origin={"center_on_species": "Pb"})
    r.pop("facet_distances", None)
    r["facets"] = [{"hkl": "111", "scope": "family", "gamma": 1.0, "termination": "cation_rich"}]
    c, _comp, res = _run(r, tmp_path, "s12")
    s = np.array(res["symbols"]); P = np.asarray(res["pts"], float)
    pb, hal = np.where(s == "Pb")[0], np.where((s == "Br") | (s == "Cl"))[0]
    assert c["Q"] == 0
    for i in pb:
        d = P[hal] - P[i]; r_ = np.linalg.norm(d, axis=1); v = d[r_ < 3.6] / r_[r_ < 3.6, None]
        cn = len(v); trans = int(((v @ v.T) < -0.9).sum() // 2)
        assert cn >= 3
        assert trans <= max(0, cn - 3)        # fac at 3, cis-divacant at 4


def _cut111(centre, n):
    r = copy.deepcopy(PRESET)
    r.update(size_unit_cells=[n, n, n], construction_origin={"center_on_species": centre})
    r.pop("facet_distances", None)
    r["facets"] = [{"hkl": "111", "scope": "family", "gamma": 1.0, "termination": "cation_rich"}]
    return r


def test_tip_cs_removed_before_halide_added(tmp_path):
    # Cs-centred {111}, 1.5 cells: Q = +29, Pb on the {111} faces and Cs at
    # the truncated tips, beyond every Pb and Br but below the {111} planes.
    # The tip Cs go first (they are on the envelope), halide covers the rest.
    c, _comp, res = _run(_cut111("Cs", 1.5), tmp_path, "cs15")
    assert c["Q"] == 0 and c["Cs"] < 25 and c["Cl"] < 29


def test_negative_cross_keeps_octahedra(tmp_path):
    # Pb-centred {111}, 1 cell: seven complete PbBr6 and 8 Cs (Q = -14). The
    # terminal Br stay on their Pb and empty A sites take Cs: every Pb keeps
    # its octahedron.
    import numpy as np
    c, _comp, res = _run(_cut111("Pb", 1), tmp_path, "pb1")
    s = np.array(res["symbols"]); P = np.asarray(res["pts"], float)
    hal = P[(s == "Br") | (s == "Cl")]
    cn = [(np.linalg.norm(hal - P[i], axis=1) < 3.6).sum() for i in np.where(s == "Pb")[0]]
    assert c["Q"] == 0 and c["Pb"] == 7 and min(cn) == 6
