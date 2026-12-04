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
