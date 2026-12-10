# src/builder/config.py
from __future__ import annotations
import argparse
import re
import sys
from typing import Tuple, List, Dict

try:
    import yaml
except ImportError:
    sys.exit("pip install pyyaml")

from .nc_types import (
    Config, Facet,
    PassivationSpec, MaterialSpec, BuildSpec, AlignSpec, StrainPolicy,
    FacetReconstructionSpec, StackSpec,
    NeutralLigandPass, NeutralLigandPostTreatSpec,
    LigandExchangePass, LigandExchangePostTreatSpec,
    AlloyingPass, AlloyingPostTreatSpec,
    ZTypeDisplacementPass, ZTypeDisplacementPostTreatSpec,
    ZTypeLigandPass, ZTypeLigandPostTreatSpec, ZTypeTargetSpec, LatticeUnitPass, LatticeUnitSpec,
    SurfaceReconstructionSpec, PostTreatmentSpec,
    NeutralExchangePass, NeutralExchangePostTreatSpec,
)

# -------------------- CLI --------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nc-builder",
        description="Coordination-aware Wulff-cut nanocrystal builder with surface passivation."
    )
    p.add_argument(
        "inputs",
        nargs="+",
        metavar="INPUT",
        help="Stack mode: YAML recipe only. Single-material: CIF file then YAML recipe.",
    )
    p.add_argument("-r", "--radius", type=float, default=None,
                   help="Target outer Wulff radius (Å)")
    p.add_argument("-size-unit-cells", "--size-unit-cells", type=float, default=None,
                   help="Material-scaled size: set Wulff radius to this many shortest lattice vectors; floats like 1.5 are allowed.")

    p.add_argument("-o", "--out", default="nanocrystal.xyz", help="Output XYZ path (final)")
    p.add_argument("--write-all", action="store_true", help="Also write *_cut.xyz")
    p.add_argument("--center", action="store_true", help="Center the particle at the COM before writing")
    p.add_argument("--verbose", action="store_true", help="Verbose logging")
    p.add_argument(
        "--from-xyz", metavar="DOT.xyz", default=None,
        help="Post-treatment only on this already-passivated dot (no Wulff cut). Single-material mode."
    )
    p.add_argument(
        "--extra-native-cif", metavar="CIF", action="append", default=None,
        help="With --from-xyz: additional material CIF(s) treated as native, not ligands. Repeatable."
    )
    p.add_argument(
        "--prior-xyz", metavar="PRIOR.xyz", default=None,
        help="With --from-xyz: a prior XYZ (with --prior-metadata) to chain ligand provenance from."
    )
    p.add_argument(
        "--prior-metadata", metavar="PRIOR_METADATA.json", default=None,
        help="With --from-xyz: the surface-metadata JSON matching --prior-xyz."
    )
    p.add_argument(
        "--builder-params-json", metavar="PARAMS.json", default=None,
        help="With --from-xyz: JSON describing the original build (radius_A, size_unit_cells, "
             "aspect, shape, center_ion, shells), merged into the metadata's \"builder\" field."
    )
    p.add_argument(
        "--options", metavar="DOT.xyz", default=None,
        help="Write the post-treatment options (Z-type, alloying, X/L-type, Z-type ligands) "
             "and size metrics of this dot to <OUT stem>.json; nothing is built."
    )
    p.add_argument("--size-xyz", metavar="XYZ", default=None,
                   help="With --options: dot for the size metrics (default: the --options dot)")
    p.add_argument("--size-cif", metavar="CIF", action="append", default=None,
                   help="With --options: CIF for bulk volumes, repeatable, core first (default: the CIF)")

    p.add_argument(
        "--positive-q-mode",
        choices=["remove", "add"],
        default="remove",
        help="Strategy for neutralizing Q > 0: "
             "'remove' cations (default; cation-deficient surface). "
             "'add' more anions (ligand-rich surface)."
    )

    pre = p.add_argument_group("preprocessing")
    pre.add_argument(
        "--prune-min-cn", type=int, default=2,
        help="Remove atoms with CN < this before facet detection (default: 2 → removes CN=1)."
    )
    pre.add_argument(
        "--prune-passes", type=int, default=10,
        help="Maximum pruning passes to reach stability (default: 10)."
    )
    pre.add_argument(
        "--no-prune-mono", dest="prune_mono", action="store_false",
        help="Disable the pre-pass pruning step."
    )
    pre.add_argument(
        "--prepass-mode",
        choices=["standard", "role-aware"],
        default=None,
        help="Prepass cleaning mode: 'standard' (original CN<=2 pruning, default) or 'role-aware'."
    )
    pre.add_argument(
        "--prepass-min-cn-terrace",
        type=int,
        default=None,
        help="Minimum coordination number to keep for terrace atoms in role-aware mode (default: 3)."
    )
    pre.add_argument(
        "--prepass-min-cn-edge",
        type=int,
        default=None,
        help="Minimum coordination number to keep for edge atoms in role-aware mode (default: 3)."
    )
    pre.add_argument(
        "--prepass-min-cn-vertex",
        type=int,
        default=None,
        help="Minimum coordination number to keep for vertex atoms in role-aware mode (default: 1)."
    )
    p.set_defaults(prune_mono=True)

    # Wulff / symmetry
    w = p.add_argument_group("wulff / symmetry")
    # Tri-state via None so YAML can decide if CLI not set
    try:
        import argparse as _ap
        w.add_argument(
            "--proper-rotations-only",
            action=_ap.BooleanOptionalAction,
            default=None,
            help="Use only proper rotations (det=+1) for seed expansion; if omitted, YAML decides."
        )
    except Exception:
        w.add_argument("--proper-rotations-only", action="store_true", default=True,
                       help="Use only proper rotations (det=+1) for seed expansion (default on).")

    # Shape / anisotropy (global default for single-material; ignored in stack if YAML provides per-material)
    shape = p.add_argument_group("shape")
    shape.add_argument(
        "--aspect", type=float, nargs=3, metavar=("AX", "AY", "AZ"),
        default=None,
        help="Anisotropy along lattice a,b,c axes (default from YAML or 1 1 1). "
             "Examples: platelet 1 1 0.3; rod 0.7 0.7 2.0"
    )

    # Core lattice fit / interface strain (optional)
    strain = p.add_argument_group("core lattice fit / interface strain")
    strain.add_argument(
        "--core-lattice-fit",
        action="store_true",
        help="After relabeling, shrink inner core atoms with an affine map to the core CIF lattice, "
             "and apply a smooth strain blend near the core boundary. "
             "Enabled by default in stack mode unless --no-core-lattice-fit is set."
    )
    strain.add_argument(
        "--no-core-lattice-fit",
        action="store_true",
        help="Disable core lattice affine fit in stack mode (fit is on by default for core-shell)."
    )
    strain.add_argument(
        "--core-strain-width",
        type=float,
        default=2.0,
        help="Width (Å) of the blending zone inside the core boundary (default: 2.0 Å)."
    )
    strain.add_argument(
        "--core-center",
        choices=["origin", "com"],
        default="com",
        help="Reference point for the affine map center: 'com' (inner-core COM) or 'origin' (0,0,0)."
    )

    # Facet scan (pre-run diagnostic)
    scan = p.add_argument_group("facet scan")
    scan.add_argument("--scan-facets", action="store_true",
                      help="Scan symmetry-distinct facets and classify polar vs non-polar using user charges.")
    scan.add_argument("--scan-max-index", type=int, default=2,
                      help="Max |h|,|k|,|l| for facet scan (default: 2).")
    scan.add_argument("--scan-slab-size", type=float, default=18.0,
                      help="Min slab thickness in Å for scan (default: 18).")
    scan.add_argument("--scan-vacuum-size", type=float, default=20.0,
                      help="Min vacuum thickness in Å for scan (default: 20).")
    scan.add_argument("--scan-shifts", type=int, default=8,
                      help="Number of evenly-spaced terminations to sample with unsymmetrized slabs (default: 8).")

    return p

# -------------------- YAML helpers --------------------

def _parse_hkl(val) -> tuple[int, int, int]:
    """
    Parse a Miller index (hkl) from many notations, including compact signed per-digit:
      "111", "100", "-1-1-1", "-100", "1-10", "11-1",
      "1 1 1", "1,1,1", "(1 1 1)", "[1, 0, 0]",
      111, [1,1,1], (-1,-1,-1)
    """
    # list/tuple
    if isinstance(val, (list, tuple)) and len(val) == 3:
        h, k, l = (int(val[0]), int(val[1]), int(val[2]))
        if (h, k, l) == (0, 0, 0):
            raise ValueError("hkl cannot be (0,0,0)")
        return (h, k, l)

    # plain int like 111 or 100
    if isinstance(val, int):
        s = f"{abs(val)}"
        if not s.isdigit() or len(s) != 3:
            raise ValueError(f"Ambiguous integer Miller index: {val!r} (expect 3 digits)")
        sign = -1 if val < 0 else 1
        return (sign * int(s[0]), int(s[1]), int(s[2]))

    # string
    if isinstance(val, str):
        s = val.strip()
        # 1) Try three full signed integers when separated by non-sign delimiters.
        # Compact strings like "-1-1-1" are handled by the per-digit branch below.
        nums = re.findall(r'(?<![\d+-])[+-]?\d+(?!\d)', s)
        if len(nums) == 3 and re.search(r'[\s,;\[\]()]', s):
            h, k, l = (int(nums[0]), int(nums[1]), int(nums[2]))
            if (h, k, l) == (0, 0, 0):
                raise ValueError("hkl cannot be (0,0,0)")
            return (h, k, l)

        # 2) Compact per-digit with optional signs before each digit ("-100", "1-10", "11-1", "-1-1-1")
        s2 = re.sub(r'[^0-9+-]', '', s)
        tokens = re.findall(r'[+-]?\d', s2)
        if len(tokens) == 3 and all(len(t.replace('+','').replace('-','')) == 1 for t in tokens):
            h, k, l = (int(tokens[0]), int(tokens[1]), int(tokens[2]))
            if (h, k, l) == (0, 0, 0):
                raise ValueError("hkl cannot be (0,0,0)")
            return (h, k, l)

        # 3) Plain compact unsigned
        s3 = re.sub(r'[()\[\]\s,;]', '', s)
        if s3.isdigit() and len(s3) == 3:
            return (int(s3[0]), int(s3[1]), int(s3[2]))

        raise ValueError(f"Invalid hkl format: {val!r}")

    raise TypeError(f"Unsupported hkl type: {type(val).__name__}")

def _parse_aspect(val) -> Tuple[float, float, float]:
    """
    Parse aspect multipliers along lattice a,b,c axes.
    Accepts list/tuple, mapping {a,b,c} or {x,y,z}, or "ax ay az".
    """
    if val is None:
        return (1.0, 1.0, 1.0)
    if isinstance(val, (list, tuple)) and len(val) == 3:
        ax, ay, az = (float(val[0]), float(val[1]), float(val[2]))
        return (ax, ay, az)
    if isinstance(val, dict):
        keys = {k.lower(): float(v) for k, v in val.items()}
        def get3(a, b, c): return (keys[a], keys[b], keys[c])
        if all(k in keys for k in ("a", "b", "c")): return get3("a", "b", "c")
        if all(k in keys for k in ("x", "y", "z")): return get3("x", "y", "z")
        raise ValueError(f"shape.aspect mapping must have a/b/c or x/y/z: {val!r}")
    if isinstance(val, str):
        toks = [t for t in re.split(r"[,\s]+", val.strip()) if t]
        if len(toks) == 3:
            return (float(toks[0]), float(toks[1]), float(toks[2]))
        raise ValueError(f"Cannot parse shape.aspect string: {val!r}")
    raise TypeError(f"Unsupported shape.aspect type: {type(val).__name__}")


def _parse_size_unit_cells(val) -> Tuple[float, float, float]:
    if val is None:
        raise ValueError("size_unit_cells cannot be None")
    if isinstance(val, (int, float)):
        x = float(val)
        return (x, x, x)
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return (float(val[0]), float(val[1]), float(val[2]))
    if isinstance(val, str):
        toks = [t for t in re.split(r"[,\s]+", val.strip("[]() ")) if t]
        if len(toks) == 1:
            x = float(toks[0])
            return (x, x, x)
        if len(toks) == 3:
            return (float(toks[0]), float(toks[1]), float(toks[2]))
    raise TypeError("size_unit_cells must be a number or three values")

# -------------------- YAML → Config --------------------
def _normalize_twins(raw):
    """
    Accept twins: [ {...}, {...} ]  or twins: {...}  or missing/None.
    Return list[dict] or None.
    """
    if raw is None:
        return None
    if isinstance(raw, list):
        return [dict(x) for x in raw]
    return [dict(raw)]


def _parse_optional_bool(raw, *, field: str) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in {"true", "yes", "on", "1"}:
            return True
        if val in {"false", "no", "off", "0"}:
            return False
    raise TypeError(f"{field} must be a boolean")


def _parse_facet_geometry(raw) -> dict:
    """facet_geometry: {enabled: true, role_tolerance: 1.0} (Å) for the manifest's geometry and site roles."""
    raw = raw or {}
    if not isinstance(raw, dict):
        raise TypeError("facet_geometry must be a mapping")
    unknown = set(raw) - {"enabled", "role_tolerance"}
    if unknown:
        raise ValueError(f"facet_geometry: unknown keys {sorted(unknown)}")
    enabled = _parse_optional_bool(raw.get("enabled"), field="facet_geometry.enabled")
    tol = float(raw.get("role_tolerance", 1.0))
    if tol <= 0:
        raise ValueError("facet_geometry.role_tolerance must be positive")
    return {"enabled": True if enabled is None else enabled, "role_tolerance": tol}


def _parse_facet_distances(raw) -> list[dict]:
    """
    facet_distances: {"100": 12.4, "111A": 9.8, "111B": 14.1, "110": 13.0} (Å).
    A trailing A/B marks the cation/anion-terminated orbit of a polar family
    (termination cation_rich/anion_rich); any other key is an hkl as in
    `facets`. Returns facet items with gamma = h.
    """
    if not isinstance(raw, dict) or not raw:
        raise TypeError("facet_distances must be a non-empty mapping family -> distance in Å")
    items = []
    for key, val in raw.items():
        label = str(key).strip()
        h = float(val)
        if not h > 0:
            raise ValueError(f"facet_distances[{label!r}] must be positive, got {val!r}")
        term = None
        hkl = label
        if label[-1:].upper() in {"A", "B"}:
            term = "cation_rich" if label[-1].upper() == "A" else "anion_rich"
            hkl = _parse_hkl(label[:-1])
            if term == "anion_rich":     # the opposite orbit, written as the gamma recipes do ("-1-1-1")
                hkl = tuple(-x for x in hkl)
        items.append({"hkl": hkl, "gamma": h, **({"termination": term} if term else {})})
    keys = [tuple(_parse_hkl(it["hkl"])) for it in items]
    if len(set(keys)) != len(keys):
        raise ValueError(f"facet_distances: two keys name the same facet family: {list(raw)}")
    return items


def _parse_target(raw) -> dict:
    """target: {m, w, centres, roundings, max_builds} for the target-mode search."""
    if not isinstance(raw, dict):
        raise TypeError("target must be a mapping")
    unknown = set(raw) - {"m", "w", "centres", "centers", "roundings", "max_builds"}
    if unknown:
        raise ValueError(f"target: unknown keys {sorted(unknown)}")
    m = raw.get("m")
    if m is not None and not float(m) > 0:
        raise ValueError("target.m must be positive")
    roundings = [int(r) for r in raw.get("roundings", [-1, 0, 1])]
    if not roundings:
        raise ValueError("target.roundings must not be empty")
    centres = raw.get("centres", raw.get("centers", "auto"))
    if centres != "auto" and not isinstance(centres, list):
        raise TypeError("target.centres must be 'auto' or a list of species / {fractional_shift: [...]}")
    return {
        "m": None if m is None else float(m),
        "w": float(raw.get("w", 1.0)),
        "centres": centres,
        "roundings": sorted(set(roundings)),
        "max_builds": int(raw.get("max_builds", 400)),
    }


def _parse_facet_reconstruction(raw) -> FacetReconstructionSpec:
    if raw is None:
        return FacetReconstructionSpec()
    if not isinstance(raw, dict):
        raise TypeError("facet_reconstruction must be a mapping")

    enabled = _parse_optional_bool(raw.get("enabled"), field="facet_reconstruction.enabled")
    if enabled is False:
        return FacetReconstructionSpec()

    facets_raw = raw.get("facets") or []
    if not isinstance(facets_raw, list):
        raise TypeError("facet_reconstruction.facets must be a list")

    facets: List[tuple] = []
    for entry in facets_raw:
        if isinstance(entry, dict) and "hkl" in entry:
            hkl = _parse_hkl(entry["hkl"])
        elif isinstance(entry, (list, tuple)) and len(entry) == 3:
            hkl = (int(entry[0]), int(entry[1]), int(entry[2]))
        else:
            raise TypeError(
                f"facet_reconstruction.facets entry must be a dict with 'hkl' key: {entry!r}"
            )
        facets.append(hkl)

    cation_ligand = raw.get("cation_ligand")
    cation_ligand_charge = raw.get("cation_ligand_charge")
    if cation_ligand is not None and cation_ligand_charge is None:
        raise ValueError(
            "facet_reconstruction.cation_ligand_charge is required when cation_ligand is set"
        )

    return FacetReconstructionSpec(
        enabled=enabled if enabled is not None else bool(facets),
        facets=tuple(facets),
        cation_ligand=str(cation_ligand) if cation_ligand else None,
        cation_ligand_charge=int(cation_ligand_charge) if cation_ligand_charge is not None else None,
    )


def _parse_neutral_ligands(raw) -> NeutralLigandPostTreatSpec:
    """Parse the optional neutral_ligands: block from a YAML passivation dict."""
    if raw is None:
        return NeutralLigandPostTreatSpec()  # disabled by default
    if not isinstance(raw, dict):
        raise TypeError("neutral_ligands must be a mapping")

    enabled = bool(raw.get("enabled", False))
    if not enabled:
        return NeutralLigandPostTreatSpec(enabled=False)

    # -- Parse passes list --
    passes_raw = raw.get("passes") or []
    if not isinstance(passes_raw, list):
        raise TypeError("neutral_ligands.passes must be a list")

    valid_targets = {"anion", "cation", "both"}
    valid_distributions = {"random", "segmented", "uniform"}
    passes = []
    for i, entry in enumerate(passes_raw):
        if not isinstance(entry, dict):
            raise TypeError(f"neutral_ligands.passes[{i}] must be a mapping")
        target = str(entry.get("target", "")).strip().lower()
        if target not in valid_targets:
            raise ValueError(
                f"neutral_ligands.passes[{i}].target must be one of {valid_targets!r}, got {target!r}"
            )
        smiles = str(entry.get("smiles", "")).strip()
        if not smiles:
            raise ValueError(f"neutral_ligands.passes[{i}].smiles is required")
        target_symbol = str(entry.get("target_symbol") or "").strip() or None
        distribution = str(entry.get("distribution", "random")).strip().lower()
        if distribution not in valid_distributions:
            raise ValueError(
                f"neutral_ligands.passes[{i}].distribution must be one of {valid_distributions!r}"
            )
        ratio = float(entry.get("ratio", 1.0))
        target_count = int(entry.get("target_count", entry.get("count", 0)) or 0)
        if target_count < 0:
            raise ValueError(f"neutral_ligands.passes[{i}].target_count must be >= 0")
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(
                f"neutral_ligands.passes[{i}].ratio must be in [0, 1], got {ratio}"
            )
        if target_count <= 0 and ratio <= 0.0:
            continue
        max_per_host = int(entry.get("max_per_host", 1))
        if max_per_host < 1:
            raise ValueError(f"neutral_ligands.passes[{i}].max_per_host must be >= 1")
        passes.append(NeutralLigandPass(
            target=target,
            smiles=smiles,
            distribution=distribution,
            ratio=ratio,
            target_count=target_count,
            target_symbol=target_symbol,
            max_per_host=max_per_host,
        ))

    # -- Shared placement options --
    ff = str(raw.get("ff", "uff")).strip().lower()
    if ff not in {"uff", "mmff"}:
        raise ValueError(f"neutral_ligands.ff must be 'uff' or 'mmff', got {ff!r}")
    refinement_passes = int(raw.get("refinement_passes", 2))
    sterics_mode = str(raw.get("sterics_mode", "vdw")).strip().lower()
    if sterics_mode not in {"heavy", "all", "vdw"}:
        raise ValueError(f"neutral_ligands.sterics_mode must be 'heavy', 'all', or 'vdw'")
    offset_out = float(raw.get("offset_out", 0.5))
    seed = int(raw.get("seed", 1337))

    return NeutralLigandPostTreatSpec(
        enabled=True,
        passes=tuple(passes),
        ff=ff,
        refinement_passes=refinement_passes,
        sterics_mode=sterics_mode,
        offset_out=offset_out,
        seed=seed,
    )


def _parse_ligand_exchange(raw) -> LigandExchangePostTreatSpec:
    if raw is None:
        return LigandExchangePostTreatSpec()
    if not isinstance(raw, dict):
        raise TypeError("post_treatment.ligand_exchange must be a mapping")

    enabled = bool(raw.get("enabled", False))
    if not enabled:
        return LigandExchangePostTreatSpec(enabled=False)

    passes_raw = raw.get("passes") or []
    if not isinstance(passes_raw, list):
        raise TypeError("post_treatment.ligand_exchange.passes must be a list")

    valid_distributions = {"random", "segmented", "uniform"}
    passes = []
    for i, entry in enumerate(passes_raw):
        if not isinstance(entry, dict):
            raise TypeError(f"ligand_exchange.passes[{i}] must be a mapping")
        replace = str(entry.get("replace", "")).strip()
        if not replace:
            raise ValueError(f"ligand_exchange.passes[{i}].replace is required")
        charge_raw = entry.get("charge")
        if charge_raw is not None:
            charge = int(charge_raw)
            if charge not in {-1, +1}:
                raise ValueError(f"ligand_exchange.passes[{i}].charge currently supports -1 or +1")
        else:
            charge = None

        replace_charge_raw = entry.get("replace_charge", entry.get("replacement_charge"))
        if replace_charge_raw is not None:
            replace_charge = int(replace_charge_raw)
            if replace_charge == 0:
                raise ValueError(f"ligand_exchange.passes[{i}].replace_charge must be non-zero")
        else:
            replace_charge = None

        smiles_raw = entry.get("smiles")
        if isinstance(smiles_raw, str):
            smiles = (smiles_raw.strip(),)
        elif isinstance(smiles_raw, (list, tuple)):
            smiles = tuple(str(s).strip() for s in smiles_raw)
        else:
            raise TypeError(f"ligand_exchange.passes[{i}].smiles must be a string or list")
        smiles = tuple(s for s in smiles if s)
        if not smiles:
            raise ValueError(f"ligand_exchange.passes[{i}].smiles is required")
        distribution = str(entry.get("distribution", "random")).strip().lower()
        if distribution not in valid_distributions:
            raise ValueError(
                f"ligand_exchange.passes[{i}].distribution must be one of {valid_distributions!r}"
            )
        ratio = float(entry.get("ratio", 1.0))
        target_count = int(entry.get("target_count", entry.get("count", 0)) or 0)
        if target_count < 0:
            raise ValueError(f"ligand_exchange.passes[{i}].target_count must be >= 0")
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"ligand_exchange.passes[{i}].ratio must be in [0, 1], got {ratio}")
        if target_count <= 0 and ratio <= 0.0:
            continue
        passes.append(LigandExchangePass(
            replace=replace,
            charge=charge,
            replace_charge=replace_charge,
            smiles=smiles,
            distribution=distribution,
            ratio=ratio,
            target_count=target_count,
        ))

    ff = str(raw.get("ff", "uff")).strip().lower()
    if ff not in {"uff", "mmff"}:
        raise ValueError(f"ligand_exchange.ff must be 'uff' or 'mmff', got {ff!r}")
    sterics_mode = str(raw.get("sterics_mode", "vdw")).strip().lower()
    if sterics_mode not in {"heavy", "all", "vdw"}:
        raise ValueError("ligand_exchange.sterics_mode must be 'heavy', 'all', or 'vdw'")

    return LigandExchangePostTreatSpec(
        enabled=True,
        passes=tuple(passes),
        ff=ff,
        refinement_passes=int(raw.get("refinement_passes", 2)),
        sterics_mode=sterics_mode,
        seed=int(raw.get("seed", 1337)),
    )


def _parse_alloying(raw, charges: Dict[str, int]) -> AlloyingPostTreatSpec:
    if raw is None:
        return AlloyingPostTreatSpec()
    if not isinstance(raw, dict):
        raise TypeError("post_treatment.alloying must be a mapping")
    if not bool(raw.get("enabled", False)):
        return AlloyingPostTreatSpec(enabled=False)
    passes_raw = raw.get("passes") or []
    if not isinstance(passes_raw, list):
        raise TypeError("post_treatment.alloying.passes must be a list")
    valid_regions = {"surface", "core", "both"}
    valid_distributions = {"random", "segmented", "uniform"}
    passes = []
    for i, entry in enumerate(passes_raw):
        if not isinstance(entry, dict):
            raise TypeError(f"alloying.passes[{i}] must be a mapping")
        replace = str(entry.get("replace", "")).strip()
        replacement = str(entry.get("with", entry.get("replacement", ""))).strip()
        if not replace or not replacement:
            raise ValueError(f"alloying.passes[{i}] requires replace and with/replacement")
        if replace not in charges:
            raise ValueError(f"alloying.passes[{i}].replace {replace!r} has no known charge")
        repl_charge_raw = entry.get("with_charge", entry.get("replacement_charge", charges.get(replacement)))
        if repl_charge_raw is None:
            raise ValueError(f"alloying.passes[{i}] replacement charge is required for {replacement!r}")
        region = str(entry.get("region", entry.get("target_region", "both"))).strip().lower()
        if region not in valid_regions:
            raise ValueError(f"alloying.passes[{i}].region must be one of {valid_regions!r}")
        distribution = str(entry.get("distribution", "random")).strip().lower()
        if distribution not in valid_distributions:
            raise ValueError(f"alloying.passes[{i}].distribution must be one of {valid_distributions!r}")
        ratio = float(entry.get("ratio", 1.0))
        target_count = int(entry.get("target_count", entry.get("count", 0)) or 0)
        if target_count < 0:
            raise ValueError(f"alloying.passes[{i}].target_count must be >= 0")
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"alloying.passes[{i}].ratio must be in [0, 1], got {ratio}")
        if target_count <= 0 and ratio <= 0.0:
            continue
        passes.append(AlloyingPass(
            replace=replace,
            replacement=replacement,
            replacement_charge=int(repl_charge_raw),
            region=region,
            distribution=distribution,
            ratio=ratio,
            target_count=target_count,
        ))
    return AlloyingPostTreatSpec(enabled=True, passes=tuple(passes), seed=int(raw.get("seed", 1337)))


def _derive_z_type_anion_count(cation: str, anion: str, charges: Dict[str, int]) -> int:
    q_cat = int(charges.get(cation, 0))
    q_an = int(charges.get(anion, 0))
    if q_cat <= 0:
        raise ValueError(f"z_type_displacement cation {cation!r} must have positive charge")
    if q_an >= 0:
        raise ValueError(f"z_type_displacement anion {anion!r} must have negative charge")
    if q_cat % abs(q_an) != 0:
        raise ValueError(
            f"z_type_displacement {cation}/{anion} does not form an integer neutral unit "
            f"from charges {q_cat:+d}/{q_an:+d}"
        )
    return q_cat // abs(q_an)


def _parse_z_type_displacement(raw, charges: Dict[str, int]) -> ZTypeDisplacementPostTreatSpec:
    if raw is None:
        return ZTypeDisplacementPostTreatSpec()
    if not isinstance(raw, dict):
        raise TypeError("post_treatment.z_type_displacement must be a mapping")

    enabled = bool(raw.get("enabled", False))
    if not enabled:
        return ZTypeDisplacementPostTreatSpec(enabled=False)

    passes_raw = raw.get("passes") or []
    if not isinstance(passes_raw, list):
        raise TypeError("post_treatment.z_type_displacement.passes must be a list")

    valid_distributions = {"random", "segmented", "uniform"}
    passes = []
    for i, entry in enumerate(passes_raw):
        if not isinstance(entry, dict):
            raise TypeError(f"z_type_displacement.passes[{i}] must be a mapping")
        cation = str(entry.get("cation", "")).strip()
        anion = str(entry.get("anion", entry.get("ligand", ""))).strip()
        if not cation:
            raise ValueError(f"z_type_displacement.passes[{i}].cation is required")
        if not anion:
            raise ValueError(f"z_type_displacement.passes[{i}].anion is required")
        anion_count = int(entry.get("anion_count") or 0)
        if anion_count <= 0:
            anion_count = _derive_z_type_anion_count(cation, anion, charges)
        target_count = int(entry.get("target_count", entry.get("count", 0)) or 0)
        if target_count < 0:
            raise ValueError(f"z_type_displacement.passes[{i}].target_count must be >= 0")
        distribution = str(entry.get("distribution", "random")).strip().lower()
        if distribution not in valid_distributions:
            raise ValueError(
                f"z_type_displacement.passes[{i}].distribution must be one of {valid_distributions!r}"
            )
        ratio = float(entry.get("ratio", 1.0))
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"z_type_displacement.passes[{i}].ratio must be in [0, 1], got {ratio}")
        if target_count <= 0 and ratio <= 0.0:
            continue
        passes.append(ZTypeDisplacementPass(
            cation=cation,
            anion=anion,
            anion_count=anion_count,
            target_count=target_count,
            distribution=distribution,
            ratio=ratio,
        ))

    return ZTypeDisplacementPostTreatSpec(
        enabled=True,
        passes=tuple(passes),
        seed=int(raw.get("seed", 1337)),
    )


def _parse_neutral_exchange(raw, charges: Dict[str, int]) -> NeutralExchangePostTreatSpec:
    if raw is None:
        return NeutralExchangePostTreatSpec()
    if not isinstance(raw, dict):
        raise TypeError("post_treatment.neutral_exchange must be a mapping")

    enabled = bool(raw.get("enabled", False))
    if not enabled:
        return NeutralExchangePostTreatSpec(enabled=False)

    passes_raw = raw.get("passes") or []
    if not isinstance(passes_raw, list):
        raise TypeError("post_treatment.neutral_exchange.passes must be a list")

    valid_distributions = {"random", "segmented", "uniform"}
    passes = []
    for i, entry in enumerate(passes_raw):
        if not isinstance(entry, dict):
            raise TypeError(f"neutral_exchange.passes[{i}] must be a mapping")
        cation = str(entry.get("cation", "")).strip()
        anion = str(entry.get("anion", entry.get("ligand", ""))).strip()
        if not cation:
            raise ValueError(f"neutral_exchange.passes[{i}].cation is required")
        if not anion:
            raise ValueError(f"neutral_exchange.passes[{i}].anion is required")
        anion_count = int(entry.get("anion_count") or 0)
        if anion_count <= 0:
            anion_count = _derive_z_type_anion_count(cation, anion, charges)
        target_count = int(entry.get("target_count", entry.get("count", 0)) or 0)
        if target_count < 0:
            raise ValueError(f"neutral_exchange.passes[{i}].target_count must be >= 0")
        distribution = str(entry.get("distribution", "random")).strip().lower()
        if distribution not in valid_distributions:
            raise ValueError(
                f"neutral_exchange.passes[{i}].distribution must be one of {valid_distributions!r}"
            )
        ratio = float(entry.get("ratio", 1.0))
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"neutral_exchange.passes[{i}].ratio must be in [0, 1], got {ratio}")
        exchange_type = str(entry.get("exchange_type", "mxn")).strip().lower()
        if exchange_type == "salt":
            exchange_type = "mxn"
        valid_exchange_types = {"mxn", "zwitterion", "l_type"}
        if exchange_type not in valid_exchange_types:
            raise ValueError(f"neutral_exchange.passes[{i}].exchange_type must be one of {valid_exchange_types!r}")
        smiles = str(entry.get("smiles", "")).strip()
        if not smiles:
            raise ValueError(f"neutral_exchange.passes[{i}].smiles is required")

        if target_count <= 0 and ratio <= 0.0:
            continue
        passes.append(NeutralExchangePass(
            cation=cation,
            anion=anion,
            anion_count=anion_count,
            target_count=target_count,
            distribution=distribution,
            ratio=ratio,
            exchange_type=exchange_type,
            smiles=smiles,
        ))

    return NeutralExchangePostTreatSpec(
        enabled=True,
        passes=tuple(passes),
        seed=int(raw.get("seed", 1337)),
    )


def _parse_surface_reconstruction(raw, *, default_ligand: str) -> SurfaceReconstructionSpec:
    if raw is None:
        return SurfaceReconstructionSpec()
    if not isinstance(raw, dict):
        raise TypeError("post_treatment.surface_reconstruction must be a mapping")

    enabled = bool(raw.get("enabled", False))
    if not enabled:
        return SurfaceReconstructionSpec(enabled=False)

    facets_raw = raw.get("facets", "auto")
    auto_facets = facets_raw is None or (isinstance(facets_raw, str) and facets_raw.strip().lower() == "auto")
    facets: List[tuple[int, int, int]] = []
    if not auto_facets:
        if not isinstance(facets_raw, list):
            raise TypeError("post_treatment.surface_reconstruction.facets must be 'auto' or a list")
        for entry in facets_raw:
            if isinstance(entry, dict) and "hkl" in entry:
                facets.append(_parse_hkl(entry["hkl"]))
            else:
                facets.append(_parse_hkl(entry))

    target_reduction = float(raw.get("target_reduction", 0.5))
    if not (0.0 < target_reduction <= 1.0):
        raise ValueError("post_treatment.surface_reconstruction.target_reduction must be in (0, 1]")

    min_sep_raw = raw.get("min_separation", None)
    min_separation = None
    if min_sep_raw is not None and not (isinstance(min_sep_raw, str) and min_sep_raw.strip().lower() == "auto"):
        min_separation = float(min_sep_raw)
        if min_separation <= 0.0:
            raise ValueError("post_treatment.surface_reconstruction.min_separation must be positive or 'auto'")

    distribution = str(raw.get("distribution", "fps")).strip().lower()
    if distribution != "fps":
        raise ValueError("post_treatment.surface_reconstruction.distribution currently supports only 'fps'")

    cation_removal = str(raw.get("cation_removal", "auto")).strip().lower()
    if cation_removal not in {"auto", "max", "mirror"}:
        raise ValueError("post_treatment.surface_reconstruction.cation_removal must be auto, max or mirror")

    anion_pattern = str(raw.get("anion_pattern", "vacancy")).strip().lower()
    if anion_pattern not in {"vacancy", "swap"}:
        raise ValueError("post_treatment.surface_reconstruction.anion_pattern must be vacancy or swap")

    return SurfaceReconstructionSpec(
        enabled=True,
        ligand=str(raw.get("ligand", default_ligand)),
        facets=tuple(facets),
        auto_facets=auto_facets,
        target_reduction=target_reduction,
        min_separation=min_separation,
        distribution=distribution,
        seed=int(raw.get("seed", 1337)),
        cation_removal=cation_removal,
        anion_pattern=anion_pattern,
    )


def _surface_reconstruction_from_legacy(raw, *, default_ligand: str) -> SurfaceReconstructionSpec:
    """Compatibility shim for the old top-level facet_reconstruction block."""
    if raw is None:
        return SurfaceReconstructionSpec()
    if not isinstance(raw, dict):
        return SurfaceReconstructionSpec()
    enabled = bool(raw.get("enabled", False))
    if not enabled:
        return SurfaceReconstructionSpec()
    sr_raw = {
        "enabled": True,
        "ligand": raw.get("ligand", default_ligand),
        "facets": raw.get("facets", "auto"),
        "target_reduction": raw.get("target_reduction", 0.5),
        "min_separation": raw.get("min_separation", None),
        "distribution": raw.get("distribution", "fps"),
        "seed": raw.get("seed", 1337),
    }
    return _parse_surface_reconstruction(sr_raw, default_ligand=default_ligand)


def _parse_lattice_units(raw, charges) -> LatticeUnitSpec:
    """lattice_units: {passes: [{cation: Cs, anion: Br, count: 3, distribution: uniform}], seed}"""
    if raw is None:
        return LatticeUnitSpec()
    if not isinstance(raw, dict):
        raise TypeError("post_treatment.lattice_units must be a mapping")
    unknown = set(raw) - {"enabled", "passes", "seed"}
    if unknown:
        raise ValueError(f"post_treatment.lattice_units: unknown keys {sorted(unknown)}")
    if not bool(raw.get("enabled", True)):
        return LatticeUnitSpec()
    passes = []
    for i, e in enumerate(raw.get("passes") or []):
        if not isinstance(e, dict):
            raise TypeError(f"lattice_units.passes[{i}] must be a mapping")
        bad = set(e) - {"cation", "anion", "count", "distribution"}
        if bad:
            raise ValueError(f"lattice_units.passes[{i}]: unknown keys {sorted(bad)}")
        cat, an = str(e.get("cation", "")).strip(), str(e.get("anion", "")).strip()
        qc, qa = int(charges.get(cat, 0) or 0), int(charges.get(an, 0) or 0)
        if qc <= 0 or qa >= 0 or qc % abs(qa):
            raise ValueError(f"lattice_units.passes[{i}]: {cat}/{an} must be a cation and an anion "
                             "whose charges make a neutral unit")
        count = int(e.get("count", 1))
        if count < 0:
            raise ValueError(f"lattice_units.passes[{i}].count must be >= 0")
        dist = str(e.get("distribution", "uniform")).strip().lower()
        if dist not in {"uniform", "random"}:
            raise ValueError(f"lattice_units.passes[{i}].distribution must be uniform or random")
        if count:
            passes.append(LatticeUnitPass(cation=cat, anion=an, count=count, distribution=dist))
    return LatticeUnitSpec(enabled=bool(passes), passes=tuple(passes), seed=int(raw.get("seed", 1337)))


def _parse_z_type_target(raw) -> ZTypeTargetSpec:
    """z_type_target: {target_total: k, per_family: {"111B": 2, "edge": 1}, complex, distribution}"""
    if raw is None:
        return ZTypeTargetSpec()
    if not isinstance(raw, dict):
        raise TypeError("post_treatment.z_type_target must be a mapping")
    unknown = set(raw) - {"enabled", "target_total", "per_family", "complex", "distribution"}
    if unknown:
        raise ValueError(f"post_treatment.z_type_target: unknown keys {sorted(unknown)}")
    if not bool(raw.get("enabled", True)):
        return ZTypeTargetSpec()
    if raw.get("target_total") is None:
        raise ValueError("post_treatment.z_type_target.target_total is required")
    # Signed: a ternary core (ABX3) counts k = N_A - N_B, negative on
    # B-salt-rich dots; a binary core's target is checked >= 0 at build time.
    total = int(raw["target_total"])
    fam_raw = raw.get("per_family") or {}
    if not isinstance(fam_raw, dict):
        raise TypeError("post_treatment.z_type_target.per_family must be a mapping family -> weight")
    per_family = []
    for fam, wt in fam_raw.items():
        if float(wt) < 0:
            raise ValueError(f"z_type_target.per_family[{fam!r}] must be >= 0")
        per_family.append((str(fam).strip(), float(wt)))
    distribution = str(raw.get("distribution", "uniform")).strip().lower()
    if distribution not in {"uniform", "random", "segmented"}:
        raise ValueError("z_type_target.distribution must be uniform, random or segmented")
    complex_ = raw.get("complex")
    return ZTypeTargetSpec(
        enabled=True,
        target_total=total,
        per_family=tuple(per_family),
        complex=str(complex_).strip() if complex_ else None,
        distribution=distribution,
    )


def _parse_z_type_ligands(raw) -> ZTypeLigandPostTreatSpec:
    if raw is None:
        return ZTypeLigandPostTreatSpec()
    if not isinstance(raw, dict):
        raise TypeError("post_treatment.z_type_ligands must be a mapping")

    enabled = bool(raw.get("enabled", False))
    if not enabled:
        return ZTypeLigandPostTreatSpec(enabled=False)

    passes_raw = raw.get("passes") or []
    if not isinstance(passes_raw, list):
        raise TypeError("post_treatment.z_type_ligands.passes must be a list")

    valid_distributions = {"random", "segmented", "uniform"}
    passes = []
    for i, entry in enumerate(passes_raw):
        if not isinstance(entry, dict):
            raise TypeError(f"z_type_ligands.passes[{i}] must be a mapping")
        complex_ = str(entry.get("complex", entry.get("formula", entry.get("smiles", "")))).strip()
        if not complex_:
            raise ValueError(f"z_type_ligands.passes[{i}].complex is required, e.g. CdCl2")
        target_symbol = str(entry.get("target_symbol") or "").strip() or None
        target_count = int(entry.get("target_count", entry.get("count", 0)) or 0)
        if target_count < 0:
            raise ValueError(f"z_type_ligands.passes[{i}].target_count must be >= 0")
        distribution = str(entry.get("distribution", "uniform")).strip().lower()
        if distribution not in valid_distributions:
            raise ValueError(
                f"z_type_ligands.passes[{i}].distribution must be one of {valid_distributions!r}"
            )
        ratio = float(entry.get("ratio", 1.0))
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"z_type_ligands.passes[{i}].ratio must be in [0, 1], got {ratio}")
        targets_raw = entry.get("targets") or {}
        if not isinstance(targets_raw, dict):
            raise TypeError(f"z_type_ligands.passes[{i}].targets must be a mapping family -> count")
        targets = []
        for fam, cnt in targets_raw.items():
            if int(cnt) < 0:
                raise ValueError(f"z_type_ligands.passes[{i}].targets[{fam!r}] must be >= 0")
            targets.append((str(fam).strip(), int(cnt)))
        if target_count <= 0 and ratio <= 0.0 and not targets:
            continue
        passes.append(ZTypeLigandPass(
            complex=complex_,
            target_symbol=target_symbol,
            distribution=distribution,
            ratio=ratio,
            target_count=target_count,
            targets=tuple(targets),
        ))

    ff = str(raw.get("ff", "uff")).strip().lower()
    if ff not in {"uff", "mmff"}:
        raise ValueError(f"z_type_ligands.ff must be 'uff' or 'mmff', got {ff!r}")
    return ZTypeLigandPostTreatSpec(
        enabled=True,
        passes=tuple(passes),
        ff=ff,
        seed=int(raw.get("seed", 1337)),
    )


def _parse_post_treatment(raw, *, pass_cfg: dict, charges: Dict[str, int], default_ligand: str, legacy_recon_raw) -> PostTreatmentSpec:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise TypeError("post_treatment must be a mapping")

    neutral_raw = raw.get("neutral_ligands", raw.get("neutral-ligands"))
    if neutral_raw is None:
        neutral_raw = pass_cfg.get("neutral_ligands")
    neutral_ligands = _parse_neutral_ligands(neutral_raw)

    exchange_raw = raw.get("ligand_exchange", raw.get("ligand-exchange"))
    ligand_exchange = _parse_ligand_exchange(exchange_raw)

    alloying_raw = raw.get("alloying", raw.get("alloy"))
    alloying = _parse_alloying(alloying_raw, charges)

    z_type_raw = raw.get(
        "z_type_displacement",
        raw.get("z-type-displacement", raw.get("z_type", raw.get("z-type"))),
    )
    z_type_displacement = _parse_z_type_displacement(z_type_raw, charges)

    neutral_exchange_raw = raw.get("neutral_exchange", raw.get("neutral-exchange"))
    neutral_exchange = _parse_neutral_exchange(neutral_exchange_raw, charges)

    z_type_ligands = _parse_z_type_ligands(raw.get("z_type_ligands", raw.get("z-type-ligands")))
    z_type_target = _parse_z_type_target(raw.get("z_type_target", raw.get("z-type-target")))
    lattice_units = _parse_lattice_units(raw.get("lattice_units", raw.get("lattice-units")), charges)
    if z_type_target.enabled and (z_type_ligands.enabled or z_type_displacement.enabled):
        raise ValueError("post_treatment.z_type_target sets the Z-type units itself: "
                         "drop z_type_ligands and z_type_displacement")

    surface_raw = raw.get("surface_reconstruction", raw.get("surface-reconstruction"))
    surface_reconstruction = _parse_surface_reconstruction(surface_raw, default_ligand=default_ligand)
    if not surface_reconstruction.enabled:
        surface_reconstruction = _surface_reconstruction_from_legacy(
            legacy_recon_raw, default_ligand=default_ligand
        )

    return PostTreatmentSpec(
        surface_reconstruction=surface_reconstruction,
        alloying=alloying,
        z_type_displacement=z_type_displacement,
        neutral_ligands=neutral_ligands,
        ligand_exchange=ligand_exchange,
        neutral_exchange=neutral_exchange,
        z_type_ligands=z_type_ligands,
        z_type_target=z_type_target,
        lattice_units=lattice_units,
    )


def parse_yaml_config(path: str) -> Config:
    with open(path, "r") as fh:
        cfg = yaml.safe_load(fh) or {}

    # ---- Global passivation + charges ----
    pass_cfg = cfg.get("passivation") or {}
    lig_old = pass_cfg.get("ligand")           # legacy key
    lig_new = pass_cfg.get("anion_ligand")     # new key
    cat_new = pass_cfg.get("cation_ligand")    # optional new key
    surf_tol = float(pass_cfg.get("surf_tol", 1.0))

    # Back-compat shim: accept either 'ligand' or 'anion_ligand'
    if not lig_old:
        if lig_new:
            pass_cfg["ligand"] = lig_new
            cfg["passivation"] = pass_cfg
            lig_old = lig_new
        else:
            raise KeyError("YAML: need passivation.ligand or passivation.anion_ligand")

    # Charges are required
    if "charges" not in cfg:
        raise KeyError("YAML: need 'charges' (global)")
    # keep them numeric but allow +2/-1 in YAML
    charges: Dict[str, int] = {str(k): int(v) for k, v in cfg["charges"].items()}

    # Ensure ligand charges exist (harmless if already provided)
    if lig_old not in charges:
        charges[lig_old] = -1
    if cat_new and (cat_new not in charges):
        charges[cat_new] = +1

    # Build the passivation spec.
    prepass_mode = str(pass_cfg.get("prepass_mode", "standard")).strip().lower()
    prepass_cn_mode = str(pass_cfg.get("prepass_cn_mode", "absolute")).strip().lower()
    if prepass_cn_mode not in ("absolute", "fraction"):
        raise ValueError(f"passivation.prepass_cn_mode must be absolute or fraction, got {prepass_cn_mode!r}")
    # fraction mode: thresholds are fractions of the bulk CN, kept as floats
    _cn = float if prepass_cn_mode == "fraction" else int
    prepass_min_cn_terrace = _cn(pass_cfg.get("prepass_min_cn_terrace", 3))
    prepass_min_cn_edge = _cn(pass_cfg.get("prepass_min_cn_edge", 3))
    prepass_min_cn_vertex = _cn(pass_cfg.get("prepass_min_cn_vertex", 1 if prepass_mode == "role-aware" else 3))
    if prepass_cn_mode == "fraction" and any(
            not 0.0 <= v <= 1.0 for v in (prepass_min_cn_terrace, prepass_min_cn_edge, prepass_min_cn_vertex)):
        raise ValueError("passivation.prepass_cn_mode: fraction needs prepass_min_cn_* between 0 and 1")
    # per-species thresholds [terrace, edge, vertex] (absolute CN), over the
    # three above: octahedral Pb needs 5/4/3 where tetrahedral Cd needs 3/2/1
    by_sp_raw = pass_cfg.get("prepass_min_cn_by_species") or {}
    if not isinstance(by_sp_raw, dict):
        raise ValueError("passivation.prepass_min_cn_by_species must map an element to [terrace, edge, vertex]")
    prepass_min_cn_by_species = {}
    for el, v in by_sp_raw.items():
        if not isinstance(v, (list, tuple)) or len(v) != 3 or any(int(x) != x or x < 0 for x in v):
            raise ValueError(f"passivation.prepass_min_cn_by_species.{el} must be three CN counts [terrace, edge, vertex]")
        prepass_min_cn_by_species[str(el)] = tuple(int(x) for x in v)
    corners_raw = pass_cfg.get("prepass_min_corners_by_species") or {}
    if not isinstance(corners_raw, dict):
        raise ValueError("passivation.prepass_min_corners_by_species must map an element to [terrace, edge, vertex]")
    prepass_min_corners_by_species = {}
    for el, v in corners_raw.items():
        if not isinstance(v, (list, tuple)) or len(v) != 3 or any(int(x) != x or x < 0 for x in v):
            raise ValueError(f"passivation.prepass_min_corners_by_species.{el} must be three corner counts [terrace, edge, vertex]")
        prepass_min_corners_by_species[str(el)] = tuple(int(x) for x in v)
    include_sublayer = bool(pass_cfg.get("include_sublayer", False))
    passivation_mode = str(pass_cfg.get("mode", "auto")).strip().lower()
    if passivation_mode not in ("auto", "ionic", "covalent", "bare"):
        raise ValueError(f"passivation.mode must be auto, ionic, covalent or bare, got {passivation_mode!r}")
    covalent_cap = str(pass_cfg.get("cap", "H")).strip()

    legacy_neutral_ligands = _parse_neutral_ligands(pass_cfg.get("neutral_ligands"))
    passiv_spec = PassivationSpec(
        ligand=str(lig_old),                # anion ligand (legacy field)
        surf_tol=surf_tol,
        cation_ligand=str(cat_new) if cat_new else None,
        prepass_mode=prepass_mode,
        prepass_min_cn_terrace=prepass_min_cn_terrace,
        prepass_min_cn_edge=prepass_min_cn_edge,
        prepass_min_cn_vertex=prepass_min_cn_vertex,
        prepass_cn_mode=prepass_cn_mode,
        prepass_min_cn_by_species=prepass_min_cn_by_species or None,
        prepass_min_corners_by_species=prepass_min_corners_by_species or None,
        include_sublayer=include_sublayer,
        mode=passivation_mode,
        cap=covalent_cap,
        neutral_ligands=legacy_neutral_ligands,
    )

    # ---- Global options ----
    proper_only = bool(cfg.get("symmetry", {}).get("proper_rotations_only", True))
    pair_opposites = bool(cfg.get("facet_options", {}).get("pair_opposites", True))

    # ---- twins (top-level) ----
    twins = _normalize_twins(cfg.get("twins"))
    construction_origin = cfg.get("construction_origin")
    if construction_origin is not None and not isinstance(construction_origin, dict):
        raise TypeError("construction_origin must be a mapping, e.g. {center_on_species: In}")
    facet_reconstruction = _parse_facet_reconstruction(cfg.get("facet_reconstruction"))
    post_treatment = _parse_post_treatment(
        cfg.get("post_treatment", cfg.get("post-treatment")),
        pass_cfg=pass_cfg,
        charges=charges,
        default_ligand=str(lig_old),
        legacy_recon_raw=cfg.get("facet_reconstruction"),
    )
    experimental = cfg.get("experimental") or {}
    if not isinstance(experimental, dict):
        raise TypeError("experimental must be a mapping")
    facet_geometry = _parse_facet_geometry(cfg.get("facet_geometry"))
    stack_raw = cfg.get("stack") or {}
    if not isinstance(stack_raw, dict):
        raise TypeError("stack must be a mapping")
    geometry_reference = str(stack_raw.get("geometry_reference", "core")).strip().lower()
    if geometry_reference not in {"core", "shortest", "shell"}:
        raise ValueError("stack.geometry_reference must be 'core', 'shortest', or 'shell'")
    interface = str(stack_raw.get("interface", "abrupt")).strip().lower()
    if interface not in {"abrupt", "mixed"}:
        raise ValueError("stack.interface must be 'abrupt' or 'mixed'")
    mixing_width = float(stack_raw.get("mixing_width", 3.0))
    stack_spec = StackSpec(
        geometry_reference=geometry_reference,
        interface=interface,
        mixing_width=mixing_width
    )

    # Register cation_ligand charge if provided
    if facet_reconstruction.cation_ligand and facet_reconstruction.cation_ligand not in charges:
        charges[facet_reconstruction.cation_ligand] = facet_reconstruction.cation_ligand_charge or +1
    if post_treatment.surface_reconstruction.ligand and post_treatment.surface_reconstruction.ligand not in charges:
        charges[post_treatment.surface_reconstruction.ligand] = -1
    for alloy_pass in post_treatment.alloying.passes:
        charges.setdefault(alloy_pass.replacement, alloy_pass.replacement_charge)

    # ---- Helper: parse facets list/mapping → List[Facet] ----
    def _parse_facets(raw) -> List[Facet]:
        if raw is None:
            raise KeyError("Missing 'facets' (or 'seeds') section")

        # Accept mapping {hkl: gamma} or list of {"hkl": ..., "gamma": ...}
        if isinstance(raw, dict):
            items = [{"hkl": k, "gamma": v} for k, v in raw.items()]
        elif isinstance(raw, list):
            # Also accept compact [ [hkl, gamma], ... ]
            items = []
            for it in raw:
                if isinstance(it, dict) and "hkl" in it and "gamma" in it:
                    items.append(it)
                elif isinstance(it, dict) and "family" in it:
                    raise ValueError("Use hkl with scope: family instead of family")
                elif isinstance(it, (list, tuple)) and len(it) == 2:
                    items.append({"hkl": it[0], "gamma": it[1]})
                else:
                    raise TypeError(
                        "facets/seeds list items must be dicts with keys {hkl,gamma}, "
                        "or 2-tuples [hkl, gamma]"
                    )
        else:
            raise TypeError("facets/seeds must be a list or a mapping of hkl->gamma")

        g_by: Dict[tuple[int, int, int], float] = {}
        term_by: Dict[tuple[int, int, int], str | None] = {}
        scope_by: Dict[tuple[int, int, int], str] = {}
        for f in items:
            if "family" in f:
                raise ValueError("Use hkl with scope: family instead of family")
            hkl_raw = f.get("hkl")
            h, k, l = _parse_hkl(hkl_raw)
            g_by[(h, k, l)] = float(f["gamma"])
            scope = str(f.get("scope", "family")).strip().lower()
            if scope not in {"family", "facet"}:
                raise ValueError("facet scope must be 'family' or 'facet'")
            scope_by[(h, k, l)] = scope
            term = f.get("termination")
            if term is not None:
                term_s = str(term).strip().lower().replace("-", "_")
                if term_s in {"", "none", "null"}:
                    term_by[(h, k, l)] = None   # key present but empty -- genuinely unspecified
                elif term_s == "stoichiometric":
                    term_by[(h, k, l)] = "stoichiometric"   # explicit real choice: no termination to impose
                elif term_s in {"cation_rich", "anion_rich"}:
                    term_by[(h, k, l)] = term_s
                else:
                    raise ValueError(
                        f"facet {hkl_raw}: termination {term!r} must be 'cation_rich', "
                        "'anion_rich' or 'stoichiometric'"
                    )
            else:
                term_by[(h, k, l)] = None   # termination never mentioned at all -- genuinely unknown

        if pair_opposites:
            for (h, k, l), g in list(g_by.items()):
                if scope_by.get((h, k, l)) == "facet":
                    continue
                if term_by.get((h, k, l)) in {"cation_rich", "anion_rich"}:
                    continue
                opp = (-h, -k, -l)
                if opp not in g_by:
                    g_by[opp] = g
                    term_by[opp] = term_by.get((h, k, l))  # inherit, never hardcode
                    scope_by[opp] = scope_by.get((h, k, l), "family")

        return [
            Facet(h=h, k=k, l=l, gamma=g, termination=term_by.get((h, k, l)), scope=scope_by.get((h, k, l), "family"))
            for (h, k, l), g in sorted(g_by.items())
        ]

    def _parse_shape(raw) -> tuple[Tuple[float, float, float], str, int]:
        aspect = (1.0, 1.0, 1.0)
        mode = "wulff"
        sphere_planes = 192
        if isinstance(raw, dict):
            if "aspect" in raw:
                aspect = _parse_aspect(raw.get("aspect"))
            mode = str(raw.get("mode", mode)).strip().lower()
            sphere_planes = int(raw.get("sphere_planes", sphere_planes))
        if mode not in {"wulff", "sphere"}:
            raise ValueError("shape.mode must be 'wulff' or 'sphere'")
        if sphere_planes < 12:
            raise ValueError("shape.sphere_planes must be at least 12")
        return aspect, mode, sphere_planes

    # ---- STACK MODE (multi-material) ----
    if "materials" in cfg:
        mats: List[MaterialSpec] = []
        for m in cfg["materials"]:
            if not isinstance(m, dict):
                raise TypeError("Each entry in 'materials' must be a mapping")

            name = str(m.get("name", "material"))
            if "cif" not in m:
                raise KeyError("materials[]: missing 'cif'")
            cif = str(m["cif"])

            # facets or seeds (accept either key)
            aspect, shape_mode, sphere_planes = _parse_shape(m.get("shape"))

            raw_facets = m.get("facets", m.get("seeds"))
            if raw_facets is None and shape_mode == "sphere":
                seeds = []
            else:
                seeds = _parse_facets(raw_facets)

            # build (optional; provide safe defaults so YAML can omit it)
            b = m.get("build", {}) or {}
            size_raw = m.get("size_unit_cells", b.get("size_unit_cells"))
            build = BuildSpec(
                radius=float(b["radius"]) if "radius" in b else None,
                radius_scale=float(b["radius_scale"]) if "radius_scale" in b else None,
                size_unit_cells=_parse_size_unit_cells(size_raw) if size_raw is not None else None,
                interface_clearance=float(b.get("interface_clearance", 1.6)),
            )

            # optional alignment (kept for future use)
            align = None
            if "align" in m and isinstance(m["align"], dict):
                a = m["align"]
                strain = a.get("strain_policy", {}) or {}
                align = AlignSpec(
                    core_facet=_parse_hkl(a["core_facet"]) if "core_facet" in a else None,
                    shell_facet=_parse_hkl(a["shell_facet"]) if "shell_facet" in a else None,
                    core_dir=tuple(int(x) for x in a["core_dir"]) if "core_dir" in a else None,
                    shell_dir=tuple(int(x) for x in a["shell_dir"]) if "shell_dir" in a else None,
                    strain=StrainPolicy(
                        type=str(strain.get("type", "none")).lower(),
                        max_percent=float(strain.get("max_percent", 3.0)),
                    ),
                )

            interface = m.get("interface")
            if interface is not None and not isinstance(interface, dict):
                raise TypeError(f"Material {name} 'interface' must be a mapping")

            mats.append(MaterialSpec(
                name=name,
                cif=cif,
                seeds=seeds,
                aspect=aspect,
                build=build,
                shape_mode=shape_mode,
                sphere_planes=sphere_planes,
                align=align,
                interface=interface,
            ))

        return Config(
            mode="stack",
            seeds=[], aspect=(1.0, 1.0, 1.0), shape_mode="wulff", sphere_planes=192,
            size_unit_cells=None,
            proper_only=proper_only, pair_opposites=pair_opposites,
            passivation=passiv_spec, charges=charges, materials=mats,
            twins=twins,
            construction_origin=construction_origin,
            facet_reconstruction=facet_reconstruction,
            post_treatment=post_treatment,
            experimental=experimental,
            stack=stack_spec,
            facet_geometry=facet_geometry,
        )

    # ---- SINGLE MODE (legacy) ----
    # top-level: accept 'facets' or 'seeds'
    aspect, shape_mode, sphere_planes = _parse_shape(cfg.get("shape"))
    size_unit_cells = (
        _parse_size_unit_cells(cfg.get("size_unit_cells"))
        if cfg.get("size_unit_cells") is not None
        else None
    )

    top_facets = cfg.get("facets", cfg.get("seeds"))
    facet_distances = None
    radius_ang = None
    target = None
    if cfg.get("facet_distances") is not None:
        if top_facets is not None:
            raise ValueError("facet_distances replaces facets: give one or the other")
        if size_unit_cells is not None:
            raise ValueError("facet_distances sets the size: drop size_unit_cells")
        if shape_mode == "sphere" or aspect != (1.0, 1.0, 1.0):
            raise ValueError("facet_distances needs a Wulff shape with aspect (1, 1, 1)")
        facet_distances = {str(k): float(v) for k, v in cfg["facet_distances"].items()}
        top_facets = _parse_facet_distances(cfg["facet_distances"])
        radius_ang = min(f["gamma"] for f in top_facets)
    if cfg.get("target") is not None:
        if facet_distances is None:
            raise ValueError("target needs facet_distances")
        target = _parse_target(cfg["target"])
    if top_facets is None and shape_mode != "sphere":
        raise KeyError("YAML: need 'facets' (or 'seeds') for single mode")

    seeds = [] if top_facets is None else _parse_facets(top_facets)

    return Config(
        mode="single",
        seeds=seeds, aspect=aspect, shape_mode=shape_mode, sphere_planes=sphere_planes,
        size_unit_cells=size_unit_cells,
        proper_only=proper_only, pair_opposites=pair_opposites,
        passivation=passiv_spec, charges=charges, materials=[],
        twins=twins,
        construction_origin=construction_origin,
        facet_reconstruction=facet_reconstruction,
        post_treatment=post_treatment,
        experimental=experimental,
        stack=stack_spec,
        facet_geometry=facet_geometry,
        facet_distances=facet_distances,
        radius_ang=radius_ang,
        target=target,
    )
