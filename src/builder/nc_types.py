# src/builder/nc_types.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Optional, Any
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Neutral-ligand post-treatment types (declared first; used by PassivationSpec)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class NeutralLigandPass:
    """
    A single pass in the neutral-ligand post-treatment.

    target      : 'cation' | 'anion' | 'both'
    smiles      : SMILES string of the neutral molecule (kept in neutral form).
    distribution: 'random' | 'segmented' | 'uniform'
    ratio       : fraction of eligible sites to passivate (0.0 – 1.0).
    """
    target: str
    smiles: str
    distribution: str = "random"
    ratio: float = 1.0
    target_count: int = 0
    target_symbol: Optional[str] = None
    # ligands one host atom may take (open octahedral sites of a Pb2+, as in
    # PbBr2(TOPO)_n); 1 keeps the one-per-host rule
    max_per_host: int = 1


@dataclass(frozen=True)
class NeutralLigandPostTreatSpec:
    """
    Configuration for the optional neutral-ligand post-treatment step.
    Executed after charge-balance (Q=0) to passivate remaining structurally
    undercoordinated surface sites with neutral organic/inorganic ligands.
    """
    enabled: bool = False
    passes: Tuple[NeutralLigandPass, ...] = ()
    ff: str = "uff"               # RDKit force-field for 3-D embedding
    refinement_passes: int = 2     # steric rotational-scan passes
    sterics_mode: str = "vdw"      # heavy | all | vdw
    offset_out: float = 0.5        # extra Å along anchor direction
    seed: int = 1337


@dataclass(frozen=True)
class LigandExchangePass:
    """
    Replace native charge-balance ligands with charged ligands built from SMILES.

    replace     : native ligand symbol to replace, e.g. "Cl".
    charge      : final molecular ligand charge; currently supports -1 and +1.
    smiles      : one or more neutral precursor SMILES.
    distribution: 'random' | 'segmented' | 'uniform'
    ratio       : fraction of eligible native ligands to exchange.
    """
    replace: str
    smiles: Tuple[str, ...]
    charge: Optional[int] = None
    replace_charge: Optional[int] = None
    distribution: str = "random"
    ratio: float = 1.0
    target_count: int = 0


@dataclass(frozen=True)
class AlloyingPass:
    """Replace inorganic core/surface atoms with another ion before ligand treatments."""
    replace: str
    replacement: str
    replacement_charge: int
    region: str = "both"              # surface | core | both
    distribution: str = "random"      # random | segmented | uniform
    ratio: float = 1.0
    target_count: int = 0


@dataclass(frozen=True)
class AlloyingPostTreatSpec:
    enabled: bool = False
    passes: Tuple[AlloyingPass, ...] = ()
    seed: int = 1337


@dataclass(frozen=True)
class LigandExchangePostTreatSpec:
    """
    Optional post-treatment ligand exchange.
    Runs after coordination-based post-treatments and substitutes already placed
    native charge-balance ligands without changing their validated virtual site.
    """
    enabled: bool = False
    passes: Tuple[LigandExchangePass, ...] = ()
    ff: str = "uff"
    refinement_passes: int = 2
    sterics_mode: str = "vdw"
    seed: int = 1337


@dataclass(frozen=True)
class ZTypeDisplacementPass:
    """
    Remove neutral Z-type surface units, e.g. CdCl2, CdSe, CsBr, PbBr2.

    cation     : positive surface species used as the group center.
    anion      : negative ligand/native species removed nearest to the cation.
    anion_count: number of anions removed per cation; if omitted by YAML/API,
                 it is derived from formal charges.
    target_count: exact number of groups to remove; if <= 0, ratio is used.
    distribution: 'random' | 'segmented' | 'uniform'
    ratio      : fraction of eligible cation-centered groups to displace.
    """
    cation: str
    anion: str
    anion_count: int = 0
    target_count: int = 0
    distribution: str = "random"
    ratio: float = 1.0
    exchange_type: str = "displacement"
    smiles: Optional[str] = None


@dataclass(frozen=True)
class ZTypeDisplacementPostTreatSpec:
    """Optional post-treatment for removing neutral inorganic Z-type units."""
    enabled: bool = False
    passes: Tuple[ZTypeDisplacementPass, ...] = ()
    seed: int = 1337


@dataclass(frozen=True)
class SurfaceReconstructionSpec:
    """
    Polar {111} reconstruction of zinc-blende II-VI / III-V nanocrystals.

    Runs only when both a cation_rich {111} and an anion_rich {-1-1-1} family
    are active: sub-surface cation vacancies on the anion-terminated facets
    (two-coordinated anions become `ligand`), then ligand stripping and outer
    cation removal on the cation-terminated facets to restore neutrality.
    With `anion_pattern: swap` the outer anions are converted instead and the
    charge is compensated by ligands on the cation-terminated facets.
    `facets`, `target_reduction`, `min_separation` and `distribution` are
    parsed for backward compatibility but no longer used.
    """
    enabled: bool = False
    ligand: Optional[str] = None
    facets: Tuple[Tuple[int, int, int], ...] = ()
    auto_facets: bool = True
    target_reduction: float = 0.5
    min_separation: Optional[float] = None
    distribution: str = "fps"
    seed: int = 1337
    # Cations removed on the cation-{111} facets: "max" (as many as the
    # charge allows, rest as ligands), "mirror" (as many as the cation
    # vacancies made on the {-1-1-1} facets, rest as ligands), or "auto"
    # (mirror, for II-VI and III-V).
    cation_removal: str = "auto"
    # How the anion-terminated facets are compensated: "vacancy" (sub-surface
    # cation vacancies; the two-coordinated anions become the ligand) or
    # "swap" (outer anions become the ligand, no vacancies; the charge goes to
    # ligands added on the cation-terminated facets, no cations removed).
    anion_pattern: str = "vacancy"


@dataclass(frozen=True)
class NeutralExchangePass:
    cation: str
    anion: str
    anion_count: int = 0
    exchange_type: str = "mxn"   # "mxn" | "zwitterion" | "l_type"; "salt" accepted as legacy alias
    smiles: str = ""
    distribution: str = "random"
    ratio: float = 1.0
    target_count: int = 0


@dataclass(frozen=True)
class NeutralExchangePostTreatSpec:
    enabled: bool = False
    passes: Tuple[NeutralExchangePass, ...] = ()
    seed: int = 1337


@dataclass(frozen=True)
class ZTypeLigandPass:
    """
    Add neutral Z-type complexes MXn on free surface anions.

    complex      : MXn formula ("CdCl2") or ionic SMILES
                   ("[Cd+2].CC(=O)[O-].CC(=O)[O-]"); must be neutral.
    target_symbol: native anion to bind to; None means any native anion.
    distribution : 'uniform' (alternate sites, then fill in) | 'random' | 'segmented'
    ratio        : fraction of the free anion sites to use (0.0 - 1.0).
    target_count : exact number of complexes; if > 0 it overrides ratio.
    targets      : complexes per site family, e.g. (("111B", 6), ("edge:100|111B", 2));
                   a family is a facet label, "edge:<a>|<b>", "vertex:<...>", or
                   "edge" / "vertex" for all of them. Overrides ratio and target_count.
    """
    complex: str
    target_symbol: Optional[str] = None
    distribution: str = "uniform"
    ratio: float = 1.0
    target_count: int = 0
    targets: Tuple[Tuple[str, int], ...] = ()


@dataclass(frozen=True)
class ZTypeLigandPostTreatSpec:
    """Optional post-treatment adding Z-type complexes; runs before neutral_ligands."""
    enabled: bool = False
    passes: Tuple[ZTypeLigandPass, ...] = ()
    ff: str = "uff"
    seed: int = 1337


@dataclass(frozen=True)
class ZTypeTargetSpec:
    """
    Bring the charge-neutral dot to a total of ``target_total`` MX_q units.

    After charge balance the core holds k_X units (its excess cations); for
    target_total > k_X the missing units are added as Z-type complexes, for
    target_total < k_X the extra ones are displaced (a cation with q of its
    own ligands). Units go one at a time, split over ``per_family`` by its
    weights (all sites when empty), so successive totals are nested.
    """
    enabled: bool = False
    target_total: int = 0
    per_family: Tuple[Tuple[str, float], ...] = ()
    complex: Optional[str] = None          # default: the MX_q unit of the core, e.g. CdCl2
    distribution: str = "uniform"


@dataclass(frozen=True)
class LatticeUnitPass:
    """`count` neutral units of `cation` + its `anion`s on empty lattice sites."""
    cation: str
    anion: str
    count: int = 1
    distribution: str = "uniform"     # uniform | random


@dataclass(frozen=True)
class LatticeUnitSpec:
    """
    Grow the passivated dot by whole neutral units (CsBr, PbBr2, CdSe) on
    the next layer's empty lattice sites, most new bonds first (see
    builder.lattice_units). Runs right after charge balance; the added atoms
    are core.
    """
    enabled: bool = False
    passes: Tuple[LatticeUnitPass, ...] = ()
    seed: int = 1337


@dataclass(frozen=True)
class PostTreatmentSpec:
    surface_reconstruction: SurfaceReconstructionSpec = field(default_factory=SurfaceReconstructionSpec)
    alloying: AlloyingPostTreatSpec = field(default_factory=AlloyingPostTreatSpec)
    z_type_displacement: ZTypeDisplacementPostTreatSpec = field(default_factory=ZTypeDisplacementPostTreatSpec)
    neutral_ligands: NeutralLigandPostTreatSpec = field(default_factory=NeutralLigandPostTreatSpec)
    ligand_exchange: LigandExchangePostTreatSpec = field(default_factory=LigandExchangePostTreatSpec)
    neutral_exchange: NeutralExchangePostTreatSpec = field(default_factory=NeutralExchangePostTreatSpec)
    z_type_ligands: ZTypeLigandPostTreatSpec = field(default_factory=ZTypeLigandPostTreatSpec)
    z_type_target: ZTypeTargetSpec = field(default_factory=ZTypeTargetSpec)
    lattice_units: LatticeUnitSpec = field(default_factory=LatticeUnitSpec)

# Basic
@dataclass(frozen=True)
class Facet:
    h: int
    k: int
    l: int
    gamma: float
    termination: Optional[str] = None
    scope: str = "family"

Plane = Tuple[np.ndarray, float]

# Global passivation spec
@dataclass(frozen=True)
class PassivationSpec:
    ligand: str                 # anion ligand (legacy)
    surf_tol: float = 1.0
    cation_ligand: Optional[str] = None
    prepass_mode: str = "standard"
    prepass_min_cn_terrace: int = 3
    prepass_min_cn_edge: int = 3
    prepass_min_cn_vertex: int = 3
    # absolute: the thresholds are CN counts; fraction: fractions (0-1) of each
    # cation's bulk CN from the CIF (Pb 6, Cs 12 in CsPbBr3), rounded up
    prepass_cn_mode: str = "absolute"
    # element -> (terrace, edge, vertex) CN counts, over the three above
    prepass_min_cn_by_species: Optional[Dict[str, Tuple[int, int, int]]] = None
    # multi-cation cores (ABX3): framework cation -> (terrace, edge, vertex)
    # minimum number of shared octahedral corners (anions bonded to another
    # framework cation). None = default (3, 3, 3) for every framework cation;
    # [0, 0, 0] switches the rule off. A vertex value above the terrace one
    # spares a framework cation with its full bulk CN (CsBr-terminated cube
    # corners); PbBr2-terminated cube corners share 3 and would go.
    prepass_min_corners_by_species: Optional[Dict[str, Tuple[int, int, int]]] = None
    include_sublayer: bool = False
    # auto|ionic|covalent|bare: auto classifies the CIF (bonding.classify_bonding)
    mode: str = "auto"
    # cap atom on the dangling bonds of a covalent crystal
    cap: str = "H"
    neutral_ligands: NeutralLigandPostTreatSpec = field(
        default_factory=NeutralLigandPostTreatSpec
    )


@dataclass(frozen=True)
class FacetReconstructionSpec:
    """
    Minimal spec for polar-facet Lannoo reconstruction.

    Algorithm (Option C): strip all selected-facet ligands simultaneously →
    reconstruct each facet greedily (most-charged-first) → one final global
    charge-balance pass.

    YAML keys:
      facets:               list of {hkl: ...} entries to reconstruct
      cation_ligand:        optional symbol for cationic passivant (e.g. "NH3")
      cation_ligand_charge: formal charge of cation_ligand (required when set)
    """
    enabled: bool = False
    facets: Tuple[Tuple[int, int, int], ...] = ()
    cation_ligand: Optional[str] = None
    cation_ligand_charge: Optional[int] = None

# Stack building specs
@dataclass(frozen=True)
class BuildSpec:
    radius: Optional[float] = None          # core: absolute Å
    radius_scale: Optional[float] = None    # shell: multiplier on core radius
    size_unit_cells: Optional[Tuple[float, float, float]] = None
    interface_clearance: float = 1.6        # Å

@dataclass(frozen=True)
class StrainPolicy:
    type: str = "none"      # "none" | "uniform" | "biaxial"
    max_percent: float = 3.0

@dataclass(frozen=True)
class AlignSpec:
    core_facet: Optional[Tuple[int,int,int]] = None
    shell_facet: Optional[Tuple[int,int,int]] = None
    core_dir:   Optional[Tuple[int,int,int]] = None
    shell_dir:  Optional[Tuple[int,int,int]] = None
    strain:     StrainPolicy = StrainPolicy()

@dataclass(frozen=True)
class MaterialSpec:
    name: str
    cif: str
    seeds: List[Facet]
    aspect: Tuple[float,float,float]
    build: BuildSpec
    shape_mode: str = "wulff"
    sphere_planes: int = 192
    align: Optional[AlignSpec] = None
    interface: Optional[Dict] = None

@dataclass(frozen=True)
class StackSpec:
    """Stack-mode options (core-shell builds)."""
    geometry_reference: str = "core"  # core | shortest | shell
    interface: str = "abrupt"          # abrupt | mixed
    mixing_width: float = 3.0          # in Angstroms

# Unified config returned by parse_yaml_config
@dataclass(frozen=True)
class Config:
    mode: str                               # "single" | "stack"
    seeds: List[Facet]
    aspect: Tuple[float,float,float]
    shape_mode: str
    sphere_planes: int
    size_unit_cells: Optional[Tuple[float, float, float]]
    proper_only: bool
    pair_opposites: bool
    passivation: PassivationSpec
    charges: Dict[str,int]
    materials: List[MaterialSpec]
    twins: Optional[List[Dict[str, Any]]] = None
    construction_origin: Optional[Dict[str, Any]] = None
    facet_reconstruction: FacetReconstructionSpec = field(default_factory=FacetReconstructionSpec)
    post_treatment: PostTreatmentSpec = field(default_factory=PostTreatmentSpec)
    experimental: Dict[str, Any] = field(default_factory=dict)
    stack: StackSpec = field(default_factory=StackSpec)
    facet_geometry: Dict[str, Any] = field(default_factory=dict)  # {enabled, role_tolerance}
    # Distance mode: one plane distance per facet family (Å from the construction origin);
    # the seeds then carry gamma = h and the cut uses R = min h, aspect (1, 1, 1).
    facet_distances: Optional[Dict[str, float]] = None
    radius_ang: Optional[float] = None
    # Target mode (with facet_distances): {m, w, centres, roundings, max_builds}
    target: Optional[Dict[str, Any]] = None
