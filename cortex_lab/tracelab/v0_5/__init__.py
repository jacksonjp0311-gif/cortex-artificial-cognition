"""TraceLab v0.5 — Zero-Shot Non-Abelian O(2)/Dihedral D_4 Geometric Algebra Engine & Stable NL Transfer."""

try:
    from .dihedral_benchmark import (
        DEFAULT_ENTITY_NAMES,
        DihedralGraphInput,
        LABEL_EAST,
        LABEL_NORTH,
        LABEL_SOUTH,
        LABEL_UNKNOWN,
        LABEL_WEST,
        NUM_REL_TYPES,
        PHASE_NAMES,
        PHASE_VECTORS,
        REL_ALIAS,
        REL_LINKS,
        REL_OPPOSES,
        REL_ROTATES,
        REL_STOP,
        VOCAB_SIZE,
        oracle_backward_d4,
        oracle_forward_d4,
        parse_nl_d4_puzzle,
        verify_dual_oracle_d4,
    )
except ImportError:
    pass
try:
    from .infer_numpy_v5 import NumpyCortexGeoReasonerV5, export_torch_v5_to_npz
except ImportError:
    NumpyCortexGeoReasonerV5 = None  # type: ignore[assignment]
    export_torch_v5_to_npz = None  # type: ignore[assignment]

__all__ = [
    "DEFAULT_ENTITY_NAMES",
    "DihedralGraphInput",
    "LABEL_EAST",
    "LABEL_NORTH",
    "LABEL_SOUTH",
    "LABEL_UNKNOWN",
    "LABEL_WEST",
    "NUM_REL_TYPES",
    "PHASE_NAMES",
    "PHASE_VECTORS",
    "REL_ALIAS",
    "REL_LINKS",
    "REL_OPPOSES",
    "REL_ROTATES",
    "REL_STOP",
    "VOCAB_SIZE",
    "NumpyCortexGeoReasonerV5",
    "export_torch_v5_to_npz",
    "oracle_backward_d4",
    "oracle_forward_d4",
    "parse_nl_d4_puzzle",
    "verify_dual_oracle_d4",
]
