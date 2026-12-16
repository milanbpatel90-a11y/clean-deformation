"""Canonical Jigu V2 11-component anatomical segmentation schema.

Annotation IDs follow the V2 mask contract used by ``annotations/jigu-v2``:

    0    Background
    1    Left lens        (wearer's left)
    2    Right lens       (wearer's right)
    3    Left rim         (wearer's left)
    4    Right rim        (wearer's right)
    5    Bridge
    6    Left temple      (wearer's left)
    7    Right temple     (wearer's right)
    8    Left hinge       (wearer's left)
    9    Right hinge      (wearer's right)
    10   Left nose pad    (wearer's left)
    11   Right nose pad   (wearer's right)
    255  Unknown / Ignore

Left/right always refer to the wearer, never to image position. Image-position
to wearer-side conversion is only a documented heuristic for unmirrored
front-facing catalog photos (wearer-left appears on image-right) and is only
ever applied to geometry-proposed components, never to AI detections.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Canonical annotation IDs (V2 contract).
BACKGROUND = 0
LEFT_LENS = 1
RIGHT_LENS = 2
LEFT_RIM = 3
RIGHT_RIM = 4
BRIDGE = 5
LEFT_TEMPLE = 6
RIGHT_TEMPLE = 7
LEFT_HINGE = 8
RIGHT_HINGE = 9
LEFT_NOSE_PAD = 10
RIGHT_NOSE_PAD = 11
IGNORE = 255

COMPONENT_NAMES: dict[int, str] = {
    BACKGROUND: "background",
    LEFT_LENS: "left_lens",
    RIGHT_LENS: "right_lens",
    LEFT_RIM: "left_rim",
    RIGHT_RIM: "right_rim",
    BRIDGE: "bridge",
    LEFT_TEMPLE: "left_temple",
    RIGHT_TEMPLE: "right_temple",
    LEFT_HINGE: "left_hinge",
    RIGHT_HINGE: "right_hinge",
    LEFT_NOSE_PAD: "left_nose_pad",
    RIGHT_NOSE_PAD: "right_nose_pad",
    IGNORE: "unknown",
}

# All anatomical component IDs required for the V2 11-component interface.
ANATOMY_IDS: tuple[int, ...] = tuple(range(1, 12))

# Canonical annotation ID -> legacy pipeline component key. Hinge IDs are
# included so downstream consumers that support them receive the masks;
# consumers that do not simply ignore the extra keys.
LEGACY_COMPONENT_NAMES: dict[int, str] = {
    LEFT_LENS: "left_lens",
    RIGHT_LENS: "right_lens",
    LEFT_RIM: "left_rim",
    RIGHT_RIM: "right_rim",
    BRIDGE: "bridge",
    LEFT_TEMPLE: "left_temple",
    RIGHT_TEMPLE: "right_temple",
    LEFT_HINGE: "left_hinge",
    RIGHT_HINGE: "right_hinge",
    LEFT_NOSE_PAD: "left_nose_pad",
    RIGHT_NOSE_PAD: "right_nose_pad",
}

# Per-component resolution statuses reported by the anatomy layer.
STATUS_AI_DETECTED = "ai_detected"
STATUS_GEOMETRY_PROPOSED = "geometry_proposed"
STATUS_UNAVAILABLE = "unavailable_no_evidence"
STATUS_UNRESOLVED_ORIENTATION = "unresolved_orientation"
STATUS_SPLIT_FAILED = "split_failed"

# Checkpoint class label -> (annotation id, provenance).
# provenance is "ai" when the checkpoint emits a wearer-side-resolved class,
# or "ai_unpaired" when it emits a class covering both sides (left/right
# identity must be resolved geometrically and stays geometry-proposed).
@dataclass(frozen=True)
class ClassMapping:
    annotation_id: int | None
    provenance: str  # "ai" | "ai_unpaired" | "ignore"
    targets: tuple[int, ...] = ()  # annotation ids this class can support


# Explicit mapping for the trained checkpoint currently in models/best.pt
# (YOLOv8n-seg, 6 classes, SHA-256 deac564e... — see reports/v2_checkpoint_scan.json).
# It emits wearer-resolved classes only for lenses and bridge. Rim, temple and
# nose pad are single unpaired classes, so per-side IDs 3/4, 6/7, 10/11 can
# only be geometry proposals. No hinge class exists in this checkpoint.
BEST_PT_CLASS_MAP: dict[str, ClassMapping] = {
    "left_lens": ClassMapping(LEFT_LENS, "ai"),
    "right_lens": ClassMapping(RIGHT_LENS, "ai"),
    "bridge": ClassMapping(BRIDGE, "ai"),
    "eyewear_rim": ClassMapping(None, "ai_unpaired", targets=(LEFT_RIM, RIGHT_RIM)),
    "eyewear_temple": ClassMapping(None, "ai_unpaired", targets=(LEFT_TEMPLE, RIGHT_TEMPLE)),
    "nose_pad": ClassMapping(None, "ai_unpaired", targets=(LEFT_NOSE_PAD, RIGHT_NOSE_PAD)),
    "rim": ClassMapping(None, "ai_unpaired", targets=(LEFT_RIM, RIGHT_RIM)),
    "temple": ClassMapping(None, "ai_unpaired", targets=(LEFT_TEMPLE, RIGHT_TEMPLE)),
}

# Canonical V2 checkpoint schema: a model trained on the Jigu-V2 annotation
# contract emits wearer-resolved names for every component.
V2_CLASS_MAP: dict[str, ClassMapping] = {
    "left_lens": ClassMapping(LEFT_LENS, "ai"),
    "right_lens": ClassMapping(RIGHT_LENS, "ai"),
    "left_rim": ClassMapping(LEFT_RIM, "ai"),
    "right_rim": ClassMapping(RIGHT_RIM, "ai"),
    "bridge": ClassMapping(BRIDGE, "ai"),
    "left_temple": ClassMapping(LEFT_TEMPLE, "ai"),
    "right_temple": ClassMapping(RIGHT_TEMPLE, "ai"),
    "left_hinge": ClassMapping(LEFT_HINGE, "ai"),
    "right_hinge": ClassMapping(RIGHT_HINGE, "ai"),
    "left_nose_pad": ClassMapping(LEFT_NOSE_PAD, "ai"),
    "right_nose_pad": ClassMapping(RIGHT_NOSE_PAD, "ai"),
}

# Name aliases accepted from checkpoints that use the dataset naming.
_NAME_ALIASES = {
    "left_lens_area": "left_lens",
    "right_lens_area": "right_lens",
    "left_pad": "left_nose_pad",
    "right_pad": "right_nose_pad",
    "left_arm": "left_temple",
    "right_arm": "right_temple",
    "left_hinge_area": "left_hinge",
    "right_hinge_area": "right_hinge",
    "hinge_left": "left_hinge",
    "hinge_right": "right_hinge",
}


def canonical_name(label: str) -> str:
    label = _NAME_ALIASES.get(label, label)
    return label


def build_class_map(class_labels: list[str] | set[str]) -> dict[str, ClassMapping]:
    """Select the explicit checkpoint->annotation mapping for a model's labels.

    If every wearer-resolved V2 name is present, the canonical V2 map is used.
    Otherwise the best.pt 6-class map is used for its known labels; unknown
    labels are ignored (never guessed into anatomical IDs).
    """
    labels = {canonical_name(str(c)) for c in class_labels}
    if {"left_lens", "right_lens", "left_rim", "right_rim", "left_hinge",
            "right_hinge", "left_nose_pad", "right_nose_pad"} <= labels:
        return {k: v for k, v in V2_CLASS_MAP.items() if k in labels}
    return {k: v for k, v in BEST_PT_CLASS_MAP.items() if k in labels}


@dataclass
class AnatomyObservation:
    """Per-view segmentation output in the canonical 11-component schema."""

    view: str
    masks: dict[int, "np.ndarray"] = field(default_factory=dict)  # type: ignore[name-defined]
    ai_detected: set[int] = field(default_factory=set)
    geometry_proposed: set[int] = field(default_factory=set)
    unavailable: set[int] = field(default_factory=set)
    detections: list[dict] = field(default_factory=list)
    confidence_threshold: float = 0.6
    requires_manual_review: bool = True
    # Unpaired checkpoint masks that could not be wearer-side resolved for
    # this view (e.g. side/top/folded). Keys are checkpoint class labels.
    unpaired_masks: dict[str, "np.ndarray"] = field(default_factory=dict)  # type: ignore[name-defined]
    # annotation_id -> resolution status (see STATUS_* constants).
    component_status: dict[int, str] = field(default_factory=dict)
    # Documented assumption applied, e.g. "unmirrored_front_photo".
    orientation_assumption: str | None = None
