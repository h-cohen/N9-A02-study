"""Data preparation for E01_compositions (streams, splits, class pairs).

Part A only (streams, splits, class pairs). This package is the *only* new
code location allowed by the E01 implementation contract; it is CPU-only and
never imports the model/backbone code in ``src/cow`` beyond read-only audio
feature settings recorded in E00 verify.md.
"""

from .ontology import (
    build_hierarchy,
    ensure_ontology,
    load_ontology,
    sha256_file,
    smeared_ancestors,
    AUDIOSET_ONTOLOGY_URL,
    AUDIOSET_ONTOLOGY_COMMIT,
)
from .fsd50k import (
    load_vocabulary,
    load_ground_truth,
    load_clip_info,
    read_durations,
    compute_stems,
    select_stream_classes,
    restrict_labels,
    background_pool,
    source_disjointness,
)
from .coco import (
    COCO_ORDER_VOC_FIRST,
    coco_order_alphabetical,
    coco_hash_split,
    load_coco_instances,
)
from .pairs import pair_quartiles
from .audio import (
    load_wav_mono,
    resample,
    trim_active,
    log_mel,
    beats_spectrum,
)

__all__ = [
    "build_hierarchy",
    "ensure_ontology",
    "load_ontology",
    "sha256_file",
    "smeared_ancestors",
    "AUDIOSET_ONTOLOGY_URL",
    "AUDIOSET_ONTOLOGY_COMMIT",
    "load_vocabulary",
    "load_ground_truth",
    "load_clip_info",
    "read_durations",
    "compute_stems",
    "select_stream_classes",
    "restrict_labels",
    "background_pool",
    "source_disjointness",
    "COCO_ORDER_VOC_FIRST",
    "coco_order_alphabetical",
    "coco_hash_split",
    "load_coco_instances",
    "pair_quartiles",
    "load_wav_mono",
    "resample",
    "trim_active",
    "log_mel",
    "beats_spectrum",
]
