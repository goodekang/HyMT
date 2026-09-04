"""Protocol constants taken from the study design (Methods / Table 1)."""

from __future__ import annotations

ROOM_TYPES = (
    "living_room",
    "bedroom",
    "kitchen",
    "dining_room",
    "bathroom",
    "home_office",
)

ROOM_LABELS = {
    "living_room": "Living room",
    "bedroom": "Bedroom",
    "kitchen": "Kitchen",
    "dining_room": "Dining room",
    "bathroom": "Bathroom",
    "home_office": "Home office",
}

# Places365-Standard training-split category names used for discovery curation.
PLACES365_CATEGORIES = dict(ROOM_LABELS)
PLACES365_CATEGORIES.update(
    {
        "living_room": "living_room",
        "dining_room": "dining_room",
        "home_office": "home_office",
    }
)

# Image counts after curation (discovery / ADE20K external I).
N_ROOM_DISCOVERY = {
    "living_room": 486,
    "bedroom": 462,
    "kitchen": 441,
    "dining_room": 338,
    "bathroom": 352,
    "home_office": 333,
}
N_DISCOVERY = 2412

N_ROOM_ADE20K = {
    "living_room": 141,
    "bedroom": 118,
    "kitchen": 122,
    "dining_room": 79,
    "bathroom": 84,
    "home_office": 74,
}
N_ADE20K = 618
N_SABENCH = 1500
N_PROFESSIONAL_IMAGES = 360

# Held-out discovery test counts by room (sum 483). Remaining 1,929 images
# are split 1,688 / 241 for train / val, stratified on room type.
N_ROOM_TEST = {
    "living_room": 97,
    "bedroom": 93,
    "kitchen": 88,
    "dining_room": 68,
    "bathroom": 70,
    "home_office": 67,
}
N_TRAIN = 1688
N_VAL = 241
N_TEST = 483

# Val allocation on the 1,929 non-test images (proportional, then rounded to 241).
N_ROOM_VAL = {
    "living_room": 49,
    "bedroom": 46,
    "kitchen": 44,
    "dining_room": 34,
    "bathroom": 35,
    "home_office": 33,
}

DATAEFF_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)
DATAEFF_TRAIN_COUNTS = (169, 422, 844, 1266, 1688)

N_SEEDS = 5
DEFAULT_SEEDS = (42, 43, 44, 45, 46)

APPEAL_BINS = 7
APPEAL_MIN = 1.0
APPEAL_MAX = 7.0
BIN_CENTERS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)

# Rating protocol.
DISCOVERY_SESSION_IMAGES = 120
ADE_SESSION_IMAGES = 80
PROFESSIONAL_MEDIAN_RATERS = 14
LAY_MEDIAN_RATERS = 21
LAY_BALANCED_K = 15
PROFESSIONAL_BALANCED_K = 12
ATTENTION_CHECKS_PER_SESSION = 6
MAX_FAILED_CHECKS = 1
MIN_MEDIAN_RT_SEC = 1.5
RATER_LOO_CORR_MIN = 0.1
PHASH_HAMMING_MAX = 6
MIN_SHORT_SIDE = 512
RATING_LONG_SIDE = 1024
DESCRIPTOR_LONG_SIDE = 512
MODEL_INPUT_SIZE = 224

# HyMT optimisation (Methods).
LORA_RANK = 8
LORA_LAST_BLOCKS = 6
CLIP_EMBED_DIM = 768
CLIP_WIDTH = 1024
CLIP_DEPTH = 24
FUSION_DIM = 256
FEAT_HIDDEN = 64
FEAT_DROPOUT = 0.2
N_FEATURES = 27
AUX_LOSS_WEIGHT = 0.5
ADAPTER_LR = 2.0e-5
HEAD_LR = 1.0e-4
WEIGHT_DECAY = 0.01
BATCH_SIZE = 32
MAX_EPOCHS = 40
CROP_SCALE = (0.8, 1.0)

# LightGBM baseline.
GBM_TREES = 500
GBM_LR = 0.03
GBM_MAX_DEPTH = 5
GBM_FEATURE_FRACTION = 0.8
GBM_BAGGING_FRACTION = 0.8

# Decluttering experiment.
N_DECLUTTER_PAIRS = 128
DECLUTTER_JUDGES = 96
DECLUTTER_PAIRS_PER_JUDGE = 32
DECLUTTER_JUDGEMENTS_PER_PAIR = 24
DECLUTTER_PROMPT = "empty clean surface, same room, same lighting"
SAM_MIN_MASK_FRAC = 0.005

# Curation: Places365 candidates before filtering.
CANDIDATES_PER_ROOM = 500

COHORTS = ("discovery", "ade20k", "professional", "sabench")

FEATURE_NAMES = (
    "natural_light_fraction",
    "mean_luminance",
    "wall_lightness",
    "rms_contrast",
    "colour_harmony",
    "hue_entropy",
    "distinct_dominant_colours",
    "warm_cool_balance",
    "mean_saturation",
    "colourfulness",
    "ceiling_visibility",
    "floor_visibility",
    "aspect_ratio",
    "phog_self_similarity",
    "edge_density",
    "vertical_symmetry",
    "anisotropy",
    "vanishing_line_regularity",
    "rule_of_thirds_saliency",
    "fractal_dimension",
    "visual_clutter",
    "object_count",
    "greenery_fraction",
    "text_signage",
    "blur_defocus",
    "compression_noise",
    "image_resolution",
)

FEATURE_FAMILIES = {
    "light": (
        "natural_light_fraction",
        "mean_luminance",
        "wall_lightness",
        "rms_contrast",
    ),
    "colour": (
        "colour_harmony",
        "hue_entropy",
        "distinct_dominant_colours",
        "warm_cool_balance",
        "mean_saturation",
        "colourfulness",
    ),
    "space": (
        "ceiling_visibility",
        "floor_visibility",
        "aspect_ratio",
    ),
    "structure": (
        "phog_self_similarity",
        "edge_density",
        "vertical_symmetry",
        "anisotropy",
        "vanishing_line_regularity",
        "rule_of_thirds_saliency",
        "fractal_dimension",
    ),
    "content": (
        "visual_clutter",
        "object_count",
        "greenery_fraction",
        "text_signage",
    ),
    "quality": (
        "blur_defocus",
        "compression_noise",
        "image_resolution",
    ),
}

assert len(FEATURE_NAMES) == N_FEATURES
assert sum(N_ROOM_DISCOVERY.values()) == N_DISCOVERY
assert sum(N_ROOM_ADE20K.values()) == N_ADE20K
assert sum(N_ROOM_TEST.values()) == N_TEST
assert sum(N_ROOM_VAL.values()) == N_VAL
assert N_TRAIN + N_VAL + N_TEST == N_DISCOVERY
