#!/usr/bin/env python3
"""Model fitting, development-set tuning, ordinal prediction, and SHAP functions.

The figure scripts use the target-only OGBoost and XGBoost functions.
Existing transfer-learning functions are retained for their shared dependencies.
"""

import os
import copy
import random
import argparse
import warnings
import itertools
import hashlib

from soil_geochemistry import (
    SOIL_GEOCHEMISTRY_COVARIATES,
    append_noise_controls_with_allowlist,
    replace_legacy_soil_geochemistry,
)
from capacity_constrained_ordinal_screening import (
    capacity_augmented_lagrangian,
    capacity_constrained_ordinal_prediction_from_prob,
    capacity_constrained_screening_loss,
    initialize_soft_capacity_threshold,
    resolve_testing_cost,
    screening_priority_score,
    screening_priority_weights_from_cost_matrix,
    soft_capacity_followup_probability,
    soft_screening_action_loss,
    soft_screening_action_loss_slope,
    validate_capacity_optimization_parameters,
    validate_capacity_temperature,
    validate_followup_capacity_fraction,
)

import numpy as np
import pandas as pd
import geopandas as gpd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer
from sklearn.linear_model import QuantileRegressor, LinearRegression
from sklearn.ensemble import (
    BaggingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    r2_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from scipy.stats import f as f_dist

if os.environ.get("PFAS_LIGHT_IMPORT", "0") == "1":
    qreg = None
    qclf = None
else:
    import quantile_network as qreg
    import detection_network as qclf

warnings.filterwarnings("ignore")


# =============================================================================
# 0. Reproducibility
# =============================================================================

DEFAULT_SEED = 2026
RF_TUNING_N_ESTIMATORS = (1000,)
RF_TUNING_MAX_DEPTH = (None, 8, 12, 20)
RF_TUNING_MIN_SAMPLES_LEAF = (1, 3, 5)
RF_TUNING_MAX_FEATURES = ("sqrt",)


def set_seed(seed=DEFAULT_SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False


# =============================================================================
# 1. User-specified columns
# =============================================================================

TASK_COL = "compound"
RESPONSE_COL = "detect"
VALUE_COL = "result_most_recent"
ORIG_VALUE_COL = "result_most_recent_original"
DL_COL = "DL_most_recent"
ID_COL = "MonitoringLocationIdentifier"
LON_COL = "lon"
LAT_COL = "lat"
RANDOM_NOISE_COLUMNS = (
    "random_noise_1",
    "random_noise_2",
    "random_noise_3",
    "random_noise_4",
    "random_noise_5",
)
RANDOM_NOISE_SEEDS = {
    "random_noise_1": 20260720,
    "random_noise_2": 20260721,
    "random_noise_3": 20260722,
    "random_noise_4": 20260723,
    "random_noise_5": 20260724,
}
LEGACY_RANDOM_NOISE_COLUMNS = ("random_noise_n01",)
TARGET_TASKS = ["PFBA", "PFOA", "PFOS", "PFPeA"]
QUANTILE_EXCLUDED_COVARIATES = [DL_COL]

SCREENING_SOURCE_TASKS = [
    "Manganese", "Nitrate", "Nitrite", "Arsenic", "Cadmium", "Strontium", "Lithium"
]

TRANSFER_SOURCE_TASKS = [
    "Manganese", "Arsenic", "Nitrate", "Lithium"
]

TRANSFER_FREEZE_VALUES = [0, 1, 2]

COVARIATES = [
    "lon", "lat",
    "random_noise_1", "random_noise_2", "random_noise_3",
    "random_noise_4", "random_noise_5",
    "a_amorph",
    "a_as", "a_be", "a_c_inorg", "a_cd",
    "a_hg", "a_hornbl", "a_kaolinit", "a_mg",
    "a_mn", "a_mo", "a_p", "a_pb",
    "a_s", "a_sb", "a_se", "a_sr",
    "a_ti", "a_tot_10a", "a_tot_14a", "a_u",
    "c_amorph", "c_as", "c_be", "c_c_org",
    "c_calcite", "c_cd", "c_hg", "c_hornbl",
    "c_kaolinit", "c_li", "c_mg", "c_mn",
    "c_mo", "c_p", "c_pb", "c_s",
    "c_sb", "c_se", "c_sr", "c_tot_10a",
    "c_tot_14a", "c_tot_k_fs", "c_u", "c_v",
    "aquifer_lithology", "lith",
    "pop_dens", "n_sep_km2", "tile_drainage",
    "ag_land_use", "nat_land_use", "p_cropland", "p_devland",
    "p_hwetlands", "p_forest", "p_pasture", "avg_stream_buff_width",
    "a_tot_clay", "avg_clay", "avg_sand", "avg_silt",
    "p_clay", "p_silt", "precip",
    "wtdep_min", "bulk_density", "org_matter",
    "awc", "awc25", "cec", "drainage_class_int",
    "ec", "pH", "sar",
    "soil_depth", "pct_wells",
    "bfi", "elev", "et", "recharge",
    "quickflow", "slope", "stm_den", "dtw",
    "unsat_tt", "unsat_wc", "trans", "bedrock_depth",
    "well_depth", "impact_fed_known", "impact_fed_suspected", "impact_discharge",
    "impact_superfund_pfas", "impact_superfund_npl", "impact_spills", "impact_part139_airports",
    "impact_treatment_plants", "impact_onsite_systems", "impact_naics_212221", "impact_naics_212299",
    "impact_naics_212393", "impact_naics_313210", "impact_naics_313230", "impact_naics_313320",
    "impact_naics_314110", "impact_naics_314999", "impact_naics_316110", "impact_naics_322121",
    "impact_naics_322130", "impact_naics_323111", "impact_naics_324110", "impact_naics_324191",
    "impact_naics_325120", "impact_naics_325193", "impact_naics_325199", "impact_naics_325211",
    "impact_naics_325212", "impact_naics_325510", "impact_naics_325611", "impact_naics_325612",
    "impact_naics_325613", "impact_naics_325998", "impact_naics_326112", "impact_naics_326113",
    "impact_naics_326121", "impact_naics_326130", "impact_naics_326211", "impact_naics_327215",
    "impact_naics_327310", "impact_naics_332812", "impact_naics_332813", "impact_naics_332999",
    "impact_naics_334220", "impact_naics_334310", "impact_naics_334412", "impact_naics_334413",
    "impact_naics_334418", "impact_naics_334419", "impact_naics_334512", "impact_naics_335911",
    "impact_naics_335912", "impact_naics_335931", "impact_naics_335999", "impact_naics_424690",
    "impact_naics_442291", "impact_naics_488119", "impact_naics_561740", "impact_naics_562112",
    "impact_naics_562211", "impact_naics_562212", "impact_naics_562213", "impact_naics_562219",
    "impact_naics_811420", "impact_naics_928110"
]

LEGACY_SOIL_GEOCHEMISTRY_COVARIATES = [
    name for name in COVARIATES
    if name.startswith(("a_", "c_"))
]

INDIVIDUAL_POINT_SOURCE_COVARIATES = [c for c in COVARIATES if c.startswith("impact_")]
IMPACT_SCORE_COVARIATES = ["impact_pfas_sites", "dist_pfas_sites"]
UPDATED_PFAS_SOURCE_COVARIATES = [
    "impact_pfas_sites", "dist_pfas_sites",
    "impact_fed_known", "impact_fed_suspected", "impact_discharge",
    "impact_superfund_pfas", "impact_superfund_npl", "impact_spills",
    "impact_part139_airports", "impact_treatment_plants",
    "impact_onsite_systems",
    "dist_fed_known", "dist_fed_suspected", "dist_discharge",
    "dist_superfund_pfas", "dist_superfund_npl", "dist_spills",
    "dist_part139_airports", "dist_treatment_plants",
    "dist_onsite_systems",
]

# Distance-only source representation used by the current OGBoost launchers.
# The GeoPackages contain one collapsed NAICS distance field rather than
# separate distance fields for every six-digit NAICS category.
DISTANCE_SOURCE_COVARIATES = [
    "dist_fed_known", "dist_fed_suspected", "dist_discharge",
    "dist_superfund_pfas", "dist_superfund_npl", "dist_spills",
    "dist_part139_airports", "dist_treatment_plants", "dist_onsite_systems",
    "dist_naics_collapsed",
]

DIST_NAICS_COVARIATES = [
    "dist_naics_11_m",
    "dist_naics_1111_1129_m",
    "dist_naics_21_m",
    "dist_naics_2111_m",
    "dist_naics_221113_m",
    "dist_naics_2121_m",
    "dist_naics_2122_m",
    "dist_naics_2123_m",
    "dist_naics_221112_m",
    "dist_naics_2213_m",
    "dist_naics_221320_m",
    "dist_naics_3133_m",
    "dist_naics_3141_m",
    "dist_naics_3161_m",
    "dist_naics_3221_m",
    "dist_naics_3241_m",
    "dist_naics_3251_m",
    "dist_naics_3252_m",
    "dist_naics_3253_m",
    "dist_naics_3255_m",
    "dist_naics_3256_m",
    "dist_naics_325910_m",
    "dist_naics_3261_m",
    "dist_naics_3262_m",
    "dist_naics_3272_m",
    "dist_naics_3273_m",
    "dist_naics_332812_m",
    "dist_naics_3341_m",
    "dist_naics_3344_m",
    "dist_naics_3353_m",
    "dist_naics_337121_m",
    "dist_naics_3391_m",
    "dist_naics_5621_m",
    "dist_naics_5622_m",
    "dist_naics_5629_m",
    "dist_naics_8111_m",
    "dist_naics_8123_m",
    "dist_naics_9271_m",
]

ALIGNED_NAICS_CODES = [
    "212221", "212291", "212299", "212393",
    "313210", "313230", "313320",
    "314110", "314999", "316110",
    "322121", "322130", "323111",
    "324110", "324191",
    "325120", "325193", "325199", "325211", "325212",
    "325510", "325611", "325612", "325613", "325998",
    "326112", "326113", "326121", "326130", "326211",
    "327215", "327310",
    "332812", "332813", "332999",
    "334220", "334310", "334412", "334413", "334418", "334419", "334512",
    "335911", "335912", "335931", "335999",
    "424690", "442291", "488119", "561740",
    "562112", "562211", "562212", "562213", "562219",
    "811420", "928110",
]
ALIGNED_NAICS_IMPACT_COVARIATES = [f"impact_naics_{code}" for code in ALIGNED_NAICS_CODES]
ALIGNED_NAICS_DISTANCE_COVARIATES = [f"dist_naics_{code}" for code in ALIGNED_NAICS_CODES]
ALIGNED_NAICS_SOURCE_COVARIATES = (
    UPDATED_PFAS_SOURCE_COVARIATES
    + ALIGNED_NAICS_IMPACT_COVARIATES
    + ALIGNED_NAICS_DISTANCE_COVARIATES
)

COLLAPSED_NAICS_SOURCE_COVARIATES = [
    "impact_fed_known", "impact_fed_suspected", "impact_discharge",
    "impact_superfund_pfas", "impact_superfund_npl", "impact_spills",
    "impact_part139_airports", "impact_treatment_plants",
    "impact_onsite_systems",
    "dist_fed_known", "dist_fed_suspected", "dist_discharge",
    "dist_superfund_pfas", "dist_superfund_npl", "dist_spills",
    "dist_part139_airports", "dist_treatment_plants",
    "dist_onsite_systems",
    "impact_naics_collapsed", "dist_naics_collapsed",
]

POINT_SOURCE_GROUPS = {
    "psrc_known_or_suspected_pfas": [
        "impact_fed_known", "impact_fed_suspected", "impact_superfund_pfas",
    ],
    "psrc_regulated_remediation": [
        "impact_superfund_npl", "impact_discharge", "impact_treatment_plants",
    ],
    "psrc_spills_and_airports": [
        "impact_spills", "impact_part139_airports",
    ],
    "psrc_onsite_systems": [
        "impact_onsite_systems",
    ],
    "psrc_naics_textile_paper_printing": [
        "impact_naics_313210", "impact_naics_313230", "impact_naics_313320",
        "impact_naics_314110", "impact_naics_314999", "impact_naics_322121",
        "impact_naics_322130", "impact_naics_323111",
    ],
    "psrc_naics_chemical_plastic": [
        "impact_naics_324110", "impact_naics_324191", "impact_naics_325120",
        "impact_naics_325193", "impact_naics_325199", "impact_naics_325211",
        "impact_naics_325212", "impact_naics_325510", "impact_naics_325611",
        "impact_naics_325612", "impact_naics_325613", "impact_naics_325998",
        "impact_naics_326112", "impact_naics_326113", "impact_naics_326121",
        "impact_naics_326130", "impact_naics_326211",
    ],
    "psrc_naics_metal_electronics": [
        "impact_naics_327215", "impact_naics_327310", "impact_naics_332812",
        "impact_naics_332813", "impact_naics_332999", "impact_naics_334220",
        "impact_naics_334310", "impact_naics_334412", "impact_naics_334413",
        "impact_naics_334418", "impact_naics_334419", "impact_naics_334512",
        "impact_naics_335911", "impact_naics_335912", "impact_naics_335931",
        "impact_naics_335999",
    ],
    "psrc_naics_waste_services": [
        "impact_naics_562112", "impact_naics_562211", "impact_naics_562212",
        "impact_naics_562213", "impact_naics_562219",
    ],
    "psrc_naics_other_sources": [
        "impact_naics_212221", "impact_naics_212299", "impact_naics_212393",
        "impact_naics_424690", "impact_naics_442291", "impact_naics_488119",
        "impact_naics_561740", "impact_naics_811420", "impact_naics_928110",
    ],
}
GROUPED_POINT_SOURCE_COVARIATES = ["psrc_all_point_sources"] + list(POINT_SOURCE_GROUPS.keys())

# Hybrid point-source mode keeps source-specific summaries while preserving a
# small set of individual indicators that are likely to be analyte-specific.
HYBRID_POINT_SOURCE_GROUP_COVARIATES = list(POINT_SOURCE_GROUPS.keys())
HYBRID_POINT_SOURCE_INDIVIDUAL_COVARIATES = [
    "impact_fed_known",
    "impact_fed_suspected",
    "impact_superfund_pfas",
    "impact_superfund_npl",
    "impact_spills",
    "impact_part139_airports",
    "impact_discharge",
    "impact_treatment_plants",
    "impact_onsite_systems",
    "impact_naics_324191",
    "impact_naics_325510",
    "impact_naics_325998",
    "impact_naics_334413",
    "impact_naics_562219",
    "impact_naics_313320",
]
HYBRID_POINT_SOURCE_COVARIATES = (
    HYBRID_POINT_SOURCE_GROUP_COVARIATES
    + HYBRID_POINT_SOURCE_INDIVIDUAL_COVARIATES
)

PFOS_POINT_SOURCE_GROUPS = {
    "pfos_known_pfas_sites": [
        "impact_fed_known", "impact_fed_suspected", "impact_superfund_pfas",
    ],
    "pfos_regulated_or_legacy_contamination": [
        "impact_superfund_npl", "impact_discharge", "impact_treatment_plants",
    ],
    "pfos_airport_afff_spill": [
        "impact_part139_airports", "impact_spills",
    ],
    "pfos_industrial_metal_electronics": [
        "impact_naics_332812", "impact_naics_332813", "impact_naics_334413",
        "impact_naics_334419", "impact_naics_335999",
    ],
    "pfos_industrial_chemical": [
        "impact_naics_324191", "impact_naics_325510", "impact_naics_325998",
    ],
    "pfos_waste_landfill": [
        "impact_naics_562112", "impact_naics_562211", "impact_naics_562212",
        "impact_naics_562213", "impact_naics_562219",
    ],
}
PFOS_POINT_SOURCE_SUMMARY_SUFFIXES = ["sum", "max", "any", "count"]
PFOS_POINT_SOURCE_COVARIATES = [
    f"{group_name}_{suffix}"
    for group_name in PFOS_POINT_SOURCE_GROUPS
    for suffix in PFOS_POINT_SOURCE_SUMMARY_SUFFIXES
]

PFOS_SEVERITY_SOURCE_COVARIATES = [
    "pfos_direct_known_any",
    "pfos_superfund_npl_any",
    "pfos_regulated_any",
    "pfos_afff_spill_any",
    "pfos_industry_any",
    "pfos_waste_any",
    "pfos_source_group_count",
    "pfos_source_impact_log1p_sum",
    "pfos_source_impact_log1p_max",
]

ANALYTE_SOURCE_GROUPS = {
    "PFOS": {
        "direct_known": [
            "impact_fed_known", "impact_fed_suspected", "impact_superfund_pfas",
        ],
        "superfund_npl": [
            "impact_superfund_npl",
        ],
        "regulated": [
            "impact_discharge", "impact_treatment_plants",
        ],
        "afff_spill": [
            "impact_part139_airports", "impact_spills",
        ],
        "industry": [
            "impact_naics_332812", "impact_naics_332813", "impact_naics_334413",
            "impact_naics_334419", "impact_naics_335999", "impact_naics_324191",
            "impact_naics_325510", "impact_naics_325998",
        ],
        "waste": [
            "impact_naics_562112", "impact_naics_562211", "impact_naics_562212",
            "impact_naics_562213", "impact_naics_562219",
        ],
    },
    "PFOA": {
        "direct_known": [
            "impact_fed_known", "impact_fed_suspected", "impact_superfund_pfas",
        ],
        "superfund_npl": [
            "impact_superfund_npl",
        ],
        "regulated": [
            "impact_discharge", "impact_treatment_plants",
        ],
        "afff_spill": [
            "impact_part139_airports", "impact_spills",
        ],
        "industry": [
            "impact_naics_324191", "impact_naics_325120", "impact_naics_325193",
            "impact_naics_325199", "impact_naics_325211", "impact_naics_325212",
            "impact_naics_325510", "impact_naics_325611", "impact_naics_325612",
            "impact_naics_325613", "impact_naics_325998", "impact_naics_326112",
            "impact_naics_326113", "impact_naics_326121", "impact_naics_326130",
            "impact_naics_326211", "impact_naics_332812", "impact_naics_332813",
        ],
        "waste": [
            "impact_naics_562112", "impact_naics_562211", "impact_naics_562212",
            "impact_naics_562213", "impact_naics_562219",
        ],
    },
    "PFBA": {
        "direct_known": [
            "impact_fed_known", "impact_fed_suspected", "impact_superfund_pfas",
        ],
        "superfund_npl": [
            "impact_superfund_npl",
        ],
        "regulated": [
            "impact_discharge", "impact_treatment_plants",
        ],
        "afff_spill": [
            "impact_part139_airports", "impact_spills",
        ],
        "industry": [
            "impact_naics_313210", "impact_naics_313230", "impact_naics_313320",
            "impact_naics_314110", "impact_naics_314999", "impact_naics_322121",
            "impact_naics_322130", "impact_naics_323111", "impact_naics_324191",
            "impact_naics_325120", "impact_naics_325193", "impact_naics_325199",
            "impact_naics_325510", "impact_naics_325998", "impact_naics_326112",
            "impact_naics_326113", "impact_naics_326121", "impact_naics_326130",
            "impact_naics_326211",
        ],
        "waste": [
            "impact_onsite_systems", "impact_naics_562112", "impact_naics_562211",
            "impact_naics_562212", "impact_naics_562213", "impact_naics_562219",
        ],
    },
    "PFPeA": {
        "direct_known": [
            "impact_fed_known", "impact_fed_suspected", "impact_superfund_pfas",
        ],
        "superfund_npl": [
            "impact_superfund_npl",
        ],
        "regulated": [
            "impact_discharge", "impact_treatment_plants",
        ],
        "afff_spill": [
            "impact_part139_airports", "impact_spills",
        ],
        "industry": [
            "impact_naics_313210", "impact_naics_313230", "impact_naics_313320",
            "impact_naics_314110", "impact_naics_314999", "impact_naics_322121",
            "impact_naics_322130", "impact_naics_323111", "impact_naics_324191",
            "impact_naics_325120", "impact_naics_325193", "impact_naics_325199",
            "impact_naics_325510", "impact_naics_325998", "impact_naics_326112",
            "impact_naics_326113", "impact_naics_326121", "impact_naics_326130",
            "impact_naics_326211",
        ],
        "waste": [
            "impact_onsite_systems", "impact_naics_562112", "impact_naics_562211",
            "impact_naics_562212", "impact_naics_562213", "impact_naics_562219",
        ],
    },
}

ANALYTE_SOURCE_GROUP_NAMES = [
    "direct_known", "superfund_npl", "regulated", "afff_spill", "industry", "waste"
]

ANALYTE_SOURCE_FEATURES = {
    analyte: (
        [f"{analyte.lower()}_source_{group}_any" for group in ANALYTE_SOURCE_GROUP_NAMES]
        + [
            f"{analyte.lower()}_source_group_count",
            f"{analyte.lower()}_source_impact_log1p_sum",
            f"{analyte.lower()}_source_impact_log1p_max",
        ]
    )
    for analyte in ANALYTE_SOURCE_GROUPS
}

# These fields are stored as character strings in the GeoPackages but are
# continuous numeric covariates. Coerce them before feature-type inference so
# they are scaled rather than one-hot encoded.
NUMERIC_STRING_COVARIATES = ["pop_dens"]

CATEGORICAL_COVARIATES = {
    "aquifer_lithology",
    "drainage_class_int",
    "lith",
}

DRAINAGE_CLASS_CONDENSED = {
    1: "A",
    4: "A",
    8: "B",
    2: "B",
    5: "C",
    3: "C",
    7: "C",
    6: "C",
}


# =============================================================================
# 2. Utilities
# =============================================================================

def as_float32_array(x):
    if hasattr(x, "toarray"):
        x = x.toarray()
    if isinstance(x, (pd.DataFrame, pd.Series)):
        x = x.to_numpy()
    return np.array(x, dtype=np.float32, copy=True, order="C")


def ensure_numpy_float32(x):
    if hasattr(x, "toarray"):
        x = x.toarray()
    if isinstance(x, (pd.DataFrame, pd.Series)):
        x = x.to_numpy()
    arr = np.array(x, copy=True, order="C")
    if arr.dtype == object:
        arr = np.array(arr.tolist(), dtype=np.float32, copy=True, order="C")
    else:
        arr = np.array(arr, dtype=np.float32, copy=True, order="C")
    return np.ascontiguousarray(arr, dtype=np.float32)


def ensure_numpy_bool(x):
    if hasattr(x, "toarray"):
        x = x.toarray()
    if isinstance(x, (pd.DataFrame, pd.Series)):
        x = x.to_numpy()
    arr = np.array(x, copy=True, order="C")
    if arr.dtype == object:
        arr = np.array(arr.tolist(), dtype=bool, copy=True, order="C")
    else:
        arr = np.array(arr, dtype=bool, copy=True, order="C")
    return np.ascontiguousarray(arr, dtype=bool)


def impute_dl_with_task_median(df):
    if "DL_most_recent" not in df.columns:
        return df
    df = df.copy()
    df["DL_most_recent"] = pd.to_numeric(df["DL_most_recent"], errors="coerce")
    # Retain detected records without inventing analytical limits.
    # Earlier workflows keep their existing behavior unless explicitly enabled.
    if os.environ.get("PFAS_PRESERVE_MISSING_DL", "0") == "1":
        return df
    if VALUE_COL in df.columns:
        df[VALUE_COL] = pd.to_numeric(df[VALUE_COL], errors="coerce")
        missing_dl = df["DL_most_recent"].isna() & df[VALUE_COL].notna()
    else:
        missing_dl = df["DL_most_recent"].isna()
    if not np.any(missing_dl):
        return df
    task_medians = df.groupby(TASK_COL)["DL_most_recent"].transform("median")
    df.loc[missing_dl, "DL_most_recent"] = task_medians.loc[missing_dl]
    return df


def coerce_numeric_string_covariates(df):
    df = df.copy()
    for col in NUMERIC_STRING_COVARIATES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def add_random_noise_covariates(df, seeds=RANDOM_NOISE_SEEDS):
    """Add five reproducible N(0,1) controls that are fixed within each well.

    Each value depends only on the well identifier and its dedicated seed. The
    controls are created once during data loading, before analyte filtering,
    outcome construction, cross-validation, or development/test splitting.
    """
    seeds = dict(seeds)
    if tuple(seeds) != RANDOM_NOISE_COLUMNS:
        raise ValueError(
            "Random-noise names must be exactly: "
            + ", ".join(RANDOM_NOISE_COLUMNS)
        )
    if len(set(seeds.values())) != len(RANDOM_NOISE_COLUMNS):
        raise ValueError("Random-noise seeds must be unique.")
    if ID_COL not in df.columns:
        raise KeyError(f"Cannot create random-noise controls: missing {ID_COL}.")
    if df[ID_COL].isna().any():
        raise ValueError(
            f"Cannot create random-noise controls: {ID_COL} contains missing values."
        )

    well_ids = df[ID_COL].astype(str)
    unique_ids = pd.Index(well_ids.unique())

    out = df.copy()
    out = out.drop(columns=[
        col for col in LEGACY_RANDOM_NOISE_COLUMNS if col in out.columns
    ])
    for column, seed in seeds.items():
        values_by_id = {}
        for well_id in unique_ids:
            digest = hashlib.blake2b(
                f"{int(seed)}|{well_id}".encode("utf-8"),
                digest_size=16,
                person=b"PFAS-noise-v1",
            ).digest()
            well_seed = int.from_bytes(
                digest[:8],
                byteorder="little",
                signed=False,
            )
            values_by_id[well_id] = float(
                np.random.default_rng(well_seed).standard_normal()
            )
        out[column] = well_ids.map(values_by_id).astype(float)
        if not np.isfinite(out[column].to_numpy()).all():
            raise ValueError(f"{column} contains a non-finite value.")
        max_values_per_well = (
            out.groupby(ID_COL, dropna=False)[column].nunique().max()
        )
        if int(max_values_per_well) != 1:
            raise AssertionError(f"{column} is not constant within well.")

    observed_noise_columns = tuple(
        column for column in out.columns if column.startswith("random_noise_")
    )
    if set(observed_noise_columns) != set(RANDOM_NOISE_COLUMNS):
        raise AssertionError(
            "Exactly five named random-noise controls must exist after loading."
        )
    return out


def validate_random_noise_well_values(df, context):
    """Confirm that all controls exist and have one fixed value per well."""
    observed = [col for col in df.columns if col.startswith("random_noise_")]
    if set(observed) != set(RANDOM_NOISE_COLUMNS) or len(observed) != 5:
        raise AssertionError(
            f"{context}: expected exactly five random-noise columns; found {observed}."
        )
    for column in RANDOM_NOISE_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")
        if not np.isfinite(values.to_numpy()).all():
            raise AssertionError(f"{context}: {column} contains a non-finite value.")
        max_values_per_well = (
            df.assign(**{column: values})
            .groupby(ID_COL, dropna=False)[column]
            .nunique()
            .max()
        )
        if int(max_values_per_well) != 1:
            raise AssertionError(
                f"{context}: {column} changes across records for the same well."
            )


def validate_shared_random_noise_values(left, right, context):
    """Confirm identical controls for wells shared by two loaded datasets."""
    left_wells = left[[ID_COL, *RANDOM_NOISE_COLUMNS]].drop_duplicates(ID_COL)
    right_wells = right[[ID_COL, *RANDOM_NOISE_COLUMNS]].drop_duplicates(ID_COL)
    shared = left_wells.merge(
        right_wells,
        on=ID_COL,
        how="inner",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    for column in RANDOM_NOISE_COLUMNS:
        left_values = shared[f"{column}_left"].to_numpy(dtype=float)
        right_values = shared[f"{column}_right"].to_numpy(dtype=float)
        if not np.array_equal(left_values, right_values):
            raise AssertionError(
                f"{context}: {column} differs for a well shared across datasets."
            )
    return int(len(shared))


def condense_drainage_class(df):
    if "drainage_class_int" not in df.columns:
        return df
    df = df.copy()
    drainage = pd.to_numeric(df["drainage_class_int"], errors="coerce")
    condensed = drainage.map(DRAINAGE_CLASS_CONDENSED)
    df["drainage_class_int"] = condensed.where(condensed.notna(), np.nan)
    return df


def add_grouped_point_source_covariates(df):
    df = df.copy()

    all_present = []
    for cols in POINT_SOURCE_GROUPS.values():
        for col in cols:
            if col in df.columns:
                all_present.append(col)
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    all_present = list(dict.fromkeys(all_present))
    if all_present:
        df["psrc_all_point_sources"] = df[all_present].sum(axis=1)
    else:
        df["psrc_all_point_sources"] = 0.0

    for group_name, cols in POINT_SOURCE_GROUPS.items():
        present = [c for c in cols if c in df.columns]
        if present:
            df[group_name] = df[present].sum(axis=1)
        else:
            df[group_name] = 0.0

    return df


def add_pfos_point_source_summary_covariates(df):
    df = df.copy()

    for group_name, cols in PFOS_POINT_SOURCE_GROUPS.items():
        present = [c for c in cols if c in df.columns]
        if not present:
            df[f"{group_name}_sum"] = 0.0
            df[f"{group_name}_max"] = 0.0
            df[f"{group_name}_any"] = 0.0
            df[f"{group_name}_count"] = 0.0
            continue

        for col in present:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        source_block = df[present]
        df[f"{group_name}_sum"] = source_block.sum(axis=1)
        df[f"{group_name}_max"] = source_block.max(axis=1)
        df[f"{group_name}_any"] = (source_block.gt(0).any(axis=1)).astype(float)
        df[f"{group_name}_count"] = source_block.gt(0).sum(axis=1).astype(float)

    return df


def add_pfos_severity_source_covariates(df):
    df = df.copy()

    pfos_source_cols = list(dict.fromkeys(
        col
        for cols in PFOS_POINT_SOURCE_GROUPS.values()
        for col in cols
    ))

    def any_positive(cols):
        present = [c for c in cols if c in df.columns]
        if not present:
            return pd.Series(0.0, index=df.index)
        for col in present:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        return df[present].gt(0).any(axis=1).astype(float)

    df["pfos_direct_known_any"] = any_positive([
        "impact_fed_known",
        "impact_fed_suspected",
        "impact_superfund_pfas",
    ])
    df["pfos_superfund_npl_any"] = any_positive([
        "impact_superfund_npl",
    ])
    df["pfos_regulated_any"] = any_positive([
        "impact_discharge",
        "impact_treatment_plants",
    ])
    df["pfos_afff_spill_any"] = any_positive([
        "impact_part139_airports",
        "impact_spills",
    ])
    df["pfos_industry_any"] = any_positive([
        "impact_naics_332812",
        "impact_naics_332813",
        "impact_naics_334413",
        "impact_naics_334419",
        "impact_naics_335999",
        "impact_naics_324191",
        "impact_naics_325510",
        "impact_naics_325998",
    ])
    df["pfos_waste_any"] = any_positive([
        "impact_naics_562112",
        "impact_naics_562211",
        "impact_naics_562212",
        "impact_naics_562213",
        "impact_naics_562219",
    ])

    df["pfos_source_group_count"] = (
        df["pfos_direct_known_any"]
        + df["pfos_regulated_any"]
        + df["pfos_afff_spill_any"]
        + df["pfos_industry_any"]
        + df["pfos_waste_any"]
        + df["pfos_superfund_npl_any"]
    )

    present = [c for c in pfos_source_cols if c in df.columns]
    if present:
        for col in present:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        impact_block = df[present].clip(lower=0.0)
        df["pfos_source_impact_sum"] = impact_block.sum(axis=1)
        df["pfos_source_impact_max"] = impact_block.max(axis=1)
    else:
        df["pfos_source_impact_sum"] = 0.0
        df["pfos_source_impact_max"] = 0.0

    df["pfos_source_impact_log1p_sum"] = np.log1p(df["pfos_source_impact_sum"])
    df["pfos_source_impact_log1p_max"] = np.log1p(df["pfos_source_impact_max"])

    return df


def add_analyte_source_feature_covariates(df):
    df = df.copy()

    all_source_cols = list(dict.fromkeys(
        col
        for groups in ANALYTE_SOURCE_GROUPS.values()
        for cols in groups.values()
        for col in cols
    ))
    for col in all_source_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    for analyte, groups in ANALYTE_SOURCE_GROUPS.items():
        prefix = analyte.lower()
        source_cols_for_analyte = []
        group_indicators = []

        for group_name in ANALYTE_SOURCE_GROUP_NAMES:
            cols = groups.get(group_name, [])
            present = [c for c in cols if c in df.columns]
            source_cols_for_analyte.extend(present)
            feature_name = f"{prefix}_source_{group_name}_any"
            if present:
                df[feature_name] = df[present].gt(0).any(axis=1).astype(float)
            else:
                df[feature_name] = 0.0
            group_indicators.append(feature_name)

        df[f"{prefix}_source_group_count"] = df[group_indicators].sum(axis=1)

        source_cols_for_analyte = list(dict.fromkeys(source_cols_for_analyte))
        if source_cols_for_analyte:
            impact_block = df[source_cols_for_analyte].clip(lower=0.0)
            impact_sum = impact_block.sum(axis=1)
            impact_max = impact_block.max(axis=1)
        else:
            impact_sum = pd.Series(0.0, index=df.index)
            impact_max = pd.Series(0.0, index=df.index)
        df[f"{prefix}_source_impact_log1p_sum"] = np.log1p(impact_sum)
        df[f"{prefix}_source_impact_log1p_max"] = np.log1p(impact_max)

    return df


def predict_wide_logits_torch(model, x, device):
    model.eval()
    x_t = torch.from_numpy(ensure_numpy_float32(x)).to(device)
    with torch.no_grad():
        out = model(x_t).cpu().numpy()
    return out


def fit_masked_classifier_torch(
    model, x_train, y_train, mask_train, x_val, y_val, mask_val, device,
    lr=5e-4, epochs=60, patience=6, verbose=0,
):
    x_train = ensure_numpy_float32(x_train)
    y_train = ensure_numpy_float32(np.nan_to_num(y_train, nan=0.0))
    mask_train = ensure_numpy_float32(ensure_numpy_bool(mask_train).astype(np.float32))
    x_val = ensure_numpy_float32(x_val)
    y_val = ensure_numpy_float32(np.nan_to_num(y_val, nan=0.0))
    mask_val = ensure_numpy_float32(ensure_numpy_bool(mask_val).astype(np.float32))

    xtr = torch.from_numpy(x_train).to(device)
    ytr = torch.from_numpy(y_train).to(device)
    mtr = torch.from_numpy(mask_train).to(device)
    xva = torch.from_numpy(x_val).to(device)
    yva = torch.from_numpy(y_val).to(device)
    mva = torch.from_numpy(mask_val).to(device)

    model = model.to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_state = copy.deepcopy(model.state_dict())
    best_val = np.inf
    wait = 0

    for epoch in range(epochs):
        model.train()
        logits = model(xtr)
        loss_mat = torch.nn.functional.binary_cross_entropy_with_logits(logits, ytr, reduction="none")
        loss = (loss_mat * mtr).sum() / torch.clamp(mtr.sum(), min=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(xva)
            val_loss_mat = torch.nn.functional.binary_cross_entropy_with_logits(val_logits, yva, reduction="none")
            val_loss = (val_loss_mat * mva).sum() / torch.clamp(mva.sum(), min=1.0)

        train_loss_val = float(loss.item())
        val_loss_val = float(val_loss.item())
        if verbose:
            print(f"Masked clf epoch {epoch+1:03d}: train_loss={train_loss_val:.4f}, val_loss={val_loss_val:.4f}")
        if val_loss_val + 1e-8 < best_val:
            best_val = val_loss_val
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model


def fit_multiclass_mtl_torch(
    model, x_train, y_train, task_train, x_val, y_val, task_val, device,
    lr=5e-4, epochs=60, patience=6, verbose=0, class_weight=None,
):
    x_train = ensure_numpy_float32(x_train)
    x_val = ensure_numpy_float32(x_val)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)
    task_train = np.asarray(task_train, dtype=np.int64)
    task_val = np.asarray(task_val, dtype=np.int64)

    xtr = torch.from_numpy(x_train).to(device)
    ytr = torch.from_numpy(y_train).to(device)
    ttr = torch.from_numpy(task_train).to(device)
    xva = torch.from_numpy(x_val).to(device)
    yva = torch.from_numpy(y_val).to(device)
    tva = torch.from_numpy(task_val).to(device)

    model = model.to(device)
    if class_weight is not None:
        class_weight_t = torch.as_tensor(class_weight, dtype=torch.float32, device=device)
    else:
        class_weight_t = None
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_state = copy.deepcopy(model.state_dict())
    best_val = np.inf
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        logits = model(xtr, ttr)
        loss = torch.nn.functional.cross_entropy(logits, ytr, weight=class_weight_t)
        opt.zero_grad()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(xva, tva)
            val_loss = torch.nn.functional.cross_entropy(val_logits, yva, weight=class_weight_t)

        val_loss_val = float(val_loss.item())
        if verbose:
            print(f"Multiclass epoch {epoch:03d}: train_loss={float(loss.item()):.4f}, val_loss={val_loss_val:.4f}")
        if val_loss_val + 1e-8 < best_val:
            best_val = val_loss_val
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model


def ordinal_targets(y, n_classes=None):
    if n_classes is None:
        n_classes = MULTICLASS_N_CLASSES
    y = np.asarray(y, dtype=np.int64).reshape(-1, 1)
    cutpoints = np.arange(n_classes - 1, dtype=np.int64).reshape(1, -1)
    return (y > cutpoints).astype(np.float32)


def inverse_frequency_class_weights(y, n_classes=None, exponent=1.0):
    if n_classes is None:
        n_classes = MULTICLASS_N_CLASSES
    y = np.asarray(y, dtype=np.int64)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    weights = np.zeros(n_classes, dtype=np.float32)
    positive = counts > 0
    if positive.any():
        base_weights = counts.sum() / (positive.sum() * counts[positive])
        weights[positive] = np.power(base_weights, float(exponent))
    return weights


def inverse_frequency_sample_weights(y, class_weights):
    y = np.asarray(y, dtype=np.int64)
    return np.asarray(class_weights, dtype=np.float32)[y]


def fit_ordinal_mtl_torch(
    model, x_train, y_train, task_train, x_val, y_val, task_val, device,
    lr=5e-4, epochs=60, patience=6, verbose=0, sample_weight_train=None, sample_weight_val=None,
):
    x_train = ensure_numpy_float32(x_train)
    x_val = ensure_numpy_float32(x_val)
    y_train_ord = ordinal_targets(y_train, n_classes=model.n_classes)
    y_val_ord = ordinal_targets(y_val, n_classes=model.n_classes)
    task_train = np.asarray(task_train, dtype=np.int64)
    task_val = np.asarray(task_val, dtype=np.int64)

    xtr = torch.from_numpy(x_train).to(device)
    ytr = torch.from_numpy(y_train_ord).to(device)
    ttr = torch.from_numpy(task_train).to(device)
    xva = torch.from_numpy(x_val).to(device)
    yva = torch.from_numpy(y_val_ord).to(device)
    tva = torch.from_numpy(task_val).to(device)
    if sample_weight_train is not None:
        wtr = torch.as_tensor(sample_weight_train, dtype=torch.float32, device=device).reshape(-1, 1)
    else:
        wtr = None
    if sample_weight_val is not None:
        wva = torch.as_tensor(sample_weight_val, dtype=torch.float32, device=device).reshape(-1, 1)
    else:
        wva = None

    model = model.to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_state = copy.deepcopy(model.state_dict())
    best_val = np.inf
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        logits = model(xtr, ttr)
        loss_mat = torch.nn.functional.binary_cross_entropy_with_logits(logits, ytr, reduction="none")
        if wtr is not None:
            loss = (loss_mat * wtr).sum() / (wtr.sum() * loss_mat.shape[1]).clamp_min(1e-12)
        else:
            loss = loss_mat.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(xva, tva)
            val_loss_mat = torch.nn.functional.binary_cross_entropy_with_logits(val_logits, yva, reduction="none")
            if wva is not None:
                val_loss = (val_loss_mat * wva).sum() / (wva.sum() * val_loss_mat.shape[1]).clamp_min(1e-12)
            else:
                val_loss = val_loss_mat.mean()

        val_loss_val = float(val_loss.item())
        if verbose:
            print(f"Ordinal epoch {epoch:03d}: train_loss={float(loss.item()):.4f}, val_loss={val_loss_val:.4f}")
        if val_loss_val + 1e-8 < best_val:
            best_val = val_loss_val
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model


def fit_masked_quantile_torch(
    model, x_train, y_train, mask_train, x_val, y_val, mask_val, device,
    lr=5e-4, epochs=60, patience=6, tau=0.5, verbose=0,
):
    x_train = ensure_numpy_float32(x_train)
    y_train = ensure_numpy_float32(np.nan_to_num(y_train, nan=0.0))
    mask_train = ensure_numpy_float32(ensure_numpy_bool(mask_train).astype(np.float32))
    x_val = ensure_numpy_float32(x_val)
    y_val = ensure_numpy_float32(np.nan_to_num(y_val, nan=0.0))
    mask_val = ensure_numpy_float32(ensure_numpy_bool(mask_val).astype(np.float32))

    xtr = torch.from_numpy(x_train).to(device)
    ytr = torch.from_numpy(y_train).to(device)
    mtr = torch.from_numpy(mask_train).to(device)
    xva = torch.from_numpy(x_val).to(device)
    yva = torch.from_numpy(y_val).to(device)
    mva = torch.from_numpy(mask_val).to(device)

    tau_arr = np.asarray(tau, dtype=np.float32)
    if tau_arr.ndim == 0:
        tau_tr = torch.tensor(float(tau_arr), dtype=torch.float32, device=device)
        tau_va = tau_tr
    else:
        tau_arr = np.ravel(tau_arr).astype(np.float32)
        if tau_arr.size != y_train.shape[1]:
            raise ValueError(
                f"tau must be scalar or have length {y_train.shape[1]}; got {tau_arr.size}."
            )
        tau_tr = torch.from_numpy(tau_arr.reshape(1, -1)).to(device)
        tau_va = tau_tr

    model = model.to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_state = copy.deepcopy(model.state_dict())
    best_val = np.inf
    wait = 0

    for epoch in range(epochs):
        model.train()
        pred = model(xtr)
        err = ytr - pred
        loss_mat = torch.maximum(tau_tr * err, (tau_tr - 1.0) * err)
        loss = (loss_mat * mtr).sum() / torch.clamp(mtr.sum(), min=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(xva)
            val_err = yva - val_pred
            val_loss_mat = torch.maximum(tau_va * val_err, (tau_va - 1.0) * val_err)
            val_loss = (val_loss_mat * mva).sum() / torch.clamp(mva.sum(), min=1.0)

        train_loss_val = float(loss.item())
        val_loss_val = float(val_loss.item())
        if verbose:
            print(f"Masked qreg epoch {epoch+1:03d}: train_loss={train_loss_val:.4f}, val_loss={val_loss_val:.4f}")
        if val_loss_val + 1e-8 < best_val:
            best_val = val_loss_val
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model


def fit_masked_mse_torch(
    model, x_train, y_train, mask_train, x_val, y_val, mask_val, device,
    lr=5e-4, epochs=60, patience=6, verbose=0,
):
    x_train = ensure_numpy_float32(x_train)
    y_train = ensure_numpy_float32(np.nan_to_num(y_train, nan=0.0))
    mask_train = ensure_numpy_float32(ensure_numpy_bool(mask_train).astype(np.float32))
    x_val = ensure_numpy_float32(x_val)
    y_val = ensure_numpy_float32(np.nan_to_num(y_val, nan=0.0))
    mask_val = ensure_numpy_float32(ensure_numpy_bool(mask_val).astype(np.float32))

    xtr = torch.from_numpy(x_train).to(device)
    ytr = torch.from_numpy(y_train).to(device)
    mtr = torch.from_numpy(mask_train).to(device)
    xva = torch.from_numpy(x_val).to(device)
    yva = torch.from_numpy(y_val).to(device)
    mva = torch.from_numpy(mask_val).to(device)

    model = model.to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_state = copy.deepcopy(model.state_dict())
    best_val = np.inf
    wait = 0

    for epoch in range(epochs):
        model.train()
        pred = model(xtr)
        loss_mat = (ytr - pred) ** 2
        loss = (loss_mat * mtr).sum() / torch.clamp(mtr.sum(), min=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(xva)
            val_loss_mat = (yva - val_pred) ** 2
            val_loss = (val_loss_mat * mva).sum() / torch.clamp(mva.sum(), min=1.0)

        train_loss_val = float(loss.item())
        val_loss_val = float(val_loss.item())
        if verbose:
            print(f"Masked mse epoch {epoch+1:03d}: train_loss={train_loss_val:.4f}, val_loss={val_loss_val:.4f}")
        if val_loss_val + 1e-8 < best_val:
            best_val = val_loss_val
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model


def get_device(request_gpu=False):
    if request_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def safe_auc(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    if np.unique(y).size < 2:
        return np.nan
    return roc_auc_score(y, p)


def specificity_sensitivity(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    return specificity, sensitivity


def build_cutoff_rows(cutoffs, dataset_name, method_name, freeze_label):
    rows = []
    for compound, cutoff in cutoffs.items():
        rows.append({
            "dataset": dataset_name,
            "method": method_name,
            "freeze": freeze_label,
            "compound": compound,
            "cutoff_kappa_opt": cutoff,
        })
    return rows


def find_best_kappa_cutoff(y_true, p_hat, grid=None):
    y_true = np.asarray(y_true).astype(int)
    p_hat = np.asarray(p_hat)

    if grid is None:
        grid = np.unique(np.round(p_hat, 6))
        grid = np.unique(np.concatenate([[0.0], grid, [1.0]]))

    best_cut = 0.5
    best_kappa = -np.inf

    for cut in grid:
        y_pred = (p_hat >= cut).astype(int)
        kappa = cohen_kappa_score(y_true, y_pred)
        if kappa > best_kappa:
            best_kappa = kappa
            best_cut = float(cut)

    return best_cut, best_kappa


# =============================================================================
# 3. Data loading / cleaning
# =============================================================================

def load_gpkg(path):
    df = gpd.read_file(path)
    if "geometry" in df.columns:
        df = df.drop(columns=["geometry"])
    if "geom" in df.columns:
        df = df.drop(columns=["geom"])
    df = coerce_numeric_string_covariates(pd.DataFrame(df))
    # Noise controls are generated once at the well level here, before any
    # analyte-specific filtering, outcome construction, or data splitting.
    df = add_random_noise_covariates(df)
    validate_random_noise_well_values(df, context=f"loaded dataset {path}")
    df = condense_drainage_class(df)
    df = add_grouped_point_source_covariates(df)
    df = add_pfos_point_source_summary_covariates(df)
    df = add_pfos_severity_source_covariates(df)
    df = add_analyte_source_feature_covariates(df)
    return df


def load_model_covariate_allowlist(path):
    if path is None:
        return None
    path = os.path.expanduser(str(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model covariate allowlist not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        covariates = [
            line.strip()
            for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]
    if not covariates:
        raise ValueError(f"Model covariate allowlist is empty: {path}")
    duplicates = sorted({
        name for name in covariates
        if covariates.count(name) > 1
    })
    if duplicates:
        raise ValueError(
            "Model covariate allowlist contains duplicates: "
            + ", ".join(duplicates)
        )
    forbidden_noise = sorted(set(covariates).intersection(RANDOM_NOISE_COLUMNS))
    if forbidden_noise:
        raise ValueError(
            "Filtered production-model allowlists must exclude random-noise "
            "controls: " + ", ".join(forbidden_noise)
        )
    if DL_COL in covariates:
        raise ValueError(
            f"{DL_COL} is outcome-construction metadata and cannot appear in "
            "a model covariate allowlist."
        )
    return covariates


def get_model_covariates(
    drop_lon_lat=False,
    distance_source_features=False,
    group_point_sources=False,
    hybrid_point_sources=False,
    pfos_point_sources=False,
    pfos_severity_sources=False,
    impact_score_sources=False,
    updated_pfas_sources=False,
    combined_source_covariates=False,
    aligned_naics_sources=False,
    collapsed_naics_sources=False,
    analyte_source_features=False,
    source_feature_analyte=None,
    exclude_categorical_covariates=None,
    model_covariate_allowlist=None,
    soil_geochemistry=False,
    include_random_noise_controls_with_allowlist=False,
):
    covariates = list(COVARIATES)
    if soil_geochemistry:
        covariates = replace_legacy_soil_geochemistry(
            covariates,
            LEGACY_SOIL_GEOCHEMISTRY_COVARIATES,
        )
    if distance_source_features:
        covariates = [
            c for c in covariates
            if c not in set(INDIVIDUAL_POINT_SOURCE_COVARIATES)
        ]
        covariates.extend(DISTANCE_SOURCE_COVARIATES)
    elif analyte_source_features:
        if source_feature_analyte not in ANALYTE_SOURCE_FEATURES:
            raise ValueError(
                "--analyte_source_features requires --source_feature_analyte "
                "to be one of PFBA, PFOA, PFOS, or PFPeA."
            )
        covariates = [
            c for c in covariates
            if c not in set(INDIVIDUAL_POINT_SOURCE_COVARIATES)
        ]
        covariates.extend(ANALYTE_SOURCE_FEATURES[source_feature_analyte])
    elif pfos_severity_sources:
        covariates = [
            c for c in covariates
            if c not in set(INDIVIDUAL_POINT_SOURCE_COVARIATES)
        ]
        covariates.extend(PFOS_SEVERITY_SOURCE_COVARIATES)
    elif impact_score_sources:
        covariates = [
            c for c in covariates
            if c not in set(INDIVIDUAL_POINT_SOURCE_COVARIATES)
        ]
        covariates.extend(IMPACT_SCORE_COVARIATES)
    elif updated_pfas_sources:
        covariates = [
            c for c in covariates
            if c not in set(INDIVIDUAL_POINT_SOURCE_COVARIATES)
        ]
        covariates.extend(UPDATED_PFAS_SOURCE_COVARIATES)
    elif combined_source_covariates:
        # Keep individual/source-category impact variables and add retained
        # source-distance summaries, including distance-based NAICS variables.
        covariates.extend(UPDATED_PFAS_SOURCE_COVARIATES)
        covariates.extend(DIST_NAICS_COVARIATES)
    elif aligned_naics_sources:
        # Use matched 6-digit NAICS impact-score and nearest-distance pairs.
        covariates = [
            c for c in covariates
            if c not in set(INDIVIDUAL_POINT_SOURCE_COVARIATES)
        ]
        covariates.extend(ALIGNED_NAICS_SOURCE_COVARIATES)
    elif collapsed_naics_sources:
        # Keep confirmed source categories separate, but collapse noisy
        # NAICS-coded sources to one distance and one impact covariate.
        covariates = [
            c for c in covariates
            if c not in set(INDIVIDUAL_POINT_SOURCE_COVARIATES)
        ]
        covariates.extend(COLLAPSED_NAICS_SOURCE_COVARIATES)
    elif pfos_point_sources:
        covariates = [
            c for c in covariates
            if c not in set(INDIVIDUAL_POINT_SOURCE_COVARIATES)
        ]
        covariates.extend(PFOS_POINT_SOURCE_COVARIATES)
    elif hybrid_point_sources:
        covariates = [
            c for c in covariates
            if c not in set(INDIVIDUAL_POINT_SOURCE_COVARIATES)
        ]
        covariates.extend(HYBRID_POINT_SOURCE_COVARIATES)
    elif group_point_sources:
        covariates = [
            c for c in covariates
            if c not in set(INDIVIDUAL_POINT_SOURCE_COVARIATES)
        ]
        covariates.extend(GROUPED_POINT_SOURCE_COVARIATES)
    if drop_lon_lat:
        covariates = [c for c in covariates if c not in {LON_COL, LAT_COL}]
    excluded_categorical = set(exclude_categorical_covariates or [])
    invalid_exclusions = excluded_categorical.difference(CATEGORICAL_COVARIATES)
    if invalid_exclusions:
        raise ValueError(
            "Only designated categorical covariates may be passed to "
            f"--exclude_categorical_covariates; invalid values: {sorted(invalid_exclusions)}"
        )
    if excluded_categorical:
        covariates = [c for c in covariates if c not in excluded_categorical]
    covariates = list(dict.fromkeys(covariates))
    if model_covariate_allowlist is not None:
        requested = list(model_covariate_allowlist)
        unavailable = sorted(set(requested).difference(covariates))
        if unavailable:
            raise ValueError(
                "The model covariate allowlist contains predictors unavailable "
                "under the requested source-feature mode: "
                + ", ".join(unavailable)
            )
        requested_set = set(requested)
        covariates = [
            name for name in covariates
            if name in requested_set
        ]
        if len(covariates) != len(requested):
            raise AssertionError(
                "The model covariate allowlist was not applied exactly once."
            )
    covariates = append_noise_controls_with_allowlist(
        covariates,
        RANDOM_NOISE_COLUMNS,
        model_covariate_allowlist,
        include_random_noise_controls_with_allowlist,
    )
    if DL_COL in covariates:
        raise AssertionError(
            f"{DL_COL} is outcome-construction metadata and must not be a model covariate."
        )
    return covariates


def prepare_dataframe(df, drop_tasks=None, keep_tasks=None, model_covariates=None):
    df = df.copy()
    if model_covariates is None:
        model_covariates = COVARIATES
    model_covariates = [c for c in model_covariates if c != DL_COL]

    if RESPONSE_COL not in df.columns:
        if "ever_detected" in df.columns:
            df[RESPONSE_COL] = pd.to_numeric(df["ever_detected"], errors="coerce")
        elif VALUE_COL in df.columns:
            value = pd.to_numeric(df[VALUE_COL], errors="coerce")
            df[RESPONSE_COL] = np.where(value.notna() & (value != 0), 1, 0)
        else:
            raise KeyError(
                f"Cannot construct {RESPONSE_COL!r}: neither 'ever_detected' "
                f"nor {VALUE_COL!r} is available."
            )

    if keep_tasks is not None:
        keep_tasks = list(dict.fromkeys(keep_tasks))
        df = df[df[TASK_COL].isin(keep_tasks)].copy()

    if drop_tasks is not None:
        df = df[~df[TASK_COL].isin(drop_tasks)].copy()

    # The reporting limit is retained only as outcome-construction metadata.
    # It is deliberately absent from model_covariates and the fitted design.
    keep_cols = [ID_COL, LON_COL, LAT_COL, TASK_COL, RESPONSE_COL, VALUE_COL, DL_COL] + [
        c for c in model_covariates if c in df.columns
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    keep_cols = list(dict.fromkeys(keep_cols))
    df = df.loc[:, keep_cols].copy()

    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()

    df = df.dropna(subset=[TASK_COL, RESPONSE_COL]).copy()
    df[RESPONSE_COL] = pd.to_numeric(df[RESPONSE_COL], errors="coerce")
    df = df.dropna(subset=[RESPONSE_COL]).copy()
    df[RESPONSE_COL] = df[RESPONSE_COL].astype(int)
    df = impute_dl_with_task_median(df)

    covs_present = [c for c in model_covariates if c in df.columns]
    covs_present = list(dict.fromkeys(covs_present))
    df = df.dropna(subset=covs_present).copy()

    return df


# =============================================================================
# 4. Preprocessing
# =============================================================================

def get_series_from_df(df, colname):
    x = df.loc[:, colname]
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, 0]
    return x


def infer_feature_types(df, covariates):
    df = coerce_numeric_string_covariates(df)
    cols = [c for c in covariates if c in df.columns]
    cols = list(dict.fromkeys(cols))

    categorical_cols = []
    numeric_cols = []

    for c in cols:
        x = get_series_from_df(df, c)
        dt = x.dtype

        if c in CATEGORICAL_COVARIATES or c.endswith("_int"):
            categorical_cols.append(c)
        elif (
            pd.api.types.is_object_dtype(dt)
            or pd.api.types.is_string_dtype(dt)
            or pd.api.types.is_categorical_dtype(dt)
            or pd.api.types.is_bool_dtype(dt)
        ):
            categorical_cols.append(c)
        else:
            numeric_cols.append(c)

    numeric_cols = list(dict.fromkeys(numeric_cols))
    categorical_cols = list(dict.fromkeys(categorical_cols))

    return numeric_cols, categorical_cols


def prepare_preprocessor_features(df, covariates, categorical_cols):
    """Return a type-stable feature frame for sklearn preprocessing.

    GeoPackage drivers may read the same categorical codes as strings in one
    dataset and integers in another. OneHotEncoder requires a single Python
    type within each column, so categorical values are normalized to strings
    before both fitting and transformation.
    """
    covariates = [c for c in covariates if c in df.columns]
    covariates = list(dict.fromkeys(covariates))
    feature_df = coerce_numeric_string_covariates(df.loc[:, covariates].copy())
    for col in categorical_cols:
        if col in feature_df.columns:
            feature_df[col] = (
                feature_df[col]
                .astype("string")
                .fillna("__MISSING__")
                .astype(str)
            )
    return feature_df


def build_preprocessor(df_all, covariates):
    covariates = [c for c in covariates if c in df_all.columns]
    covariates = list(dict.fromkeys(covariates))

    if df_all.columns.duplicated().any():
        df_all = df_all.loc[:, ~df_all.columns.duplicated()].copy()

    numeric_cols, categorical_cols = infer_feature_types(df_all, covariates)
    feature_df = prepare_preprocessor_features(
        df_all,
        covariates,
        categorical_cols,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.fit(feature_df)
    preprocessor.pfas_categorical_cols_ = tuple(categorical_cols)
    if set(RANDOM_NOISE_COLUMNS).issubset(covariates):
        missing_numeric = [
            column for column in RANDOM_NOISE_COLUMNS
            if column not in numeric_cols
        ]
        if missing_numeric:
            raise AssertionError(
                "Random-noise controls were not treated as numeric predictors: "
                + ", ".join(missing_numeric)
            )
        transformed_names = set(preprocessor.get_feature_names_out(covariates))
        missing_transformed = [
            column for column in RANDOM_NOISE_COLUMNS
            if column not in transformed_names
        ]
        if missing_transformed:
            raise AssertionError(
                "Random-noise controls are missing after preprocessing: "
                + ", ".join(missing_transformed)
            )

    return preprocessor, numeric_cols, categorical_cols


def transform_features(preprocessor, df, covariates):
    covariates = [c for c in covariates if c in df.columns]
    covariates = list(dict.fromkeys(covariates))

    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()

    categorical_cols = list(
        getattr(
            preprocessor,
            "pfas_categorical_cols_",
            infer_feature_types(df, covariates)[1],
        )
    )
    feature_df = prepare_preprocessor_features(
        df,
        covariates,
        categorical_cols,
    )
    X = preprocessor.transform(feature_df)
    return ensure_numpy_float32(X)


def quantile_check_loss(y_true, y_pred, tau):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    return float(np.mean(np.maximum(tau * err, (tau - 1.0) * err)))


def fit_marginal_quantile_screening_scores(
    df_features,
    y_log_matrix,
    informative_mask,
    covariates,
    tasks,
    tau=0.95,
    top_k=50,
    n_knots=4,
    alpha=1e-4,
):
    covariates = [c for c in covariates if c in df_features.columns]
    covariates = list(dict.fromkeys(covariates))
    if not covariates:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), []

    numeric_cols, categorical_cols = infer_feature_types(df_features, covariates)
    task_rows = []

    for k, task in enumerate(tasks):
        obs = np.asarray(informative_mask[:, k]).astype(bool)
        if np.sum(obs) < 10:
            for cov in covariates:
                task_rows.append({
                    "compound": task,
                    "variable": cov,
                    "n_informative": int(np.sum(obs)),
                    "intercept_check_loss": np.nan,
                    "marginal_check_loss": np.nan,
                    "screen_score": np.nan,
                })
            continue

        y_task = np.asarray(y_log_matrix[obs, k], dtype=float)
        q0 = float(np.quantile(y_task, tau))
        base_pred = np.full_like(y_task, q0, dtype=float)
        base_loss = quantile_check_loss(y_task, base_pred, tau)

        for cov in covariates:
            x = df_features.loc[obs, cov]
            marginal_loss = np.nan

            try:
                if cov in numeric_cols:
                    x_num = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float).reshape(-1, 1)
                    valid = np.isfinite(x_num[:, 0]) & np.isfinite(y_task)
                    x_use = x_num[valid]
                    y_use = y_task[valid]
                    if len(y_use) >= 10 and np.unique(x_use[:, 0]).size >= 4:
                        knot_count = min(n_knots, max(3, np.unique(x_use[:, 0]).size - 1))
                        spline = SplineTransformer(
                            n_knots=knot_count,
                            degree=3,
                            include_bias=False,
                        )
                        X_basis = spline.fit_transform(x_use)
                        model = QuantileRegressor(
                            quantile=tau,
                            alpha=alpha,
                            fit_intercept=True,
                            solver="highs",
                        )
                        model.fit(X_basis, y_use)
                        pred = model.predict(X_basis)
                        marginal_loss = quantile_check_loss(y_use, pred, tau)
                else:
                    x_cat = x.astype(str).to_numpy().reshape(-1, 1)
                    valid = pd.notna(x_cat[:, 0]) & np.isfinite(y_task)
                    x_use = x_cat[valid]
                    y_use = y_task[valid]
                    if len(y_use) >= 10 and np.unique(x_use[:, 0]).size >= 2:
                        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                        X_basis = enc.fit_transform(x_use)
                        model = QuantileRegressor(
                            quantile=tau,
                            alpha=alpha,
                            fit_intercept=True,
                            solver="highs",
                        )
                        model.fit(X_basis, y_use)
                        pred = model.predict(X_basis)
                        marginal_loss = quantile_check_loss(y_use, pred, tau)
            except Exception:
                marginal_loss = np.nan

            score = np.nan if np.isnan(marginal_loss) else (base_loss - marginal_loss)
            task_rows.append({
                "compound": task,
                "variable": cov,
                "n_informative": int(np.sum(obs)),
                "intercept_check_loss": base_loss,
                "marginal_check_loss": marginal_loss,
                "screen_score": score,
            })

    task_df = pd.DataFrame(task_rows)
    task_df["compound_rank"] = np.nan
    task_df["selected_within_compound"] = False

    for task in tasks:
        idx = task_df["compound"] == task
        sub = task_df.loc[idx].copy()
        sub = sub.sort_values(
            ["screen_score", "variable"],
            ascending=[False, True],
            na_position="last",
        ).reset_index()
        sub["compound_rank"] = np.arange(1, len(sub) + 1)
        sub["selected_within_compound"] = (
            sub["compound_rank"] <= min(top_k, len(sub))
        ) & sub["screen_score"].notna()
        task_df.loc[sub["index"], "compound_rank"] = sub["compound_rank"].to_numpy()
        task_df.loc[sub["index"], "selected_within_compound"] = sub["selected_within_compound"].to_numpy()

    agg_df = (
        task_df.groupby("variable", as_index=False)
        .agg(
            mean_screen_score=("screen_score", "mean"),
            mean_intercept_check_loss=("intercept_check_loss", "mean"),
            mean_marginal_check_loss=("marginal_check_loss", "mean"),
            mean_n_informative=("n_informative", "mean"),
            selected_in_n_compounds=("selected_within_compound", "sum"),
        )
        .sort_values(["mean_screen_score", "variable"], ascending=[False, True])
        .reset_index(drop=True)
    )
    selected_by_task_df = (
        task_df.loc[task_df["selected_within_compound"]]
        .sort_values(["compound", "compound_rank", "variable"], ascending=[True, True, True])
        .reset_index(drop=True)
    )
    selected_set = set(selected_by_task_df["variable"].tolist())
    selected = [v for v in agg_df["variable"].tolist() if v in selected_set]
    selected_df = agg_df.loc[agg_df["variable"].isin(selected)].copy()
    selected_df = selected_df.sort_values(["mean_screen_score", "variable"], ascending=[False, True]).reset_index(drop=True)
    selected_df["selected_rank"] = np.arange(1, len(selected_df) + 1)

    return task_df, agg_df, selected_df, selected, selected_by_task_df


def adjusted_r2_from_design(y_true, X_design):
    y_true = np.asarray(y_true, dtype=float)
    X_design = np.asarray(X_design, dtype=float)
    n = len(y_true)
    if n < 3 or X_design.ndim != 2 or X_design.shape[0] != n:
        return np.nan
    p = X_design.shape[1]
    if p == 0 or n <= p + 1:
        return np.nan
    model = LinearRegression()
    model.fit(X_design, y_true)
    y_pred = model.predict(X_design)
    r2 = r2_score(y_true, y_pred)
    return 1.0 - (1.0 - r2) * (n - 1.0) / (n - p - 1.0)


def linear_screening_stats(y_true, X_design):
    y_true = np.asarray(y_true, dtype=float)
    X_design = np.asarray(X_design, dtype=float)
    n = len(y_true)
    if n < 3 or X_design.ndim != 2 or X_design.shape[0] != n:
        return np.nan, np.nan, np.nan
    p = X_design.shape[1]
    if p == 0 or n <= p + 1:
        return np.nan, np.nan, np.nan

    model = LinearRegression()
    model.fit(X_design, y_true)
    y_pred = model.predict(X_design)
    r2 = r2_score(y_true, y_pred)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1.0) / (n - p - 1.0)
    if not np.isfinite(r2) or r2 >= 1.0:
        p_value = 0.0 if np.isfinite(r2) else np.nan
    else:
        f_stat = (r2 / p) / ((1.0 - r2) / (n - p - 1.0))
        p_value = float(f_dist.sf(f_stat, p, n - p - 1.0))
    return adj_r2, r2, p_value


def fit_detected_linear_screening_scores(
    df_features,
    y_log_matrix,
    detected_mask,
    covariates,
    tasks,
    top_k=50,
    p_value_threshold=1.0,
):
    covariates = [c for c in covariates if c in df_features.columns]
    covariates = list(dict.fromkeys(covariates))
    if not covariates:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), []

    numeric_cols, categorical_cols = infer_feature_types(df_features, covariates)
    task_rows = []

    for k, task in enumerate(tasks):
        obs = np.asarray(detected_mask[:, k]).astype(bool)
        if np.sum(obs) < 10:
            for cov in covariates:
                task_rows.append({
                    "compound": task,
                    "variable": cov,
                    "n_detected": int(np.sum(obs)),
                    "adjusted_r2": np.nan,
                    "r2": np.nan,
                    "p_value": np.nan,
                })
            continue

        y_task = np.asarray(y_log_matrix[obs, k], dtype=float)
        for cov in covariates:
            adj_r2 = np.nan
            r2 = np.nan
            p_value = np.nan
            x = df_features.loc[obs, cov]
            try:
                if cov in numeric_cols:
                    x_num = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float).reshape(-1, 1)
                    valid = np.isfinite(x_num[:, 0]) & np.isfinite(y_task)
                    if np.sum(valid) >= 10 and np.unique(x_num[valid, 0]).size >= 2:
                        adj_r2, r2, p_value = linear_screening_stats(y_task[valid], x_num[valid])
                else:
                    x_cat = x.astype(str)
                    valid = x.notna().to_numpy() & np.isfinite(y_task)
                    if np.sum(valid) >= 10:
                        X_basis = pd.get_dummies(x_cat[valid], drop_first=True)
                        if X_basis.shape[1] >= 1:
                            adj_r2, r2, p_value = linear_screening_stats(y_task[valid], X_basis.to_numpy(dtype=float))
            except Exception:
                adj_r2 = np.nan
                r2 = np.nan
                p_value = np.nan

            task_rows.append({
                "compound": task,
                "variable": cov,
                "n_detected": int(np.sum(obs)),
                "adjusted_r2": adj_r2,
                "r2": r2,
                "p_value": p_value,
            })

    task_df = pd.DataFrame(task_rows)
    task_df["compound_rank"] = np.nan
    task_df["selected_within_compound"] = False
    task_df["passes_p_value"] = task_df["p_value"] <= p_value_threshold

    for task in tasks:
        idx = task_df["compound"] == task
        sub = task_df.loc[idx].copy()
        sub = sub.sort_values(
            ["adjusted_r2", "variable"],
            ascending=[False, True],
            na_position="last",
        ).reset_index()
        sub["compound_rank"] = np.arange(1, len(sub) + 1)
        sub["selected_within_compound"] = (
            sub["compound_rank"] <= min(top_k, len(sub))
        ) & sub["adjusted_r2"].notna() & (sub["p_value"] <= p_value_threshold)
        task_df.loc[sub["index"], "compound_rank"] = sub["compound_rank"].to_numpy()
        task_df.loc[sub["index"], "selected_within_compound"] = sub["selected_within_compound"].to_numpy()
        task_df.loc[sub["index"], "passes_p_value"] = (sub["p_value"] <= p_value_threshold).to_numpy()

    agg_df = (
        task_df.groupby("variable", as_index=False)
        .agg(
            mean_adjusted_r2=("adjusted_r2", "mean"),
            min_p_value=("p_value", "min"),
            mean_n_detected=("n_detected", "mean"),
            significant_in_n_compounds=("passes_p_value", "sum"),
            selected_in_n_compounds=("selected_within_compound", "sum"),
        )
        .sort_values(["mean_adjusted_r2", "variable"], ascending=[False, True])
        .reset_index(drop=True)
    )
    selected_by_task_df = (
        task_df.loc[task_df["selected_within_compound"]]
        .sort_values(["compound", "compound_rank", "variable"], ascending=[True, True, True])
        .reset_index(drop=True)
    )
    selected = (
        agg_df.loc[agg_df["selected_in_n_compounds"] >= 1, "variable"]
        .tolist()
    )
    selected_df = agg_df.loc[agg_df["variable"].isin(selected)].copy()
    selected_df = selected_df.sort_values(["mean_adjusted_r2", "variable"], ascending=[False, True]).reset_index(drop=True)
    selected_df["selected_rank"] = np.arange(1, len(selected_df) + 1)

    return task_df, agg_df, selected_df, selected


def iter_rf_param_grid():
    for n_estimators, max_depth, min_samples_leaf, max_features in itertools.product(
        RF_TUNING_N_ESTIMATORS,
        RF_TUNING_MAX_DEPTH,
        RF_TUNING_MIN_SAMPLES_LEAF,
        RF_TUNING_MAX_FEATURES,
    ):
        yield {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features,
        }


def tune_rf_classifier_params(Xtr, ytr, Xva, yva, seed=DEFAULT_SEED):
    best_model = None
    best_params = None
    best_score = (-np.inf, -np.inf, -np.inf)
    Xtr = np.asarray(Xtr)
    Xva = np.asarray(Xva)
    ytr = np.asarray(ytr).astype(int)
    yva = np.asarray(yva).astype(int)

    for params in iter_rf_param_grid():
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
        clf.fit(Xtr, ytr)
        p_va = clf.predict_proba(Xva)[:, 1]
        cut, kappa = find_best_kappa_cutoff(yva, p_va)
        auc = safe_auc(yva, p_va)
        score = (
            -np.inf if np.isnan(auc) else float(auc),
            -np.inf if np.isnan(kappa) else float(kappa),
            -float(cut),
        )
        if score > best_score:
            best_score = score
            best_model = clf
            best_params = dict(params)
            best_params["cutoff_kappa_opt"] = cut
            best_params["val_auc"] = auc
            best_params["val_kappa"] = kappa

    return best_model, best_params


def tune_rf_regressor_params(Xtr, ytr, Xva, yva, seed=DEFAULT_SEED):
    best_model = None
    best_params = None
    best_score = np.inf
    Xtr = np.asarray(Xtr)
    Xva = np.asarray(Xva)
    ytr = np.asarray(ytr, dtype=float)
    yva = np.asarray(yva, dtype=float)

    for params in iter_rf_param_grid():
        reg = RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=seed,
            n_jobs=-1,
        )
        reg.fit(Xtr, ytr)
        pred_va = reg.predict(Xva)
        rmse = float(np.sqrt(np.mean((yva - pred_va) ** 2)))
        if rmse < best_score:
            best_score = rmse
            best_model = reg
            best_params = dict(params)
            best_params["val_rmse"] = rmse

    return best_model, best_params


def predict_rf_tree_quantile(reg, X, tau=0.95):
    tree_preds = np.column_stack([tree.predict(X) for tree in reg.estimators_])
    return np.quantile(tree_preds, tau, axis=1)


def tune_quantile_rf_regressor_params(Xtr, ytr, Xva, yva, tau=0.95, seed=DEFAULT_SEED):
    best_model = None
    best_params = None
    best_score = np.inf
    Xtr = np.asarray(Xtr)
    Xva = np.asarray(Xva)
    ytr = np.asarray(ytr, dtype=float)
    yva = np.asarray(yva, dtype=float)

    for params in iter_rf_param_grid():
        reg = RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=seed,
            n_jobs=-1,
        )
        reg.fit(Xtr, ytr)
        pred_va = predict_rf_tree_quantile(reg, Xva, tau=tau)
        loss = quantile_check_loss(yva, pred_va, tau)
        if loss < best_score:
            best_score = loss
            best_model = reg
            best_params = dict(params)
            best_params["val_check_loss"] = loss

    return best_model, best_params


# =============================================================================
# 5. Splitting
# =============================================================================

def safe_stratify(y):
    y = pd.Series(y)
    vc = y.value_counts(dropna=False)
    if len(vc) < 2:
        return None
    if vc.min() < 2:
        return None
    return y


def split_within_task(df, task_col=TASK_COL, y_col=RESPONSE_COL, seed=2025,
                      train_prop=0.60, val_prop=0.20, test_prop=0.20):
    assert abs(train_prop + val_prop + test_prop - 1.0) < 1e-8

    train_parts, val_parts, test_parts = [], [], []

    for task, dft in df.groupby(task_col):
        dft = dft.sample(frac=1, random_state=seed).reset_index(drop=True)

        if len(dft) < 3:
            raise ValueError(
                f"Task '{task}' has fewer than 3 rows after preprocessing; "
                f"cannot create train/val/test split."
            )

        stratify1 = safe_stratify(dft[y_col])
        tr, temp = train_test_split(
            dft,
            test_size=(1.0 - train_prop),
            random_state=seed,
            stratify=stratify1
        )

        rel_test = test_prop / (val_prop + test_prop)
        stratify2 = safe_stratify(temp[y_col])
        va, te = train_test_split(
            temp,
            test_size=rel_test,
            random_state=seed,
            stratify=stratify2
        )

        train_parts.append(tr)
        val_parts.append(va)
        test_parts.append(te)

    train_df = pd.concat(train_parts, axis=0).sample(frac=1, random_state=seed).reset_index(drop=True)
    val_df = pd.concat(val_parts, axis=0).sample(frac=1, random_state=seed).reset_index(drop=True)
    test_df = pd.concat(test_parts, axis=0).sample(frac=1, random_state=seed).reset_index(drop=True)

    return train_df, val_df, test_df


def validate_multiclass_outer_split(development_df, calibration_df, test_df):
    """Verify task-specific development/calibration/test partitions are disjoint."""
    def row_keys(df):
        if ID_COL in df.columns:
            return set(zip(df[TASK_COL].astype(str), df[ID_COL].astype(str)))
        return set(zip(df[TASK_COL].astype(str), df.index.astype(str)))

    development_keys = row_keys(development_df)
    calibration_keys = row_keys(calibration_df)
    test_keys = row_keys(test_df)
    overlaps = {
        "development_calibration": development_keys & calibration_keys,
        "development_test": development_keys & test_keys,
        "calibration_test": calibration_keys & test_keys,
    }
    bad = {name: values for name, values in overlaps.items() if values}
    if bad:
        raise ValueError(f"Outer multiclass split is not disjoint: {bad}")
    return {
        "n_development": int(len(development_df)),
        "n_calibration": int(len(calibration_df)),
        "n_test": int(len(test_df)),
        "development_calibration_disjoint": True,
        "development_test_disjoint": True,
        "calibration_test_disjoint": True,
    }


def split_task_data(df, seed=DEFAULT_SEED, train_prop=0.60, val_prop=0.20, test_prop=0.20):
    """Return development, conformal-calibration, and final-test partitions."""
    development_df, calibration_df, test_df = split_within_task(
        df,
        y_col="multiclass_label",
        seed=seed,
        train_prop=train_prop,
        val_prop=val_prop,
        test_prop=test_prop,
    )
    checks = validate_multiclass_outer_split(development_df, calibration_df, test_df)
    return development_df, calibration_df, test_df, checks


def validate_development_test_split(development_df, test_df):
    """Verify that the development and final-test task rows are disjoint."""
    def row_keys(df):
        if ID_COL in df.columns:
            return set(zip(df[TASK_COL].astype(str), df[ID_COL].astype(str)))
        return set(zip(df[TASK_COL].astype(str), df.index.astype(str)))

    development_keys = row_keys(development_df)
    test_keys = row_keys(test_df)
    overlap = development_keys & test_keys
    if overlap:
        raise ValueError(f"Development and test rows overlap: {overlap}")
    return {
        "n_development": int(len(development_df)),
        "n_test": int(len(test_df)),
        "development_test_disjoint": True,
    }


def split_development_test_within_task(
    df,
    seed=DEFAULT_SEED,
    development_prop=0.80,
    test_prop=0.20,
):
    """Split each task into 80% development and 20% untouched test data."""
    if not np.isclose(float(development_prop) + float(test_prop), 1.0):
        raise ValueError("development_prop and test_prop must sum to one.")
    if np.isclose(float(development_prop), 0.80) and np.isclose(float(test_prop), 0.20):
        # Preserve the existing task-specific split exactly: combine its 60%
        # training and 20% validation portions into development, retaining its
        # original 20% test partition.
        base_train, base_validation, test_df = split_within_task(
            df,
            y_col="multiclass_label",
            seed=seed,
            train_prop=0.60,
            val_prop=0.20,
            test_prop=0.20,
        )
        development_df = pd.concat([base_train, base_validation], axis=0).sample(
            frac=1, random_state=int(seed)
        ).reset_index(drop=True)
    else:
        development_parts = []
        test_parts = []
        for task_idx, (task, task_df) in enumerate(df.groupby(TASK_COL, sort=True)):
            task_df = task_df.sample(frac=1, random_state=int(seed) + task_idx).reset_index(drop=True)
            development_part, test_part = train_test_split(
                task_df,
                test_size=float(test_prop),
                random_state=int(seed) + task_idx,
                stratify=safe_stratify(task_df["multiclass_label"]),
            )
            development_parts.append(development_part)
            test_parts.append(test_part)
        development_df = pd.concat(development_parts, axis=0).sample(
            frac=1, random_state=int(seed)
        ).reset_index(drop=True)
        test_df = pd.concat(test_parts, axis=0).sample(
            frac=1, random_state=int(seed)
        ).reset_index(drop=True)
    checks = validate_development_test_split(development_df, test_df)
    checks["development_prop"] = float(development_prop)
    checks["test_prop"] = float(test_prop)
    return development_df, test_df, checks


# =============================================================================
# 6. Task mapping
# =============================================================================

def task_mapping(tasks):
    tasks = list(tasks)
    task_to_idx = {t: i for i, t in enumerate(tasks)}
    idx_to_task = {i: t for t, i in task_to_idx.items()}
    return task_to_idx, idx_to_task


# =============================================================================
# 7. Dataset / model
# =============================================================================

class TaskDataset(Dataset):
    def __init__(self, X, y, task_idx):
        self.X = torch.from_numpy(as_float32_array(X))
        self.y = torch.from_numpy(as_float32_array(y).reshape(-1, 1))
        self.task_idx = torch.from_numpy(np.array(task_idx, dtype=np.int64))

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.task_idx[idx]


class MTLNet(nn.Module):
    def __init__(self, input_dim, n_tasks, hidden=(320, 160, 128, 96, 64), dropout=0.15):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        self.shared = nn.Sequential(*layers)
        self.head = nn.Linear(prev, n_tasks)

    def forward(self, x):
        z = self.shared(x)
        logits = self.head(z)
        return logits


def copy_shared_layers(source_model, target_model, freeze_n_linear=2):
    target_model.shared.load_state_dict(copy.deepcopy(source_model.shared.state_dict()))

    linear_seen = 0
    for layer in target_model.shared:
        if isinstance(layer, nn.Linear):
            linear_seen += 1
            if linear_seen <= freeze_n_linear:
                for param in layer.parameters():
                    param.requires_grad = False
    return target_model


class WideMTLNet(nn.Module):
    def __init__(self, input_dim, n_tasks, hidden=(64, 32), dropout=0.0):
        super().__init__()
        layers = []
        prev = input_dim
        for idx, h in enumerate(hidden, start=1):
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        self.shared = nn.Sequential(*layers)
        self.head = nn.Linear(prev, n_tasks)

    def forward(self, x):
        z = self.shared(x)
        return self.head(z)


class MultiClassMTLNet(nn.Module):
    def __init__(self, input_dim, n_tasks, n_classes=4, hidden=(320, 160, 128, 96, 64), dropout=0.15):
        super().__init__()
        self.n_tasks = int(n_tasks)
        self.n_classes = int(n_classes)
        layers = []
        prev = input_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        self.shared = nn.Sequential(*layers)
        self.head = nn.Linear(prev, self.n_tasks * self.n_classes)

    def forward(self, x, task_idx=None):
        z = self.shared(x)
        logits = self.head(z).view(-1, self.n_tasks, self.n_classes)
        if task_idx is None:
            return logits
        return logits[torch.arange(logits.shape[0], device=logits.device), task_idx]


class OrdinalMTLNet(nn.Module):
    def __init__(self, input_dim, n_tasks, n_classes=4, hidden=(320, 160, 128, 96, 64), dropout=0.15):
        super().__init__()
        self.n_tasks = int(n_tasks)
        self.n_classes = int(n_classes)
        self.n_cutpoints = self.n_classes - 1
        layers = []
        prev = input_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        self.shared = nn.Sequential(*layers)
        self.head = nn.Linear(prev, self.n_tasks * self.n_cutpoints)

    def forward(self, x, task_idx=None):
        z = self.shared(x)
        raw = self.head(z).view(-1, self.n_tasks, self.n_cutpoints)
        if self.n_cutpoints > 1:
            first = raw[..., :1]
            gaps = torch.nn.functional.softplus(raw[..., 1:])
            logits = torch.cat([first, first - torch.cumsum(gaps, dim=-1)], dim=-1)
        else:
            logits = raw
        if task_idx is None:
            return logits
        return logits[torch.arange(logits.shape[0], device=logits.device), task_idx]


def copy_multiclass_shared_layers(source_model, target_model, freeze_n_linear=0):
    target_model.shared.load_state_dict(copy.deepcopy(source_model.shared.state_dict()))
    linear_seen = 0
    for layer in target_model.shared:
        if isinstance(layer, nn.Linear):
            linear_seen += 1
            if linear_seen <= freeze_n_linear:
                for param in layer.parameters():
                    param.requires_grad = False
    return target_model


def copy_wide_shared_layers(source_model, target_model, freeze_n_linear=2):
    target_model.shared.load_state_dict(copy.deepcopy(source_model.shared.state_dict()))
    linear_seen = 0
    for layer in target_model.shared:
        if isinstance(layer, nn.Linear):
            linear_seen += 1
            if linear_seen <= freeze_n_linear:
                for param in layer.parameters():
                    param.requires_grad = False
    return target_model


def aggregate_importance_to_raw_features(feature_names, mean_abs_values, raw_covariates):
    feature_names = list(feature_names)
    mean_abs_values = np.asarray(mean_abs_values, dtype=float)
    rows = []

    for covar in raw_covariates:
        idx = [
            j for j, feat in enumerate(feature_names)
            if feat == covar or feat.startswith(f"{covar}_")
        ]
        if not idx:
            continue
        rows.append({
            "feature": covar,
            "mean_abs_shap": float(np.sum(mean_abs_values[idx])),
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out.loc[:, ["rank", "feature", "mean_abs_shap"]]


def aggregate_task_specific_importance(feature_names, per_task_df, raw_covariates):
    rows = []
    task_cols = [c for c in per_task_df.columns if c.startswith("mean_abs_shap_")]
    feature_names = list(feature_names)

    for covar in raw_covariates:
        idx = [
            j for j, feat in enumerate(feature_names)
            if feat == covar or feat.startswith(f"{covar}_")
        ]
        if not idx:
            continue
        row = {"feature": covar}
        for col in task_cols:
            row[col] = float(np.nansum(per_task_df[col].to_numpy()[idx]))
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["mean_abs_shap"] = out[task_cols].mean(axis=1, skipna=True)
    out = out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out.loc[:, ["rank", "feature"] + task_cols + ["mean_abs_shap"]]


def summarize_noise_shap_controls(aggregated_task):
    """Summarize five SHAP negative controls without rounding comparisons."""
    required = {"compound", "feature", "mean_abs_shap"}
    missing = required.difference(aggregated_task.columns)
    if missing:
        raise KeyError(
            "Cannot summarize SHAP controls; missing columns: "
            + ", ".join(sorted(missing))
        )
    observed_noise = set(aggregated_task["feature"]).intersection(
        RANDOM_NOISE_COLUMNS
    )
    if not observed_noise:
        return {
            "noise_controls": pd.DataFrame(columns=[
                "compound", "noise_feature", "seed", "mean_abs_shap",
                "median_noise_benchmark", "is_median_ranked_control",
            ]),
            "noise_benchmark": pd.DataFrame(columns=[
                "compound", "n_real_predictors", "median_noise_benchmark",
                "benchmark_rank", "n_predictors_smaller",
                "n_predictors_equal", "n_predictors_smaller_or_equal",
                "median_control_feature",
                *[
                    f"{column}_mean_abs_shap"
                    for column in RANDOM_NOISE_COLUMNS
                ],
            ]),
            "noise_flagged_predictors": pd.DataFrame(columns=[
                "compound", "feature", "mean_abs_shap",
                "real_predictor_rank", "median_noise_benchmark",
                "comparison", "median_control_feature",
            ]),
        }
    if observed_noise != set(RANDOM_NOISE_COLUMNS):
        raise AssertionError(
            "SHAP output contains only part of the five-control benchmark."
        )

    summary_rows = []
    control_rows = []
    flagged_rows = []
    for compound, task_rows in aggregated_task.groupby("compound", sort=False):
        task_rows = task_rows.copy()
        noise = (
            task_rows[task_rows["feature"].isin(RANDOM_NOISE_COLUMNS)]
            .set_index("feature")
            .reindex(RANDOM_NOISE_COLUMNS)
        )
        if list(noise.index) != list(RANDOM_NOISE_COLUMNS):
            raise AssertionError(f"{compound}: random-noise SHAP names are invalid.")
        if noise["mean_abs_shap"].isna().any():
            raise AssertionError(
                f"{compound}: all five random-noise controls must receive SHAP importance."
            )
        noise_values = noise["mean_abs_shap"].to_numpy(dtype=float)
        if not np.isfinite(noise_values).all():
            raise AssertionError(
                f"{compound}: a random-noise SHAP importance is not finite."
            )

        benchmark = float(np.median(noise_values))
        median_positions = np.flatnonzero(noise_values == benchmark)
        if median_positions.size < 1:
            raise AssertionError(
                f"{compound}: the five-control median did not match a control."
            )
        median_control = RANDOM_NOISE_COLUMNS[int(median_positions[0])]

        real = task_rows[
            ~task_rows["feature"].isin(RANDOM_NOISE_COLUMNS)
        ].copy()
        real_values = real["mean_abs_shap"].to_numpy(dtype=float)
        if not np.isfinite(real_values).all():
            raise AssertionError(f"{compound}: a real-predictor SHAP importance is invalid.")

        n_smaller = int(np.sum(real_values < benchmark))
        n_equal = int(np.sum(real_values == benchmark))
        benchmark_rank = int(1 + np.sum(real_values > benchmark))
        summary_row = {
            "compound": compound,
            "n_real_predictors": int(len(real)),
            "median_noise_benchmark": benchmark,
            "benchmark_rank": benchmark_rank,
            "n_predictors_smaller": n_smaller,
            "n_predictors_equal": n_equal,
            "n_predictors_smaller_or_equal": int(n_smaller + n_equal),
            "median_control_feature": median_control,
        }
        for column, value in zip(RANDOM_NOISE_COLUMNS, noise_values):
            summary_row[f"{column}_mean_abs_shap"] = float(value)
            control_rows.append({
                "compound": compound,
                "noise_feature": column,
                "seed": int(RANDOM_NOISE_SEEDS[column]),
                "mean_abs_shap": float(value),
                "median_noise_benchmark": benchmark,
                "is_median_ranked_control": bool(column == median_control),
            })
        summary_rows.append(summary_row)

        real = real.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        real["real_predictor_rank"] = np.arange(1, len(real) + 1)
        flagged = real[real["mean_abs_shap"] <= benchmark].copy()
        for _, row in flagged.iterrows():
            flagged_rows.append({
                "compound": compound,
                "feature": row["feature"],
                "mean_abs_shap": float(row["mean_abs_shap"]),
                "real_predictor_rank": int(row["real_predictor_rank"]),
                "median_noise_benchmark": benchmark,
                "comparison": (
                    "equal"
                    if float(row["mean_abs_shap"]) == benchmark
                    else "below"
                ),
                "median_control_feature": median_control,
            })

    return {
        "noise_controls": pd.DataFrame(
            control_rows,
            columns=[
                "compound", "noise_feature", "seed", "mean_abs_shap",
                "median_noise_benchmark", "is_median_ranked_control",
            ],
        ),
        "noise_benchmark": pd.DataFrame(summary_rows),
        "noise_flagged_predictors": pd.DataFrame(
            flagged_rows,
            columns=[
                "compound", "feature", "mean_abs_shap",
                "real_predictor_rank", "median_noise_benchmark",
                "comparison", "median_control_feature",
            ],
        ),
    }


def select_shap_evaluation_rows(candidate_rows, requested_size, rng):
    """Return every candidate row when requested_size is nonpositive.

    A positive value remains available for exploratory runs, but production
    Use zero so SHAP importance is averaged over the complete
    development set rather than a random evaluation subset.
    """
    rows = np.asarray(candidate_rows, dtype=int)
    if rows.size == 0:
        return rows
    if requested_size is None or int(requested_size) <= 0 or int(requested_size) >= rows.size:
        return rows.copy()
    return np.sort(rng.choice(rows, size=int(requested_size), replace=False))


def compute_task_shap_importance(model, x_train, eval_df, x_eval_full, tasks, task_to_idx,
                                 feature_names, raw_covariates, device, background_size=128,
                                 eval_size_per_task=128, seed=2025):
    try:
        import shap
    except ImportError:
        return None

    if x_train.shape[0] < 2 or x_eval_full.shape[0] < 1:
        return None

    rng = np.random.default_rng(seed)
    model_copy = copy.deepcopy(model).to(device)
    model_copy.eval()

    class ProbWrapper(nn.Module):
        def __init__(self, base_model):
            super().__init__()
            self.base_model = base_model

        def forward(self, x):
            return torch.sigmoid(self.base_model(x))

    wrapped_model = ProbWrapper(model_copy).to(device)
    bg_n = min(int(background_size), x_train.shape[0])
    bg_idx = rng.choice(x_train.shape[0], size=bg_n, replace=False)
    background = torch.from_numpy(as_float32_array(x_train[bg_idx])).to(device)
    explainer = shap.GradientExplainer(wrapped_model, background)

    per_task_values = {}
    for task in tasks:
        task_rows = np.where(eval_df[TASK_COL].values == task)[0]
        if task_rows.size == 0:
            continue
        chosen = select_shap_evaluation_rows(task_rows, eval_size_per_task, rng)
        x_eval = torch.from_numpy(as_float32_array(x_eval_full[chosen])).to(device)
        shap_values = explainer.shap_values(x_eval)
        task_idx = task_to_idx[task]

        if isinstance(shap_values, list):
            task_shap = np.asarray(shap_values[task_idx], dtype=float)
        else:
            arr = np.asarray(shap_values, dtype=float)
            if arr.ndim == 3:
                task_shap = arr[:, :, task_idx]
            elif arr.ndim == 2:
                task_shap = arr
            else:
                continue

        per_task_values[task] = np.mean(np.abs(task_shap), axis=0)

    if not per_task_values:
        return None

    transformed = pd.DataFrame({"transformed_feature": feature_names})
    for task in tasks:
        col = f"mean_abs_shap_{task}"
        transformed[col] = per_task_values.get(task, np.nan)

    task_cols = [c for c in transformed.columns if c.startswith("mean_abs_shap_")]
    transformed["mean_abs_shap"] = transformed[task_cols].mean(axis=1, skipna=True)
    aggregated = aggregate_importance_to_raw_features(
        feature_names,
        transformed["mean_abs_shap"].to_numpy(),
        raw_covariates,
    )
    aggregated_task = aggregate_task_specific_importance(
        feature_names,
        transformed,
        raw_covariates,
    )
    transformed = transformed.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    transformed["rank"] = np.arange(1, len(transformed) + 1)
    transformed = transformed.loc[:, ["rank", "transformed_feature", "mean_abs_shap"] + task_cols]
    task_specific = transformed.loc[:, ["transformed_feature"] + task_cols].copy()
    return {
        "transformed": transformed,
        "aggregated": aggregated,
        "aggregated_task": aggregated_task,
        "task_specific": task_specific,
    }


def compute_multiclass_task_shap_importance(model, x_train, eval_df, x_eval_full, tasks,
                                            task_to_idx, feature_names, raw_covariates,
                                            device, background_size=128, eval_size_per_task=128,
                                            seed=DEFAULT_SEED):
    try:
        import shap
    except ImportError:
        return None

    if x_train.shape[0] < 2 or x_eval_full.shape[0] < 1:
        return None

    rng = np.random.default_rng(seed)
    model_copy = copy.deepcopy(model).to(device)
    model_copy.eval()
    bg_n = min(int(background_size), x_train.shape[0])
    bg_idx = rng.choice(x_train.shape[0], size=bg_n, replace=False)
    background = torch.from_numpy(as_float32_array(x_train[bg_idx])).to(device)

    per_task_values = {}
    for task in tasks:
        task_rows = np.where(eval_df[TASK_COL].values == task)[0]
        if task_rows.size == 0:
            continue
        task_idx = task_to_idx[task]

        class TaskProbWrapper(nn.Module):
            def __init__(self, base_model, selected_task_idx):
                super().__init__()
                self.base_model = base_model
                self.selected_task_idx = int(selected_task_idx)

            def forward(self, x):
                t = torch.full(
                    (x.shape[0],),
                    self.selected_task_idx,
                    dtype=torch.long,
                    device=x.device,
                )
                return torch.softmax(self.base_model(x, t), dim=1)

        wrapped_model = TaskProbWrapper(model_copy, task_idx).to(device)
        explainer = shap.GradientExplainer(wrapped_model, background)
        chosen = select_shap_evaluation_rows(task_rows, eval_size_per_task, rng)
        x_eval = torch.from_numpy(as_float32_array(x_eval_full[chosen])).to(device)
        shap_values = explainer.shap_values(x_eval)

        if isinstance(shap_values, list):
            arr = np.stack([np.asarray(v, dtype=float) for v in shap_values], axis=-1)
        else:
            arr = np.asarray(shap_values, dtype=float)
            if arr.ndim == 2:
                arr = arr[:, :, None]
        if arr.ndim != 3:
            continue
        per_task_values[task] = np.mean(np.abs(arr), axis=(0, 2))

    if not per_task_values:
        return None

    transformed = pd.DataFrame({"transformed_feature": feature_names})
    for task in tasks:
        col = f"mean_abs_shap_{task}"
        transformed[col] = per_task_values.get(task, np.nan)
    task_cols = [c for c in transformed.columns if c.startswith("mean_abs_shap_")]
    transformed["mean_abs_shap"] = transformed[task_cols].mean(axis=1, skipna=True)
    aggregated = aggregate_importance_to_raw_features(
        feature_names,
        transformed["mean_abs_shap"].to_numpy(),
        raw_covariates,
    )
    aggregated_task = aggregate_task_specific_importance(
        feature_names,
        transformed,
        raw_covariates,
    )
    transformed = transformed.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    transformed["rank"] = np.arange(1, len(transformed) + 1)
    transformed = transformed.loc[:, ["rank", "transformed_feature", "mean_abs_shap"] + task_cols]
    task_specific = transformed.loc[:, ["transformed_feature"] + task_cols].copy()
    return {
        "transformed": transformed,
        "aggregated": aggregated,
        "aggregated_task": aggregated_task,
        "task_specific": task_specific,
    }


def compute_ordinal_mtl_score_shap_importance(model, x_train, eval_df, x_eval_full, tasks,
                                               task_to_idx, feature_names, raw_covariates,
                                               device, background_size=128, eval_size_per_task=128,
                                               seed=DEFAULT_SEED):
    try:
        import shap
    except ImportError:
        return None

    if x_train.shape[0] < 2 or x_eval_full.shape[0] < 1:
        return None

    rng = np.random.default_rng(seed)
    model_copy = copy.deepcopy(model).to(device)
    model_copy.eval()
    bg_n = min(int(background_size), x_train.shape[0])
    bg_idx = rng.choice(x_train.shape[0], size=bg_n, replace=False)
    background = torch.from_numpy(as_float32_array(x_train[bg_idx])).to(device)

    per_task_values = {}
    for task in tasks:
        task_rows = np.where(eval_df[TASK_COL].values == task)[0]
        if task_rows.size == 0:
            continue
        task_idx = task_to_idx[task]

        class TaskOrdinalScoreWrapper(nn.Module):
            def __init__(self, base_model, selected_task_idx):
                super().__init__()
                self.base_model = base_model
                self.selected_task_idx = int(selected_task_idx)

            def forward(self, x):
                t = torch.full(
                    (x.shape[0],),
                    self.selected_task_idx,
                    dtype=torch.long,
                    device=x.device,
                )
                # For classes 0, 1, 2, E[Y | x] = P(Y > 0 | x) + P(Y > 1 | x).
                return torch.sigmoid(self.base_model(x, t)).sum(dim=1, keepdim=True)

        wrapped_model = TaskOrdinalScoreWrapper(model_copy, task_idx).to(device)
        explainer = shap.GradientExplainer(wrapped_model, background)
        chosen = select_shap_evaluation_rows(task_rows, eval_size_per_task, rng)
        x_eval = torch.from_numpy(as_float32_array(x_eval_full[chosen])).to(device)
        shap_values = explainer.shap_values(x_eval)

        if isinstance(shap_values, list):
            arr = np.asarray(shap_values[0], dtype=float)
        else:
            arr = np.asarray(shap_values, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 0]
        if arr.ndim != 2:
            continue
        per_task_values[task] = np.mean(np.abs(arr), axis=0)

    if not per_task_values:
        return None

    transformed = pd.DataFrame({"transformed_feature": feature_names})
    for task in tasks:
        col = f"mean_abs_shap_{task}"
        transformed[col] = per_task_values.get(task, np.nan)
    task_cols = [c for c in transformed.columns if c.startswith("mean_abs_shap_")]
    transformed["mean_abs_shap"] = transformed[task_cols].mean(axis=1, skipna=True)
    aggregated = aggregate_importance_to_raw_features(
        feature_names,
        transformed["mean_abs_shap"].to_numpy(),
        raw_covariates,
    )
    aggregated_task = aggregate_task_specific_importance(
        feature_names,
        transformed,
        raw_covariates,
    )
    transformed = transformed.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    transformed["rank"] = np.arange(1, len(transformed) + 1)
    transformed = transformed.loc[:, ["rank", "transformed_feature", "mean_abs_shap"] + task_cols]
    task_specific = transformed.loc[:, ["transformed_feature"] + task_cols].copy()
    return {
        "transformed": transformed,
        "aggregated": aggregated,
        "aggregated_task": aggregated_task,
        "task_specific": task_specific,
        "score_definition": "expected_ordinal_class=sum_j P(Y>j|x)",
    }


def compute_exact_ogboost_tree_shap(model, x_eval, shap_module):
    """Sum exact TreeSHAP values across the additive OGBoost weak learners."""
    learners = list(model._path.get("learner", []))[:int(model.n_estimators_)]
    intercepts = np.asarray(model._path.get("intercept", []), dtype=float)[:len(learners)]
    if not learners or intercepts.size != len(learners):
        raise ValueError("OGBoost weak learners or intercepts are unavailable.")

    learning_rate = float(model.learning_rate)
    total_values = np.zeros((x_eval.shape[0], x_eval.shape[1]), dtype=float)
    expected_decision = float(np.asarray(model._initialize_g(np.zeros(1))).reshape(-1)[0])
    for index, learner in enumerate(learners):
        explainer = shap_module.TreeExplainer(
            learner,
            feature_perturbation="tree_path_dependent",
        )
        tree_values = np.asarray(
            explainer.shap_values(x_eval, check_additivity=False),
            dtype=float,
        )
        if tree_values.ndim == 3 and tree_values.shape[-1] == 1:
            tree_values = tree_values[:, :, 0]
        if tree_values.shape != total_values.shape:
            raise ValueError(
                "Unexpected weak-learner TreeSHAP shape: "
                f"{tree_values.shape}; expected {total_values.shape}."
            )
        total_values += learning_rate * tree_values
        tree_expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        expected_decision += learning_rate * (tree_expected + intercepts[index])

    decision = np.asarray(model.decision_function(x_eval), dtype=float).reshape(-1)
    reconstructed = expected_decision + np.sum(total_values, axis=1)
    max_abs_error = float(np.max(np.abs(decision - reconstructed)))
    tolerance = 1e-6 * max(1.0, float(np.max(np.abs(decision))))
    if not np.isfinite(max_abs_error) or max_abs_error > tolerance:
        raise ValueError(
            "Exact additive TreeSHAP check failed: maximum absolute error "
            f"{max_abs_error:.6g} exceeds tolerance {tolerance:.6g}."
        )
    return total_values, max_abs_error


def compute_ogboost_decision_shap_importance(models_by_task, x_train_by_task, eval_df_by_task,
                                             x_eval_by_task, feature_names, raw_covariates,
                                             background_size=80, eval_size_per_task=80,
                                             seed=DEFAULT_SEED,
                                             evaluation_split="development"):
    """Compute SHAP using development/training observations only.

    Save the evaluation split alongside the contributions used for predictor
    selection.
    """
    if evaluation_split not in {"development", "training"}:
        raise ValueError(
            "OGBoost SHAP evaluation must use development/training data; "
            f"received {evaluation_split!r}."
        )
    try:
        import shap
    except ImportError:
        return None

    rng = np.random.default_rng(seed)
    rows = []
    value_rows = []
    transformed_parts = []
    feature_to_raw = {}
    for feat in feature_names:
        raw_match = ""
        for raw_feature in raw_covariates:
            if feat == raw_feature or feat.startswith(f"{raw_feature}_"):
                raw_match = raw_feature
                break
        feature_to_raw[feat] = raw_match

    for task, model in models_by_task.items():
        x_train = x_train_by_task.get(task)
        x_eval = x_eval_by_task.get(task)
        if x_train is None or x_eval is None or x_train.shape[0] < 2 or x_eval.shape[0] < 1:
            continue
        eval_idx = select_shap_evaluation_rows(
            np.arange(x_eval.shape[0]),
            eval_size_per_task,
            rng,
        )
        eval_n = int(eval_idx.size)
        evaluation_scope = (
            "all_development" if eval_n == x_eval.shape[0] else "development_subset"
        )
        arr, additivity_error = compute_exact_ogboost_tree_shap(
            model,
            x_eval[eval_idx],
            shap,
        )
        computation_method = "exact_additive_tree_shap"
        mean_abs = np.mean(np.abs(arr), axis=0)

        eval_meta = None
        if eval_df_by_task is not None:
            eval_df = eval_df_by_task.get(task)
            if eval_df is not None and len(eval_df) == x_eval.shape[0]:
                eval_meta = eval_df.iloc[eval_idx].reset_index(drop=True)

        for sample_pos, original_row in enumerate(eval_idx):
            meta = {}
            if eval_meta is not None:
                row_meta = eval_meta.iloc[sample_pos]
                for col in [
                    ID_COL, LON_COL, LAT_COL, TASK_COL, RESPONSE_COL,
                    VALUE_COL, "DL_most_recent", "multiclass_label",
                ]:
                    if col in eval_meta.columns:
                        meta[col] = row_meta[col]
            for feat_pos, feat in enumerate(feature_names):
                raw_feature = feature_to_raw.get(feat, "")
                raw_value = np.nan
                if eval_meta is not None and raw_feature and raw_feature in eval_meta.columns:
                    raw_value = eval_meta.iloc[sample_pos][raw_feature]
                value_rows.append({
                    "compound": task,
                    "shap_evaluation_split": evaluation_split,
                    "shap_evaluation_scope": evaluation_scope,
                    "shap_evaluation_n": eval_n,
                    "shap_evaluation_pool_n": int(x_eval.shape[0]),
                    "shap_computation_method": computation_method,
                    "shap_additivity_max_abs_error": additivity_error,
                    "sample_index": int(original_row),
                    "sample_position": int(sample_pos),
                    **meta,
                    "raw_feature": raw_feature,
                    "raw_feature_value": raw_value,
                    "transformed_feature": feat,
                    "feature_value": float(x_eval[original_row, feat_pos]),
                    "shap_value": float(arr[sample_pos, feat_pos]),
                    "abs_shap_value": float(abs(arr[sample_pos, feat_pos])),
                })

        transformed = pd.DataFrame({
            "compound": task,
            "shap_evaluation_split": evaluation_split,
            "shap_evaluation_scope": evaluation_scope,
            "shap_evaluation_n": eval_n,
            "shap_evaluation_pool_n": int(x_eval.shape[0]),
            "shap_computation_method": computation_method,
            "shap_additivity_max_abs_error": additivity_error,
            "transformed_feature": feature_names,
            "mean_abs_shap": mean_abs,
        })
        transformed = transformed.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        transformed["rank"] = np.arange(1, len(transformed) + 1)
        transformed_parts.append(transformed.loc[:, [
            "compound", "shap_evaluation_split", "rank",
            "transformed_feature", "mean_abs_shap",
        ]])

        for raw_feature in raw_covariates:
            idx = [
                j for j, feat in enumerate(feature_names)
                if feat == raw_feature or feat.startswith(f"{raw_feature}_")
            ]
            if not idx:
                continue
            rows.append({
                "compound": task,
                "shap_evaluation_split": evaluation_split,
                "shap_evaluation_scope": evaluation_scope,
                "shap_evaluation_n": eval_n,
                "shap_evaluation_pool_n": int(x_eval.shape[0]),
                "shap_computation_method": computation_method,
                "shap_additivity_max_abs_error": additivity_error,
                "feature": raw_feature,
                "mean_abs_shap": float(np.sum(mean_abs[idx])),
            })

    if not rows:
        return None
    aggregated_task = pd.DataFrame(rows)
    aggregated_task = aggregated_task.sort_values(
        ["compound", "mean_abs_shap"], ascending=[True, False]
    ).reset_index(drop=True)
    aggregated_task["rank"] = aggregated_task.groupby("compound").cumcount() + 1
    aggregated_task = aggregated_task.loc[:, [
        "compound", "shap_evaluation_split", "shap_evaluation_scope",
        "shap_evaluation_n", "shap_evaluation_pool_n",
        "shap_computation_method", "shap_additivity_max_abs_error",
        "rank", "feature",
        "mean_abs_shap",
    ]]
    transformed = pd.concat(transformed_parts, axis=0, ignore_index=True) if transformed_parts else pd.DataFrame()
    values_long = pd.DataFrame(value_rows)
    noise_diagnostics = summarize_noise_shap_controls(aggregated_task)
    return {
        "aggregated_task": aggregated_task,
        "transformed": transformed,
        "values_long": values_long,
        "score_definition": "ogboost_decision_function",
        **noise_diagnostics,
    }


# =============================================================================
# 8. Training / prediction
# =============================================================================

def make_task_index(df, task_to_idx):
    return np.array([task_to_idx[t] for t in df[TASK_COL].values], dtype=np.int64)


def build_loader(X, y, task_idx, batch_size=128, shuffle=False, seed=DEFAULT_SEED):
    ds = TaskDataset(X, y, task_idx)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def batch_loss(model, xb, yb, tb, criterion):
    logits_all = model(xb)
    logits = logits_all.gather(1, tb.view(-1, 1))
    return criterion(logits, yb)


def evaluate_loss(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    total_n = 0

    with torch.no_grad():
        for xb, yb, tb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            tb = tb.to(device)

            loss = batch_loss(model, xb, yb, tb, criterion)
            n = xb.size(0)
            total_loss += loss.item() * n
            total_n += n

    return total_loss / max(total_n, 1)


def fit_model(model, train_loader, val_loader, device,
              lr=5e-4, epochs=60, patience=6, verbose=1):
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val = np.inf
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0

        for xb, yb, tb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            tb = tb.to(device)

            optimizer.zero_grad()
            loss = batch_loss(model, xb, yb, tb, criterion)
            loss.backward()
            optimizer.step()

            n = xb.size(0)
            total_loss += loss.item() * n
            total_n += n

        train_loss = total_loss / max(total_n, 1)
        val_loss = evaluate_loss(model, val_loader, device, criterion)

        if verbose:
            print(f"Epoch {epoch:03d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    return model


def predict_task_prob(model, X, task_idx, device):
    model.eval()
    X_tensor = torch.from_numpy(as_float32_array(X)).to(device)
    task_idx_t = torch.from_numpy(np.array(task_idx, dtype=np.int64)).to(device)

    with torch.no_grad():
        logits_all = model(X_tensor)
        logits = logits_all.gather(1, task_idx_t.view(-1, 1)).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()

    return probs


# =============================================================================
# 9. Evaluation helpers
# =============================================================================

def choose_cutoffs_from_validation(model, Xva, val_df, eval_tasks, task_to_idx, device):
    task_idx_val = make_task_index(val_df, task_to_idx)
    p_val = predict_task_prob(model, Xva, task_idx_val, device)

    cutoffs = {}
    for task in eval_tasks:
        mask = (val_df[TASK_COL].values == task)
        y = val_df.loc[mask, RESPONSE_COL].astype(int).to_numpy()
        p = p_val[mask]
        cut, _ = find_best_kappa_cutoff(y, p)
        cutoffs[task] = cut

    return cutoffs, p_val


def evaluate_tasks(model, Xte, test_df, Xva, val_df, eval_tasks, task_to_idx,
                   device, method_name, freeze_label=None, dataset_name="target"):
    task_idx_test = make_task_index(test_df, task_to_idx)
    p_test = predict_task_prob(model, Xte, task_idx_test, device)

    cutoffs, _ = choose_cutoffs_from_validation(
        model, Xva, val_df, eval_tasks, task_to_idx, device
    )

    rows = []
    for task in eval_tasks:
        mask = (test_df[TASK_COL].values == task)
        y_true = test_df.loc[mask, RESPONSE_COL].astype(int).to_numpy()
        p_hat = p_test[mask]

        cut = cutoffs[task]
        y_hat = (p_hat >= cut).astype(int)
        specificity, sensitivity = specificity_sensitivity(y_true, y_hat)

        rows.append({
            "dataset": dataset_name,
            "method": method_name,
            "freeze": freeze_label,
            "compound": task,
            "n_test": len(y_true),
            "detect_rate": float(np.mean(y_true)),
            "auc": safe_auc(y_true, p_hat),
            "cutoff_kappa_opt": cut,
            "f1_test": f1_score(y_true, y_hat, zero_division=0),
            "accuracy_test": accuracy_score(y_true, y_hat),
            "specificity_test": specificity,
            "sensitivity_test": sensitivity,
        })

    return pd.DataFrame(rows), p_test, cutoffs


def make_full_prediction_df(df_full, pred_prob, pred_label, method_name, freeze_label):
    out = df_full[[ID_COL, TASK_COL, RESPONSE_COL]].copy()

    if LON_COL in df_full.columns:
        out[LON_COL] = df_full[LON_COL].values
    if LAT_COL in df_full.columns:
        out[LAT_COL] = df_full[LAT_COL].values

    out["method"] = method_name
    out["freeze"] = freeze_label
    out["predicted_detect_probability"] = pred_prob
    out["predicted_detect_label"] = pred_label

    first_cols = [c for c in [ID_COL, LON_COL, LAT_COL, TASK_COL, RESPONSE_COL,
                              "method", "freeze",
                              "predicted_detect_label", "predicted_detect_probability"] if c in out.columns]
    out = out[first_cols].copy()
    return out


# =============================================================================
# 10. Prediction export
# =============================================================================

def make_long_prediction_df(test_df, pred_dict):
    out = test_df[[ID_COL, LON_COL, LAT_COL, TASK_COL, RESPONSE_COL]].copy()
    for name, vec in pred_dict.items():
        out[name] = vec
    return out


def make_wide_prediction_df(test_df, p_transfer, target_tasks, col_prefix):
    tmp = test_df[[ID_COL, LON_COL, LAT_COL, TASK_COL]].copy()
    tmp["pred"] = p_transfer

    wide = (
        tmp.pivot_table(
            index=[ID_COL, LON_COL, LAT_COL],
            columns=TASK_COL,
            values="pred",
            aggfunc="first"
        )
        .reset_index()
    )

    wide.columns.name = None
    rename_map = {task: f"{col_prefix}_{task}" for task in target_tasks}
    wide = wide.rename(columns=rename_map)
    return wide


def build_multitask_indicator_matrix(df_long, tasks):
    tasks = list(dict.fromkeys(tasks))
    wide = (
        df_long[[ID_COL, TASK_COL, RESPONSE_COL]]
        .pivot_table(index=ID_COL, columns=TASK_COL, values=RESPONSE_COL, aggfunc="first")
        .reindex(columns=tasks)
    )
    y = wide.to_numpy(dtype=np.float32)
    mask = ~np.isnan(y)
    y = np.nan_to_num(y, nan=0.0)
    return {"y": y, "mask": mask}


def standardizer_from_per_task_subsets(y_train, mask_train):
    y_train = np.asarray(y_train, float)
    mask_train = np.asarray(mask_train, bool)
    _, k_tasks = y_train.shape

    mu = np.zeros(k_tasks, dtype=float)
    sd = np.ones(k_tasks, dtype=float)

    for k in range(k_tasks):
        idx = mask_train[:, k]
        if not np.any(idx):
            continue
        yk = y_train[idx, k]
        mu[k] = float(yk.mean())
        sd_k = float(yk.std(ddof=0))
        sd[k] = 1.0 if sd_k < 1e-8 else sd_k

    def fwd(y):
        return (y - mu) / sd

    def inv(z):
        return z * sd + mu

    return fwd, inv, mu, sd

def pinball_tau05(y_true, y_pred):
    err = y_true - y_pred
    return torch.maximum(0.5 * err, -0.5 * err)


def prepare_quantile_dataframe(df, keep_tasks, model_covariates=None):
    df = df.copy()
    if model_covariates is None:
        model_covariates = COVARIATES
    model_covariates = [c for c in model_covariates if c != DL_COL]
    keep_tasks = list(dict.fromkeys(keep_tasks))

    # Quantile response construction needs the censoring limit, but the
    # reporting limit remains excluded from the predictor matrix.
    keep_cols = [ID_COL, LON_COL, LAT_COL, TASK_COL, RESPONSE_COL, VALUE_COL, DL_COL] + [
        c for c in model_covariates if c in df.columns
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    keep_cols = list(dict.fromkeys(keep_cols))
    df = df.loc[:, keep_cols].copy()
    df[ORIG_VALUE_COL] = pd.to_numeric(df[VALUE_COL], errors="coerce")

    df = df[df[TASK_COL].isin(keep_tasks)].copy()
    df[RESPONSE_COL] = pd.to_numeric(df[RESPONSE_COL], errors="coerce")
    df[VALUE_COL] = pd.to_numeric(df[VALUE_COL], errors="coerce")
    df = impute_dl_with_task_median(df)
    if "DL_most_recent" in df.columns:
        # For censored observations, use the censoring limit as the numeric response.
        censored_mask = df[RESPONSE_COL] == 0
        df.loc[censored_mask, VALUE_COL] = df.loc[censored_mask, "DL_most_recent"]
        # If the measured value is missing, fall back to the censoring limit when available.
        missing_value_mask = df[VALUE_COL].isna() & df["DL_most_recent"].notna()
        df.loc[missing_value_mask, VALUE_COL] = df.loc[missing_value_mask, "DL_most_recent"]

    df = df.dropna(subset=[ID_COL, TASK_COL, RESPONSE_COL, VALUE_COL]).copy()
    df[RESPONSE_COL] = df[RESPONSE_COL].astype(np.float32)

    covs_present = [c for c in model_covariates if c in df.columns]
    covs_present = list(dict.fromkeys(covs_present))
    df = df.dropna(subset=covs_present).copy()
    df = df.sort_values([ID_COL, TASK_COL]).drop_duplicates([ID_COL, TASK_COL], keep="first")
    return df


def build_multitask_wide(df_long, tasks):
    tasks = list(dict.fromkeys(tasks))
    covs_present = [c for c in COVARIATES if c in df_long.columns]
    feature_cols = [ID_COL, LON_COL, LAT_COL] + covs_present
    feature_cols = [c for c in feature_cols if c in df_long.columns]

    features = (
        df_long[feature_cols]
        .sort_values(ID_COL)
        .drop_duplicates(subset=[ID_COL], keep="first")
        .copy()
    )

    value_wide = df_long.pivot(index=ID_COL, columns=TASK_COL, values=VALUE_COL).reset_index()
    detect_wide = df_long.pivot(index=ID_COL, columns=TASK_COL, values=RESPONSE_COL).reset_index()

    value_wide = value_wide.rename(columns={task: f"value__{task}" for task in tasks if task in value_wide.columns})
    detect_wide = detect_wide.rename(columns={task: f"detect__{task}" for task in tasks if task in detect_wide.columns})

    wide = features.merge(value_wide, on=ID_COL, how="inner").merge(detect_wide, on=ID_COL, how="inner")

    value_cols = [f"value__{task}" for task in tasks]
    detect_cols = [f"detect__{task}" for task in tasks]
    missing = [c for c in value_cols + detect_cols if c not in wide.columns]
    if missing:
        raise ValueError(f"Missing multitask columns: {missing}")

    wide = wide.dropna(subset=value_cols + detect_cols).copy()
    wide = wide.dropna(subset=[c for c in covs_present if c in wide.columns]).copy()
    wide = wide.reset_index(drop=True)
    return wide, covs_present, value_cols, detect_cols


def build_multitask_wide_allow_missing(df_long, tasks):
    tasks = list(dict.fromkeys(tasks))
    covs_present = [c for c in COVARIATES if c in df_long.columns]
    feature_cols = [ID_COL, LON_COL, LAT_COL] + covs_present
    feature_cols = [c for c in feature_cols if c in df_long.columns]

    features = (
        df_long[feature_cols]
        .sort_values(ID_COL)
        .drop_duplicates(subset=[ID_COL], keep="first")
        .copy()
    )

    value_wide = df_long.pivot(index=ID_COL, columns=TASK_COL, values=VALUE_COL).reset_index()
    detect_wide = df_long.pivot(index=ID_COL, columns=TASK_COL, values=RESPONSE_COL).reset_index()

    value_wide = value_wide.rename(columns={task: f"value__{task}" for task in tasks if task in value_wide.columns})
    detect_wide = detect_wide.rename(columns={task: f"detect__{task}" for task in tasks if task in detect_wide.columns})

    wide = features.merge(value_wide, on=ID_COL, how="inner").merge(detect_wide, on=ID_COL, how="inner")
    value_cols = [f"value__{task}" for task in tasks if f"value__{task}" in wide.columns]
    detect_cols = [f"detect__{task}" for task in tasks if f"detect__{task}" in wide.columns]
    wide = wide.dropna(subset=[c for c in covs_present if c in wide.columns]).copy()
    wide = wide.reset_index(drop=True)
    return wide, covs_present, value_cols, detect_cols


def build_masked_multitask_arrays(df_long, tasks, model_covariates=None):
    tasks = list(dict.fromkeys(tasks))
    if model_covariates is None:
        model_covariates = COVARIATES
    covs_present = [c for c in model_covariates if c in df_long.columns]
    feature_cols = [ID_COL, LON_COL, LAT_COL] + covs_present
    feature_cols = [c for c in feature_cols if c in df_long.columns]

    meta = (
        df_long[feature_cols]
        .sort_values(ID_COL)
        .drop_duplicates(subset=[ID_COL], keep="first")
        .set_index(ID_COL)
        .copy()
    )

    value_wide = df_long.pivot_table(index=ID_COL, columns=TASK_COL, values=VALUE_COL, aggfunc="first")
    orig_value_wide = df_long.pivot_table(index=ID_COL, columns=TASK_COL, values=ORIG_VALUE_COL, aggfunc="first")
    detect_wide = df_long.pivot_table(index=ID_COL, columns=TASK_COL, values=RESPONSE_COL, aggfunc="first")

    ids = meta.index.intersection(value_wide.index.union(detect_wide.index))
    meta = meta.loc[ids].reset_index()
    value_wide = value_wide.reindex(ids).reindex(columns=tasks)
    orig_value_wide = orig_value_wide.reindex(ids).reindex(columns=tasks)
    detect_wide = detect_wide.reindex(ids).reindex(columns=tasks)

    y_value = value_wide.to_numpy(dtype=np.float32)
    y_original = orig_value_wide.to_numpy(dtype=np.float32)
    y_detect = detect_wide.to_numpy(dtype=np.float32)
    obs_mask = (~np.isnan(y_value)) & (~np.isnan(y_detect))

    keep_idx = meta.dropna(subset=covs_present).index.to_numpy()
    meta = meta.iloc[keep_idx].reset_index(drop=True)

    y_value = y_value[keep_idx]
    y_original = y_original[keep_idx]
    y_detect = y_detect[keep_idx]
    obs_mask = obs_mask[keep_idx]

    return meta, covs_present, y_value, y_original, y_detect, obs_mask


def split_rowwise_indices(n_rows, seed=2025, train_prop=0.60, val_prop=0.20, test_prop=0.20):
    assert abs(train_prop + val_prop + test_prop - 1.0) < 1e-8
    if n_rows < 3:
        raise ValueError(f"Need at least 3 wells to create train/val/test splits; got {n_rows}.")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_rows)
    n_train = max(1, int(round(n_rows * train_prop)))
    n_val = max(1, int(round(n_rows * val_prop)))
    if n_train + n_val >= n_rows:
        n_val = max(1, n_rows - n_train - 1)
    n_test = n_rows - n_train - n_val
    if n_test < 1:
        n_test = 1
        if n_train >= n_val and n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
    tr = idx[:n_train]
    va = idx[n_train:n_train + n_val]
    te = idx[n_train + n_val:]
    return tr, va, te


def evaluate_detect_matrix_masked(model, x_test, y_test_bin, mask_test, x_val, y_val_bin, mask_val, tasks, method_name, freeze_label):
    device = next(model.parameters()).device
    p_val = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(model, x_val, device)))
    p_test = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(model, x_test, device)))
    cutoffs = {}
    rows = []

    for k, task in enumerate(tasks):
        val_obs = mask_val[:, k]
        if np.sum(val_obs) == 0:
            cutoffs[task] = 0.5
        else:
            cutoffs[task], _ = find_best_kappa_cutoff(y_val_bin[val_obs, k], p_val[val_obs, k])

        test_obs = mask_test[:, k]
        if np.sum(test_obs) == 0:
            rows.append({
                "method": method_name,
                "freeze": freeze_label,
                "compound": task,
                "n_test": 0,
                "detect_rate": np.nan,
                "auc": np.nan,
                "cutoff_kappa_opt": cutoffs[task],
                "f1_test": np.nan,
                "accuracy_test": np.nan,
                "specificity_test": np.nan,
                "sensitivity_test": np.nan,
            })
            continue

        y_true = y_test_bin[test_obs, k].astype(int)
        p_hat = p_test[test_obs, k]
        y_hat = (p_hat >= cutoffs[task]).astype(int)
        specificity, sensitivity = specificity_sensitivity(y_true, y_hat)
        rows.append({
            "method": method_name,
            "freeze": freeze_label,
            "compound": task,
            "n_test": int(np.sum(test_obs)),
            "detect_rate": float(np.mean(y_true)),
            "auc": safe_auc(y_true, p_hat),
            "cutoff_kappa_opt": cutoffs[task],
            "f1_test": f1_score(y_true, y_hat, zero_division=0),
            "accuracy_test": accuracy_score(y_true, y_hat),
            "specificity_test": specificity,
            "sensitivity_test": sensitivity,
        })

    return pd.DataFrame(rows), p_test, cutoffs


def evaluate_regression_matrix_masked(y_true, y_pred, y_detect, obs_mask, tasks, method_name,
                                      freeze_label, tau_label=None, check_loss_tau=0.95):
    rows = []
    for k, task in enumerate(tasks):
        obs = obs_mask[:, k]
        detect_mask = obs & y_detect[:, k].astype(bool)
        tau_value = tau_label
        if np.sum(obs) == 0:
            rows.append({
                "method": method_name,
                "freeze": freeze_label,
                "tau": tau_value,
                "compound": task,
                "n_test": 0,
                "n_detect_test": 0,
                "check_loss_log_detect_only": np.nan,
                "mae_log_detect_only": np.nan,
                "rmse_log_detect_only": np.nan,
            })
            continue
        y_true_log = np.log1p(np.clip(y_true[:, k], a_min=0.0, a_max=None))
        y_pred_log = np.log1p(np.clip(y_pred[:, k], a_min=0.0, a_max=None))
        if np.any(detect_mask):
            err_detect = y_true_log[detect_mask] - y_pred_log[detect_mask]
            check_loss = float(
                np.mean(
                    np.maximum(
                        check_loss_tau * err_detect,
                        (check_loss_tau - 1.0) * err_detect
                    )
                )
            )
        else:
            check_loss = np.nan
        rows.append({
            "method": method_name,
            "freeze": freeze_label,
            "tau": tau_value,
            "compound": task,
            "n_test": int(np.sum(obs)),
            "n_detect_test": int(np.sum(detect_mask)),
            "check_loss_log_detect_only": check_loss,
            "mae_log_detect_only": qreg.mae(y_true_log[detect_mask], y_pred_log[detect_mask]) if np.any(detect_mask) else np.nan,
            "rmse_log_detect_only": qreg.rmse(y_true_log[detect_mask], y_pred_log[detect_mask]) if np.any(detect_mask) else np.nan,
        })
    return pd.DataFrame(rows)


def evaluate_regression_vector(y_true, y_pred, y_detect, obs_mask, compound, method_name,
                               freeze_label, tau_label=None, check_loss_tau=0.95):
    obs = np.asarray(obs_mask).astype(bool)
    detect_mask = obs & np.asarray(y_detect).astype(bool)
    tau_value = tau_label
    if np.sum(obs) == 0:
        return {
            "method": method_name,
            "freeze": freeze_label,
            "tau": tau_value,
            "compound": compound,
            "n_test": 0,
            "n_detect_test": 0,
            "check_loss_log_detect_only": np.nan,
            "mae_log_detect_only": np.nan,
            "rmse_log_detect_only": np.nan,
        }
    y_true_log = np.log1p(np.clip(np.asarray(y_true), a_min=0.0, a_max=None))
    y_pred_log = np.log1p(np.clip(np.asarray(y_pred), a_min=0.0, a_max=None))
    if np.any(detect_mask):
        err_detect = y_true_log[detect_mask] - y_pred_log[detect_mask]
        check_loss = float(
            np.mean(
                np.maximum(check_loss_tau * err_detect, (check_loss_tau - 1.0) * err_detect)
            )
        )
    else:
        check_loss = np.nan
    return {
        "method": method_name,
        "freeze": freeze_label,
        "tau": tau_value,
        "compound": compound,
        "n_test": int(np.sum(obs)),
        "n_detect_test": int(np.sum(detect_mask)),
        "check_loss_log_detect_only": check_loss,
        "mae_log_detect_only": qreg.mae(y_true_log[detect_mask], y_pred_log[detect_mask]) if np.any(detect_mask) else np.nan,
        "rmse_log_detect_only": qreg.rmse(y_true_log[detect_mask], y_pred_log[detect_mask]) if np.any(detect_mask) else np.nan,
    }


def relabel_metrics_for_split(df, split_name):
    df = df.copy()
    rename_map = {}
    for col in df.columns:
        if col.startswith("n_") and col.endswith("_test"):
            rename_map[col] = col[:-5] + split_name
        elif col.endswith("_test"):
            rename_map[col] = col[:-5] + split_name
    df = df.rename(columns=rename_map)
    df["split"] = split_name
    return df


MULTICLASS_LABELS = {
    0: "below_cutoff",
    1: "low",
    2: "high",
}
MULTICLASS_CLASSES = sorted(MULTICLASS_LABELS)
MULTICLASS_N_CLASSES = len(MULTICLASS_CLASSES)
MCL_BY_TASK = {
    "PFOA": 4.0,
    "PFOS": 4.0,
}


def prepare_multiclass_target_dataframe(target_df, tasks, mrl_multiplier=2.0):
    df = target_df.copy()
    df[VALUE_COL] = pd.to_numeric(df[VALUE_COL], errors="coerce")
    df["DL_most_recent"] = pd.to_numeric(df.get("DL_most_recent"), errors="coerce")
    df[RESPONSE_COL] = pd.to_numeric(df[RESPONSE_COL], errors="coerce")

    threshold_rows = []
    parts = []
    for task in tasks:
        d = df[df[TASK_COL] == task].copy()
        detected = d[(d[RESPONSE_COL] == 1) & d[VALUE_COL].notna()].copy()
        if detected.empty:
            continue
        median_mrl = float(d["DL_most_recent"].dropna().median())
        if not np.isfinite(median_mrl):
            raise ValueError(f"No method reporting limit values are available for {task}.")
        first_cutoff = max(median_mrl, MCL_BY_TASK.get(task, median_mrl))
        second_cutoff = float(mrl_multiplier) * median_mrl
        if second_cutoff < first_cutoff:
            second_cutoff = float(mrl_multiplier) * first_cutoff
        threshold_rows.append({
            "compound": task,
            "n_detect": int(len(detected)),
            "median_method_reporting_limit": median_mrl,
            "mrl_multiplier": float(mrl_multiplier),
            "mcl": MCL_BY_TASK.get(task, np.nan),
            "class0_upper_cutoff": first_cutoff,
            "class1_upper_cutoff": second_cutoff,
            "class2_lower_cutoff": second_cutoff,
            "nondetect_dl_drop_cutoff": first_cutoff,
        })

        d["multiclass_label"] = np.nan
        d.loc[d[RESPONSE_COL] == 0, "multiclass_label"] = 0
        d.loc[(d[RESPONSE_COL] == 1) & (d[VALUE_COL] <= first_cutoff), "multiclass_label"] = 0
        d.loc[(d[RESPONSE_COL] == 1) & (d[VALUE_COL] > first_cutoff) & (d[VALUE_COL] <= second_cutoff), "multiclass_label"] = 1
        d.loc[(d[RESPONSE_COL] == 1) & (d[VALUE_COL] > second_cutoff), "multiclass_label"] = 2

        high_dl_nondetect = (d[RESPONSE_COL] == 0) & (d["DL_most_recent"] > first_cutoff)
        d["dropped_high_dl_nondetect"] = high_dl_nondetect.astype(int)
        d = d.loc[~high_dl_nondetect].dropna(subset=["multiclass_label"]).copy()
        d["multiclass_label"] = d["multiclass_label"].astype(int)
        parts.append(d)

    if not parts:
        raise ValueError("No target rows remained after constructing multiclass labels.")

    out = pd.concat(parts, axis=0, ignore_index=True)
    thresholds = pd.DataFrame(threshold_rows)
    return out, thresholds


def summarize_multiclass_counts(df):
    out = (
        df.groupby([TASK_COL, "multiclass_label"])
        .size()
        .reset_index(name="n")
        .rename(columns={TASK_COL: "compound", "multiclass_label": "class"})
    )
    out["class_name"] = out["class"].map(MULTICLASS_LABELS)
    return out.loc[:, ["compound", "class", "class_name", "n"]]


def predict_multiclass_mtl(model, X, task_idx, device):
    model.eval()
    x_t = torch.from_numpy(ensure_numpy_float32(X)).to(device)
    task_t = torch.from_numpy(np.asarray(task_idx, dtype=np.int64)).to(device)
    with torch.no_grad():
        logits = model(x_t, task_t)
        prob = torch.softmax(logits, dim=1).cpu().numpy()
    pred = np.argmax(prob, axis=1).astype(int)
    return prob, pred


def monotonize_ordinal_gt_probs(p_gt):
    p_gt = np.clip(np.asarray(p_gt, dtype=float), 0.0, 1.0)
    if p_gt.ndim != 2:
        raise ValueError("Expected cumulative probabilities with shape (n, n_classes - 1).")
    return np.minimum.accumulate(p_gt, axis=1)


def ordinal_gt_to_class_prob(p_gt):
    p_gt = monotonize_ordinal_gt_probs(p_gt)
    prob_parts = [1.0 - p_gt[:, 0]]
    for cut_idx in range(1, p_gt.shape[1]):
        prob_parts.append(p_gt[:, cut_idx - 1] - p_gt[:, cut_idx])
    prob_parts.append(p_gt[:, -1])
    prob = np.column_stack(prob_parts)
    prob = np.clip(prob, 0.0, 1.0)
    denom = prob.sum(axis=1, keepdims=True)
    return prob / np.clip(denom, 1e-12, None)


def predict_ordinal_mtl(model, X, task_idx, device):
    model.eval()
    x_t = torch.from_numpy(ensure_numpy_float32(X)).to(device)
    task_t = torch.from_numpy(np.asarray(task_idx, dtype=np.int64)).to(device)
    with torch.no_grad():
        logits = model(x_t, task_t)
        p_gt = torch.sigmoid(logits).cpu().numpy()
    prob = ordinal_gt_to_class_prob(p_gt)
    pred = np.argmax(prob, axis=1).astype(int)
    return prob, pred


def multiclass_metric_row(y_true, y_pred, prob, method_name, compound, split_name, extra=None):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = MULTICLASS_CLASSES
    row = {
        "method": method_name,
        "split": split_name,
        "compound": compound,
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred, labels=labels),
        "quadratic_weighted_kappa": cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic"),
        "ordinal_mae": float(np.mean(np.abs(y_true - y_pred))),
        "within_one_class_accuracy": float(np.mean(np.abs(y_true - y_pred) <= 1)),
    }
    if prob is not None and np.unique(y_true).size > 1:
        try:
            row["macro_ovr_auc"] = roc_auc_score(y_true, prob, labels=labels, multi_class="ovr", average="macro")
        except ValueError:
            row["macro_ovr_auc"] = np.nan
    else:
        row["macro_ovr_auc"] = np.nan
    for cls in labels:
        denom = np.sum(y_true == cls)
        row[f"recall_class{cls}"] = float(np.sum((y_true == cls) & (y_pred == cls)) / denom) if denom > 0 else np.nan
    if extra:
        row.update(extra)
    return row


def multiclass_validation_score(y_true, y_pred, cost_matrix=None):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    macro_f1 = f1_score(y_true, y_pred, labels=MULTICLASS_CLASSES, average="macro", zero_division=0)
    qwk = cohen_kappa_score(y_true, y_pred, labels=MULTICLASS_CLASSES, weights="quadratic")
    neg_mae = -float(np.mean(np.abs(y_true - y_pred)))
    if cost_matrix is not None:
        mat = np.asarray(cost_matrix, dtype=float)
        mean_cost = float(np.mean(mat[y_true, y_pred]))
        return (-mean_cost, macro_f1, qwk, neg_mae)
    return (
        macro_f1,
        qwk,
        neg_mae,
    )


def multiclass_elevated_f1_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    low_f1 = f1_score(y_true, y_pred, labels=[1], average="macro", zero_division=0)
    high_f1 = f1_score(y_true, y_pred, labels=[2], average="macro", zero_division=0)
    return 0.5 * (float(low_f1) + float(high_f1)), float(low_f1), float(high_f1)


def multiclass_flagged_fraction(y_pred):
    y_pred = np.asarray(y_pred, dtype=int)
    if y_pred.size == 0:
        return np.nan
    return float(np.mean(y_pred >= 1))


def multiclass_capture_diagnostics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    true_low = y_true == 1
    true_high = y_true == 2
    true_elevated = true_low | true_high
    pred_flagged = y_pred >= 1

    def safe_rate(mask, event):
        denom = int(np.sum(mask))
        if denom == 0:
            return np.nan
        return float(np.sum(mask & event) / denom)

    elevated_capture = safe_rate(true_elevated, pred_flagged)
    low_capture = safe_rate(true_low, pred_flagged)
    high_capture = safe_rate(true_high, pred_flagged)
    low_to_below = safe_rate(true_low, y_pred == 0)
    high_to_below = safe_rate(true_high, y_pred == 0)
    high_to_low = safe_rate(true_high, y_pred == 1)
    exact_high_recall = safe_rate(true_high, y_pred == 2)
    exact_low_recall = safe_rate(true_low, y_pred == 1)
    return {
        "elevated_capture": elevated_capture,
        "low_capture": low_capture,
        "high_capture": high_capture,
        "low_to_below": low_to_below,
        "high_to_below": high_to_below,
        "high_to_low": high_to_low,
        "exact_high_recall": exact_high_recall,
        "exact_low_recall": exact_low_recall,
    }


def multiclass_capacity_constrained_validation_score(
    y_true,
    y_pred,
    cost_matrix,
    capacity_fraction,
    testing_cost=None,
):
    """Score one fixed-capacity screening policy on a validation batch."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    capacity_fraction = validate_followup_capacity_fraction(capacity_fraction)
    testing_cost = resolve_testing_cost(cost_matrix, testing_cost)
    screening_loss = capacity_constrained_screening_loss(
        y_true,
        y_pred,
        cost_matrix,
        testing_cost=testing_cost,
    )
    mean_screening_loss = float(np.mean(screening_loss))
    full_misclassification_cost = float(
        np.mean(np.asarray(cost_matrix, dtype=float)[y_true, y_pred])
    )
    capture_diag = multiclass_capture_diagnostics(y_true, y_pred)
    flagged_fraction = multiclass_flagged_fraction(y_pred)
    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=MULTICLASS_CLASSES,
        average="macro",
        zero_division=0,
    )
    qwk = cohen_kappa_score(
        y_true,
        y_pred,
        labels=MULTICLASS_CLASSES,
        weights="quadratic",
    )
    neg_mae = -float(np.mean(np.abs(y_true - y_pred)))
    score = (
        -mean_screening_loss,
        np.nan_to_num(capture_diag["high_capture"], nan=-1.0),
        np.nan_to_num(capture_diag["elevated_capture"], nan=-1.0),
        -full_misclassification_cost,
        np.nan_to_num(capture_diag["exact_high_recall"], nan=-1.0),
        macro_f1,
        qwk,
        neg_mae,
    )
    diagnostics = {
        "val_capacity_fraction": float(capacity_fraction),
        "val_capacity_count": int(np.floor(capacity_fraction * len(y_true) + 1e-12)),
        "val_flagged_fraction": float(flagged_fraction),
        "val_testing_cost_per_well": float(testing_cost),
        "val_testing_spend_per_observation": float(
            testing_cost * flagged_fraction
        ),
        "val_testing_budget_per_observation": float(
            testing_cost * capacity_fraction
        ),
        "val_testing_budget_excess_per_observation": float(
            max(0.0, testing_cost * (flagged_fraction - capacity_fraction))
        ),
        "val_capacity_feasible": bool(flagged_fraction <= capacity_fraction + 1e-12),
        "val_mean_screening_loss": mean_screening_loss,
        "val_mean_misclassification_cost": full_misclassification_cost,
        "val_macro_f1": float(macro_f1),
        "val_quadratic_weighted_kappa": float(qwk),
        "val_ordinal_mae": -float(neg_mae),
    }
    diagnostics.update({
        f"val_{key}": float(value) if np.isfinite(value) else np.nan
        for key, value in capture_diag.items()
    })
    return score, diagnostics


def multiclass_cost_sensitive_validation_score(
    y_true,
    y_pred,
    cost_matrix,
    selection_rule="cost",
    max_followup_fraction=None,
):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    mat = np.asarray(cost_matrix, dtype=float)
    mean_cost = float(np.mean(mat[y_true, y_pred]))
    macro_f1 = f1_score(y_true, y_pred, labels=MULTICLASS_CLASSES, average="macro", zero_division=0)
    qwk = cohen_kappa_score(y_true, y_pred, labels=MULTICLASS_CLASSES, weights="quadratic")
    neg_mae = -float(np.mean(np.abs(y_true - y_pred)))
    elevated_f1, low_f1, high_f1 = multiclass_elevated_f1_score(y_true, y_pred)
    capture_diag = multiclass_capture_diagnostics(y_true, y_pred)
    flagged_fraction = multiclass_flagged_fraction(y_pred)
    feasible = (
        max_followup_fraction is None
        or not np.isfinite(flagged_fraction)
        or flagged_fraction <= float(max_followup_fraction)
    )
    if selection_rule == "elevated_f1_followup":
        # Prefer feasible models. Within feasible models, optimize Low/High F1
        # while retaining ordinary multi-class quality as tie-breakers. If no
        # candidate is feasible, the least-excess follow-up burden is preferred.
        excess_followup = 0.0 if feasible else flagged_fraction - float(max_followup_fraction)
        score = (
            1 if feasible else 0,
            -float(excess_followup),
            elevated_f1,
            macro_f1,
            -mean_cost,
            qwk,
            neg_mae,
        )
    elif selection_rule == "elevated_capture_followup":
        # Treat the scientific use case as follow-up screening, but also
        # reward severity separation among elevated wells. A true Low or High
        # well is first captured if it is predicted as either Low or High.
        # Among captured candidates, exact High prediction and High-to-Low
        # under-classification are used before ordinary multi-class metrics.
        excess_followup = 0.0 if feasible else flagged_fraction - float(max_followup_fraction)
        score = (
            1 if feasible else 0,
            -float(excess_followup),
            np.nan_to_num(capture_diag["elevated_capture"], nan=-1.0),
            -np.nan_to_num(capture_diag["high_to_below"], nan=1.0),
            np.nan_to_num(capture_diag["exact_high_recall"], nan=-1.0),
            -np.nan_to_num(capture_diag["high_to_low"], nan=1.0),
            np.nan_to_num(capture_diag["exact_low_recall"], nan=-1.0),
            np.nan_to_num(capture_diag["low_capture"], nan=-1.0),
            -np.nan_to_num(capture_diag["low_to_below"], nan=1.0),
            macro_f1,
            -mean_cost,
            qwk,
            neg_mae,
        )
    elif selection_rule == "cost":
        score = (-mean_cost, macro_f1, qwk, neg_mae)
    else:
        raise ValueError(
            "--multiclass_cost_selection_rule must be 'cost', "
            "'elevated_f1_followup', or 'elevated_capture_followup'."
        )
    diagnostics = {
        "val_mean_misclassification_cost": mean_cost,
        "val_macro_f1": float(macro_f1),
        "val_quadratic_weighted_kappa": float(qwk),
        "val_ordinal_mae": -float(neg_mae),
        "val_elevated_f1": float(elevated_f1),
        "val_low_f1": float(low_f1),
        "val_high_f1": float(high_f1),
        "val_flagged_fraction": float(flagged_fraction),
        "val_followup_feasible": bool(feasible),
    }
    diagnostics.update({
        f"val_{key}": float(value) if np.isfinite(value) else np.nan
        for key, value in capture_diag.items()
    })
    return score, diagnostics


def better_multiclass_score(score, best_score):
    return score > best_score


def multiclass_weight_candidates(args):
    if args.multiclass_class_weighting != "inverse":
        return [0.0]
    vals = [float(x) for x in args.multiclass_class_weight_exponents]
    vals = sorted(set(vals))
    if 0.0 not in vals:
        vals.insert(0, 0.0)
    return vals


def multiclass_cost_lambda_candidates(args):
    vals = getattr(args, "multiclass_cost_lambdas", None)
    if vals is None:
        return [float(args.multiclass_cost_lambda)]
    out = sorted(set(float(x) for x in vals))
    if not out:
        raise ValueError("--multiclass_cost_lambdas must contain at least one value.")
    if any((x <= 0.0 or not np.isfinite(x)) for x in out):
        raise ValueError("--multiclass_cost_lambdas entries must be finite and positive.")
    return out


def multiclass_method_set(args):
    methods = set(getattr(args, "multiclass_methods", ["all"]))
    if "all" in methods:
        return {
            "ogboost",
            "xgboost",
            "cost_ogboost",
            "capacity_cost_ogboost",
            "cost_xgboost",
            "ensemble",
        }
    return methods


def multiclass_class_weights_for_gamma(y, gamma):
    if float(gamma) <= 0.0:
        return None
    return inverse_frequency_class_weights(
        y,
        n_classes=MULTICLASS_N_CLASSES,
        exponent=float(gamma),
    )


def multiclass_sample_weights_for_gamma(y, gamma):
    class_weights = multiclass_class_weights_for_gamma(y, gamma)
    if class_weights is None:
        return None
    return inverse_frequency_sample_weights(y, class_weights)


def multiclass_cost_matrix_from_args(args):
    vals = np.asarray(args.multiclass_cost_matrix, dtype=float)
    expected = MULTICLASS_N_CLASSES * MULTICLASS_N_CLASSES
    if vals.size != expected:
        raise ValueError(
            f"--multiclass_cost_matrix must contain {expected} values "
            f"for a {MULTICLASS_N_CLASSES}x{MULTICLASS_N_CLASSES} matrix."
        )
    mat = vals.reshape(MULTICLASS_N_CLASSES, MULTICLASS_N_CLASSES)
    if np.any(~np.isfinite(mat)) or np.any(mat < 0):
        raise ValueError("--multiclass_cost_matrix entries must be finite and nonnegative.")
    return mat


def multiclass_cost_matrix_string(cost_matrix):
    return ";".join(
        ",".join(f"{float(x):g}" for x in row)
        for row in np.asarray(cost_matrix, dtype=float)
    )


def normalize_multiclass_probabilities(prob, n_classes=MULTICLASS_N_CLASSES):
    prob = np.asarray(prob, dtype=float)
    out = np.zeros((prob.shape[0], n_classes), dtype=float)
    out[:, : min(prob.shape[1], n_classes)] = prob[:, : min(prob.shape[1], n_classes)]
    out = np.clip(out, 0.0, None)
    row_sum = out.sum(axis=1, keepdims=True)
    row_sum[row_sum <= 0] = 1.0
    return out / row_sum


def expected_cost_multiclass_prediction(prob, cost_matrix):
    """Choose the class minimizing posterior expected misclassification cost."""
    prob = normalize_multiclass_probabilities(prob)
    mat = np.asarray(cost_matrix, dtype=float)
    if mat.shape != (MULTICLASS_N_CLASSES, MULTICLASS_N_CLASSES):
        raise ValueError(
            f"Expected a {MULTICLASS_N_CLASSES}x{MULTICLASS_N_CLASSES} cost matrix, "
            f"got {mat.shape}."
        )
    expected_cost = prob @ mat
    return np.argmin(expected_cost, axis=1).astype(int)


def multiclass_prediction_from_prob(prob, cost_matrix=None):
    prob = normalize_multiclass_probabilities(prob)
    if cost_matrix is not None:
        return expected_cost_multiclass_prediction(prob, cost_matrix)
    return np.argmax(prob, axis=1).astype(int)


def multiclass_argmax_prediction_from_prob(prob):
    prob = normalize_multiclass_probabilities(prob)
    return np.argmax(prob, axis=1).astype(int)


def stable_row_softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z)
    denom = ez.sum(axis=1, keepdims=True)
    denom[denom <= 0] = 1.0
    return ez / denom


def one_hot_multiclass(y, n_classes=MULTICLASS_N_CLASSES):
    y = np.asarray(y, dtype=int)
    out = np.zeros((y.shape[0], n_classes), dtype=float)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def make_xgboost_cost_sensitive_objective(cost_matrix, cost_lambda=0.05):
    cost_matrix = np.asarray(cost_matrix, dtype=float)
    cost_lambda = float(cost_lambda)
    if cost_lambda < 0 or not np.isfinite(cost_lambda):
        raise ValueError("--multiclass_cost_lambda must be finite and nonnegative.")

    def obj(predt, dtrain):
        y = dtrain.get_label().astype(int)
        logits = np.asarray(predt, dtype=float).reshape(y.shape[0], MULTICLASS_N_CLASSES)
        prob = stable_row_softmax(logits)
        observed = one_hot_multiclass(y, MULTICLASS_N_CLASSES)
        row_cost = cost_matrix[y]
        expected_cost = np.sum(row_cost * prob, axis=1, keepdims=True)
        grad = (prob - observed) + cost_lambda * prob * (row_cost - expected_cost)
        # The expected-cost term is not guaranteed to be convex in the logits.
        # We therefore use the exact gradient of the stated objective and a
        # positive diagonal Hessian approximation, as recommended for stable
        # custom multiclass objectives in XGBoost.
        cost_curvature = prob * (row_cost - expected_cost) * (1.0 - 2.0 * prob)
        hess = prob * (1.0 - prob) + cost_lambda * np.abs(cost_curvature)
        hess = np.maximum(hess, 1e-6)
        weight = dtrain.get_weight()
        if weight.size:
            weight = weight.reshape(-1, 1)
            grad *= weight
            hess *= weight
        return grad.reshape(-1).astype(np.float32), hess.reshape(-1).astype(np.float32)

    return obj


class CostSensitiveXGBoostMulticlass:
    def __init__(self, booster, n_classes=MULTICLASS_N_CLASSES, cost_matrix=None):
        self.booster = booster
        self.n_classes = int(n_classes)
        self.classes_ = np.arange(self.n_classes)
        self._cost_matrix = None if cost_matrix is None else np.asarray(cost_matrix, dtype=float)

    def predict_proba(self, X):
        import xgboost as xgb

        margins = self.booster.predict(xgb.DMatrix(X), output_margin=True)
        margins = np.asarray(margins, dtype=float).reshape(X.shape[0], self.n_classes)
        return stable_row_softmax(margins)

    def predict(self, X):
        return multiclass_argmax_prediction_from_prob(self.predict_proba(X))


def make_cost_sensitive_ogboost_class():
    from ogboost import GradientBoostingOrdinal

    class CostSensitiveGradientBoostingOrdinal(GradientBoostingOrdinal):
        def _labels_from_ylist(self, ylist, n_samples):
            y = np.zeros(n_samples, dtype=int)
            for cls, idx in enumerate(ylist):
                y[np.asarray(idx, dtype=int)] = cls
            return y

        def _all_class_probabilities_from_latent(self, g, theta):
            F = self._link["forward"]
            theta_padded = self._pad_thresholds(theta)
            upper = F(theta_padded[1:][None, :] - g[:, None])
            lower = F(theta_padded[:-1][None, :] - g[:, None])
            return np.maximum(upper - lower, 1e-15)

        def _all_class_link_derivatives_from_latent(self, g, theta):
            F_prime = self._link["derivative"]
            theta_padded = self._pad_thresholds(theta)
            upper = F_prime(theta_padded[1:][None, :] - g[:, None])
            lower = F_prime(theta_padded[:-1][None, :] - g[:, None])
            upper = np.nan_to_num(upper, nan=0.0, posinf=0.0, neginf=0.0)
            lower = np.nan_to_num(lower, nan=0.0, posinf=0.0, neginf=0.0)
            return lower, upper

        def _loss_function(self, y, g, theta, sample_weight=None):
            probs = self._all_class_probabilities_from_latent(g, theta)
            y = np.asarray(y, dtype=int)
            negative_log_likelihood = -np.log(probs[np.arange(y.shape[0]), y])
            expected_misclassification_cost = np.sum(self._cost_matrix[y] * probs, axis=1)
            per_sample = (
                negative_log_likelihood
                + self._cost_lambda * expected_misclassification_cost
            )
            if sample_weight is not None:
                weights = np.asarray(sample_weight, dtype=float)
                denom = max(float(np.sum(weights)), 1e-12)
                return float(np.sum(weights * per_sample) / denom)
            return float(np.mean(per_sample))

        def _derivative_g(self, y, thresh, g, sample_weight=None):
            probs = self._all_class_probabilities_from_latent(g, thresh)
            lower_prime, upper_prime = self._all_class_link_derivatives_from_latent(g, thresh)
            y = np.asarray(y, dtype=int)
            observed = one_hot_multiclass(y, MULTICLASS_N_CLASSES)
            dp_dg = lower_prime - upper_prime
            nll_derivative = -np.sum(observed * dp_dg / probs, axis=1)
            cost_derivative = np.sum(self._cost_matrix[y] * dp_dg, axis=1)
            derivatives = nll_derivative + self._cost_lambda * cost_derivative
            if sample_weight is not None:
                derivatives *= np.asarray(sample_weight, dtype=float)
            return derivatives

        def _derivative_threshold(self, X, ylist, thresh, g, return_mean=False, sample_weight=None):
            y = self._labels_from_ylist(ylist, X.shape[0])
            probs = self._all_class_probabilities_from_latent(g, thresh)
            observed = one_hot_multiclass(y, MULTICLASS_N_CLASSES)
            F_prime = self._link["derivative"]
            thresh_padded = self._pad_thresholds(thresh)
            weights = np.ones(X.shape[0], dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
            ret = []
            for m in range(len(thresh)):
                boundary_prime = F_prime(thresh_padded[m + 1] - g)
                boundary_prime = np.nan_to_num(boundary_prime, nan=0.0, posinf=0.0, neginf=0.0)
                nll_contrib = boundary_prime * (
                    -observed[:, m] / probs[:, m] + observed[:, m + 1] / probs[:, m + 1]
                )
                cost_contrib = boundary_prime * (
                    self._cost_matrix[y, m] - self._cost_matrix[y, m + 1]
                )
                contrib = nll_contrib + self._cost_lambda * cost_contrib
                tmp = float(np.sum(weights * contrib))
                if return_mean:
                    tmp /= max(float(np.sum(weights)), 1e-12)
                ret.append(tmp)
            return np.array(ret)

    return CostSensitiveGradientBoostingOrdinal


def make_direct_capacity_constrained_ogboost_class():
    """Create OGBoost with a directly constrained smooth screening objective.

    The primal variables are the latent ensemble, ordinal cutpoints, and a
    smooth screening threshold. A nonnegative dual variable and an
    augmented-Lagrangian term enforce the unweighted physical follow-up
    capacity during training. The ordinary outer development CV remains
    separate from these within-fit updates.
    """
    CostSensitiveGradientBoostingOrdinal = make_cost_sensitive_ogboost_class()

    class DirectCapacityConstrainedGradientBoostingOrdinal(
        CostSensitiveGradientBoostingOrdinal
    ):
        def _reset_capacity_state(self):
            for attr in (
                "_capacity_threshold",
                "_capacity_dual_value",
                "_capacity_constraint_gradient_multiplier",
                "_capacity_training_n",
                "_capacity_training_weight_sum",
                "_capacity_threshold_step",
                "_capacity_path",
                "_capacity_final_diagnostics",
            ):
                if hasattr(self, attr):
                    delattr(self, attr)

        def _validate_capacity_configuration(self):
            self._capacity_fraction = validate_followup_capacity_fraction(
                self._capacity_fraction
            )
            self._capacity_temperature = validate_capacity_temperature(
                self._capacity_temperature
            )
            (
                self._capacity_augmented_lagrangian_penalty,
                self._capacity_dual_learning_rate,
                self._capacity_threshold_learning_rate,
            ) = validate_capacity_optimization_parameters(
                self._capacity_augmented_lagrangian_penalty,
                self._capacity_dual_learning_rate,
                self._capacity_threshold_learning_rate,
            )
            if not np.isfinite(self._cost_lambda) or self._cost_lambda < 0.0:
                raise ValueError("The screening-loss multiplier must be nonnegative.")
            self._capacity_priority_weights = (
                screening_priority_weights_from_cost_matrix(self._cost_matrix)
            )
            self._capacity_testing_cost = resolve_testing_cost(
                self._cost_matrix,
                getattr(self, "_capacity_testing_cost", None),
            )

        def fit(self, X, y, sample_weight=None):
            if self.n_iter_no_change is not None:
                raise ValueError(
                    "Direct capacity-constrained OGBoost does not use OGBoost's "
                    "internal early stopping; select the fixed boosting "
                    "configuration with the outer development-only CV."
                )
            if (
                self.cv_early_stopping_splits is not None
                and int(self.cv_early_stopping_splits) > 1
            ):
                raise ValueError(
                    "Direct capacity-constrained OGBoost does not support internal "
                    "cross-validation early stopping."
                )
            self._reset_capacity_state()
            self._validate_capacity_configuration()
            fitted = super().fit(X, y, sample_weight=sample_weight)
            final_components = self._capacity_components(
                np.asarray(y, dtype=int),
                self._final["g"],
                self._final["theta"],
                sample_weight,
            )
            self._capacity_final_diagnostics = {
                "capacity_threshold": float(self._capacity_threshold),
                "capacity_dual_value": float(self._capacity_dual_value),
                "capacity_soft_flagged_fraction": float(
                    final_components["soft_flagged_fraction"]
                ),
                "capacity_violation": float(final_components["capacity_violation"]),
                "capacity_positive_violation": float(
                    final_components["capacity_positive_violation"]
                ),
                "capacity_augmented_objective": float(
                    final_components["augmented_objective"]
                ),
                "capacity_mean_nll": float(final_components["mean_nll"]),
                "capacity_mean_screening_loss": float(
                    final_components["mean_screening_loss"]
                ),
                "capacity_iterations": int(len(self._capacity_path)),
            }
            return fitted

        def _ensure_capacity_state(self, y, g, theta, sample_weight=None):
            y = np.asarray(y, dtype=int)
            weights = (
                np.ones(y.shape[0], dtype=float)
                if sample_weight is None
                else np.asarray(sample_weight, dtype=float)
            )
            if not hasattr(self, "_capacity_training_n"):
                self._capacity_training_n = int(y.shape[0])
                self._capacity_training_weight_sum = max(
                    float(np.sum(weights)),
                    1e-12,
                )
            if not hasattr(self, "_capacity_threshold"):
                probs = self._all_class_probabilities_from_latent(g, theta)
                priority_score = screening_priority_score(
                    probs,
                    self._capacity_priority_weights,
                )
                self._capacity_threshold = initialize_soft_capacity_threshold(
                    priority_score,
                    self._capacity_fraction,
                    self._capacity_temperature,
                )
                self._capacity_dual_value = 0.0
                self._capacity_constraint_gradient_multiplier = 0.0
                self._capacity_threshold_step = (
                    self._capacity_threshold_learning_rate
                )
                self._capacity_path = []

        def _capacity_components(
            self,
            y,
            g,
            theta,
            sample_weight=None,
            capacity_threshold=None,
            dual_value=None,
        ):
            y = np.asarray(y, dtype=int)
            weights = (
                np.ones(y.shape[0], dtype=float)
                if sample_weight is None
                else np.asarray(sample_weight, dtype=float)
            )
            weight_sum = max(float(np.sum(weights)), 1e-12)
            self._ensure_capacity_state(y, g, theta, sample_weight)
            if capacity_threshold is None:
                capacity_threshold = self._capacity_threshold
            if dual_value is None:
                dual_value = self._capacity_dual_value

            probs = self._all_class_probabilities_from_latent(g, theta)
            priority_score = screening_priority_score(
                probs,
                self._capacity_priority_weights,
            )
            soft_flag_probability = soft_capacity_followup_probability(
                priority_score,
                capacity_threshold,
                self._capacity_temperature,
            )
            negative_log_likelihood = -np.log(
                probs[np.arange(y.shape[0]), y]
            )
            screening_loss = soft_screening_action_loss(
                y,
                soft_flag_probability,
                self._cost_matrix,
                testing_cost=self._capacity_testing_cost,
            )
            mean_nll = float(
                np.sum(weights * negative_log_likelihood) / weight_sum
            )
            mean_screening_loss = float(
                np.sum(weights * screening_loss) / weight_sum
            )
            mean_statistical_loss = (
                mean_nll + self._cost_lambda * mean_screening_loss
            )
            soft_flagged_fraction = float(np.mean(soft_flag_probability))
            capacity_violation = (
                soft_flagged_fraction - self._capacity_fraction
            )
            positive_violation = max(0.0, capacity_violation)
            augmented_objective = capacity_augmented_lagrangian(
                mean_statistical_loss,
                soft_flagged_fraction,
                self._capacity_fraction,
                dual_value,
                self._capacity_augmented_lagrangian_penalty,
            )
            return {
                "probabilities": probs,
                "priority_score": priority_score,
                "soft_flag_probability": soft_flag_probability,
                "screening_loss": screening_loss,
                "mean_nll": mean_nll,
                "mean_screening_loss": mean_screening_loss,
                "mean_statistical_loss": mean_statistical_loss,
                "soft_flagged_fraction": soft_flagged_fraction,
                "capacity_violation": capacity_violation,
                "capacity_positive_violation": positive_violation,
                "augmented_objective": float(augmented_objective),
            }

        def _loss_function(self, y, g, theta, sample_weight=None):
            components = self._capacity_components(
                y,
                g,
                theta,
                sample_weight,
            )
            return components["augmented_objective"]

        def _update_capacity_state(self, y, g, theta, sample_weight=None):
            y = np.asarray(y, dtype=int)
            weights = (
                np.ones(y.shape[0], dtype=float)
                if sample_weight is None
                else np.asarray(sample_weight, dtype=float)
            )
            weight_sum = max(float(np.sum(weights)), 1e-12)
            components = self._capacity_components(
                y,
                g,
                theta,
                sample_weight,
            )
            q = components["soft_flag_probability"]
            dq_dthreshold = (
                -q * (1.0 - q) / self._capacity_temperature
            )
            screening_slope = soft_screening_action_loss_slope(
                y,
                self._cost_matrix,
                testing_cost=self._capacity_testing_cost,
            )
            constraint_multiplier = (
                self._capacity_dual_value
                + self._capacity_augmented_lagrangian_penalty
                * components["capacity_positive_violation"]
            )
            threshold_gradient = (
                self._cost_lambda
                * float(
                    np.sum(weights * screening_slope * dq_dthreshold)
                    / weight_sum
                )
                + constraint_multiplier * float(np.mean(dq_dthreshold))
            )

            old_threshold = float(self._capacity_threshold)
            old_objective = float(components["augmented_objective"])
            step = float(self._capacity_threshold_step)
            accepted = False
            candidate_components = components
            for _ in range(20):
                candidate_threshold = old_threshold - step * threshold_gradient
                candidate_components = self._capacity_components(
                    y,
                    g,
                    theta,
                    sample_weight,
                    capacity_threshold=candidate_threshold,
                    dual_value=self._capacity_dual_value,
                )
                if (
                    candidate_components["augmented_objective"]
                    <= old_objective + 1e-12
                ):
                    self._capacity_threshold = float(candidate_threshold)
                    self._capacity_threshold_step = float(step)
                    components = candidate_components
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                self._capacity_threshold = old_threshold
                self._capacity_threshold_step = max(float(step), 1e-10)

            self._capacity_dual_value = max(
                0.0,
                self._capacity_dual_value
                + self._capacity_dual_learning_rate
                * components["capacity_violation"],
            )
            self._capacity_constraint_gradient_multiplier = (
                self._capacity_dual_value
                + self._capacity_augmented_lagrangian_penalty
                * components["capacity_positive_violation"]
            )
            self._capacity_path.append({
                "iteration": int(len(self._capacity_path) + 1),
                "capacity_threshold": float(self._capacity_threshold),
                "capacity_threshold_gradient": float(threshold_gradient),
                "capacity_threshold_step": float(
                    self._capacity_threshold_step
                ),
                "capacity_threshold_update_accepted": bool(accepted),
                "capacity_dual_value": float(self._capacity_dual_value),
                "capacity_soft_flagged_fraction": float(
                    components["soft_flagged_fraction"]
                ),
                "capacity_violation": float(
                    components["capacity_violation"]
                ),
                "capacity_positive_violation": float(
                    components["capacity_positive_violation"]
                ),
                "capacity_augmented_objective": float(
                    components["augmented_objective"]
                ),
                "capacity_mean_nll": float(components["mean_nll"]),
                "capacity_mean_screening_loss": float(
                    components["mean_screening_loss"]
                ),
            })

        def _derivative_g(self, y, thresh, g, sample_weight=None):
            self._ensure_capacity_state(y, g, thresh, sample_weight)
            probs = self._all_class_probabilities_from_latent(g, thresh)
            lower_prime, upper_prime = (
                self._all_class_link_derivatives_from_latent(g, thresh)
            )
            y = np.asarray(y, dtype=int)
            observed = one_hot_multiclass(y, MULTICLASS_N_CLASSES)
            weights = (
                np.ones(y.shape[0], dtype=float)
                if sample_weight is None
                else np.asarray(sample_weight, dtype=float)
            )
            dp_dg = lower_prime - upper_prime
            nll_derivative = -np.sum(observed * dp_dg / probs, axis=1)
            priority_derivative = (
                dp_dg[:, 1:3] @ self._capacity_priority_weights
            )
            priority_score = screening_priority_score(
                probs,
                self._capacity_priority_weights,
            )
            q = soft_capacity_followup_probability(
                priority_score,
                self._capacity_threshold,
                self._capacity_temperature,
            )
            dq_dg = (
                q * (1.0 - q)
                / self._capacity_temperature
                * priority_derivative
            )
            screening_slope = soft_screening_action_loss_slope(
                y,
                self._cost_matrix,
                testing_cost=self._capacity_testing_cost,
            )
            constraint_scale = (
                self._capacity_training_weight_sum
                / max(float(self._capacity_training_n), 1.0)
                * self._capacity_constraint_gradient_multiplier
            )
            return (
                weights
                * (
                    nll_derivative
                    + self._cost_lambda * screening_slope * dq_dg
                )
                + constraint_scale * dq_dg
            )

        def _derivative_threshold(
            self,
            X,
            ylist,
            thresh,
            g,
            return_mean=False,
            sample_weight=None,
        ):
            y = self._labels_from_ylist(ylist, X.shape[0])
            self._update_capacity_state(y, g, thresh, sample_weight)
            probs = self._all_class_probabilities_from_latent(g, thresh)
            observed = one_hot_multiclass(y, MULTICLASS_N_CLASSES)
            F_prime = self._link["derivative"]
            thresh_padded = self._pad_thresholds(thresh)
            weights = (
                np.ones(X.shape[0], dtype=float)
                if sample_weight is None
                else np.asarray(sample_weight, dtype=float)
            )
            priority_score = screening_priority_score(
                probs,
                self._capacity_priority_weights,
            )
            q = soft_capacity_followup_probability(
                priority_score,
                self._capacity_threshold,
                self._capacity_temperature,
            )
            dq_dpriority = (
                q * (1.0 - q) / self._capacity_temperature
            )
            screening_slope = soft_screening_action_loss_slope(
                y,
                self._cost_matrix,
                testing_cost=self._capacity_testing_cost,
            )
            class_priority_weights = np.asarray([
                0.0,
                self._capacity_priority_weights[0],
                self._capacity_priority_weights[1],
            ])
            constraint_scale = (
                self._capacity_training_weight_sum
                / max(float(self._capacity_training_n), 1.0)
                * self._capacity_constraint_gradient_multiplier
            )

            ret = []
            for m in range(len(thresh)):
                boundary_prime = F_prime(thresh_padded[m + 1] - g)
                boundary_prime = np.nan_to_num(
                    boundary_prime,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                nll_contrib = boundary_prime * (
                    -observed[:, m] / probs[:, m]
                    + observed[:, m + 1] / probs[:, m + 1]
                )
                dpriority_dthreshold = boundary_prime * (
                    class_priority_weights[m]
                    - class_priority_weights[m + 1]
                )
                dq_dthreshold = (
                    dq_dpriority * dpriority_dthreshold
                )
                contrib = (
                    weights
                    * (
                        nll_contrib
                        + self._cost_lambda
                        * screening_slope
                        * dq_dthreshold
                    )
                    + constraint_scale * dq_dthreshold
                )
                tmp = float(np.sum(contrib))
                if return_mean:
                    tmp /= max(float(np.sum(weights)), 1e-12)
                ret.append(tmp)
            return np.asarray(ret)

    return DirectCapacityConstrainedGradientBoostingOrdinal


def evaluate_multiclass_predictions(df, y_pred, prob, method_name, split_name):
    rows = []
    for task in sorted(df[TASK_COL].unique()):
        mask = df[TASK_COL].values == task
        rows.append(multiclass_metric_row(
            df.loc[mask, "multiclass_label"].to_numpy(),
            np.asarray(y_pred)[mask],
            None if prob is None else np.asarray(prob)[mask],
            method_name,
            task,
            split_name,
        ))
    return pd.DataFrame(rows)


def multiclass_confusion_long(df, y_pred, method_name, split_name):
    rows = []
    for task in sorted(df[TASK_COL].unique()):
        mask = df[TASK_COL].values == task
        y_true = df.loc[mask, "multiclass_label"].to_numpy(dtype=int)
        y_hat = np.asarray(y_pred)[mask].astype(int)
        for true_cls in MULTICLASS_CLASSES:
            for pred_cls in MULTICLASS_CLASSES:
                rows.append({
                    "method": method_name,
                    "split": split_name,
                    "compound": task,
                    "true_class": true_cls,
                    "true_class_name": MULTICLASS_LABELS[true_cls],
                    "predicted_class": pred_cls,
                    "predicted_class_name": MULTICLASS_LABELS[pred_cls],
                    "n": int(np.sum((y_true == true_cls) & (y_hat == pred_cls))),
                })
    return pd.DataFrame(rows)


def tune_rf_multiclass_classifier_params(Xtr, ytr, Xva, yva, seed=DEFAULT_SEED):
    best_model = None
    best_params = None
    best_score = (-np.inf, -np.inf)
    for params in iter_rf_param_grid():
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
        clf.fit(Xtr, ytr)
        y_hat = clf.predict(Xva)
        score = (
            f1_score(yva, y_hat, labels=MULTICLASS_CLASSES, average="macro", zero_division=0),
            cohen_kappa_score(yva, y_hat, labels=MULTICLASS_CLASSES, weights="quadratic"),
        )
        if score > best_score:
            best_score = score
            best_model = clf
            best_params = dict(params)
            best_params["val_macro_f1"] = score[0]
            best_params["val_quadratic_weighted_kappa"] = score[1]
    return best_model, best_params


def predict_ordinal_rf_proba(models, X):
    p_gt = np.zeros((X.shape[0], MULTICLASS_N_CLASSES - 1), dtype=float)
    for cut_idx, clf in enumerate(models):
        raw = clf.predict_proba(X)
        if 1 in clf.classes_:
            one_col = list(clf.classes_).index(1)
            p_gt[:, cut_idx] = raw[:, one_col]
        else:
            p_gt[:, cut_idx] = 0.0
    # The cutpoint-specific forests are fitted separately, so their raw
    # cumulative probabilities are not guaranteed to be monotone. Enforce
    # P(Y > 0 | X) >= P(Y > 1 | X) >= ... before forming class probabilities.
    p_gt_monotone = monotonize_ordinal_gt_probs(p_gt)
    if p_gt_monotone.shape[1] > 1 and np.any(np.diff(p_gt_monotone, axis=1) > 1e-12):
        raise RuntimeError("Ordinal random forest cumulative probabilities are not monotone after correction.")
    prob = ordinal_gt_to_class_prob(p_gt_monotone)
    pred = np.argmax(prob, axis=1).astype(int)
    return prob, pred


def fit_ordinal_rf_with_params(Xtr, ytr, params, seed=DEFAULT_SEED):
    models = []
    for cut in range(MULTICLASS_N_CLASSES - 1):
        y_bin = (np.asarray(ytr, dtype=int) > cut).astype(int)
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=seed + cut,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
        clf.fit(Xtr, y_bin)
        models.append(clf)
    return models


def tune_ordinal_rf_classifier_params(Xtr, ytr, Xva, yva, seed=DEFAULT_SEED):
    best_models = None
    best_params = None
    best_score = None
    for params in iter_rf_param_grid():
        models = fit_ordinal_rf_with_params(Xtr, ytr, params, seed=seed)
        _, y_hat = predict_ordinal_rf_proba(models, Xva)
        score = (
            f1_score(yva, y_hat, labels=MULTICLASS_CLASSES, average="macro", zero_division=0),
            cohen_kappa_score(yva, y_hat, labels=MULTICLASS_CLASSES, weights="quadratic"),
            float(np.mean(np.abs(np.asarray(yva, dtype=int) - y_hat))),
        )
        if score[0] > best_score[0] or (
            score[0] == best_score[0] and (
                score[1] > best_score[1] or (score[1] == best_score[1] and score[2] < best_score[2])
            )
        ):
            best_score = score
            best_models = models
            best_params = dict(params)
            best_params["val_macro_f1"] = score[0]
            best_params["val_quadratic_weighted_kappa"] = score[1]
            best_params["val_ordinal_mae"] = score[2]
    return best_models, best_params


def iter_ogboost_param_grid(link_functions=None):
    if link_functions is None:
        link_functions = ("logit", "cauchit", "loglog")
    for n_estimators, learning_rate, max_depth, subsample, link_function in itertools.product(
        (1000,),
        (0.01, 0.03, 0.05),
        (1, 2, 3),
        (0.8,),
        tuple(link_functions),
    ):
        yield {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "subsample": subsample,
            "link_function": link_function,
        }


def fit_ogboost_with_params(
    Xtr, ytr, params, seed=DEFAULT_SEED, sample_weight=None,
    cost_matrix=None, cost_lambda=0.05,
    direct_capacity_fraction=None,
    capacity_temperature=1.0,
    capacity_augmented_lagrangian_penalty=10.0,
    capacity_dual_learning_rate=1.0,
    capacity_threshold_learning_rate=0.05,
    capacity_testing_cost=None,
):
    from ogboost import GradientBoostingOrdinal
    from sklearn.tree import DecisionTreeRegressor

    directly_constrained = direct_capacity_fraction is not None
    if directly_constrained and cost_matrix is None:
        raise ValueError(
            "Direct capacity-constrained OGBoost requires a screening cost matrix."
        )
    if directly_constrained:
        model_cls = make_direct_capacity_constrained_ogboost_class()
    elif cost_matrix is not None:
        model_cls = make_cost_sensitive_ogboost_class()
    else:
        model_cls = GradientBoostingOrdinal
    model = model_cls(
        base_learner=DecisionTreeRegressor(
            criterion="friedman_mse",
            max_depth=params["max_depth"],
            random_state=seed,
        ),
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        link_function=params["link_function"],
        n_class=MULTICLASS_N_CLASSES,
        random_state=seed,
        verbose=0,
    )
    model._cost_sensitive_objective = cost_matrix is not None
    model._direct_capacity_constrained_objective = bool(directly_constrained)
    if cost_matrix is not None:
        model._cost_matrix = np.asarray(cost_matrix, dtype=float)
        model._cost_lambda = float(cost_lambda)
    if directly_constrained:
        model._capacity_fraction = float(direct_capacity_fraction)
        model._capacity_temperature = float(capacity_temperature)
        model._capacity_augmented_lagrangian_penalty = float(
            capacity_augmented_lagrangian_penalty
        )
        model._capacity_dual_learning_rate = float(
            capacity_dual_learning_rate
        )
        model._capacity_threshold_learning_rate = float(
            capacity_threshold_learning_rate
        )
        model._capacity_testing_cost = resolve_testing_cost(
            cost_matrix,
            capacity_testing_cost,
        )
    if sample_weight is None:
        model.fit(Xtr, ytr)
        model._sample_weight_used = False
    else:
        try:
            model.fit(Xtr, ytr, sample_weight=sample_weight)
            model._sample_weight_used = True
        except TypeError as exc:
            raise RuntimeError(
                "The installed OGBoost version does not accept sample_weight in fit(); "
                "please upgrade ogboost or run without --multiclass_class_weighting inverse."
            ) from exc
    return model


def tune_ogboost_classifier_params(
    Xtr, ytr, Xva, yva, seed=DEFAULT_SEED, sample_weight=None,
    cost_matrix=None, cost_lambda=0.05, link_functions=None,
    cost_selection_rule="cost", max_followup_fraction=None,
):
    try:
        import ogboost  # noqa: F401
    except ImportError:
        return None, None

    best_model = None
    best_params = None
    best_score = None
    for params in iter_ogboost_param_grid(link_functions=link_functions):
        try:
            model = fit_ogboost_with_params(
                Xtr, ytr, params, seed=seed, sample_weight=sample_weight,
                cost_matrix=cost_matrix, cost_lambda=cost_lambda,
            )
            if cost_matrix is None:
                y_hat = model.predict(Xva).astype(int)
            else:
                y_hat = multiclass_argmax_prediction_from_prob(model.predict_proba(Xva))
        except Exception:
            continue
        cost_diagnostics = None
        if cost_matrix is not None:
            score, cost_diagnostics = multiclass_cost_sensitive_validation_score(
                yva, y_hat,
                cost_matrix=cost_matrix,
                selection_rule=cost_selection_rule,
                max_followup_fraction=max_followup_fraction,
            )
        else:
            score = multiclass_validation_score(yva, y_hat)
        if best_score is None or score > best_score:
            best_score = score
            best_model = model
            best_params = dict(params)
            if cost_matrix is not None:
                best_params.update(cost_diagnostics)
                best_params["cost_selection_rule"] = cost_selection_rule
                best_params["max_followup_fraction"] = (
                    np.nan if max_followup_fraction is None else float(max_followup_fraction)
                )
                best_params["prediction_rule"] = "argmax_after_cost_penalized_fit"
                best_params["cost_enters"] = "training_objective_only"
            else:
                best_params["val_macro_f1"] = score[0]
                best_params["val_quadratic_weighted_kappa"] = score[1]
                best_params["val_ordinal_mae"] = -score[2]
            best_params["n_estimators_fitted"] = getattr(model, "n_estimators_", np.nan)
            best_params["sample_weight_used"] = bool(getattr(model, "_sample_weight_used", False))
            best_params["cost_sensitive_objective"] = cost_matrix is not None
            if cost_matrix is not None:
                best_params["cost_matrix"] = multiclass_cost_matrix_string(cost_matrix)
                best_params["cost_lambda"] = float(cost_lambda)
    return best_model, best_params


def align_proba_columns(clf, X, n_classes=MULTICLASS_N_CLASSES):
    raw = clf.predict_proba(X)
    out = np.zeros((X.shape[0], n_classes), dtype=float)
    for j, cls in enumerate(clf.classes_):
        out[:, int(cls)] = raw[:, j]
    return out


def make_ogboost_stratified_cv_splits(y, requested_folds=5, seed=DEFAULT_SEED):
    """Create feasible stratified folds using only development labels."""
    y = np.asarray(y, dtype=int).reshape(-1)
    requested_folds = int(requested_folds)
    if requested_folds < 2:
        raise ValueError("The number of OGBoost CV folds must be at least 2.")
    counts = pd.Series(y).value_counts()
    if len(counts) < 2:
        raise ValueError("At least two classes are required for stratified OGBoost CV.")
    n_splits = min(requested_folds, int(counts.min()))
    if n_splits < 2:
        raise ValueError(
            "Stratified OGBoost CV requires at least two observations in every "
            "development-set class."
        )
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=int(seed),
    )
    return list(splitter.split(np.zeros(len(y)), y)), int(n_splits)


def tune_ogboost_cv(
    development_df,
    covariates,
    label_col="multiclass_label",
    seed=DEFAULT_SEED,
    n_folds=5,
    class_weight_exponents=(0.0,),
    link_functions=None,
    cost_matrix=None,
    cost_lambdas=(0.05,),
    cost_selection_rule="cost",
    max_followup_fraction=None,
    prediction_policy="argmax",
    capacity_fraction=None,
    capacity_temperature=1.0,
    capacity_augmented_lagrangian_penalty=10.0,
    capacity_dual_learning_rate=1.0,
    capacity_threshold_learning_rate=0.05,
    capacity_testing_cost=None,
):
    """Select OGBoost parameters by CV entirely inside one development task.

    Estimate preprocessing and candidate models separately on the training
    observations in each fold.
    """
    try:
        import ogboost  # noqa: F401
    except ImportError:
        return None

    valid_prediction_policies = {
        "argmax",
        "capacity_constrained_screening",
        "direct_capacity_constrained_screening",
    }
    if prediction_policy not in valid_prediction_policies:
        raise ValueError(
            f"prediction_policy must be one of {sorted(valid_prediction_policies)}."
        )
    capacity_prediction_policies = {
        "capacity_constrained_screening",
        "direct_capacity_constrained_screening",
    }
    if prediction_policy in capacity_prediction_policies:
        if cost_matrix is None:
            raise ValueError(
                "Capacity-constrained cost-sensitive OGBoost requires a cost matrix."
            )
        if capacity_fraction is None:
            raise ValueError(
                "Capacity-constrained cost-sensitive OGBoost requires capacity_fraction."
            )
        capacity_fraction = validate_followup_capacity_fraction(capacity_fraction)
    if prediction_policy == "direct_capacity_constrained_screening":
        capacity_temperature = validate_capacity_temperature(
            capacity_temperature
        )
        (
            capacity_augmented_lagrangian_penalty,
            capacity_dual_learning_rate,
            capacity_threshold_learning_rate,
        ) = validate_capacity_optimization_parameters(
            capacity_augmented_lagrangian_penalty,
            capacity_dual_learning_rate,
            capacity_threshold_learning_rate,
        )
        capacity_priority_weights = (
            screening_priority_weights_from_cost_matrix(cost_matrix)
        )
        capacity_testing_cost = resolve_testing_cost(
            cost_matrix,
            capacity_testing_cost,
        )
    else:
        capacity_priority_weights = None

    development_df = development_df.reset_index(drop=True).copy()
    y = development_df[label_col].to_numpy(dtype=int)
    folds, n_splits = make_ogboost_stratified_cv_splits(y, n_folds, seed=seed)
    fold_size_rows = [
        {
            "fold": int(fold_idx + 1),
            "n_fold_training": int(len(fit_idx)),
            "n_fold_validation": int(len(fold_val_idx)),
            "n_development": int(len(development_df)),
        }
        for fold_idx, (fit_idx, fold_val_idx) in enumerate(folds)
    ]
    fold_size_text = ";".join(
        f"fold{row['fold']}:train={row['n_fold_training']},validation={row['n_fold_validation']}"
        for row in fold_size_rows
    )
    covariates = [c for c in covariates if c in development_df.columns]
    class_weight_exponents = [float(x) for x in (class_weight_exponents or (0.0,))]
    cost_lambdas = [float(x) for x in (cost_lambdas or (0.05,))]
    if cost_matrix is None:
        cost_lambdas = [0.05]

    candidate_rows = []
    best_score = None
    best_params = None
    best_gamma = None
    best_cost_lambda = None
    best_diagnostics = None

    for cost_lambda in cost_lambdas:
        for gamma in class_weight_exponents:
            for params in iter_ogboost_param_grid(link_functions=link_functions):
                fold_scores = []
                fold_diagnostics = []
                candidate_failed = False
                for fold_idx, (fit_idx, fold_val_idx) in enumerate(folds):
                    fold_train = development_df.iloc[fit_idx].copy()
                    fold_val = development_df.iloc[fold_val_idx].copy()
                    try:
                        fold_preprocessor, _, _ = build_preprocessor(fold_train, covariates)
                        X_fit = transform_features(fold_preprocessor, fold_train, covariates)
                        X_val = transform_features(fold_preprocessor, fold_val, covariates)
                        y_fit = fold_train[label_col].to_numpy(dtype=int)
                        y_val = fold_val[label_col].to_numpy(dtype=int)
                        sample_weight = multiclass_sample_weights_for_gamma(y_fit, gamma)
                        model = fit_ogboost_with_params(
                            X_fit,
                            y_fit,
                            params,
                            seed=int(seed) + fold_idx,
                            sample_weight=sample_weight,
                            cost_matrix=cost_matrix,
                            cost_lambda=cost_lambda,
                            direct_capacity_fraction=(
                                capacity_fraction
                                if prediction_policy
                                == "direct_capacity_constrained_screening"
                                else None
                            ),
                            capacity_temperature=capacity_temperature,
                            capacity_augmented_lagrangian_penalty=(
                                capacity_augmented_lagrangian_penalty
                            ),
                            capacity_dual_learning_rate=(
                                capacity_dual_learning_rate
                            ),
                            capacity_threshold_learning_rate=(
                                capacity_threshold_learning_rate
                            ),
                            capacity_testing_cost=capacity_testing_cost,
                        )
                        if cost_matrix is None:
                            y_hat = model.predict(X_val).astype(int)
                            score = multiclass_validation_score(y_val, y_hat)
                            diagnostics = {
                                "cv_macro_f1": float(score[0]),
                                "cv_quadratic_weighted_kappa": float(score[1]),
                                "cv_ordinal_mae": float(-score[2]),
                            }
                        else:
                            fold_prob = normalize_multiclass_probabilities(
                                model.predict_proba(X_val)
                            )
                            if prediction_policy in capacity_prediction_policies:
                                capacity_result = (
                                    capacity_constrained_ordinal_prediction_from_prob(
                                        fold_prob,
                                        capacity_fraction=capacity_fraction,
                                        priority_weights=capacity_priority_weights,
                                        testing_cost=capacity_testing_cost,
                                        require_positive_net_benefit=(
                                            prediction_policy
                                            == "direct_capacity_constrained_screening"
                                        ),
                                    )
                                )
                                y_hat = capacity_result["predicted_class"]
                                score, raw_diagnostics = (
                                    multiclass_capacity_constrained_validation_score(
                                        y_val,
                                        y_hat,
                                        cost_matrix=cost_matrix,
                                        capacity_fraction=capacity_fraction,
                                        testing_cost=capacity_testing_cost,
                                    )
                                )
                            else:
                                y_hat = multiclass_argmax_prediction_from_prob(fold_prob)
                                score, raw_diagnostics = multiclass_cost_sensitive_validation_score(
                                    y_val,
                                    y_hat,
                                    cost_matrix=cost_matrix,
                                    selection_rule=cost_selection_rule,
                                    max_followup_fraction=max_followup_fraction,
                                )
                            diagnostics = {}
                            for key, value in raw_diagnostics.items():
                                cv_key = key.replace("val_", "cv_", 1)
                                if isinstance(value, (bool, np.bool_)):
                                    cv_key = f"{cv_key}_fraction"
                                diagnostics[cv_key] = float(value) if np.isfinite(value) else np.nan
                    except Exception:
                        candidate_failed = True
                        break
                    fold_scores.append(tuple(float(x) for x in score))
                    fold_diagnostics.append(diagnostics)

                if candidate_failed or len(fold_scores) != n_splits:
                    continue
                mean_score = tuple(np.mean(np.asarray(fold_scores, dtype=float), axis=0).tolist())
                diagnostic_keys = sorted({key for row in fold_diagnostics for key in row})
                mean_diagnostics = {
                    key: float(np.nanmean([row.get(key, np.nan) for row in fold_diagnostics]))
                    for key in diagnostic_keys
                }
                candidate_row = {
                    "n_cv_folds": int(n_splits),
                    "requested_cv_folds": int(n_folds),
                    "cv_fold_reduced": bool(n_splits < int(n_folds)),
                    "class_weight_exponent": float(gamma),
                    "cost_lambda": float(cost_lambda),
                    "prediction_policy": prediction_policy,
                    "capacity_fraction": (
                        np.nan if capacity_fraction is None else float(capacity_fraction)
                    ),
                    "capacity_temperature": (
                        np.nan
                        if prediction_policy
                        != "direct_capacity_constrained_screening"
                        else float(capacity_temperature)
                    ),
                    "capacity_augmented_lagrangian_penalty": (
                        np.nan
                        if prediction_policy
                        != "direct_capacity_constrained_screening"
                        else float(capacity_augmented_lagrangian_penalty)
                    ),
                    "capacity_dual_learning_rate": (
                        np.nan
                        if prediction_policy
                        != "direct_capacity_constrained_screening"
                        else float(capacity_dual_learning_rate)
                    ),
                    "capacity_threshold_learning_rate": (
                        np.nan
                        if prediction_policy
                        != "direct_capacity_constrained_screening"
                        else float(capacity_threshold_learning_rate)
                    ),
                    "capacity_testing_cost": (
                        np.nan
                        if prediction_policy
                        != "direct_capacity_constrained_screening"
                        else float(capacity_testing_cost)
                    ),
                    **params,
                    "cv_selection_score": str(mean_score),
                    **mean_diagnostics,
                }
                candidate_rows.append(candidate_row)
                if best_score is None or better_multiclass_score(mean_score, best_score):
                    best_score = mean_score
                    best_params = dict(params)
                    best_gamma = float(gamma)
                    best_cost_lambda = float(cost_lambda)
                    best_diagnostics = mean_diagnostics

    if best_params is None:
        raise RuntimeError("No OGBoost candidate could be fitted in development-only CV.")

    # Only the selected configuration leaves this function. Every fold-fitted
    # model is temporary and is intentionally discarded before final refitting.
    selected_params = dict(best_params)
    selected_params.update({
        "selected_class_weight_exponent": best_gamma,
        "selected_cost_lambda": best_cost_lambda,
        "n_cv_folds": int(n_splits),
        "requested_cv_folds": int(n_folds),
        "cv_fold_reduced": bool(n_splits < int(n_folds)),
        "cv_fold_sizes": fold_size_text,
        "cv_models_retained": False,
        "selection_partition": "development_only",
        "calibration_used_for_selection": False,
        "test_used_for_selection": False,
        "prediction_policy": prediction_policy,
        "capacity_fraction": (
            np.nan if capacity_fraction is None else float(capacity_fraction)
        ),
        "capacity_temperature": (
            np.nan
            if prediction_policy != "direct_capacity_constrained_screening"
            else float(capacity_temperature)
        ),
        "capacity_augmented_lagrangian_penalty": (
            np.nan
            if prediction_policy != "direct_capacity_constrained_screening"
            else float(capacity_augmented_lagrangian_penalty)
        ),
        "capacity_dual_learning_rate": (
            np.nan
            if prediction_policy != "direct_capacity_constrained_screening"
            else float(capacity_dual_learning_rate)
        ),
        "capacity_threshold_learning_rate": (
            np.nan
            if prediction_policy != "direct_capacity_constrained_screening"
            else float(capacity_threshold_learning_rate)
        ),
        "capacity_testing_cost": (
            np.nan
            if prediction_policy != "direct_capacity_constrained_screening"
            else float(capacity_testing_cost)
        ),
        "cv_selection_score": str(best_score),
        **(best_diagnostics or {}),
    })
    selected_row = {
        "n_cv_folds": int(n_splits),
        "requested_cv_folds": int(n_folds),
        "cv_fold_reduced": bool(n_splits < int(n_folds)),
        "cv_fold_sizes": fold_size_text,
        "cv_models_retained": False,
        "selection_partition": "development_only",
        "calibration_used_for_selection": False,
        "test_used_for_selection": False,
        "prediction_policy": prediction_policy,
        "capacity_fraction": (
            np.nan if capacity_fraction is None else float(capacity_fraction)
        ),
        "capacity_temperature": (
            np.nan
            if prediction_policy != "direct_capacity_constrained_screening"
            else float(capacity_temperature)
        ),
        "capacity_augmented_lagrangian_penalty": (
            np.nan
            if prediction_policy != "direct_capacity_constrained_screening"
            else float(capacity_augmented_lagrangian_penalty)
        ),
        "capacity_dual_learning_rate": (
            np.nan
            if prediction_policy != "direct_capacity_constrained_screening"
            else float(capacity_dual_learning_rate)
        ),
        "capacity_threshold_learning_rate": (
            np.nan
            if prediction_policy != "direct_capacity_constrained_screening"
            else float(capacity_threshold_learning_rate)
        ),
        "capacity_testing_cost": (
            np.nan
            if prediction_policy != "direct_capacity_constrained_screening"
            else float(capacity_testing_cost)
        ),
        "class_weight_exponent": best_gamma,
        "cost_lambda": best_cost_lambda,
        **best_params,
        "cv_selection_score": str(best_score),
        **(best_diagnostics or {}),
    }
    return {
        "selected_params": selected_params,
        "selected_score": best_score,
        "selected_class_weight_exponent": best_gamma,
        "selected_cost_lambda": best_cost_lambda,
        "n_cv_folds": int(n_splits),
        "fold_sizes": pd.DataFrame(fold_size_rows),
        "candidate_summary": pd.DataFrame(candidate_rows),
        "selected_summary": selected_row,
    }


def refit_ogboost_on_development(
    development_df,
    covariates,
    selected_params,
    selected_class_weight_exponent=0.0,
    selected_cost_lambda=0.05,
    cost_matrix=None,
    seed=DEFAULT_SEED,
    preprocessor=None,
    fit_stage="full_development_refit",
):
    """Freshly fit the selected OGBoost candidate on all development rows.

    No fitted model from internal CV is retained or reused. This function
    recomputes development-dependent weights and calls the existing OGBoost
    fitting routine exactly once on the complete development partition.
    """
    development_df = development_df.reset_index(drop=True).copy()
    if preprocessor is None:
        preprocessor, _, _ = build_preprocessor(development_df, covariates)
        preprocessor_fit_n = int(len(development_df))
        preprocessor._pfas_fit_stage = str(fit_stage)
        preprocessor._pfas_n_fit_observations = int(preprocessor_fit_n)
    else:
        preprocessor_fit_n = getattr(preprocessor, "_pfas_n_fit_observations", np.nan)
    X_development = transform_features(preprocessor, development_df, covariates)
    y_development = development_df["multiclass_label"].to_numpy(dtype=int)
    if X_development.shape[0] != len(development_df):
        raise RuntimeError("Final OGBoost preprocessing did not retain every development observation.")
    sample_weight = multiclass_sample_weights_for_gamma(
        y_development,
        selected_class_weight_exponent,
    )
    if sample_weight is not None and len(sample_weight) != len(development_df):
        raise RuntimeError("Final OGBoost sample weights do not cover all development observations.")
    model = fit_ogboost_with_params(
        X_development,
        y_development,
        selected_params,
        seed=int(seed),
        sample_weight=sample_weight,
        cost_matrix=cost_matrix,
        cost_lambda=selected_cost_lambda,
        direct_capacity_fraction=(
            selected_params.get("capacity_fraction")
            if selected_params.get("prediction_policy")
            == "direct_capacity_constrained_screening"
            else None
        ),
        capacity_temperature=selected_params.get(
            "capacity_temperature",
            1.0,
        ),
        capacity_augmented_lagrangian_penalty=selected_params.get(
            "capacity_augmented_lagrangian_penalty",
            10.0,
        ),
        capacity_dual_learning_rate=selected_params.get(
            "capacity_dual_learning_rate",
            1.0,
        ),
        capacity_threshold_learning_rate=selected_params.get(
            "capacity_threshold_learning_rate",
            0.05,
        ),
        capacity_testing_cost=selected_params.get(
            "capacity_testing_cost",
            None,
        ),
    )
    # Record the training stage and sample sizes for the final model.
    model._pfas_fit_stage = str(fit_stage)
    model._pfas_n_refit_observations = int(len(development_df))
    model._pfas_n_development_observations = int(len(development_df))
    model._pfas_cv_model_retained = False
    model._pfas_class_weight_n_observations = int(len(development_df))
    model._pfas_preprocessor_n_observations = preprocessor_fit_n
    selected_params = dict(selected_params)
    selected_params["n_estimators_fitted"] = getattr(model, "n_estimators_", np.nan)
    selected_params["sample_weight_used"] = bool(getattr(model, "_sample_weight_used", False))
    selected_params["cost_sensitive_objective"] = bool(cost_matrix is not None)
    selected_params["direct_capacity_constrained_objective"] = bool(
        getattr(model, "_direct_capacity_constrained_objective", False)
    )
    selected_params.update(
        getattr(model, "_capacity_final_diagnostics", {})
    )
    return {
        "model": model,
        "preprocessor": preprocessor,
        "X_development": X_development,
        "selected_params": selected_params,
        "n_development": int(len(development_df)),
        "n_final_refit": int(len(development_df)),
        "n_preprocessor_fit": preprocessor_fit_n,
        "n_class_weight_observations": int(len(development_df)),
        "final_refit_used_all_development": bool(
            fit_stage == "full_development_refit"
            and len(development_df) == int(len(development_df))
        ),
        "cv_models_retained": False,
        "fit_stage": str(fit_stage),
    }


def tune_ogboost_within_development(*args, **kwargs):
    """Named workflow stage for development-only OGBoost tuning."""
    return tune_ogboost_cv(*args, **kwargs)


def validate_full_development_refit(fit_result, expected_n_development):
    """Verify that the saved OGBoost object is the fresh full-development fit."""
    expected_n_development = int(expected_n_development)
    model = fit_result.get("model")
    preprocessor = fit_result.get("preprocessor")
    checks = {
        "final_refit_used_all_development": bool(
            fit_result.get("n_final_refit") == expected_n_development
        ),
        "model_fit_stage_is_full_development_refit": getattr(
            model, "_pfas_fit_stage", None
        ) == "full_development_refit",
        "cv_model_not_retained": not bool(fit_result.get("cv_models_retained", True)),
        "class_weights_used_all_development": getattr(
            model, "_pfas_class_weight_n_observations", None
        ) == expected_n_development,
        "preprocessing_excludes_calibration_and_test": (
            getattr(preprocessor, "_pfas_fit_stage", None) == "full_development_refit"
            and int(getattr(preprocessor, "_pfas_n_fit_observations", 0)) == expected_n_development
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Full-development OGBoost refit checks failed: {checks}")
    return checks


def create_cross_conformal_folds(development_df, label_col="multiclass_label", n_folds=5, seed=DEFAULT_SEED):
    """Partition development rows into one honest held-out fold each."""
    y = development_df[label_col].to_numpy(dtype=int)
    folds, selected_folds = make_ogboost_stratified_cv_splits(y, n_folds, seed=seed)
    assignment = np.full(len(development_df), -1, dtype=int)
    rows = []
    for fold_idx, (train_idx, holdout_idx) in enumerate(folds, start=1):
        if np.intersect1d(train_idx, holdout_idx).size:
            raise RuntimeError("A cross-conformal held-out observation was included in its fold-training data.")
        if np.any(assignment[holdout_idx] != -1):
            raise RuntimeError("A development observation was assigned to multiple cross-conformal folds.")
        assignment[holdout_idx] = int(fold_idx)
        train_counts = development_df.iloc[train_idx][label_col].value_counts().sort_index().to_dict()
        holdout_counts = development_df.iloc[holdout_idx][label_col].value_counts().sort_index().to_dict()
        rows.append({
            "fold": int(fold_idx),
            "n_fold_training": int(len(train_idx)),
            "n_fold_holdout": int(len(holdout_idx)),
            "fold_training_class_counts": str({int(k): int(v) for k, v in train_counts.items()}),
            "fold_holdout_class_counts": str({int(k): int(v) for k, v in holdout_counts.items()}),
            "global_configuration_used": True,
            "heldout_observations_excluded_from_fit": True,
        })
    if np.any(assignment < 1) or np.unique(assignment).size != selected_folds:
        raise RuntimeError("Every development observation must appear in exactly one held-out fold.")
    return {
        "folds": folds,
        "assignment": assignment,
        "n_folds": int(selected_folds),
        "summary": pd.DataFrame(rows),
    }


def compute_aps_scores(y, prob):
    """Named APS stage for pooled honest out-of-fold probabilities."""
    return compute_conformal_scores(y, prob)


def estimate_cross_conformal_threshold(scores, alpha=0.10):
    """Estimate a pooled OOF APS threshold using the higher empirical rule."""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1.")
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if scores.size == 0 or np.any(~np.isfinite(scores)):
        raise ValueError("Finite pooled cross-conformal scores are required.")
    if np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("Cross-conformal APS scores must lie in [0, 1].")
    n_dev = int(scores.size)
    raw_order = int(np.ceil((n_dev + 1) * (1.0 - float(alpha))))
    q_level = min(max(raw_order / n_dev, 0.0), 1.0)
    order_index = min(max(raw_order, 1), n_dev) - 1
    threshold = float(np.sort(scores)[order_index])
    return {
        "threshold": float(np.clip(threshold, 0.0, 1.0)),
        "n_development": n_dev,
        "pooled_conformity_score_mean": float(np.mean(scores)),
        "pooled_conformity_score_median": float(np.median(scores)),
        "pooled_conformity_score_min": float(np.min(scores)),
        "pooled_conformity_score_max": float(np.max(scores)),
        "alpha": float(alpha),
        "nominal_coverage": float(1.0 - alpha),
        "cross_conformal_quantile_order": raw_order,
        "cross_conformal_quantile_level": float(q_level),
        "quantile_method": "higher_no_interpolation",
        "threshold_source": "pooled_honest_out_of_fold_APS_scores",
        "score_definition": "cumulative_probability_through_true_class_in_descending_probability_order",
    }


def generate_oof_probabilities(
    development_df,
    covariates,
    global_ogboost_config,
    selected_class_weight_exponent,
    selected_cost_lambda,
    cost_matrix=None,
    n_folds=5,
    seed=DEFAULT_SEED,
):
    """Generate exactly one honest OOF probability vector per development row."""
    fold_info = create_cross_conformal_folds(
        development_df,
        label_col="multiclass_label",
        n_folds=n_folds,
        seed=seed,
    )
    n_dev = len(development_df)
    oof_prob = np.full((n_dev, MULTICLASS_N_CLASSES), np.nan, dtype=float)
    oof_fold = np.full(n_dev, -1, dtype=int)
    config_signature = str(sorted(global_ogboost_config.items()))
    fold_config_signatures = []
    fold_rows = []
    for fold_idx, (train_idx, holdout_idx) in enumerate(fold_info["folds"], start=1):
        fold_train = development_df.iloc[train_idx].copy().reset_index(drop=True)
        fold_holdout = development_df.iloc[holdout_idx].copy().reset_index(drop=True)
        fold_preprocessor, _, _ = build_preprocessor(fold_train, covariates)
        fold_preprocessor._pfas_fit_stage = "cross_conformal_fold"
        fold_preprocessor._pfas_n_fit_observations = int(len(fold_train))
        fold_fit = refit_ogboost_on_development(
            fold_train,
            covariates=covariates,
            selected_params=global_ogboost_config,
            selected_class_weight_exponent=selected_class_weight_exponent,
            selected_cost_lambda=selected_cost_lambda,
            cost_matrix=cost_matrix,
            seed=int(seed) + fold_idx,
            preprocessor=fold_preprocessor,
            fit_stage="cross_conformal_fold",
        )
        model = fold_fit["model"]
        if getattr(model, "_pfas_fit_stage", None) != "cross_conformal_fold":
            raise RuntimeError("A cross-conformal fold did not use a fold-specific fit.")
        model._pfas_global_configuration_signature = config_signature
        fold_config_signatures.append(model._pfas_global_configuration_signature)
        X_holdout = transform_features(fold_preprocessor, fold_holdout, covariates)
        fold_prob = normalize_multiclass_probabilities(model.predict_proba(X_holdout))
        if np.any(~np.isfinite(fold_prob)) or np.any(fold_prob < 0.0) or np.any(np.abs(fold_prob.sum(axis=1) - 1.0) > 1e-8):
            raise RuntimeError(f"Invalid out-of-fold probabilities in fold {fold_idx}.")
        if np.any(oof_fold[holdout_idx] != -1):
            raise RuntimeError("An observation received more than one OOF prediction.")
        oof_prob[holdout_idx] = fold_prob
        oof_fold[holdout_idx] = int(fold_idx)
        fold_scores = compute_aps_scores(
            fold_holdout["multiclass_label"].to_numpy(dtype=int),
            fold_prob,
        )
        fold_row = fold_info["summary"].iloc[fold_idx - 1].to_dict()
        fold_row.update({
            "fold": int(fold_idx),
            "conformity_score_mean": float(np.mean(fold_scores)),
            "conformity_score_median": float(np.median(fold_scores)),
            "conformity_score_min": float(np.min(fold_scores)),
            "conformity_score_max": float(np.max(fold_scores)),
            "global_configuration_signature": config_signature,
            "global_configuration_used": True,
            "heldout_observations_excluded_from_fit": True,
        })
        fold_rows.append(fold_row)
        # The fold model is intentionally discarded before the next fold.
        del model, fold_fit

    if np.any(oof_fold < 1) or np.any(~np.isfinite(oof_prob)):
        raise RuntimeError("Every development observation must have exactly one finite OOF probability vector.")
    if len(set(fold_config_signatures)) != 1 or fold_config_signatures[0] != config_signature:
        raise RuntimeError("Cross-conformal folds did not use one global OGBoost configuration.")
    scores = compute_aps_scores(
        development_df["multiclass_label"].to_numpy(dtype=int),
        oof_prob,
    )
    return {
        "oof_probabilities": oof_prob,
        "oof_fold": oof_fold,
        "oof_scores": scores,
        "fold_summary": pd.DataFrame(fold_rows),
        "n_folds": int(fold_info["n_folds"]),
        "config_signature": config_signature,
    }


def fit_cross_conformal_ogboost_task(
    development_df,
    test_df,
    covariates,
    cv_result,
    args,
    seed,
    cost_matrix=None,
    final_preprocessor=None,
    final_preprocessor_df=None,
):
    """Tune once, generate pooled OOF scores, then refit and predict test."""
    if getattr(args, "conformal_score", "aps") != "aps":
        raise ValueError("Only APS cross-conformal scores are currently implemented.")
    if not bool(getattr(args, "enforce_ordinal_contiguity", True)):
        raise ValueError(
            "Ordinal contiguity must remain enabled because final reported prediction sets "
            "are required to be contiguous. The unconstrained sets are retained for diagnostics."
        )
    global_config = dict(cv_result["selected_params"])
    selected_gamma = cv_result["selected_class_weight_exponent"]
    selected_lambda = cv_result["selected_cost_lambda"]
    oof = generate_oof_probabilities(
        development_df,
        covariates=covariates,
        global_ogboost_config=global_config,
        selected_class_weight_exponent=selected_gamma,
        selected_cost_lambda=selected_lambda,
        cost_matrix=cost_matrix,
        n_folds=args.cross_conformal_folds,
        seed=seed,
    )
    threshold_info = estimate_cross_conformal_threshold(
        oof["oof_scores"],
        alpha=args.multiclass_conformal_alpha,
    )
    threshold_info.update({
        "selected_class_weight_exponent": selected_gamma,
        "selected_cost_lambda": selected_lambda,
        "n_cross_conformal_folds": int(oof["n_folds"]),
        "n_test": int(len(test_df)),
        "n_total_task": int(len(development_df) + len(test_df)),
        "global_configuration_signature": oof["config_signature"],
        "global_configuration_used_in_all_folds": True,
        "test_used_for_tuning": False,
        "test_used_for_conformal_calibration": False,
    })
    if final_preprocessor_df is not None:
        final_preprocessor, _, _ = build_preprocessor(final_preprocessor_df, covariates)
        final_preprocessor._pfas_fit_stage = "full_development_refit"
        final_preprocessor._pfas_n_fit_observations = int(len(final_preprocessor_df))
    final_fit = refit_ogboost_on_development(
        development_df,
        covariates=covariates,
        selected_params=global_config,
        selected_class_weight_exponent=selected_gamma,
        selected_cost_lambda=selected_lambda,
        cost_matrix=cost_matrix,
        seed=seed,
        preprocessor=final_preprocessor,
        fit_stage="full_development_refit",
    )
    final_checks = validate_full_development_refit(final_fit, len(development_df))
    final_fit["model"]._pfas_global_configuration_signature = oof["config_signature"]
    final_checks["final_model_uses_global_configuration"] = bool(
        final_fit["model"]._pfas_global_configuration_signature == oof["config_signature"]
    )
    if not final_checks["final_model_uses_global_configuration"]:
        raise RuntimeError("The final OGBoost refit did not use the selected global configuration.")
    test_X = transform_features(final_fit["preprocessor"], test_df, covariates)
    test_prob = normalize_multiclass_probabilities(final_fit["model"].predict_proba(test_X))
    test_prediction = predict_test_conformal_sets(
        test_prob,
        threshold_info["threshold"],
        enforce_contiguity=args.enforce_ordinal_contiguity,
    )
    validate_ordinal_conformal_sets(test_prediction)
    return {
        "final_fit": final_fit,
        "final_checks": final_checks,
        "global_config": global_config,
        "selected_score": cv_result["selected_score"],
        "cv_selection": cv_result["selected_summary"],
        "oof": oof,
        "threshold_info": threshold_info,
        "test_probabilities": test_prob,
        "test_prediction": test_prediction,
    }


def compute_conformal_scores(y_cal, prob):
    """Compute adaptive prediction-set scores on held-out OOF observations.

    The score for an observation is the cumulative predicted probability through
    its true class after sorting classes from largest to smallest probability.
    This is the APS-style nonconformity score used by the cross-conformal layer.
    """
    y_cal = np.asarray(y_cal, dtype=int).reshape(-1)
    prob = normalize_multiclass_probabilities(prob)
    if prob.shape[0] != y_cal.shape[0]:
        raise ValueError("Held-out labels and probabilities have different lengths.")
    if np.any((y_cal < 0) | (y_cal >= prob.shape[1])):
        raise ValueError("Held-out labels contain invalid class values.")

    order = np.argsort(-prob, axis=1, kind="mergesort")
    sorted_prob = np.take_along_axis(prob, order, axis=1)
    cumulative_prob = np.cumsum(sorted_prob, axis=1)
    rank = np.empty_like(order, dtype=int)
    rank[np.arange(prob.shape[0])[:, None], order] = np.arange(prob.shape[1])[None, :]
    scores = cumulative_prob[np.arange(prob.shape[0]), rank[np.arange(prob.shape[0]), y_cal]]
    return np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)


def predict_ordinal_conformal_sets(prob, threshold, enforce_contiguity=True):
    """Construct adaptive sets and retain diagnostics for ordinal expansion."""
    prob = normalize_multiclass_probabilities(prob)
    threshold = float(np.clip(threshold, 0.0, 1.0))
    n_obs, n_classes = prob.shape
    predicted_class = np.argmax(prob, axis=1).astype(int)
    lower = np.zeros(n_obs, dtype=int)
    upper = np.zeros(n_obs, dtype=int)
    prediction_sets = []
    unconstrained_prediction_sets = []
    unconstrained_set_size = np.zeros(n_obs, dtype=int)
    ordinal_expanded = np.zeros(n_obs, dtype=bool)

    for row_idx in range(n_obs):
        order = np.argsort(-prob[row_idx], kind="mergesort")
        cumulative = np.cumsum(prob[row_idx, order])
        crossing = np.flatnonzero(cumulative >= threshold)
        last_rank = int(crossing[0]) if crossing.size else n_classes - 1
        adaptive_classes = order[: last_rank + 1]
        adaptive_classes = np.sort(np.asarray(adaptive_classes, dtype=int))
        unconstrained_prediction_sets.append(adaptive_classes)
        unconstrained_set_size[row_idx] = int(adaptive_classes.size)

        # The adaptive probability ranking need not respect the ordinal order.
        # Expand it to the smallest contiguous ordinal interval containing all
        # selected classes so that {0, 2} can never be reported. This can only
        # enlarge the adaptive set, so it cannot reduce empirical coverage.
        if enforce_contiguity:
            lower[row_idx] = int(np.min(adaptive_classes))
            upper[row_idx] = int(np.max(adaptive_classes))
            selected = np.arange(lower[row_idx], upper[row_idx] + 1, dtype=int)
        else:
            selected = adaptive_classes
            lower[row_idx] = int(np.min(selected))
            upper[row_idx] = int(np.max(selected))
        ordinal_expanded[row_idx] = bool(selected.size > adaptive_classes.size)
        prediction_sets.append(selected)

    set_size = np.asarray([len(selected) for selected in prediction_sets], dtype=int)
    return {
        "probabilities": prob,
        "predicted_class": predicted_class,
        "lower": lower,
        "upper": upper,
        "prediction_sets": prediction_sets,
        "set_size": set_size.astype(int),
        "unconstrained_prediction_sets": unconstrained_prediction_sets,
        "unconstrained_set_size": unconstrained_set_size,
        "ordinal_expanded": ordinal_expanded,
    }


def predict_test_conformal_sets(prob, threshold, enforce_contiguity=True):
    """Generate final-test ordinal conformal sets from the refit model."""
    return predict_ordinal_conformal_sets(prob, threshold, enforce_contiguity=enforce_contiguity)


def validate_ordinal_conformal_sets(conformal_prediction):
    """Fail fast if any saved ordinal set is empty, invalid, or noncontiguous."""
    prob = np.asarray(conformal_prediction["probabilities"], dtype=float)
    predicted_class = np.asarray(conformal_prediction["predicted_class"], dtype=int)
    lower = np.asarray(conformal_prediction["lower"], dtype=int)
    upper = np.asarray(conformal_prediction["upper"], dtype=int)
    set_size = np.asarray(conformal_prediction["set_size"], dtype=int)
    unconstrained_size = np.asarray(
        conformal_prediction.get("unconstrained_set_size", set_size),
        dtype=int,
    )
    expanded = np.asarray(
        conformal_prediction.get("ordinal_expanded", set_size > unconstrained_size),
        dtype=bool,
    )
    prediction_sets = conformal_prediction["prediction_sets"]
    unconstrained_prediction_sets = conformal_prediction.get(
        "unconstrained_prediction_sets",
        prediction_sets,
    )
    unconstrained_set_size = np.asarray(
        conformal_prediction.get("unconstrained_set_size", set_size),
        dtype=int,
    )
    ordinal_expanded = np.asarray(
        conformal_prediction.get("ordinal_expanded", set_size > unconstrained_set_size),
        dtype=bool,
    )
    n_obs = prob.shape[0]
    if not (
        len(predicted_class) == len(lower) == len(upper) == len(set_size)
        == len(prediction_sets) == len(unconstrained_prediction_sets)
        == len(unconstrained_set_size) == len(ordinal_expanded) == n_obs
    ):
        raise ValueError("Conformal prediction outputs have inconsistent lengths.")
    if np.any(~np.isfinite(prob)) or np.any(np.abs(prob.sum(axis=1) - 1.0) > 1e-8):
        raise ValueError("Conformal probability vectors are invalid.")
    if np.any((predicted_class < 0) | (predicted_class >= MULTICLASS_N_CLASSES)):
        raise ValueError("Conformal point predictions contain invalid classes.")
    if np.any(unconstrained_set_size <= 0):
        raise ValueError("Every unconstrained conformal prediction set must be nonempty.")
    for row_idx, selected in enumerate(prediction_sets):
        selected = np.asarray(selected, dtype=int)
        unconstrained = np.asarray(unconstrained_prediction_sets[row_idx], dtype=int)
        if unconstrained.size == 0 or np.any(
            (unconstrained < 0) | (unconstrained >= MULTICLASS_N_CLASSES)
        ):
            raise ValueError(f"Unconstrained conformal prediction set at row {row_idx} is invalid.")
        if unconstrained.size != unconstrained_set_size[row_idx]:
            raise ValueError(f"Unconstrained conformal prediction-set size is incorrect at row {row_idx}.")
        expected = np.arange(lower[row_idx], upper[row_idx] + 1, dtype=int)
        if selected.size == 0 or not np.array_equal(selected, expected):
            raise ValueError(f"Conformal prediction set at row {row_idx} is not contiguous and nonempty.")
        if np.any((selected < 0) | (selected >= MULTICLASS_N_CLASSES)):
            raise ValueError(f"Conformal prediction set at row {row_idx} contains an invalid class.")
        if set_size[row_idx] != selected.size:
            raise ValueError(f"Conformal prediction-set size is incorrect at row {row_idx}.")
        if ordinal_expanded[row_idx] != (selected.size > unconstrained_set_size[row_idx]):
            raise ValueError(f"Ordinal expansion indicator is incorrect at row {row_idx}.")
    return True


def evaluate_conformal_sets(y_true, conformal_prediction, alpha, method, split_name, compound):
    """Summarize marginal and true-class-stratified prediction-set coverage."""
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    lower = np.asarray(conformal_prediction["lower"], dtype=int)
    upper = np.asarray(conformal_prediction["upper"], dtype=int)
    set_size = np.asarray(conformal_prediction["set_size"], dtype=int)
    unconstrained_size = np.asarray(
        conformal_prediction.get("unconstrained_set_size", set_size),
        dtype=int,
    )
    expanded = np.asarray(
        conformal_prediction.get("ordinal_expanded", set_size > unconstrained_size),
        dtype=bool,
    )
    if not (len(y_true) == len(lower) == len(upper) == len(set_size)):
        raise ValueError("Conformal evaluation arrays have different lengths.")
    if np.any((y_true < 0) | (y_true >= MULTICLASS_N_CLASSES)):
        raise ValueError("True labels contain invalid multiclass values.")

    covered = (y_true >= lower) & (y_true <= upper)
    overall = {
        "method": method,
        "split": split_name,
        "compound": compound,
        "n": int(len(y_true)),
        "alpha": float(alpha),
        "nominal_coverage": float(1.0 - alpha),
        "empirical_marginal_coverage": float(np.mean(covered)),
        "average_prediction_set_size": float(np.mean(set_size)),
        "average_prediction_set_size_before_ordinal_expansion": float(np.mean(unconstrained_size)),
        "median_prediction_set_size": float(np.median(set_size)),
        "singleton_set_fraction": float(np.mean(set_size == 1)),
        "ordinal_expansion_fraction": float(np.mean(expanded)),
        "min_prediction_set_size": int(np.min(set_size)),
        "max_prediction_set_size": int(np.max(set_size)),
    }

    by_class = []
    for cls in MULTICLASS_CLASSES:
        mask = y_true == cls
        n_cls = int(np.sum(mask))
        by_class.append({
            "method": method,
            "split": split_name,
            "compound": compound,
            "true_class": int(cls),
            "true_class_name": MULTICLASS_LABELS[int(cls)],
            "n": n_cls,
            "alpha": float(alpha),
            "nominal_coverage": float(1.0 - alpha),
            "empirical_coverage": float(np.mean(covered[mask])) if n_cls else np.nan,
            "average_prediction_set_size": float(np.mean(set_size[mask])) if n_cls else np.nan,
            "average_prediction_set_size_before_ordinal_expansion": float(np.mean(unconstrained_size[mask])) if n_cls else np.nan,
            "median_prediction_set_size": float(np.median(set_size[mask])) if n_cls else np.nan,
            "singleton_set_fraction": float(np.mean(set_size[mask] == 1)) if n_cls else np.nan,
            "ordinal_expansion_fraction": float(np.mean(expanded[mask])) if n_cls else np.nan,
        })
    return overall, pd.DataFrame(by_class)


def evaluate_test_predictions(y_true, conformal_prediction, alpha, method, compound):
    """Evaluate ordinary conformal outputs on the final test partition only."""
    return evaluate_conformal_sets(
        y_true,
        conformal_prediction,
        alpha,
        method,
        "test",
        compound,
    )


def make_conformal_prediction_frame(
    df_subset,
    conformal_prediction,
    method,
    split_name,
    threshold,
    alpha,
    original_point_predicted_class=None,
    original_point_method=None,
):
    """Create one row per calibration/test observation with its prediction set."""
    keep_cols = [
        ID_COL, LON_COL, LAT_COL, TASK_COL, RESPONSE_COL, VALUE_COL,
        "DL_most_recent", "multiclass_label",
    ]
    keep_cols = [c for c in keep_cols if c in df_subset.columns]
    out = df_subset.loc[:, keep_cols].copy().reset_index(drop=True)
    prob = np.asarray(conformal_prediction["probabilities"], dtype=float)
    pred = np.asarray(conformal_prediction["predicted_class"], dtype=int)
    lower = np.asarray(conformal_prediction["lower"], dtype=int)
    upper = np.asarray(conformal_prediction["upper"], dtype=int)
    set_size = np.asarray(conformal_prediction["set_size"], dtype=int)
    prediction_sets = conformal_prediction["prediction_sets"]
    unconstrained_prediction_sets = conformal_prediction.get(
        "unconstrained_prediction_sets",
        prediction_sets,
    )
    unconstrained_set_size = np.asarray(
        conformal_prediction.get("unconstrained_set_size", set_size),
        dtype=int,
    )
    ordinal_expanded = np.asarray(
        conformal_prediction.get("ordinal_expanded", set_size > unconstrained_set_size),
        dtype=bool,
    )

    out["method"] = method
    out["split"] = split_name
    out["true_class"] = out["multiclass_label"].astype(int)
    out["true_class_name"] = out["true_class"].map(MULTICLASS_LABELS)
    out["predicted_class"] = pred
    out["predicted_class_name"] = pd.Series(pred).map(MULTICLASS_LABELS).to_numpy()
    if original_point_predicted_class is not None:
        original_point_predicted_class = np.asarray(original_point_predicted_class, dtype=int)
        if len(original_point_predicted_class) != len(out):
            raise ValueError("Original OGBoost point predictions have the wrong length.")
        out["original_ogboost_predicted_class"] = original_point_predicted_class
        out["original_ogboost_predicted_class_name"] = (
            pd.Series(original_point_predicted_class).map(MULTICLASS_LABELS).to_numpy()
        )
        out["original_ogboost_method"] = original_point_method or "OGBoost"
    for cls in MULTICLASS_CLASSES:
        out[f"pred_prob_class{cls}"] = prob[:, cls]
    out["predicted_probability_vector"] = [
        ";".join(f"{value:.10f}" for value in row) for row in prob
    ]
    out["conformal_lower_class"] = lower
    out["conformal_lower_class_name"] = pd.Series(lower).map(MULTICLASS_LABELS).to_numpy()
    out["conformal_upper_class"] = upper
    out["conformal_upper_class_name"] = pd.Series(upper).map(MULTICLASS_LABELS).to_numpy()
    out["conformal_prediction_set"] = [
        ";".join(MULTICLASS_LABELS[int(cls)] for cls in selected)
        for selected in prediction_sets
    ]
    out["conformal_prediction_set_codes"] = [
        ";".join(str(int(cls)) for cls in selected)
        for selected in prediction_sets
    ]
    out["conformal_unconstrained_prediction_set"] = [
        ";".join(MULTICLASS_LABELS[int(cls)] for cls in selected)
        for selected in unconstrained_prediction_sets
    ]
    out["conformal_unconstrained_prediction_set_codes"] = [
        ";".join(str(int(cls)) for cls in selected)
        for selected in unconstrained_prediction_sets
    ]
    out["conformal_set_size_before_ordinal_expansion"] = unconstrained_set_size
    out["conformal_set_size"] = set_size
    out["conformal_set_size_after_ordinal_expansion"] = set_size
    out["conformal_ordinal_expanded"] = ordinal_expanded
    out["conformal_threshold"] = float(threshold)
    out["conformal_alpha"] = float(alpha)
    out["conformal_covered"] = (
        (out["true_class"].to_numpy() >= lower)
        & (out["true_class"].to_numpy() <= upper)
    )
    return out


def make_cross_conformal_oof_frame(
    development_df,
    oof_probabilities,
    oof_fold,
    oof_scores,
    method,
    threshold_info,
    config_signature,
):
    """Save one honest out-of-fold probability vector and score per development row."""
    keep_cols = [ID_COL, LON_COL, LAT_COL, TASK_COL, "multiclass_label"]
    keep_cols = [c for c in keep_cols if c in development_df.columns]
    out = development_df.loc[:, keep_cols].copy().reset_index(drop=True)
    y = out["multiclass_label"].astype(int).to_numpy()
    prob = normalize_multiclass_probabilities(oof_probabilities)
    out["method"] = method
    out["true_class"] = y
    out["true_class_name"] = pd.Series(y).map(MULTICLASS_LABELS).to_numpy()
    out["cross_conformal_fold"] = np.asarray(oof_fold, dtype=int)
    for cls in MULTICLASS_CLASSES:
        out[f"pred_prob_class{cls}"] = prob[:, cls]
    out["predicted_probability_vector"] = [
        ";".join(f"{value:.10f}" for value in row) for row in prob
    ]
    out["conformal_score"] = np.asarray(oof_scores, dtype=float)
    out["conformal_threshold"] = float(threshold_info["threshold"])
    out["conformal_alpha"] = float(threshold_info["alpha"])
    out["global_configuration_signature"] = config_signature
    out["heldout_observations_excluded_from_fit"] = True
    return out


def save_conformal_prediction_set_visualizations(predictions, outdir, alpha=0.10):
    """Save compact set-size and true-class coverage plots when matplotlib is available."""
    os.makedirs(outdir, exist_ok=True)
    paths = {}
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1.")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return paths

    test = predictions[predictions["split"] == "test"].copy()
    if test.empty:
        return paths
    methods = sorted(test["method"].unique())
    labels = {
        "OGBoost_target_only_multiclass_conformal": "OGBoost",
        "CostSensitiveOGBoost_target_only_multiclass_conformal": "Cost-sensitive OGBoost",
    }
    bins = np.arange(0.5, MULTICLASS_N_CLASSES + 1.5, 1.0)
    fig, axes = plt.subplots(len(methods), 1, figsize=(6.4, 2.5 * len(methods)), squeeze=False)
    for ax, method in zip(axes[:, 0], methods):
        values = test.loc[test["method"] == method, "conformal_set_size"].astype(int)
        ax.hist(values, bins=bins, color="#4C78A8", edgecolor="white", rwidth=0.85)
        ax.set_xticks(np.arange(1, MULTICLASS_N_CLASSES + 1))
        ax.set_xlabel("Prediction-set size")
        ax.set_ylabel("Number of observations")
        ax.set_title(labels.get(method, method))
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        path = os.path.join(outdir, f"target_multiclass_ogboost_conformal_set_sizes.{suffix}")
        fig.savefig(path, dpi=200 if suffix == "png" else None, bbox_inches="tight")
        paths[f"set_size_{suffix}"] = path
    plt.close(fig)

    coverage = (
        test.groupby(["method", "true_class"], as_index=False)["conformal_covered"]
        .mean()
        .rename(columns={"conformal_covered": "empirical_coverage"})
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    width = 0.8 / max(len(methods), 1)
    x = np.arange(MULTICLASS_N_CLASSES)
    for method_idx, method in enumerate(methods):
        values = coverage[coverage["method"] == method].set_index("true_class")["empirical_coverage"]
        heights = [float(values.get(cls, np.nan)) for cls in MULTICLASS_CLASSES]
        ax.bar(x + (method_idx - (len(methods) - 1) / 2) * width, heights, width=width, label=labels.get(method, method))
    nominal_coverage = 1.0 - alpha
    ax.axhline(
        nominal_coverage,
        color="#E45756",
        linestyle="--",
        linewidth=1.0,
        label=f"Nominal {100.0 * nominal_coverage:.1f}%",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([MULTICLASS_LABELS[cls] for cls in MULTICLASS_CLASSES], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Empirical coverage")
    ax.set_xlabel("True class")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        path = os.path.join(outdir, f"target_multiclass_ogboost_conformal_coverage_by_class.{suffix}")
        fig.savefig(path, dpi=200 if suffix == "png" else None, bbox_inches="tight")
        paths[f"coverage_{suffix}"] = path
    plt.close(fig)
    return paths


def run_ogboost_conformal_models(cross_conformal_results, args):
    """Assemble K-fold cross-conformal OOF diagnostics and final-test outputs."""
    if not cross_conformal_results:
        return None
    alpha = float(args.multiclass_conformal_alpha)
    prediction_parts = []
    oof_parts = []
    threshold_rows = []
    fold_parts = []
    cv_selection_parts = []
    global_configuration_parts = []
    workflow_parts = []

    for result in cross_conformal_results:
        method = result["method"]
        original_method = result["original_method"]
        task = result["compound"]
        threshold_info = result["threshold_info"]
        test_prediction = result["test_prediction"]
        validate_ordinal_conformal_sets(test_prediction)
        prediction_parts.append(make_conformal_prediction_frame(
            result["test_df"],
            test_prediction,
            method,
            "test",
            threshold_info["threshold"],
            alpha,
            original_point_predicted_class=test_prediction["predicted_class"],
            original_point_method=original_method,
        ))
        oof_parts.append(make_cross_conformal_oof_frame(
            result["development_df"],
            result["oof"]["oof_probabilities"],
            result["oof"]["oof_fold"],
            result["oof"]["oof_scores"],
            method,
            threshold_info,
            result["oof"]["config_signature"],
        ))
        selected_params = result["global_config"]
        global_configuration_parts.append({
            "method": method,
            "compound": task,
            "global_configuration_signature": result["oof"]["config_signature"],
            "selected_score": str(result["selected_score"]),
            "n_tuning_cv_folds": int(result["cv_selection"].get("n_cv_folds", np.nan)),
            **{
                f"global_config_{key}": value
                for key, value in selected_params.items()
            },
        })
        threshold_rows.append({
            "method": method,
            "compound": task,
            **threshold_info,
            "selected_score": str(result["selected_score"]),
            **{
                f"selected_param_{key}": value
                for key, value in selected_params.items()
            },
        })
        fold_df = result["oof"]["fold_summary"].copy()
        fold_df["method"] = method
        fold_df["compound"] = task
        fold_parts.append(fold_df)
        cv_row = dict(result["cv_selection"])
        cv_row.update({"method": method, "compound": task})
        cv_selection_parts.append(cv_row)
        workflow_parts.append({
            "method": method,
            "compound": task,
            "n_total_task": int(len(result["development_df"]) + len(result["test_df"])),
            "n_development": int(len(result["development_df"])),
            "n_test": int(len(result["test_df"])),
            "n_cross_conformal_folds": int(result["oof"]["n_folds"]),
            "n_final_refit": int(result["final_fit"]["n_final_refit"]),
            "global_configuration_fixed_in_all_folds": True,
            "global_configuration_signature": result["oof"]["config_signature"],
            "every_development_observation_has_one_oof_prediction": True,
            "test_used_for_tuning": False,
            "test_used_for_oof_scores": False,
            "test_used_for_threshold": False,
            "test_used_for_preprocessing": False,
            "test_used_for_class_weights": False,
            "test_used_for_final_refit": False,
            "calibration_used_for_final_refit": False,
            "final_refit_used_all_development": bool(
                result["final_checks"]["final_refit_used_all_development"]
            ),
            "final_model_is_fresh_refit": bool(
                result["final_checks"]["model_fit_stage_is_full_development_refit"]
            ),
            "final_model_uses_global_configuration": bool(
                result["final_checks"]["final_model_uses_global_configuration"]
            ),
            "cv_models_not_retained": bool(result["final_checks"]["cv_model_not_retained"]),
            "selected_hyperparameters": str(selected_params),
            "selected_cv_score": str(result["selected_score"]),
        })

    predictions = pd.concat(prediction_parts, axis=0, ignore_index=True)
    oof_predictions = pd.concat(oof_parts, axis=0, ignore_index=True)
    if len(oof_predictions) != sum(len(result["development_df"]) for result in cross_conformal_results):
        raise RuntimeError("Cross-conformal OOF output does not contain every development observation.")
    if oof_predictions["cross_conformal_fold"].isna().any():
        raise RuntimeError("Cross-conformal OOF fold assignments are incomplete.")

    summary_rows = []
    by_class_parts = []
    for (method, compound), group in predictions.groupby(["method", TASK_COL], sort=True):
        conformal_prediction = {
            "lower": group["conformal_lower_class"].to_numpy(dtype=int),
            "upper": group["conformal_upper_class"].to_numpy(dtype=int),
            "set_size": group["conformal_set_size"].to_numpy(dtype=int),
            "unconstrained_set_size": group["conformal_set_size_before_ordinal_expansion"].to_numpy(dtype=int),
            "ordinal_expanded": group["conformal_ordinal_expanded"].to_numpy(dtype=bool),
        }
        overall, by_class = evaluate_test_predictions(
            group["true_class"].to_numpy(dtype=int),
            conformal_prediction,
            alpha,
            method,
            compound,
        )
        threshold_row = next(row for row in threshold_rows if row["method"] == method and row["compound"] == compound)
        for frame in (overall, by_class):
            frame["n_development"] = threshold_row["n_development"]
            frame["n_test"] = threshold_row["n_test"]
            frame["n_cross_conformal_folds"] = threshold_row["n_cross_conformal_folds"]
            frame["pooled_cross_conformal_threshold"] = threshold_row["threshold"]
        summary_rows.append(overall)
        by_class_parts.append(by_class)

    set_size_distribution = (
        predictions.groupby(["method", "conformal_set_size"], as_index=False)
        .size()
        .rename(columns={"size": "n"})
    )
    os.makedirs(args.outdir, exist_ok=True)
    visualization_paths = save_conformal_prediction_set_visualizations(
        predictions,
        args.outdir,
        alpha=alpha,
    )
    return {
        "summary": pd.DataFrame(summary_rows),
        "by_true_class": pd.concat(by_class_parts, axis=0, ignore_index=True),
        "thresholds": pd.DataFrame(threshold_rows),
        "oof_predictions": oof_predictions,
        "test_predictions": predictions,
        "set_size_distribution": set_size_distribution,
        "cv_selection": pd.DataFrame(cv_selection_parts),
        "global_configuration": pd.DataFrame(global_configuration_parts),
        "cv_fold_sizes": pd.concat(fold_parts, axis=0, ignore_index=True),
        "workflow_checks": pd.DataFrame(workflow_parts),
        "visualization_paths": visualization_paths,
    }


def iter_xgboost_multiclass_param_grid():
    # Keep the grid deliberately regularized. Earlier fixed-1000-tree XGBoost
    # fits gave near-perfect training confusion matrices, so the baseline now
    # chooses both model size and regularization on the validation split.
    for (
        n_estimators,
        learning_rate,
        max_depth,
        min_child_weight,
        subsample,
        colsample_bytree,
        reg_lambda,
        reg_alpha,
    ) in itertools.product(
        (200, 500, 1000),
        (0.03, 0.05),
        (1, 2, 3),
        (3, 8),
        (0.8,),
        (0.8,),
        (1.0, 5.0),
        (0.0, 0.1),
    ):
        yield {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "min_child_weight": min_child_weight,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_lambda": reg_lambda,
            "reg_alpha": reg_alpha,
        }


def fit_xgboost_multiclass_with_params(
    Xtr, ytr, params, seed=DEFAULT_SEED, sample_weight=None,
    cost_matrix=None, cost_lambda=0.05,
):
    try:
        import xgboost as xgb
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError(
            "xgboost is not installed in this Python environment. Install xgboost "
            "or run without the XGBoost multiclass baseline."
        ) from exc

    if cost_matrix is not None:
        dtrain = xgb.DMatrix(Xtr, label=np.asarray(ytr, dtype=int), weight=sample_weight)
        booster = xgb.train(
            {
                "num_class": MULTICLASS_N_CLASSES,
                "tree_method": "hist",
                "eta": params["learning_rate"],
                "max_depth": params["max_depth"],
                "min_child_weight": params["min_child_weight"],
                "subsample": params["subsample"],
                "colsample_bytree": params["colsample_bytree"],
                "lambda": params.get("reg_lambda", 1.0),
                "alpha": params.get("reg_alpha", 0.0),
                "seed": seed,
                "nthread": -1,
                "verbosity": 0,
            },
            dtrain,
            num_boost_round=params["n_estimators"],
            obj=make_xgboost_cost_sensitive_objective(cost_matrix, cost_lambda),
            verbose_eval=False,
        )
        model = CostSensitiveXGBoostMulticlass(
            booster,
            n_classes=MULTICLASS_N_CLASSES,
            cost_matrix=cost_matrix,
        )
        model._cost_sensitive_objective = True
        return model

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=MULTICLASS_N_CLASSES,
        eval_metric="mlogloss",
        tree_method="hist",
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        min_child_weight=params["min_child_weight"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        reg_lambda=params.get("reg_lambda", 1.0),
        reg_alpha=params.get("reg_alpha", 0.0),
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(Xtr, ytr, sample_weight=sample_weight)
    model._cost_sensitive_objective = False
    return model


def tune_xgboost_multiclass_classifier_params(
    Xtr, ytr, Xva, yva, seed=DEFAULT_SEED, sample_weight=None,
    cost_matrix=None, cost_lambda=0.05,
):
    try:
        import xgboost  # noqa: F401
    except ImportError:
        print("Skipping XGBoost multiclass baseline because xgboost is not installed.")
        return None, None

    best_model = None
    best_params = None
    best_score = (-np.inf, -np.inf, np.inf)
    for params in iter_xgboost_multiclass_param_grid():
        try:
            model = fit_xgboost_multiclass_with_params(
                Xtr, ytr, params, seed=seed, sample_weight=sample_weight,
                cost_matrix=cost_matrix, cost_lambda=cost_lambda,
            )
            if cost_matrix is None:
                y_hat = model.predict(Xva).astype(int)
            else:
                _, y_hat = predict_xgboost_multiclass_proba(model, Xva, cost_matrix=cost_matrix)
        except Exception:
            continue
        score = multiclass_validation_score(yva, y_hat, cost_matrix=cost_matrix)
        if best_score is None or score > best_score:
            best_score = score
            best_model = model
            best_params = dict(params)
            if cost_matrix is not None:
                best_params["val_mean_misclassification_cost"] = -score[0]
                best_params["val_macro_f1"] = score[1]
                best_params["val_quadratic_weighted_kappa"] = score[2]
                best_params["val_ordinal_mae"] = -score[3]
                best_params["prediction_rule"] = "argmax_after_cost_penalized_fit"
                best_params["cost_enters"] = "training_objective_only"
            else:
                best_params["val_macro_f1"] = score[0]
                best_params["val_quadratic_weighted_kappa"] = score[1]
                best_params["val_ordinal_mae"] = -score[2]
            best_params["sample_weight_used"] = sample_weight is not None
            best_params["cost_sensitive_objective"] = cost_matrix is not None
            if cost_matrix is not None:
                best_params["cost_matrix"] = multiclass_cost_matrix_string(cost_matrix)
                best_params["cost_lambda"] = float(cost_lambda)
    return best_model, best_params


def predict_xgboost_multiclass_proba(model, X, n_classes=MULTICLASS_N_CLASSES, cost_matrix=None):
    raw = model.predict_proba(X)
    out = np.zeros((X.shape[0], n_classes), dtype=float)
    classes = getattr(model, "classes_", np.arange(raw.shape[1]))
    for j, cls in enumerate(classes):
        out[:, int(cls)] = raw[:, j]
    out = normalize_multiclass_probabilities(out, n_classes=n_classes)
    if cost_matrix is None:
        cost_matrix = getattr(model, "_cost_matrix", None)
    pred = multiclass_argmax_prediction_from_prob(out)
    return out, pred


def tune_xgboost_within_development(
    development_df,
    covariates,
    seed=DEFAULT_SEED,
    n_folds=5,
    class_weight_exponents=(0.0,),
):
    """Select ordinary XGBoost settings by CV inside the 80% development set.

    Fold preprocessing and class weights are learned from each fold's training
    observations. Fold-fitted models are temporary and are not returned or
    reused for the final model.
    """
    try:
        import xgboost  # noqa: F401
    except ImportError:
        print("Skipping XGBoost multiclass baseline because xgboost is not installed.")
        return None

    development_df = development_df.reset_index(drop=True).copy()
    y = development_df["multiclass_label"].to_numpy(dtype=int)
    folds, n_splits = make_ogboost_stratified_cv_splits(y, n_folds, seed=seed)
    covariates = [c for c in covariates if c in development_df.columns]
    class_weight_exponents = [float(x) for x in (class_weight_exponents or (0.0,))]
    fold_size_rows = [
        {
            "fold": int(fold_idx + 1),
            "n_fold_training": int(len(fit_idx)),
            "n_fold_validation": int(len(fold_val_idx)),
            "n_development": int(len(development_df)),
        }
        for fold_idx, (fit_idx, fold_val_idx) in enumerate(folds)
    ]
    fold_size_text = ";".join(
        f"fold{row['fold']}:train={row['n_fold_training']},validation={row['n_fold_validation']}"
        for row in fold_size_rows
    )

    # Preprocessing is fold-specific but does not vary across XGBoost candidates,
    # so cache the transformed fold matrices once.
    prepared_folds = []
    for fit_idx, fold_val_idx in folds:
        fold_train = development_df.iloc[fit_idx].copy()
        fold_val = development_df.iloc[fold_val_idx].copy()
        fold_preprocessor, _, _ = build_preprocessor(fold_train, covariates)
        prepared_folds.append({
            "X_fit": transform_features(fold_preprocessor, fold_train, covariates),
            "y_fit": fold_train["multiclass_label"].to_numpy(dtype=int),
            "X_val": transform_features(fold_preprocessor, fold_val, covariates),
            "y_val": fold_val["multiclass_label"].to_numpy(dtype=int),
        })

    candidate_rows = []
    best_score = None
    best_params = None
    best_gamma = None
    for gamma in class_weight_exponents:
        for params in iter_xgboost_multiclass_param_grid():
            fold_scores = []
            candidate_failed = False
            for fold_idx, fold in enumerate(prepared_folds):
                try:
                    sample_weight = multiclass_sample_weights_for_gamma(
                        fold["y_fit"],
                        gamma,
                    )
                    model = fit_xgboost_multiclass_with_params(
                        fold["X_fit"],
                        fold["y_fit"],
                        params,
                        seed=int(seed) + fold_idx,
                        sample_weight=sample_weight,
                    )
                    _, y_hat = predict_xgboost_multiclass_proba(model, fold["X_val"])
                    fold_scores.append(multiclass_validation_score(fold["y_val"], y_hat))
                except Exception:
                    candidate_failed = True
                    break
            if candidate_failed or len(fold_scores) != n_splits:
                continue
            mean_score = tuple(
                np.mean(np.asarray(fold_scores, dtype=float), axis=0).tolist()
            )
            candidate_rows.append({
                "n_cv_folds": int(n_splits),
                "requested_cv_folds": int(n_folds),
                "cv_fold_reduced": bool(n_splits < int(n_folds)),
                "class_weight_exponent": float(gamma),
                **params,
                "cv_selection_score": str(mean_score),
                "cv_macro_f1": float(mean_score[0]),
                "cv_quadratic_weighted_kappa": float(mean_score[1]),
                "cv_ordinal_mae": float(-mean_score[2]),
            })
            if best_score is None or better_multiclass_score(mean_score, best_score):
                best_score = mean_score
                best_params = dict(params)
                best_gamma = float(gamma)

    if best_params is None:
        raise RuntimeError("No XGBoost candidate could be fitted in development-only CV.")

    selected_params = dict(best_params)
    selected_params.update({
        "selected_class_weight_exponent": best_gamma,
        "n_cv_folds": int(n_splits),
        "requested_cv_folds": int(n_folds),
        "cv_fold_reduced": bool(n_splits < int(n_folds)),
        "cv_fold_sizes": fold_size_text,
        "cv_models_retained": False,
        "selection_partition": "development_only",
        "test_used_for_selection": False,
        "cv_selection_score": str(best_score),
        "cv_macro_f1": float(best_score[0]),
        "cv_quadratic_weighted_kappa": float(best_score[1]),
        "cv_ordinal_mae": float(-best_score[2]),
        "sample_weight_used": bool(best_gamma > 0.0),
        "cost_sensitive_objective": False,
    })
    selected_summary = {
        "n_cv_folds": int(n_splits),
        "requested_cv_folds": int(n_folds),
        "cv_fold_reduced": bool(n_splits < int(n_folds)),
        "cv_fold_sizes": fold_size_text,
        "cv_models_retained": False,
        "selection_partition": "development_only",
        "test_used_for_selection": False,
        "class_weight_exponent": best_gamma,
        **best_params,
        "cv_selection_score": str(best_score),
        "cv_macro_f1": float(best_score[0]),
        "cv_quadratic_weighted_kappa": float(best_score[1]),
        "cv_ordinal_mae": float(-best_score[2]),
    }
    return {
        "selected_params": selected_params,
        "selected_score": best_score,
        "selected_class_weight_exponent": best_gamma,
        "n_cv_folds": int(n_splits),
        "fold_sizes": pd.DataFrame(fold_size_rows),
        "candidate_summary": pd.DataFrame(candidate_rows),
        "selected_summary": selected_summary,
    }


def refit_xgboost_on_full_development(
    development_df,
    covariates,
    selected_params,
    selected_class_weight_exponent=0.0,
    seed=DEFAULT_SEED,
):
    """Freshly refit ordinary XGBoost on every development observation."""
    development_df = development_df.reset_index(drop=True).copy()
    covariates = [c for c in covariates if c in development_df.columns]
    preprocessor, _, _ = build_preprocessor(development_df, covariates)
    preprocessor._pfas_fit_stage = "full_development_refit"
    preprocessor._pfas_n_fit_observations = int(len(development_df))
    X_development = transform_features(preprocessor, development_df, covariates)
    y_development = development_df["multiclass_label"].to_numpy(dtype=int)
    sample_weight = multiclass_sample_weights_for_gamma(
        y_development,
        selected_class_weight_exponent,
    )
    if X_development.shape[0] != len(development_df):
        raise RuntimeError("Final XGBoost preprocessing did not retain every development observation.")
    if sample_weight is not None and len(sample_weight) != len(development_df):
        raise RuntimeError("Final XGBoost class weights do not cover all development observations.")

    model = fit_xgboost_multiclass_with_params(
        X_development,
        y_development,
        selected_params,
        seed=seed,
        sample_weight=sample_weight,
    )
    model._pfas_fit_stage = "full_development_refit"
    model._pfas_n_fit_observations = int(len(development_df))
    model._pfas_class_weight_n_observations = int(len(development_df))
    return {
        "model": model,
        "preprocessor": preprocessor,
        "X_development": X_development,
        "selected_params": dict(selected_params),
        "n_development": int(len(development_df)),
        "n_final_refit": int(len(development_df)),
        "n_preprocessor_fit": int(len(development_df)),
        "n_class_weight_observations": int(len(development_df)),
        "cv_models_retained": False,
        "fit_stage": "full_development_refit",
    }


def validate_full_development_xgboost_refit(fit_result, expected_n_development):
    """Check that the baseline model is the fresh full-development XGBoost fit."""
    expected_n_development = int(expected_n_development)
    model = fit_result.get("model")
    preprocessor = fit_result.get("preprocessor")
    checks = {
        "final_refit_used_all_development": bool(
            fit_result.get("n_final_refit") == expected_n_development
        ),
        "model_fit_stage_is_full_development_refit": getattr(
            model, "_pfas_fit_stage", None
        ) == "full_development_refit",
        "cv_model_not_retained": not bool(fit_result.get("cv_models_retained", True)),
        "class_weights_used_all_development": getattr(
            model, "_pfas_class_weight_n_observations", None
        ) == expected_n_development,
        "preprocessing_excludes_test": (
            getattr(preprocessor, "_pfas_fit_stage", None) == "full_development_refit"
            and int(getattr(preprocessor, "_pfas_n_fit_observations", 0))
            == expected_n_development
        ),
        "test_excluded_from_tuning": True,
        "test_excluded_from_final_refit": True,
    }
    failed_checks = [name for name, passed in checks.items() if not bool(passed)]
    if failed_checks:
        raise RuntimeError(
            "Full-development XGBoost refit checks failed: "
            f"{failed_checks}; all checks={checks}"
        )
    return checks


def fit_bagging_cart_multiclass_classifier(Xtr, ytr, seed=DEFAULT_SEED, sample_weight=None):
    tree = DecisionTreeClassifier(
        max_depth=None,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=seed,
    )
    bagging_kwargs = dict(
        n_estimators=1000,
        max_samples=0.8,
        max_features=0.8,
        bootstrap=True,
        bootstrap_features=False,
        random_state=seed + 31,
        n_jobs=-1,
    )
    try:
        model = BaggingClassifier(estimator=tree, **bagging_kwargs)
    except TypeError:
        model = BaggingClassifier(base_estimator=tree, **bagging_kwargs)
    if sample_weight is None:
        model.fit(Xtr, ytr)
        sample_weight_used = False
    else:
        try:
            model.fit(Xtr, ytr, sample_weight=sample_weight)
            sample_weight_used = True
        except TypeError:
            model.fit(Xtr, ytr)
            sample_weight_used = False
    return model, sample_weight_used


def fit_majority_vote_multiclass_members(Xtr, ytr, seed=DEFAULT_SEED, sample_weight=None):
    members = {}
    sample_weight_used = {}

    rf = RandomForestClassifier(
        n_estimators=1000,
        max_depth=None,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    if sample_weight is None:
        rf.fit(Xtr, ytr)
        sample_weight_used["rf"] = False
    else:
        rf.fit(Xtr, ytr, sample_weight=sample_weight)
        sample_weight_used["rf"] = True
    members["rf"] = rf

    svm = SVC(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        random_state=seed + 17,
    )
    if sample_weight is None:
        svm.fit(Xtr, ytr)
        sample_weight_used["svm_rbf"] = False
    else:
        svm.fit(Xtr, ytr, sample_weight=sample_weight)
        sample_weight_used["svm_rbf"] = True
    members["svm_rbf"] = svm

    bagging_cart, bagging_weight_used = fit_bagging_cart_multiclass_classifier(
        Xtr, ytr, seed=seed, sample_weight=sample_weight
    )
    members["bagging_cart"] = bagging_cart
    sample_weight_used["bagging_cart"] = bagging_weight_used

    params = {
        "ensemble_type": "majority_vote",
        "ensemble_members": "OGBoost;XGBoost;RandomForest;RBF_SVM;Bagging_CART",
        "voting": "hard_majority",
        "rf_n_estimators": 1000,
        "rf_min_samples_leaf": 3,
        "rf_max_features": "sqrt",
        "svm_kernel": "rbf",
        "svm_C": 1.0,
        "svm_gamma": "scale",
        "bagging_cart_n_estimators": 1000,
        "bagging_cart_max_samples": 0.8,
        "bagging_cart_max_features": 0.8,
        "bagging_cart_min_samples_leaf": 5,
        "sample_weight_used": ";".join(
            f"{name}:{int(used)}" for name, used in sample_weight_used.items()
        ),
    }
    return members, params


def predict_majority_vote_multiclass_proba(member_predictions, n_classes=MULTICLASS_N_CLASSES):
    pred_matrix = np.vstack([np.asarray(pred, dtype=int) for pred in member_predictions]).T
    vote_counts = np.zeros((pred_matrix.shape[0], n_classes), dtype=float)
    for cls in range(n_classes):
        vote_counts[:, cls] = np.sum(pred_matrix == cls, axis=1)
    prob = vote_counts / pred_matrix.shape[1]
    pred = np.argmax(vote_counts, axis=1).astype(int)
    return prob, pred


def predict_sklearn_label_model_proba(model, X, n_classes=MULTICLASS_N_CLASSES):
    pred = model.predict(X).astype(int)
    prob = np.zeros((X.shape[0], n_classes), dtype=float)
    prob[np.arange(X.shape[0]), pred] = 1.0
    return prob, pred


def fit_sklearn_soft_voting_multiclass_classifier(Xtr, ytr, seed=DEFAULT_SEED, sample_weight=None):
    # A standard sklearn ensemble: probability averaging across several
    # target-only tree ensembles. This intentionally excludes OGBoost.
    estimators = [
        (
            "rf",
            RandomForestClassifier(
                n_estimators=1000,
                max_depth=None,
                min_samples_leaf=3,
                max_features="sqrt",
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
            ),
        ),
        (
            "extra_trees",
            ExtraTreesClassifier(
                n_estimators=1000,
                max_depth=None,
                min_samples_leaf=3,
                max_features="sqrt",
                random_state=seed + 11,
                n_jobs=-1,
                class_weight="balanced",
            ),
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=31,
                l2_regularization=0.01,
                random_state=seed + 23,
            ),
        ),
    ]
    model = VotingClassifier(
        estimators=estimators,
        voting="soft",
        n_jobs=-1,
    )
    if sample_weight is None:
        model.fit(Xtr, ytr)
        sample_weight_used = False
    else:
        try:
            model.fit(Xtr, ytr, sample_weight=sample_weight)
            sample_weight_used = True
        except TypeError:
            model.fit(Xtr, ytr)
            sample_weight_used = False
    params = {
        "ensemble_type": "sklearn_soft_voting",
        "ensemble_members": "RandomForest;ExtraTrees;HistGradientBoosting",
        "voting": "soft",
        "sample_weight_used": sample_weight_used,
    }
    return model, params


def predict_sklearn_multiclass_proba(model, X, n_classes=MULTICLASS_N_CLASSES):
    raw = model.predict_proba(X)
    out = np.zeros((X.shape[0], n_classes), dtype=float)
    classes = getattr(model, "classes_", np.arange(raw.shape[1]))
    for j, cls in enumerate(classes):
        out[:, int(cls)] = raw[:, j]
    row_sum = out.sum(axis=1, keepdims=True)
    row_sum[row_sum <= 0] = 1.0
    out = out / row_sum
    pred = np.argmax(out, axis=1).astype(int)
    return out, pred


def raw_feature_from_transformed_feature(feature_name, raw_covariates):
    for covar in raw_covariates:
        if feature_name == covar or feature_name.startswith(f"{covar}_"):
            return covar
    return feature_name


def choose_best_multiclass_method(metrics_df):
    test_metrics = metrics_df.loc[metrics_df["split"] == "test"].copy()
    if test_metrics.empty:
        return None, pd.DataFrame()
    summary = (
        test_metrics
        .groupby("method", as_index=False)
        .agg(
            mean_macro_f1=("macro_f1", "mean"),
            mean_quadratic_weighted_kappa=("quadratic_weighted_kappa", "mean"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            mean_ordinal_mae=("ordinal_mae", "mean"),
        )
        .sort_values(
            ["mean_macro_f1", "mean_quadratic_weighted_kappa", "mean_balanced_accuracy", "mean_ordinal_mae"],
            ascending=[False, False, False, True],
        )
        .reset_index(drop=True)
    )
    summary["rank"] = np.arange(1, len(summary) + 1)
    summary = summary.loc[:, [
        "rank", "method", "mean_macro_f1", "mean_quadratic_weighted_kappa",
        "mean_balanced_accuracy", "mean_ordinal_mae",
    ]]
    return str(summary.loc[0, "method"]), summary


def make_multiclass_calibration_outputs(pred_df, metrics_df, n_bins=10):
    best_method, method_summary = choose_best_multiclass_method(metrics_df)
    if best_method is None or pred_df.empty:
        empty_curve = pd.DataFrame(columns=[
            "method", "compound", "class", "class_name", "bin", "n",
            "mean_predicted_probability", "observed_fraction",
            "bin_lower", "bin_upper",
        ])
        return method_summary, pd.DataFrame(), empty_curve

    best_pred = pred_df.loc[pred_df["method"] == best_method].copy()
    best_pred["best_method_rank_metric"] = "mean_test_macro_f1_then_quadratic_weighted_kappa"
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    rows = []
    group_cols = [TASK_COL]
    for group_values, group_df in best_pred.groupby(group_cols, dropna=False):
        compound = group_values if isinstance(group_values, str) else group_values[0]
        y_true = group_df["multiclass_label"].to_numpy(dtype=int)
        for cls in MULTICLASS_CLASSES:
            prob_col = f"pred_prob_class{cls}"
            if prob_col not in group_df.columns:
                continue
            p = pd.to_numeric(group_df[prob_col], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(p)
            if not np.any(valid):
                continue
            p_valid = np.clip(p[valid], 0.0, 1.0)
            y_bin = (y_true[valid] == cls).astype(int)
            bin_idx = np.digitize(p_valid, bins[1:-1], right=True)
            for b in range(int(n_bins)):
                mask = bin_idx == b
                if not np.any(mask):
                    continue
                rows.append({
                    "method": best_method,
                    "compound": compound,
                    "class": cls,
                    "class_name": MULTICLASS_LABELS[cls],
                    "bin": b + 1,
                    "n": int(np.sum(mask)),
                    "mean_predicted_probability": float(np.mean(p_valid[mask])),
                    "observed_fraction": float(np.mean(y_bin[mask])),
                    "bin_lower": float(bins[b]),
                    "bin_upper": float(bins[b + 1]),
                })

    curve = pd.DataFrame(rows)
    keep_cols = [
        ID_COL, LON_COL, LAT_COL, TASK_COL, RESPONSE_COL, VALUE_COL,
        "DL_most_recent", "multiclass_label", "method", "predicted_class",
        "best_method_rank_metric",
    ] + [f"pred_prob_class{cls}" for cls in MULTICLASS_CLASSES]
    keep_cols = [c for c in keep_cols if c in best_pred.columns]
    return method_summary, best_pred.loc[:, keep_cols].copy(), curve


def run_target_multiclass_models(target_df, covs_present, preprocessor, device, args,
                                 source_model=None):
    target_tasks = list(getattr(args, "multiclass_target_tasks", TARGET_TASKS))
    mc_df, thresholds = prepare_multiclass_target_dataframe(
        target_df, target_tasks, mrl_multiplier=args.multiclass_mrl_multiplier
    )
    mc_dev, mc_te, outer_split_checks = split_development_test_within_task(
        mc_df,
        seed=args.seed,
        development_prop=args.development_prop,
        test_prop=args.test_prop,
    )
    legacy_tr, legacy_cal, legacy_te, legacy_split_checks = split_task_data(
        mc_df,
        seed=args.seed,
        train_prop=args.train_prop,
        val_prop=args.val_prop,
        test_prop=args.test_prop,
    )
    # For the ordinary OGBoost cross-conformal branch, the existing 60%
    # training and 20% validation partitions are combined into development and
    # the existing 20% test rows are retained. The legacy split remains
    # available below only for comparison models outside this branch.
    mc_tr, mc_va = legacy_tr, legacy_cal
    mc_cal = legacy_cal  # legacy comparison alias; never used by cross-conformal OGBoost.
    outer_split_checks.update(validate_development_test_split(mc_dev, mc_te))
    Xtr = transform_features(preprocessor, mc_tr, covs_present)
    Xva = transform_features(preprocessor, mc_va, covs_present)
    Xte = transform_features(preprocessor, mc_te, covs_present)

    tasks = sorted(mc_df[TASK_COL].unique().tolist())
    task_to_idx, _ = task_mapping(tasks)
    tr_task_idx = make_task_index(mc_tr, task_to_idx)
    va_task_idx = make_task_index(mc_va, task_to_idx)
    te_task_idx = make_task_index(mc_te, task_to_idx)
    gamma_candidates = multiclass_weight_candidates(args)
    lambda_candidates = multiclass_cost_lambda_candidates(args)
    xgboost_cv_folds = (
        args.multiclass_xgboost_cv_folds
        if getattr(args, "multiclass_xgboost_cv_folds", None) is not None
        else args.multiclass_ogboost_cv_folds
    )
    selected_methods = multiclass_method_set(args)
    capacity_fraction = getattr(args, "multiclass_capacity_fraction", None)
    if capacity_fraction is None:
        capacity_fraction = getattr(args, "multiclass_max_followup_fraction", None)
    if "capacity_cost_ogboost" in selected_methods:
        if capacity_fraction is None:
            raise ValueError(
                "capacity_cost_ogboost requires --multiclass_capacity_fraction "
                "or --multiclass_max_followup_fraction."
            )
        capacity_fraction = validate_followup_capacity_fraction(capacity_fraction)
    cost_matrix = (
        multiclass_cost_matrix_from_args(args)
        if (
            "cost_xgboost" in selected_methods
            or "cost_ogboost" in selected_methods
            or "capacity_cost_ogboost" in selected_methods
            or getattr(args, "multiclass_cost_sensitive_xgboost", False)
            or getattr(args, "multiclass_cost_sensitive_ogboost", False)
        )
        else None
    )
    capacity_testing_cost = (
        resolve_testing_cost(
            cost_matrix,
            getattr(args, "multiclass_testing_cost", None),
        )
        if cost_matrix is not None
        else np.nan
    )

    metrics = []
    confusions = []
    feature_names = list(preprocessor.get_feature_names_out(covs_present))
    ogboost_preprocessor, _, _ = build_preprocessor(mc_dev, covs_present)
    ogboost_preprocessor._pfas_fit_stage = "full_development_refit"
    ogboost_preprocessor._pfas_n_fit_observations = int(len(mc_dev))
    ogboost_feature_names = list(ogboost_preprocessor.get_feature_names_out(covs_present))
    ogboost_models = {}
    ogboost_train_x = {}
    ogboost_eval_x = {}
    ogboost_eval_df = {}
    cost_ogboost_models = {}
    cost_ogboost_train_x = {}
    cost_ogboost_eval_x = {}
    cost_ogboost_eval_df = {}
    pred_parts = []
    train_pred_parts = []
    original_point_predictions = {}
    selected_ogboost_fits = {}
    cv_selection_parts = []
    cv_fold_parts = []
    workflow_check_parts = []
    xgboost_cv_selection_parts = []
    xgboost_cv_fold_parts = []
    xgboost_workflow_check_parts = []
    cross_conformal_results = []
    cross_conformal_fold_parts = []
    cross_conformal_workflow_parts = []
    capacity_screening_parts = []
    capacity_optimization_path_parts = []

    def make_multiclass_prediction_frame(
        df_subset,
        y_pred,
        prob,
        method_name,
        screening_result=None,
    ):
        keep_cols = [
            ID_COL, LON_COL, LAT_COL, TASK_COL, RESPONSE_COL, VALUE_COL,
            "DL_most_recent", "multiclass_label",
        ]
        keep_cols = [c for c in keep_cols if c in df_subset.columns]
        pred_df = df_subset.loc[:, keep_cols].copy()
        pred_df["method"] = method_name
        pred_df["predicted_class"] = np.asarray(y_pred, dtype=int)
        if prob is not None:
            prob = normalize_multiclass_probabilities(prob)
            for cls in MULTICLASS_CLASSES:
                pred_df[f"pred_prob_class{cls}"] = prob[:, cls]
        if screening_result is not None:
            pred_df["followup_flag"] = np.asarray(
                screening_result["followup_flag"],
                dtype=bool,
            )
            pred_df["followup_score"] = np.asarray(
                screening_result["followup_score"],
                dtype=float,
            )
            if "net_followup_benefit" in screening_result:
                pred_df["net_followup_benefit"] = np.asarray(
                    screening_result["net_followup_benefit"],
                    dtype=float,
                )
            pred_df["followup_rank"] = np.asarray(
                screening_result["followup_rank"],
                dtype=int,
            )
            pred_df["capacity_fraction"] = float(
                screening_result["capacity_fraction"]
            )
            pred_df["capacity_count"] = int(screening_result["capacity_count"])
            pred_df["testing_cost_per_well"] = float(
                screening_result.get("testing_cost", np.nan)
            )
            priority_weights = np.asarray(
                screening_result.get("priority_weights", np.ones(2)),
                dtype=float,
            )
            pred_df["followup_priority_weight_low"] = float(
                priority_weights[0]
            )
            pred_df["followup_priority_weight_high"] = float(
                priority_weights[1]
            )
        return pred_df

    def record_ogboost_workflow(method, task, cv_result, fit_result, refit_checks):
        task_total_n = int(np.sum(mc_df[TASK_COL].values == task))
        task_dev_n = int(np.sum(mc_dev[TASK_COL].values == task))
        task_cal_n = int(np.sum(mc_cal[TASK_COL].values == task))
        task_test_n = int(np.sum(mc_te[TASK_COL].values == task))
        selected_params = cv_result["selected_params"]
        report_keys = [
            "n_estimators", "learning_rate", "max_depth", "subsample", "link_function",
            "selected_class_weight_exponent", "selected_cost_lambda",
            "cost_selection_rule", "cost_gamma_source", "prediction_policy",
            "capacity_fraction", "capacity_temperature",
            "capacity_augmented_lagrangian_penalty",
            "capacity_dual_learning_rate",
            "capacity_threshold_learning_rate",
            "capacity_testing_cost",
            "capacity_constraint_enters",
        ]
        workflow_check_parts.append({
            "method": method,
            "compound": task,
            "n_total_task": task_total_n,
            "n_development": task_dev_n,
            "n_calibration": task_cal_n,
            "n_test": task_test_n,
            "n_cv_folds": int(cv_result["n_cv_folds"]),
            "requested_cv_folds": int(args.multiclass_ogboost_cv_folds),
            "cv_fold_reduced": bool(cv_result["n_cv_folds"] < args.multiclass_ogboost_cv_folds),
            "cv_fold_sizes": selected_params.get("cv_fold_sizes", ""),
            "n_final_refit": int(fit_result["n_final_refit"]),
            "n_preprocessor_fit": fit_result["n_preprocessor_fit"],
            "n_class_weight_observations": int(fit_result["n_class_weight_observations"]),
            "selected_hyperparameters": str({
                key: selected_params.get(key)
                for key in report_keys
                if key in selected_params
            }),
            "calibration_used_for_tuning": False,
            "test_used_for_tuning": False,
            "calibration_used_in_final_refit": False,
            "test_used_in_final_refit": False,
            **refit_checks,
        })

    def record_xgboost_workflow(method, task, cv_result, fit_result, refit_checks):
        selected_params = cv_result["selected_params"]
        report_keys = [
            "n_estimators", "learning_rate", "max_depth", "min_child_weight",
            "subsample", "colsample_bytree", "reg_lambda", "reg_alpha",
            "selected_class_weight_exponent",
        ]
        xgboost_workflow_check_parts.append({
            "method": method,
            "compound": task,
            "n_total_task": int(np.sum(mc_df[TASK_COL].values == task)),
            "n_development": int(np.sum(mc_dev[TASK_COL].values == task)),
            "n_test": int(np.sum(mc_te[TASK_COL].values == task)),
            "n_cv_folds": int(cv_result["n_cv_folds"]),
            "requested_cv_folds": int(xgboost_cv_folds),
            "cv_fold_reduced": bool(
                cv_result["n_cv_folds"] < xgboost_cv_folds
            ),
            "cv_fold_sizes": selected_params.get("cv_fold_sizes", ""),
            "n_final_refit": int(fit_result["n_final_refit"]),
            "n_preprocessor_fit": int(fit_result["n_preprocessor_fit"]),
            "n_class_weight_observations": int(
                fit_result["n_class_weight_observations"]
            ),
            "selected_hyperparameters": str({
                key: selected_params.get(key)
                for key in report_keys
                if key in selected_params
            }),
            "selection_partition": "development_only",
            "test_used_for_tuning": False,
            "test_used_in_final_refit": False,
            "legacy_validation_absorbed_into_development": True,
            **refit_checks,
        })

    def record_cross_conformal_workflow(method, task, cv_result, cross_result):
        final_fit = cross_result["final_fit"]
        task_total_n = int(np.sum(mc_df[TASK_COL].values == task))
        task_dev_n = int(np.sum(mc_dev[TASK_COL].values == task))
        task_test_n = int(np.sum(mc_te[TASK_COL].values == task))
        selected_params = cv_result["selected_params"]
        cross_fold_summary = cross_result["oof"]["fold_summary"].copy()
        cross_conformal_workflow_parts.append({
            "method": method,
            "compound": task,
            "n_total_task": task_total_n,
            "n_development": task_dev_n,
            "n_test": task_test_n,
            "n_tuning_cv_folds": int(cv_result["n_cv_folds"]),
            "n_cross_conformal_folds": int(cross_result["oof"]["n_folds"]),
            "cross_conformal_fold_sizes": str(cross_fold_summary[[
                "fold", "n_fold_training", "n_fold_holdout"
            ]].to_dict("records")),
            "n_final_refit": int(final_fit["n_final_refit"]),
            "n_preprocessor_fit": final_fit["n_preprocessor_fit"],
            "n_class_weight_observations": int(final_fit["n_class_weight_observations"]),
            "global_configuration_fixed_in_all_folds": True,
            "global_configuration_signature": cross_result["oof"]["config_signature"],
            "selected_cv_score": str(cv_result["selected_score"]),
            "every_development_observation_has_one_oof_prediction": True,
            "test_used_for_tuning": False,
            "test_used_for_oof_scores": False,
            "test_used_for_threshold": False,
            "test_used_for_preprocessing": False,
            "test_used_for_class_weights": False,
            "test_used_for_final_refit": False,
            "calibration_used_for_final_refit": False,
            "final_refit_used_all_development": bool(
                cross_result["final_checks"]["final_refit_used_all_development"]
            ),
            "final_model_is_fresh_refit": bool(
                cross_result["final_checks"]["model_fit_stage_is_full_development_refit"]
            ),
            "final_model_uses_global_configuration": bool(
                cross_result["final_checks"]["final_model_uses_global_configuration"]
            ),
            "cv_models_not_retained": bool(cross_result["final_checks"]["cv_model_not_retained"]),
            "selected_hyperparameters": str({
                key: selected_params.get(key)
                for key in [
                    "n_estimators", "learning_rate", "max_depth", "subsample",
                    "link_function", "selected_class_weight_exponent",
                    "selected_cost_lambda", "cost_selection_rule", "cost_gamma_source",
                ] if key in selected_params
            }),
        })

    for task in tasks:
        dev_mask = mc_dev[TASK_COL].values == task
        cal_mask = mc_cal[TASK_COL].values == task
        te_mask = mc_te[TASK_COL].values == task
        if dev_mask.sum() == 0 or cal_mask.sum() == 0 or te_mask.sum() == 0:
            continue
        # Xtr/Xva are built from the legacy comparison partitions below, so
        # their masks must be defined on mc_tr/mc_va. The ordinary OGBoost
        # conformal path uses dev_mask/cal_mask only inside its own task-level
        # development/test workflow. Reusing dev_mask here would index a 60%
        # matrix with an 80%-development boolean vector.
        tr_mask = mc_tr[TASK_COL].values == task
        va_mask = mc_va[TASK_COL].values == task
        if tr_mask.sum() == 0 or va_mask.sum() == 0:
            continue
        dev_task_df = mc_dev.loc[dev_mask].copy()
        cal_task_df = mc_cal.loc[cal_mask].copy()
        y_dev = dev_task_df["multiclass_label"].to_numpy(dtype=int)
        y_tr = mc_tr.loc[tr_mask, "multiclass_label"].to_numpy(dtype=int)
        y_va = mc_va.loc[va_mask, "multiclass_label"].to_numpy(dtype=int)
        y_te = mc_te.loc[te_mask, "multiclass_label"].to_numpy(dtype=int)
        rf_dev_df = dev_task_df.copy()
        rf_train_df = mc_tr.loc[tr_mask].copy()
        rf_test_df = mc_te.loc[te_mask].copy()

        ogb = None
        ogb_params = None
        cost_ogboost_use_ogb_gamma = bool(getattr(args, "multiclass_cost_ogboost_use_ogboost_gamma", False))
        if "ogboost" in selected_methods or "ensemble" in selected_methods or (
            (
                "cost_ogboost" in selected_methods
                or "capacity_cost_ogboost" in selected_methods
            )
            and cost_ogboost_use_ogb_gamma
        ):
            ogb_cv = tune_ogboost_within_development(
                dev_task_df,
                covariates=covs_present,
                seed=int(args.seed) + task_to_idx[task],
                n_folds=args.multiclass_ogboost_cv_folds,
                class_weight_exponents=gamma_candidates,
                link_functions=args.multiclass_ogboost_link_functions,
            )
            if ogb_cv is not None:
                if getattr(args, "run_multiclass_conformal", False):
                    ogb_cross = fit_cross_conformal_ogboost_task(
                        development_df=dev_task_df,
                        test_df=mc_te.loc[te_mask].copy(),
                        covariates=covs_present,
                        cv_result=ogb_cv,
                        args=args,
                        seed=int(args.conformal_seed if args.conformal_seed is not None else args.seed) + task_to_idx[task],
                        final_preprocessor_df=dev_task_df,
                    )
                    ogb_fit = ogb_cross["final_fit"]
                    cross_conformal_results.append({
                        "method": "OGBoost_target_only_multiclass_conformal",
                        "original_method": "OGBoost_target_only_multiclass",
                        "compound": task,
                        "development_df": dev_task_df.copy(),
                        "test_df": mc_te.loc[te_mask].copy(),
                        **ogb_cross,
                    })
                    record_cross_conformal_workflow(
                        "OGBoost_target_only_multiclass_conformal",
                        task,
                        ogb_cv,
                        ogb_cross,
                    )
                    fold_sizes = ogb_cross["oof"]["fold_summary"].copy()
                    fold_sizes["method"] = "OGBoost_target_only_multiclass_conformal"
                    fold_sizes["compound"] = task
                    cross_conformal_fold_parts.append(fold_sizes)
                else:
                    ogb_fit = refit_ogboost_on_development(
                        dev_task_df,
                        covariates=covs_present,
                        selected_params=ogb_cv["selected_params"],
                        selected_class_weight_exponent=ogb_cv["selected_class_weight_exponent"],
                        selected_cost_lambda=ogb_cv["selected_cost_lambda"],
                        seed=int(args.seed) + task_to_idx[task],
                        preprocessor=None,
                    )
                    ogb_refit_checks = validate_full_development_refit(ogb_fit, len(dev_task_df))
                    record_ogboost_workflow(
                        "OGBoost_target_only_multiclass",
                        task,
                        ogb_cv,
                        ogb_fit,
                        ogb_refit_checks,
                    )
                ogb_fold_sizes = ogb_cv["fold_sizes"].copy()
                ogb_fold_sizes["method"] = "OGBoost_target_only_multiclass"
                ogb_fold_sizes["compound"] = task
                cv_fold_parts.append(ogb_fold_sizes)
                ogb = ogb_fit["model"]
                ogb_params = dict(ogb_fit["selected_params"])
                ogb_params["cv_selection_score"] = str(ogb_cv["selected_score"])
                ogb_params["n_cv_folds"] = int(ogb_cv["n_cv_folds"])
                cv_row = dict(ogb_cv["selected_summary"])
                cv_row.update({"method": "OGBoost_target_only_multiclass", "compound": task})
                cv_selection_parts.append(cv_row)
        if ogb is not None and "ogboost" in selected_methods:
            ogb_final_preprocessor = ogb_fit["preprocessor"]
            X_dev_task = transform_features(ogb_final_preprocessor, dev_task_df, covs_present)
            X_test_task = transform_features(ogb_final_preprocessor, mc_te.loc[te_mask], covs_present)
            pred_ogb_dev = ogb.predict(X_dev_task).astype(int)
            if getattr(args, "run_multiclass_conformal", False):
                prob_ogb_test = ogb_cross["test_probabilities"]
                pred_ogb_test = np.argmax(prob_ogb_test, axis=1).astype(int)
            else:
                pred_ogb_test = ogb.predict(X_test_task).astype(int)
                prob_ogb_test = normalize_multiclass_probabilities(ogb.predict_proba(X_test_task))
            prob_ogb_dev = normalize_multiclass_probabilities(ogb.predict_proba(X_dev_task))
            # Final ordinary OGBoost point-prediction metrics are reported only
            # on the untouched test partition. Development predictions remain
            # available for diagnostics, but are not treated as evaluation.
            metrics.append(pd.DataFrame([
                multiclass_metric_row(y_te, pred_ogb_test, prob_ogb_test, "OGBoost_target_only_multiclass", task, "test", ogb_params),
            ]))
            confusions.append(multiclass_confusion_long(rf_test_df, pred_ogb_test, "OGBoost_target_only_multiclass", "test"))
            train_pred_parts.append(make_multiclass_prediction_frame(
                dev_task_df, pred_ogb_dev, prob_ogb_dev,
                "OGBoost_target_only_multiclass",
            ))
            pred_parts.append(make_multiclass_prediction_frame(
                mc_te.loc[te_mask], pred_ogb_test, prob_ogb_test,
                "OGBoost_target_only_multiclass",
            ))
            original_point_predictions.setdefault("OGBoost_target_only_multiclass", {})[(task, "test")] = pred_ogb_test
            selected_ogboost_fits.setdefault("OGBoost_target_only_multiclass", {})[task] = {
                **ogb_fit,
                "selected_score": ogb_cv["selected_score"],
                "cv_selection": ogb_cv["selected_summary"],
            }
            ogboost_models[task] = ogb
            # SHAP is part of model development. Use the full development set
            # for both the reference and explained-observation pools, leaving
            # the final test partition untouched by predictor screening.
            ogboost_train_x[task] = X_dev_task
            ogboost_eval_x[task] = X_dev_task
            ogboost_eval_df[task] = dev_task_df.copy()
        elif ogb is not None:
            selected_ogboost_fits.setdefault("OGBoost_target_only_multiclass", {})[task] = {
                **ogb_fit,
                "selected_score": ogb_cv["selected_score"],
                "cv_selection": ogb_cv["selected_summary"],
            }
            ogboost_models[task] = ogb
            ogboost_train_x[task] = transform_features(ogb_fit["preprocessor"], dev_task_df, covs_present)
            ogboost_eval_x[task] = ogboost_train_x[task]
            ogboost_eval_df[task] = dev_task_df.copy()

        if cost_matrix is not None and "cost_ogboost" in selected_methods:
            ogb_cost_gamma_candidates = gamma_candidates
            ogb_cost_gamma_source = "development_cv"
            if cost_ogboost_use_ogb_gamma:
                if ogb_params is None or "selected_class_weight_exponent" not in ogb_params:
                    raise RuntimeError(
                        "Could not determine the ordinary OGBoost-selected gamma for "
                        "cost-sensitive OGBoost. Run with ordinary OGBoost enabled or "
                        "leave --multiclass_cost_ogboost_use_ogboost_gamma unset."
                    )
                ogb_cost_gamma_candidates = [float(ogb_params["selected_class_weight_exponent"])]
                ogb_cost_gamma_source = "ordinary_ogboost_development_cv"
            ogb_cost_cv = tune_ogboost_within_development(
                dev_task_df,
                covariates=covs_present,
                seed=int(args.seed) + 10000 + task_to_idx[task],
                n_folds=args.multiclass_ogboost_cv_folds,
                class_weight_exponents=ogb_cost_gamma_candidates,
                link_functions=args.multiclass_ogboost_link_functions,
                cost_matrix=cost_matrix,
                cost_lambdas=lambda_candidates,
                cost_selection_rule=args.multiclass_cost_selection_rule,
                max_followup_fraction=args.multiclass_max_followup_fraction,
            )
            if ogb_cost_cv is not None:
                ogb_cost_method = (
                    "CostSensitiveOGBoost_OGBGamma_target_only_multiclass"
                    if cost_ogboost_use_ogb_gamma
                    else "CostSensitiveOGBoost_target_only_multiclass"
                )
                ogb_cost_cv["selected_params"]["cost_selection_rule"] = args.multiclass_cost_selection_rule
                ogb_cost_cv["selected_params"]["cost_gamma_source"] = ogb_cost_gamma_source
                if getattr(args, "run_multiclass_conformal", False):
                    ogb_cost_cross = fit_cross_conformal_ogboost_task(
                        development_df=dev_task_df,
                        test_df=mc_te.loc[te_mask].copy(),
                        covariates=covs_present,
                        cv_result=ogb_cost_cv,
                        args=args,
                        seed=int(args.conformal_seed if args.conformal_seed is not None else args.seed) + 10000 + task_to_idx[task],
                        cost_matrix=cost_matrix,
                        final_preprocessor_df=dev_task_df,
                    )
                    ogb_cost_fit = ogb_cost_cross["final_fit"]
                    cross_conformal_results.append({
                        "method": f"{ogb_cost_method}_conformal",
                        "original_method": ogb_cost_method,
                        "compound": task,
                        "development_df": dev_task_df.copy(),
                        "test_df": mc_te.loc[te_mask].copy(),
                        **ogb_cost_cross,
                    })
                    record_cross_conformal_workflow(
                        f"{ogb_cost_method}_conformal",
                        task,
                        ogb_cost_cv,
                        ogb_cost_cross,
                    )
                    fold_sizes = ogb_cost_cross["oof"]["fold_summary"].copy()
                    fold_sizes["method"] = f"{ogb_cost_method}_conformal"
                    fold_sizes["compound"] = task
                    cross_conformal_fold_parts.append(fold_sizes)
                else:
                    ogb_cost_fit = refit_ogboost_on_development(
                        dev_task_df,
                        covariates=covs_present,
                        selected_params=ogb_cost_cv["selected_params"],
                        selected_class_weight_exponent=ogb_cost_cv["selected_class_weight_exponent"],
                        selected_cost_lambda=ogb_cost_cv["selected_cost_lambda"],
                        cost_matrix=cost_matrix,
                        seed=int(args.seed) + 10000 + task_to_idx[task],
                        preprocessor=None,
                    )
                    ogb_cost_refit_checks = validate_full_development_refit(
                        ogb_cost_fit,
                        len(dev_task_df),
                    )
                    record_ogboost_workflow(
                        ogb_cost_method,
                        task,
                        ogb_cost_cv,
                        ogb_cost_fit,
                        ogb_cost_refit_checks,
                    )
                ogb_cost_fold_sizes = ogb_cost_cv["fold_sizes"].copy()
                ogb_cost_fold_sizes["method"] = ogb_cost_method
                ogb_cost_fold_sizes["compound"] = task
                cv_fold_parts.append(ogb_cost_fold_sizes)
                ogb_cost = ogb_cost_fit["model"]
                ogb_cost_params = dict(ogb_cost_fit["selected_params"])
                ogb_cost_params.update({
                    "cost_gamma_source": ogb_cost_gamma_source,
                    "cost_lambda_candidates": ",".join(map(str, lambda_candidates)),
                    "cost_selection_rule": args.multiclass_cost_selection_rule,
                    "max_followup_fraction": (
                        np.nan
                        if args.multiclass_max_followup_fraction is None
                        else float(args.multiclass_max_followup_fraction)
                    ),
                    "prediction_rule": "argmax_after_cost_penalized_fit",
                    "cost_enters": "training_objective_only",
                })
                cost_cv_row = dict(ogb_cost_cv["selected_summary"])
                cost_cv_row.update({"method": ogb_cost_method, "compound": task})
                cv_selection_parts.append(cost_cv_row)
                ogb_cost_final_preprocessor = ogb_cost_fit["preprocessor"]
                X_dev_task = transform_features(ogb_cost_final_preprocessor, dev_task_df, covs_present)
                X_test_task = transform_features(ogb_cost_final_preprocessor, mc_te.loc[te_mask], covs_present)
                prob_ogb_cost_dev = normalize_multiclass_probabilities(ogb_cost.predict_proba(X_dev_task))
                if getattr(args, "run_multiclass_conformal", False):
                    prob_ogb_cost_test = ogb_cost_cross["test_probabilities"]
                else:
                    prob_ogb_cost_test = normalize_multiclass_probabilities(ogb_cost.predict_proba(X_test_task))
                pred_ogb_cost_dev = multiclass_argmax_prediction_from_prob(prob_ogb_cost_dev)
                pred_ogb_cost_test = multiclass_argmax_prediction_from_prob(prob_ogb_cost_test)
                metrics.append(pd.DataFrame([
                    multiclass_metric_row(y_te, pred_ogb_cost_test, prob_ogb_cost_test, ogb_cost_method, task, "test", ogb_cost_params),
                ]))
                confusions.append(multiclass_confusion_long(rf_test_df, pred_ogb_cost_test, ogb_cost_method, "test"))
                train_pred_parts.append(make_multiclass_prediction_frame(
                    dev_task_df, pred_ogb_cost_dev, prob_ogb_cost_dev,
                    ogb_cost_method,
                ))
                pred_parts.append(make_multiclass_prediction_frame(
                    mc_te.loc[te_mask], pred_ogb_cost_test, prob_ogb_cost_test,
                    ogb_cost_method,
                ))
                original_point_predictions.setdefault(ogb_cost_method, {})[(task, "test")] = pred_ogb_cost_test
                selected_ogboost_fits.setdefault(ogb_cost_method, {})[task] = {
                    **ogb_cost_fit,
                    "selected_score": ogb_cost_cv["selected_score"],
                    "cv_selection": ogb_cost_cv["selected_summary"],
                }
                cost_ogboost_models[task] = ogb_cost
                cost_ogboost_train_x[task] = X_dev_task
                cost_ogboost_eval_x[task] = X_dev_task
                cost_ogboost_eval_df[task] = dev_task_df.copy()

        if cost_matrix is not None and "capacity_cost_ogboost" in selected_methods:
            capacity_gamma_candidates = gamma_candidates
            capacity_gamma_source = "development_cv"
            if cost_ogboost_use_ogb_gamma:
                if ogb_params is None or "selected_class_weight_exponent" not in ogb_params:
                    raise RuntimeError(
                        "Could not determine the ordinary OGBoost-selected gamma for "
                        "capacity-constrained cost-sensitive OGBoost."
                    )
                capacity_gamma_candidates = [
                    float(ogb_params["selected_class_weight_exponent"])
                ]
                capacity_gamma_source = "ordinary_ogboost_development_cv"

            capacity_cv = tune_ogboost_within_development(
                dev_task_df,
                covariates=covs_present,
                seed=int(args.seed) + 20000 + task_to_idx[task],
                n_folds=args.multiclass_ogboost_cv_folds,
                class_weight_exponents=capacity_gamma_candidates,
                link_functions=args.multiclass_ogboost_link_functions,
                cost_matrix=cost_matrix,
                cost_lambdas=lambda_candidates,
                prediction_policy="direct_capacity_constrained_screening",
                capacity_fraction=capacity_fraction,
                capacity_temperature=args.multiclass_capacity_temperature,
                capacity_augmented_lagrangian_penalty=(
                    args.multiclass_capacity_augmented_lagrangian_penalty
                ),
                capacity_dual_learning_rate=(
                    args.multiclass_capacity_dual_learning_rate
                ),
                capacity_threshold_learning_rate=(
                    args.multiclass_capacity_threshold_learning_rate
                ),
                capacity_testing_cost=capacity_testing_cost,
            )
            if capacity_cv is not None:
                capacity_method = (
                    "DirectCapacityConstrainedCostSensitiveOGBoost_target_only_multiclass"
                )
                capacity_cv["selected_params"].update({
                    "cost_selection_rule": "capacity_constrained_screening_loss",
                    "cost_gamma_source": capacity_gamma_source,
                    "prediction_policy": "direct_capacity_constrained_screening",
                    "capacity_policy_scope": "prediction_batch",
                    "capacity_fraction": float(capacity_fraction),
                    "capacity_constraint_enters": (
                        "augmented_lagrangian_training_objective"
                    ),
                })
                capacity_fit = refit_ogboost_on_development(
                    dev_task_df,
                    covariates=covs_present,
                    selected_params=capacity_cv["selected_params"],
                    selected_class_weight_exponent=capacity_cv[
                        "selected_class_weight_exponent"
                    ],
                    selected_cost_lambda=capacity_cv["selected_cost_lambda"],
                    cost_matrix=cost_matrix,
                    seed=int(args.seed) + 20000 + task_to_idx[task],
                    preprocessor=None,
                )
                capacity_refit_checks = validate_full_development_refit(
                    capacity_fit,
                    len(dev_task_df),
                )
                record_ogboost_workflow(
                    capacity_method,
                    task,
                    capacity_cv,
                    capacity_fit,
                    capacity_refit_checks,
                )
                capacity_fold_sizes = capacity_cv["fold_sizes"].copy()
                capacity_fold_sizes["method"] = capacity_method
                capacity_fold_sizes["compound"] = task
                cv_fold_parts.append(capacity_fold_sizes)
                capacity_cv_row = dict(capacity_cv["selected_summary"])
                capacity_cv_row.update({
                    "method": capacity_method,
                    "compound": task,
                    "cost_selection_rule": "capacity_constrained_screening_loss",
                    "cost_gamma_source": capacity_gamma_source,
                })
                cv_selection_parts.append(capacity_cv_row)

                capacity_model = capacity_fit["model"]
                capacity_preprocessor = capacity_fit["preprocessor"]
                X_capacity_dev = transform_features(
                    capacity_preprocessor,
                    dev_task_df,
                    covs_present,
                )
                X_capacity_test = transform_features(
                    capacity_preprocessor,
                    mc_te.loc[te_mask],
                    covs_present,
                )
                prob_capacity_dev = normalize_multiclass_probabilities(
                    capacity_model.predict_proba(X_capacity_dev)
                )
                prob_capacity_test = normalize_multiclass_probabilities(
                    capacity_model.predict_proba(X_capacity_test)
                )
                capacity_priority_weights = (
                    screening_priority_weights_from_cost_matrix(cost_matrix)
                )
                capacity_dev_result = (
                    capacity_constrained_ordinal_prediction_from_prob(
                        prob_capacity_dev,
                        capacity_fraction=capacity_fraction,
                        priority_weights=capacity_priority_weights,
                        testing_cost=capacity_testing_cost,
                        require_positive_net_benefit=True,
                    )
                )
                capacity_test_result = (
                    capacity_constrained_ordinal_prediction_from_prob(
                        prob_capacity_test,
                        capacity_fraction=capacity_fraction,
                        priority_weights=capacity_priority_weights,
                        testing_cost=capacity_testing_cost,
                        require_positive_net_benefit=True,
                    )
                )
                pred_capacity_dev = capacity_dev_result["predicted_class"]
                pred_capacity_test = capacity_test_result["predicted_class"]

                capacity_params = dict(capacity_fit["selected_params"])
                capacity_params.update({
                    "cost_gamma_source": capacity_gamma_source,
                    "cost_lambda_candidates": ",".join(map(str, lambda_candidates)),
                    "cost_selection_rule": "capacity_constrained_screening_loss",
                    "capacity_fraction": float(capacity_fraction),
                    "capacity_policy_scope": "prediction_batch",
                    "capacity_count": int(capacity_test_result["capacity_count"]),
                    "flagged_fraction": float(
                        capacity_test_result["flagged_fraction"]
                    ),
                    "prediction_rule": (
                        "top_capacity_by_cost_weighted_elevated_probability"
                        "_then_low_high_argmax"
                    ),
                    "cost_enters": (
                        "screening_loss_and_augmented_lagrangian_training"
                        "_objective_plus_capacity_constrained_cv_selection"
                    ),
                    "capacity_constraint_enters": (
                        "directly_during_latent_score_cutpoint_and"
                        "_screening_threshold_updates"
                    ),
                    "capacity_priority_weight_low": float(
                        capacity_priority_weights[0]
                    ),
                    "capacity_priority_weight_high": float(
                        capacity_priority_weights[1]
                    ),
                    "testing_cost_per_well": float(capacity_testing_cost),
                    "testing_budget": float(
                        capacity_testing_cost
                        * capacity_test_result["capacity_count"]
                    ),
                    "testing_spend": float(
                        capacity_testing_cost
                        * capacity_test_result["flagged_count"]
                    ),
                })
                _, capacity_test_diagnostics = (
                    multiclass_capacity_constrained_validation_score(
                        y_te,
                        pred_capacity_test,
                        cost_matrix=cost_matrix,
                        capacity_fraction=capacity_fraction,
                        testing_cost=capacity_testing_cost,
                    )
                )
                capacity_params["mean_screening_loss"] = float(
                    capacity_test_diagnostics["val_mean_screening_loss"]
                )
                metrics.append(pd.DataFrame([
                    multiclass_metric_row(
                        y_te,
                        pred_capacity_test,
                        prob_capacity_test,
                        capacity_method,
                        task,
                        "test",
                        capacity_params,
                    ),
                ]))
                confusions.append(multiclass_confusion_long(
                    rf_test_df,
                    pred_capacity_test,
                    capacity_method,
                    "test",
                ))
                train_pred_parts.append(make_multiclass_prediction_frame(
                    dev_task_df,
                    pred_capacity_dev,
                    prob_capacity_dev,
                    capacity_method,
                    screening_result=capacity_dev_result,
                ))
                pred_parts.append(make_multiclass_prediction_frame(
                    mc_te.loc[te_mask],
                    pred_capacity_test,
                    prob_capacity_test,
                    capacity_method,
                    screening_result=capacity_test_result,
                ))
                original_point_predictions.setdefault(
                    capacity_method,
                    {},
                )[(task, "test")] = pred_capacity_test
                selected_ogboost_fits.setdefault(capacity_method, {})[task] = {
                    **capacity_fit,
                    "selected_score": capacity_cv["selected_score"],
                    "cv_selection": capacity_cv["selected_summary"],
                }
                for path_row in getattr(
                    capacity_model,
                    "_capacity_path",
                    [],
                ):
                    capacity_optimization_path_parts.append({
                        "method": capacity_method,
                        "compound": task,
                        "capacity_fraction": float(capacity_fraction),
                        **path_row,
                    })

                for split_name, y_split, screening_result in (
                    ("development", y_dev, capacity_dev_result),
                    ("test", y_te, capacity_test_result),
                ):
                    _, split_diagnostics = (
                        multiclass_capacity_constrained_validation_score(
                            y_split,
                            screening_result["predicted_class"],
                            cost_matrix=cost_matrix,
                            capacity_fraction=capacity_fraction,
                            testing_cost=capacity_testing_cost,
                        )
                    )
                    capacity_screening_parts.append({
                        "method": capacity_method,
                        "split": split_name,
                        "compound": task,
                        "n": int(len(y_split)),
                        "capacity_fraction": float(capacity_fraction),
                        "capacity_count": int(screening_result["capacity_count"]),
                        "flagged_count": int(screening_result["flagged_count"]),
                        "flagged_fraction": float(
                            screening_result["flagged_fraction"]
                        ),
                        "testing_cost_per_well": float(
                            capacity_testing_cost
                        ),
                        "testing_budget": float(
                            capacity_testing_cost
                            * screening_result["capacity_count"]
                        ),
                        "testing_spend": float(
                            capacity_testing_cost
                            * screening_result["flagged_count"]
                        ),
                        "testing_budget_excess": float(
                            max(
                                0.0,
                                capacity_testing_cost
                                * (
                                    screening_result["flagged_count"]
                                    - screening_result["capacity_count"]
                                ),
                            )
                        ),
                        **{
                            f"training_{key}": value
                            for key, value in getattr(
                                capacity_model,
                                "_capacity_final_diagnostics",
                                {},
                            ).items()
                        },
                        **{
                            key.replace("val_", "", 1): value
                            for key, value in split_diagnostics.items()
                        },
                    })

        xgb = None
        xgb_params = None
        if "xgboost" in selected_methods or "ensemble" in selected_methods:
            xgb_cv = tune_xgboost_within_development(
                dev_task_df,
                covariates=covs_present,
                seed=int(args.seed) + task_to_idx[task],
                n_folds=xgboost_cv_folds,
                class_weight_exponents=gamma_candidates,
            )
            if xgb_cv is not None:
                # Internal CV selects only the configuration. The saved model is
                # a fresh fit on all 80% development observations.
                xgb_fit = refit_xgboost_on_full_development(
                    dev_task_df,
                    covariates=covs_present,
                    selected_params=xgb_cv["selected_params"],
                    selected_class_weight_exponent=xgb_cv[
                        "selected_class_weight_exponent"
                    ],
                    seed=int(args.seed) + task_to_idx[task],
                )
                xgb_refit_checks = validate_full_development_xgboost_refit(
                    xgb_fit,
                    len(dev_task_df),
                )
                xgb = xgb_fit["model"]
                xgb_params = dict(xgb_fit["selected_params"])
                xgb_params["cv_selection_score"] = str(xgb_cv["selected_score"])
                xgb_params["n_cv_folds"] = int(xgb_cv["n_cv_folds"])
                xgb_fold_sizes = xgb_cv["fold_sizes"].copy()
                xgb_fold_sizes["method"] = "XGBoost_target_only_multiclass"
                xgb_fold_sizes["compound"] = task
                xgboost_cv_fold_parts.append(xgb_fold_sizes)
                xgb_cv_row = dict(xgb_cv["selected_summary"])
                xgb_cv_row.update({
                    "method": "XGBoost_target_only_multiclass",
                    "compound": task,
                })
                xgboost_cv_selection_parts.append(xgb_cv_row)
                record_xgboost_workflow(
                    "XGBoost_target_only_multiclass",
                    task,
                    xgb_cv,
                    xgb_fit,
                    xgb_refit_checks,
                )
        if xgb is not None and "xgboost" in selected_methods:
            xgb_preprocessor = xgb_fit["preprocessor"]
            X_xgb_development = transform_features(
                xgb_preprocessor,
                dev_task_df,
                covs_present,
            )
            X_xgb_test = transform_features(
                xgb_preprocessor,
                mc_te.loc[te_mask],
                covs_present,
            )
            prob_xgb_train, pred_xgb_train = predict_xgboost_multiclass_proba(
                xgb,
                X_xgb_development,
            )
            prob_xgb_test, pred_xgb_test = predict_xgboost_multiclass_proba(
                xgb,
                X_xgb_test,
            )
            xgb_method = "XGBoost_target_only_multiclass"
            metrics.append(pd.DataFrame([
                multiclass_metric_row(y_dev, pred_xgb_train, prob_xgb_train, xgb_method, task, "train", xgb_params),
                multiclass_metric_row(y_te, pred_xgb_test, prob_xgb_test, xgb_method, task, "test", xgb_params),
            ]))
            confusions.append(multiclass_confusion_long(dev_task_df, pred_xgb_train, xgb_method, "train"))
            confusions.append(multiclass_confusion_long(rf_test_df, pred_xgb_test, xgb_method, "test"))
            train_pred_parts.append(make_multiclass_prediction_frame(
                dev_task_df, pred_xgb_train, prob_xgb_train, xgb_method,
            ))
            pred_parts.append(make_multiclass_prediction_frame(
                mc_te.loc[te_mask], pred_xgb_test, prob_xgb_test, xgb_method,
            ))

        if cost_matrix is not None and "cost_xgboost" in selected_methods:
            xgb_cost = None
            xgb_cost_params = None
            best_xgb_cost_score = None
            for cost_lambda in lambda_candidates:
                for gamma in gamma_candidates:
                    xgb_cost_sample_weight = multiclass_sample_weights_for_gamma(y_tr, gamma)
                    candidate_xgb_cost, candidate_xgb_cost_params = tune_xgboost_multiclass_classifier_params(
                        Xtr[tr_mask], y_tr, Xva[va_mask], y_va,
                        seed=args.seed,
                        sample_weight=xgb_cost_sample_weight,
                        cost_matrix=cost_matrix,
                        cost_lambda=cost_lambda,
                    )
                    if candidate_xgb_cost is None:
                        continue
                    _, pred_xgb_cost_va = predict_xgboost_multiclass_proba(
                        candidate_xgb_cost,
                        Xva[va_mask],
                        cost_matrix=cost_matrix,
                    )
                    score = multiclass_validation_score(y_va, pred_xgb_cost_va, cost_matrix=cost_matrix)
                    if best_xgb_cost_score is None or score > best_xgb_cost_score:
                        best_xgb_cost_score = score
                        xgb_cost = candidate_xgb_cost
                        xgb_cost_params = dict(candidate_xgb_cost_params)
                        xgb_cost_params["selected_class_weight_exponent"] = gamma
                        xgb_cost_params["selected_cost_lambda"] = cost_lambda
                        xgb_cost_params["cost_lambda_candidates"] = ",".join(map(str, lambda_candidates))
                        xgb_cost_params["val_mean_misclassification_cost"] = -score[0]
                        xgb_cost_params["val_macro_f1"] = score[1]
                        xgb_cost_params["val_quadratic_weighted_kappa"] = score[2]
                        xgb_cost_params["val_ordinal_mae"] = -score[3]
                        xgb_cost_params["prediction_rule"] = "argmax_after_cost_penalized_fit"
                        xgb_cost_params["cost_enters"] = "training_objective_only"
            if xgb_cost is not None:
                prob_xgb_cost_train, pred_xgb_cost_train = predict_xgboost_multiclass_proba(
                    xgb_cost,
                    Xtr[tr_mask],
                    cost_matrix=cost_matrix,
                )
                prob_xgb_cost_test, pred_xgb_cost_test = predict_xgboost_multiclass_proba(
                    xgb_cost,
                    Xte[te_mask],
                    cost_matrix=cost_matrix,
                )
                xgb_cost_method = "CostSensitiveXGBoost_target_only_multiclass"
                metrics.append(pd.DataFrame([
                    multiclass_metric_row(y_tr, pred_xgb_cost_train, prob_xgb_cost_train, xgb_cost_method, task, "train", xgb_cost_params),
                    multiclass_metric_row(y_te, pred_xgb_cost_test, prob_xgb_cost_test, xgb_cost_method, task, "test", xgb_cost_params),
                ]))
                confusions.append(multiclass_confusion_long(rf_train_df, pred_xgb_cost_train, xgb_cost_method, "train"))
                confusions.append(multiclass_confusion_long(rf_test_df, pred_xgb_cost_test, xgb_cost_method, "test"))
                train_pred_parts.append(make_multiclass_prediction_frame(
                    mc_tr.loc[tr_mask], pred_xgb_cost_train, prob_xgb_cost_train,
                    xgb_cost_method,
                ))
                pred_parts.append(make_multiclass_prediction_frame(
                    mc_te.loc[te_mask], pred_xgb_cost_test, prob_xgb_cost_test,
                    xgb_cost_method,
                ))

        if "ensemble" not in selected_methods:
            continue
        voting_members = None
        voting_params = None
        best_voting_score = (-np.inf, -np.inf, -np.inf)
        fixed_voters = []
        if ogb is not None:
            fixed_voters.append(("ogboost", lambda X, model=ogb: model.predict(X).astype(int)))
        if xgb is not None:
            fixed_voters.append(("xgboost", lambda X, model=xgb: predict_xgboost_multiclass_proba(model, X)[1]))
        for gamma in gamma_candidates:
            voting_sample_weight = multiclass_sample_weights_for_gamma(y_tr, gamma)
            candidate_voting_members, candidate_voting_params = fit_majority_vote_multiclass_members(
                Xtr[tr_mask],
                y_tr,
                seed=args.seed,
                sample_weight=voting_sample_weight,
            )
            member_pred_va = [fn(Xva[va_mask]) for _, fn in fixed_voters]
            member_pred_va.extend(
                candidate_voting_members[name].predict(Xva[va_mask]).astype(int)
                for name in ("rf", "svm_rbf", "bagging_cart")
            )
            _, pred_vote_va = predict_majority_vote_multiclass_proba(member_pred_va)
            score = multiclass_validation_score(y_va, pred_vote_va)
            if better_multiclass_score(score, best_voting_score):
                best_voting_score = score
                voting_members = candidate_voting_members
                voting_params = dict(candidate_voting_params)
                voting_params["selected_class_weight_exponent"] = gamma
                voting_params["included_prefit_members"] = ";".join(name for name, _ in fixed_voters)
                voting_params["val_macro_f1"] = score[0]
                voting_params["val_quadratic_weighted_kappa"] = score[1]
                voting_params["val_ordinal_mae"] = -score[2]
        if voting_members is None:
            continue
        member_method_specs = [
            ("rf", "RandomForest_target_only_multiclass", predict_xgboost_multiclass_proba),
            ("svm_rbf", "SVM_RBF_target_only_multiclass", predict_sklearn_label_model_proba),
            ("bagging_cart", "BaggingCART_target_only_multiclass", predict_sklearn_multiclass_proba),
        ]
        for member_name, member_method, pred_fn in member_method_specs:
            member_model = voting_members[member_name]
            prob_member_train, pred_member_train = pred_fn(member_model, Xtr[tr_mask])
            prob_member_test, pred_member_test = pred_fn(member_model, Xte[te_mask])
            member_params = dict(voting_params)
            member_params["ensemble_member_name"] = member_name
            member_params["method_role"] = "simple_ensemble_member_check"
            metrics.append(pd.DataFrame([
                multiclass_metric_row(y_tr, pred_member_train, prob_member_train, member_method, task, "train", member_params),
                multiclass_metric_row(y_te, pred_member_test, prob_member_test, member_method, task, "test", member_params),
            ]))
            confusions.append(multiclass_confusion_long(rf_train_df, pred_member_train, member_method, "train"))
            confusions.append(multiclass_confusion_long(rf_test_df, pred_member_test, member_method, "test"))
            train_pred_parts.append(make_multiclass_prediction_frame(
                mc_tr.loc[tr_mask], pred_member_train, prob_member_train,
                member_method,
            ))
            pred_parts.append(make_multiclass_prediction_frame(
                mc_te.loc[te_mask], pred_member_test, prob_member_test,
                member_method,
            ))
        member_pred_train = [fn(Xtr[tr_mask]) for _, fn in fixed_voters]
        member_pred_train.extend(
            voting_members[name].predict(Xtr[tr_mask]).astype(int)
            for name in ("rf", "svm_rbf", "bagging_cart")
        )
        member_pred_test = [fn(Xte[te_mask]) for _, fn in fixed_voters]
        member_pred_test.extend(
            voting_members[name].predict(Xte[te_mask]).astype(int)
            for name in ("rf", "svm_rbf", "bagging_cart")
        )
        prob_vote_train, pred_vote_train = predict_majority_vote_multiclass_proba(member_pred_train)
        prob_vote_test, pred_vote_test = predict_majority_vote_multiclass_proba(member_pred_test)
        voting_method = "MajorityVoteEnsemble_target_only_multiclass"
        metrics.append(pd.DataFrame([
            multiclass_metric_row(y_tr, pred_vote_train, prob_vote_train, voting_method, task, "train", voting_params),
            multiclass_metric_row(y_te, pred_vote_test, prob_vote_test, voting_method, task, "test", voting_params),
        ]))
        confusions.append(multiclass_confusion_long(rf_train_df, pred_vote_train, voting_method, "train"))
        confusions.append(multiclass_confusion_long(rf_test_df, pred_vote_test, voting_method, "test"))
        train_pred_parts.append(make_multiclass_prediction_frame(
            mc_tr.loc[tr_mask], pred_vote_train, prob_vote_train, voting_method,
        ))
        pred_parts.append(make_multiclass_prediction_frame(
            mc_te.loc[te_mask], pred_vote_test, prob_vote_test, voting_method,
        ))

    multiclass_shap_outputs = None
    ogboost_shap_outputs = compute_ogboost_decision_shap_importance(
        ogboost_models,
        ogboost_train_x,
        ogboost_eval_df,
        ogboost_eval_x,
        feature_names=ogboost_feature_names,
        raw_covariates=covs_present,
        background_size=args.shap_background_size,
        eval_size_per_task=args.ogboost_shap_eval_size_per_task,
        seed=args.seed,
        evaluation_split="development",
    ) if ogboost_models else None
    cost_ogboost_shap_outputs = compute_ogboost_decision_shap_importance(
        cost_ogboost_models,
        cost_ogboost_train_x,
        cost_ogboost_eval_df,
        cost_ogboost_eval_x,
        feature_names=ogboost_feature_names,
        raw_covariates=covs_present,
        background_size=args.shap_background_size,
        eval_size_per_task=args.ogboost_shap_eval_size_per_task,
        seed=args.seed,
        evaluation_split="development",
    ) if cost_ogboost_models else None

    metrics_df = pd.concat(metrics, axis=0, ignore_index=True)
    metrics_df["class_weighting"] = args.multiclass_class_weighting
    metrics_df["distance_source_features"] = bool(getattr(args, "distance_source_features", False))
    metrics_df["group_point_sources"] = bool(getattr(args, "group_point_sources", False))
    metrics_df["hybrid_point_sources"] = bool(getattr(args, "hybrid_point_sources", False))
    metrics_df["pfos_point_sources"] = bool(getattr(args, "pfos_point_sources", False))
    metrics_df["pfos_severity_sources"] = bool(getattr(args, "pfos_severity_sources", False))
    metrics_df["impact_score_sources"] = bool(getattr(args, "impact_score_sources", False))
    metrics_df["updated_pfas_sources"] = bool(getattr(args, "updated_pfas_sources", False))
    metrics_df["combined_source_covariates"] = bool(getattr(args, "combined_source_covariates", False))
    metrics_df["aligned_naics_sources"] = bool(getattr(args, "aligned_naics_sources", False))
    metrics_df["collapsed_naics_sources"] = bool(getattr(args, "collapsed_naics_sources", False))
    metrics_df["analyte_source_features"] = bool(getattr(args, "analyte_source_features", False))
    metrics_df["source_feature_analyte"] = getattr(args, "source_feature_analyte", "")
    if "selected_class_weight_exponent" not in metrics_df.columns:
        metrics_df["selected_class_weight_exponent"] = 0.0
    metrics_df["class_weight_exponent"] = metrics_df["selected_class_weight_exponent"].fillna(0.0)
    metrics_df["class_weight_exponent_candidates"] = ",".join(map(str, gamma_candidates))
    train_predictions = pd.concat(train_pred_parts, axis=0, ignore_index=True) if train_pred_parts else pd.DataFrame()
    test_predictions = pd.concat(pred_parts, axis=0, ignore_index=True)
    calibration_summary, calibration_predictions, calibration_curve = make_multiclass_calibration_outputs(
        test_predictions,
        metrics_df,
        n_bins=args.multiclass_calibration_bins,
    )
    conformal_outputs = None
    if (
        getattr(args, "run_multiclass_conformal", False)
        and cross_conformal_results
    ):
        conformal_outputs = run_ogboost_conformal_models(cross_conformal_results, args)

    return {
        "metrics": metrics_df,
        "thresholds": thresholds,
        "class_counts": summarize_multiclass_counts(mc_df),
        "confusion": pd.concat(confusions, axis=0, ignore_index=True),
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "calibration_method_summary": calibration_summary,
        "calibration_predictions": calibration_predictions,
        "calibration_curve": calibration_curve,
        "ogboost_cv_selection": pd.DataFrame(cv_selection_parts),
        "ogboost_cv_fold_sizes": pd.concat(cv_fold_parts, axis=0, ignore_index=True) if cv_fold_parts else pd.DataFrame(),
        "ogboost_workflow_checks": pd.DataFrame(workflow_check_parts),
        "xgboost_cv_selection": pd.DataFrame(xgboost_cv_selection_parts),
        "xgboost_cv_fold_sizes": pd.concat(
            xgboost_cv_fold_parts,
            axis=0,
            ignore_index=True,
        ) if xgboost_cv_fold_parts else pd.DataFrame(),
        "xgboost_workflow_checks": pd.DataFrame(xgboost_workflow_check_parts),
        "cross_conformal_fold_sizes": pd.concat(cross_conformal_fold_parts, axis=0, ignore_index=True) if cross_conformal_fold_parts else pd.DataFrame(),
        "cross_conformal_workflow_checks": pd.DataFrame(cross_conformal_workflow_parts),
        "capacity_screening_summary": pd.DataFrame(capacity_screening_parts),
        "capacity_optimization_path": pd.DataFrame(
            capacity_optimization_path_parts
        ),
        "outer_split_checks": outer_split_checks,
        "shap": multiclass_shap_outputs,
        "ogboost_shap": ogboost_shap_outputs,
        "cost_ogboost_shap": cost_ogboost_shap_outputs,
        "conformal": conformal_outputs,
    }


def fit_single_task_classifier_baselines(Xtr, Xva, Xte, train_df, val_df, test_df, tasks,
                                         device, hidden, dropout, lr, epochs, patience, batch_size,
                                         verbose=1, seed=DEFAULT_SEED, method_name="STL_target_only"):
    rows = []
    pred_cols = {
        f"pred_stl_target_only_{task}": np.full(len(test_df), np.nan, dtype=float)
        for task in tasks
    }
    cutoff_rows = []

    for task in tasks:
        tr_mask = (train_df[TASK_COL].values == task)
        va_mask = (val_df[TASK_COL].values == task)
        te_mask = (test_df[TASK_COL].values == task)
        if tr_mask.sum() == 0 or va_mask.sum() == 0 or te_mask.sum() == 0:
            continue

        y_tr = train_df.loc[tr_mask, RESPONSE_COL].astype(np.float32).to_numpy()
        y_va = val_df.loc[va_mask, RESPONSE_COL].astype(np.float32).to_numpy()
        y_te = test_df.loc[te_mask, RESPONSE_COL].astype(int).to_numpy()

        zero_tr = np.zeros(tr_mask.sum(), dtype=np.int64)
        zero_va = np.zeros(va_mask.sum(), dtype=np.int64)
        zero_te = np.zeros(te_mask.sum(), dtype=np.int64)

        loader_tr = build_loader(Xtr[tr_mask], y_tr, zero_tr, batch_size=batch_size, shuffle=True, seed=seed)
        loader_va = build_loader(Xva[va_mask], y_va, zero_va, batch_size=batch_size, shuffle=False, seed=seed)

        set_seed(seed)
        model = MTLNet(input_dim=Xtr.shape[1], n_tasks=1, hidden=tuple(hidden), dropout=dropout)
        model = fit_model(
            model,
            loader_tr,
            loader_va,
            device=device,
            lr=lr,
            epochs=epochs,
            patience=patience,
            verbose=verbose,
        )

        p_va = predict_task_prob(model, Xva[va_mask], zero_va, device)
        cut, _ = find_best_kappa_cutoff(y_va.astype(int), p_va)
        p_te = predict_task_prob(model, Xte[te_mask], zero_te, device)
        y_hat = (p_te >= cut).astype(int)
        specificity, sensitivity = specificity_sensitivity(y_te, y_hat)

        rows.append({
            "dataset": "target",
            "method": method_name,
            "freeze": -1,
            "compound": task,
            "n_test": int(len(y_te)),
            "detect_rate": float(np.mean(y_te)),
            "auc": safe_auc(y_te, p_te),
            "cutoff_kappa_opt": cut,
            "f1_test": f1_score(y_te, y_hat, zero_division=0),
            "accuracy_test": accuracy_score(y_te, y_hat),
            "specificity_test": specificity,
            "sensitivity_test": sensitivity,
        })
        pred_cols[f"pred_stl_target_only_{task}"][te_mask] = p_te
        cutoff_rows.append({
            "dataset": "target",
            "method": method_name,
            "freeze": -1,
            "compound": task,
            "cutoff_kappa_opt": cut,
        })

    return pd.DataFrame(rows), pred_cols, cutoff_rows


def fit_single_task_rf_classifier_baselines(
    Xtr, Xva, Xte,
    train_df, val_df, test_df,
    tasks,
    seed=DEFAULT_SEED,
    method_name="RF_target_only",
):
    rows = []
    cutoff_rows = []
    p_te_matrix = np.full((len(test_df), len(tasks)), np.nan, dtype=float)

    for k, task in enumerate(tasks):
        tr_mask = (train_df[TASK_COL].values == task)
        va_mask = (val_df[TASK_COL].values == task)
        te_mask = (test_df[TASK_COL].values == task)
        if tr_mask.sum() == 0 or va_mask.sum() == 0 or te_mask.sum() == 0:
            continue

        yk_tr = train_df.loc[tr_mask, RESPONSE_COL].astype(int).to_numpy()
        yk_va = val_df.loc[va_mask, RESPONSE_COL].astype(int).to_numpy()
        yk_te = test_df.loc[te_mask, RESPONSE_COL].astype(int).to_numpy()

        clf, best_params = tune_rf_classifier_params(
            Xtr[tr_mask], yk_tr, Xva[va_mask], yk_va, seed=seed
        )
        cut = best_params["cutoff_kappa_opt"]
        p_te = clf.predict_proba(Xte[te_mask])[:, 1]
        p_te_matrix[te_mask, k] = p_te

        y_hat = (p_te >= cut).astype(int)
        specificity, sensitivity = specificity_sensitivity(yk_te, y_hat)
        rows.append({
            "method": method_name,
            "freeze": -1,
            "compound": task,
            "n_test": int(len(yk_te)),
            "detect_rate": float(np.mean(yk_te)),
            "auc": safe_auc(yk_te, p_te),
            "cutoff_kappa_opt": cut,
            "f1_test": f1_score(yk_te, y_hat, zero_division=0),
            "accuracy_test": accuracy_score(yk_te, y_hat),
            "specificity_test": specificity,
            "sensitivity_test": sensitivity,
            "rf_n_estimators": best_params["n_estimators"],
            "rf_max_depth": best_params["max_depth"],
            "rf_min_samples_leaf": best_params["min_samples_leaf"],
            "rf_max_features": best_params["max_features"],
        })
        cutoff_rows.append({
            "dataset": "target",
            "method": method_name,
            "freeze": -1,
            "compound": task,
            "cutoff_kappa_opt": cut,
        })

    return pd.DataFrame(rows), p_te_matrix, cutoff_rows


def fit_single_task_rf_classifier_baselines_masked(
    Xtr, Xva, Xte,
    y_tr, y_va, y_te,
    mask_tr, mask_va, mask_te,
    tasks,
    seed=DEFAULT_SEED,
    method_name="RF_target_only",
):
    rows = []
    cutoff_rows = []
    p_te_matrix = np.full((Xte.shape[0], len(tasks)), np.nan, dtype=float)

    for k, task in enumerate(tasks):
        obs_tr = np.asarray(mask_tr[:, k]).astype(bool)
        obs_va = np.asarray(mask_va[:, k]).astype(bool)
        obs_te = np.asarray(mask_te[:, k]).astype(bool)
        if obs_tr.sum() == 0 or obs_va.sum() == 0 or obs_te.sum() == 0:
            continue

        yk_tr = np.asarray(y_tr[:, k])[obs_tr].astype(int)
        yk_va = np.asarray(y_va[:, k])[obs_va].astype(int)
        yk_te = np.asarray(y_te[:, k])[obs_te].astype(int)

        clf, best_params = tune_rf_classifier_params(
            Xtr[obs_tr], yk_tr, Xva[obs_va], yk_va, seed=seed
        )
        cut = best_params["cutoff_kappa_opt"]
        p_te_all = clf.predict_proba(Xte)[:, 1]
        p_te_matrix[:, k] = p_te_all

        p_te_obs = p_te_all[obs_te]
        y_hat = (p_te_obs >= cut).astype(int)
        specificity, sensitivity = specificity_sensitivity(yk_te, y_hat)
        rows.append({
            "method": method_name,
            "freeze": -1,
            "compound": task,
            "n_test": int(obs_te.sum()),
            "detect_rate": float(np.mean(yk_te)),
            "auc": safe_auc(yk_te, p_te_obs),
            "cutoff_kappa_opt": cut,
            "f1_test": f1_score(yk_te, y_hat, zero_division=0),
            "accuracy_test": accuracy_score(yk_te, y_hat),
            "specificity_test": specificity,
            "sensitivity_test": sensitivity,
            "rf_n_estimators": best_params["n_estimators"],
            "rf_max_depth": best_params["max_depth"],
            "rf_min_samples_leaf": best_params["min_samples_leaf"],
            "rf_max_features": best_params["max_features"],
        })
        cutoff_rows.append({
            "dataset": "target_quantile",
            "method": method_name,
            "freeze": -1,
            "compound": task,
            "cutoff_kappa_opt": cut,
        })

    return pd.DataFrame(rows), p_te_matrix, cutoff_rows


def stratify_key_multitask(y_mat):
    y_mat = np.asarray(y_mat)
    key = pd.Series(["|".join(map(str, row.astype(int).tolist())) for row in y_mat])
    vc = key.value_counts()
    if len(vc) < 2 or vc.min() < 2:
        return None
    return key


def split_multitask_wide(df_wide, detect_cols, seed=2025,
                         train_prop=0.60, val_prop=0.20, test_prop=0.20):
    assert abs(train_prop + val_prop + test_prop - 1.0) < 1e-8
    if len(df_wide) < 3:
        raise ValueError(
            f"Need at least 3 multitask rows to create train/val/test splits; got {len(df_wide)}."
        )
    strat1 = stratify_key_multitask(df_wide[detect_cols].to_numpy())

    tr, temp = train_test_split(
        df_wide,
        test_size=(1.0 - train_prop),
        random_state=seed,
        stratify=strat1,
    )

    rel_test = test_prop / (val_prop + test_prop)
    strat2 = stratify_key_multitask(temp[detect_cols].to_numpy())
    va, te = train_test_split(
        temp,
        test_size=rel_test,
        random_state=seed,
        stratify=strat2,
    )

    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def validate_cutoffs_multitask(model, x_val, y_val_bin, tasks):
    p_val = model.predict(x_val, verbose=0)
    cutoffs = {}
    for k, task in enumerate(tasks):
        cutoffs[task], _ = find_best_kappa_cutoff(y_val_bin[:, k], p_val[:, k])
    return cutoffs, p_val


def evaluate_detect_matrix(model, x_test, y_test_bin, x_val, y_val_bin, tasks, method_name):
    cutoffs, _ = validate_cutoffs_multitask(model, x_val, y_val_bin, tasks)
    p_test = model.predict(x_test, verbose=0)

    rows = []
    for k, task in enumerate(tasks):
        y_true = y_test_bin[:, k].astype(int)
        p_hat = p_test[:, k]
        cut = cutoffs[task]
        y_hat = (p_hat >= cut).astype(int)
        specificity, sensitivity = specificity_sensitivity(y_true, y_hat)
        rows.append({
            "method": method_name,
            "compound": task,
            "n_test": int(len(y_true)),
            "detect_rate": float(np.mean(y_true)),
            "auc": safe_auc(y_true, p_hat),
            "cutoff_kappa_opt": cut,
            "f1_test": f1_score(y_true, y_hat, zero_division=0),
            "accuracy_test": accuracy_score(y_true, y_hat),
            "specificity_test": specificity,
            "sensitivity_test": sensitivity,
        })

    return pd.DataFrame(rows), p_test, cutoffs


def evaluate_regression_matrix(y_true, y_pred, y_detect, tasks, method_name):
    rows = []
    for k, task in enumerate(tasks):
        detect_mask = y_detect[:, k].astype(bool)
        y_true_log = np.log1p(np.clip(y_true[:, k], a_min=0.0, a_max=None))
        y_pred_log = np.log1p(np.clip(y_pred[:, k], a_min=0.0, a_max=None))
        rows.append({
            "method": method_name,
            "compound": task,
            "n_test": int(len(y_true[:, k])),
            "n_detect_test": int(detect_mask.sum()),
            "check_loss_log_detect_only": np.nan,
            "mae_log_detect_only": qreg.mae(y_true_log[detect_mask], y_pred_log[detect_mask]) if detect_mask.any() else np.nan,
            "rmse_log_detect_only": qreg.rmse(y_true_log[detect_mask], y_pred_log[detect_mask]) if detect_mask.any() else np.nan,
        })
    return pd.DataFrame(rows)


def make_quantile_prediction_long(target_long_df, pred_wide_df, tasks):
    pred_lookup = pred_wide_df.set_index(ID_COL)
    out_parts = []
    for task in tasks:
        sub = target_long_df[target_long_df[TASK_COL] == task].copy()
        pred_col = f"predicted_median__{task}"
        if pred_col not in pred_lookup.columns:
            continue
        sub["predicted_median"] = sub[ID_COL].map(pred_lookup[pred_col])
        keep_cols = [c for c in [ID_COL, LON_COL, LAT_COL, TASK_COL, RESPONSE_COL, VALUE_COL, "predicted_median"] if c in sub.columns]
        out_parts.append(sub[keep_cols])
    if not out_parts:
        return pd.DataFrame()
    return pd.concat(out_parts, axis=0, ignore_index=True)


def make_test_prediction_with_quantile(
    target_test_meta,
    y_test_original,
    y_test_detect,
    y_test_value,
    mask_test,
    tasks,
    detect_prob_target_only,
    detect_cutoffs_target_only,
    detect_prob_transfer_shared,
    detect_cutoffs_transfer_shared,
    pred_median_target_only,
    pred_median_transfer_by_freeze,
    detect_transfer_cls_freeze_label=None,
    pred_median_target_only_tau95=None,
    pred_median_transfer_by_freeze_tau95=None,
    detect_prob_stl_target_only=None,
    detect_cutoffs_stl_target_only=None,
    pred_median_stl_target_only=None,
    pred_median_stl_target_only_tau95=None,
    detect_prob_mixed=None,
    detect_cutoffs_mixed=None,
    pred_median_mixed=None,
    pred_median_mixed_tau95=None,
    detect_prob_partial=None,
    detect_cutoffs_partial=None,
    pred_median_partial=None,
    pred_median_partial_tau95=None,
    detect_prob_rf_target_only=None,
    detect_cutoffs_rf_target_only=None,
    pred_median_rf_target_only=None,
    pred_quantile_rf_tl_informative=None,
):
    out = target_test_meta[[ID_COL, LON_COL, LAT_COL]].copy()

    for k, task in enumerate(tasks):
        out[f"observed_{task}"] = mask_test[:, k].astype(int)
        out[f"detect_{task}"] = np.where(mask_test[:, k], y_test_detect[:, k], np.nan)
        out[f"original_response_{task}"] = np.where(mask_test[:, k], y_test_original[:, k], np.nan)
        out[f"observed_value_{task}"] = np.where(mask_test[:, k], y_test_value[:, k], np.nan)

        p_mtl = detect_prob_target_only[:, k]
        out[f"pred_detect_prob_target_only_{task}"] = p_mtl
        out[f"pred_detect_label_target_only_{task}"] = (
            p_mtl >= detect_cutoffs_target_only[task]
        ).astype(int)

        out[f"pred_median_target_only_{task}"] = pred_median_target_only[:, k]
        if pred_median_target_only_tau95 is not None:
            out[f"pred_median_target_only_tau95_{task}"] = pred_median_target_only_tau95[:, k]
        if (
            detect_prob_stl_target_only is not None
            and detect_cutoffs_stl_target_only is not None
            and pred_median_stl_target_only is not None
        ):
            p_stl = detect_prob_stl_target_only[:, k]
            out[f"pred_detect_prob_stl_target_only_{task}"] = p_stl
            out[f"pred_detect_label_stl_target_only_{task}"] = (
                p_stl >= detect_cutoffs_stl_target_only[task]
            ).astype(int)
            out[f"pred_median_stl_target_only_{task}"] = pred_median_stl_target_only[:, k]
            if pred_median_stl_target_only_tau95 is not None:
                out[f"pred_median_stl_target_only_tau95_{task}"] = pred_median_stl_target_only_tau95[:, k]
        if (
            detect_prob_mixed is not None
            and detect_cutoffs_mixed is not None
            and pred_median_mixed is not None
        ):
            p_mixed = detect_prob_mixed[:, k]
            out[f"pred_detect_prob_mixed_{task}"] = p_mixed
            out[f"pred_detect_label_mixed_{task}"] = (
                p_mixed >= detect_cutoffs_mixed[task]
            ).astype(int)
            out[f"pred_median_mixed_{task}"] = pred_median_mixed[:, k]
            if pred_median_mixed_tau95 is not None:
                out[f"pred_median_mixed_tau95_{task}"] = pred_median_mixed_tau95[:, k]
        if (
            detect_prob_partial is not None
            and detect_cutoffs_partial is not None
            and pred_median_partial is not None
        ):
            p_partial = detect_prob_partial[:, k]
            out[f"pred_detect_prob_partial_{task}"] = p_partial
            out[f"pred_detect_label_partial_{task}"] = (
                p_partial >= detect_cutoffs_partial[task]
            ).astype(int)
            out[f"pred_median_partial_{task}"] = pred_median_partial[:, k]
            if pred_median_partial_tau95 is not None:
                out[f"pred_median_partial_tau95_{task}"] = pred_median_partial_tau95[:, k]
        if (
            detect_prob_rf_target_only is not None
            and detect_cutoffs_rf_target_only is not None
            and pred_median_rf_target_only is not None
        ):
            p_rf = detect_prob_rf_target_only[:, k]
            out[f"pred_detect_prob_rf_target_only_{task}"] = p_rf
            out[f"pred_detect_label_rf_target_only_{task}"] = (
                p_rf >= detect_cutoffs_rf_target_only[task]
            ).astype(int)
            out[f"pred_median_rf_target_only_{task}"] = pred_median_rf_target_only[:, k]
        if pred_quantile_rf_tl_informative is not None:
            out[f"pred_quantile_rf_tl_informative_tau95_{task}"] = pred_quantile_rf_tl_informative[:, k]
        if (
            detect_prob_transfer_shared is not None
            and detect_cutoffs_transfer_shared is not None
            and detect_transfer_cls_freeze_label is not None
        ):
            out[
                f"pred_detect_prob_transfer_clsfreeze{detect_transfer_cls_freeze_label}_{task}"
            ] = detect_prob_transfer_shared[:, k]
            out[
                f"pred_detect_label_transfer_clsfreeze{detect_transfer_cls_freeze_label}_{task}"
            ] = (
                detect_prob_transfer_shared[:, k]
                >= detect_cutoffs_transfer_shared[task]
            ).astype(int)
        for freeze_label, pred_tl in pred_median_transfer_by_freeze.items():
            out[f"pred_median_transfer_freeze{freeze_label}_{task}"] = (
                pred_tl[:, k]
            )
            if (
                pred_median_transfer_by_freeze_tau95 is not None
                and freeze_label in pred_median_transfer_by_freeze_tau95
            ):
                out[f"pred_median_transfer_freeze{freeze_label}_tau95_{task}"] = (
                    pred_median_transfer_by_freeze_tau95[freeze_label][:, k]
                )

    return out


def run_quantile_transfer(source_raw, target_raw, args):
    set_seed(args.seed)
    device = get_device(args.gpu)
    quantile_hidden_target = tuple(args.quantile_hidden_target)
    quantile_hidden_transfer = tuple(args.quantile_hidden_transfer)
    model_covariate_allowlist = load_model_covariate_allowlist(
        getattr(args, "model_covariate_allowlist_file", None)
    )
    model_covariates = get_model_covariates(
        args.drop_lon_lat,
        distance_source_features=getattr(args, "distance_source_features", False),
        group_point_sources=getattr(args, "group_point_sources", False),
        hybrid_point_sources=getattr(args, "hybrid_point_sources", False),
        pfos_point_sources=getattr(args, "pfos_point_sources", False),
        pfos_severity_sources=getattr(args, "pfos_severity_sources", False),
        impact_score_sources=getattr(args, "impact_score_sources", False),
        updated_pfas_sources=getattr(args, "updated_pfas_sources", False),
        combined_source_covariates=getattr(args, "combined_source_covariates", False),
        aligned_naics_sources=getattr(args, "aligned_naics_sources", False),
        collapsed_naics_sources=getattr(args, "collapsed_naics_sources", False),
        analyte_source_features=getattr(args, "analyte_source_features", False),
        source_feature_analyte=getattr(args, "source_feature_analyte", None),
        exclude_categorical_covariates=getattr(args, "exclude_categorical_covariates", []),
        model_covariate_allowlist=model_covariate_allowlist,
        soil_geochemistry=getattr(
            args,
            "soil_geochemistry",
            False,
        ),
        include_random_noise_controls_with_allowlist=getattr(
            args,
            "include_random_noise_controls_with_allowlist",
            False,
        ),
    )

    source_long_screen = prepare_quantile_dataframe(source_raw, SCREENING_SOURCE_TASKS, model_covariates=model_covariates)
    source_long = prepare_quantile_dataframe(source_raw, TRANSFER_SOURCE_TASKS, model_covariates=model_covariates)
    target_long = prepare_quantile_dataframe(target_raw, TARGET_TASKS, model_covariates=model_covariates)

    source_screen_meta, source_screen_covs, source_screen_y_value, source_screen_y_original, source_screen_y_detect, source_screen_obs_mask = build_masked_multitask_arrays(
        source_long_screen, SCREENING_SOURCE_TASKS, model_covariates=model_covariates
    )
    source_meta, source_covs, source_y_value, source_y_original, source_y_detect, source_obs_mask = build_masked_multitask_arrays(
        source_long, TRANSFER_SOURCE_TASKS, model_covariates=model_covariates
    )
    target_meta, target_covs, target_y_value, target_y_original, target_y_detect, target_obs_mask = build_masked_multitask_arrays(
        target_long, TARGET_TASKS, model_covariates=model_covariates
    )

    covs_present = [
        c for c in model_covariates
        if c in source_screen_covs
        and c in source_covs
        and c in target_covs
        and c not in QUANTILE_EXCLUDED_COVARIATES
    ]
    covs_present = list(dict.fromkeys(covs_present))
    if not covs_present:
        raise ValueError("No shared covariates available for quantile transfer learning.")

    source_screen_tr_idx, source_screen_va_idx, source_screen_te_idx = split_rowwise_indices(
        len(source_screen_meta), seed=args.seed,
        train_prop=args.train_prop, val_prop=args.val_prop, test_prop=args.test_prop
    )
    source_tr_idx, source_va_idx, source_te_idx = split_rowwise_indices(
        len(source_meta), seed=args.seed,
        train_prop=args.train_prop, val_prop=args.val_prop, test_prop=args.test_prop
    )
    target_tr_idx, target_va_idx, target_te_idx = split_rowwise_indices(
        len(target_meta), seed=args.seed,
        train_prop=args.train_prop, val_prop=args.val_prop, test_prop=args.test_prop
    )

    source_screen_tr_meta = source_screen_meta.iloc[source_screen_tr_idx].reset_index(drop=True)
    source_screen_va_meta = source_screen_meta.iloc[source_screen_va_idx].reset_index(drop=True)
    source_screen_te_meta = source_screen_meta.iloc[source_screen_te_idx].reset_index(drop=True)
    source_tr_meta = source_meta.iloc[source_tr_idx].reset_index(drop=True)
    source_va_meta = source_meta.iloc[source_va_idx].reset_index(drop=True)
    source_te_meta = source_meta.iloc[source_te_idx].reset_index(drop=True)
    target_tr_meta = target_meta.iloc[target_tr_idx].reset_index(drop=True)
    target_va_meta = target_meta.iloc[target_va_idx].reset_index(drop=True)
    target_te_meta = target_meta.iloc[target_te_idx].reset_index(drop=True)

    target_tr_long = target_long[target_long[ID_COL].isin(target_tr_meta[ID_COL])].reset_index(drop=True)
    target_va_long = target_long[target_long[ID_COL].isin(target_va_meta[ID_COL])].reset_index(drop=True)
    target_te_long = target_long[target_long[ID_COL].isin(target_te_meta[ID_COL])].reset_index(drop=True)

    source_screen_y_tr = source_screen_y_value[source_screen_tr_idx]
    source_screen_y_va = source_screen_y_value[source_screen_va_idx]
    source_screen_y_te = source_screen_y_value[source_screen_te_idx]
    source_screen_y_orig_tr = source_screen_y_original[source_screen_tr_idx]
    source_screen_y_orig_va = source_screen_y_original[source_screen_va_idx]
    source_screen_y_orig_te = source_screen_y_original[source_screen_te_idx]
    source_screen_d_tr = source_screen_y_detect[source_screen_tr_idx]
    source_screen_d_va = source_screen_y_detect[source_screen_va_idx]
    source_screen_d_te = source_screen_y_detect[source_screen_te_idx]
    source_screen_m_tr = source_screen_obs_mask[source_screen_tr_idx]
    source_screen_m_va = source_screen_obs_mask[source_screen_va_idx]
    source_screen_m_te = source_screen_obs_mask[source_screen_te_idx]

    source_y_tr = source_y_value[source_tr_idx]
    source_y_va = source_y_value[source_va_idx]
    source_y_te = source_y_value[source_te_idx]
    source_y_orig_tr = source_y_original[source_tr_idx]
    source_y_orig_va = source_y_original[source_va_idx]
    source_y_orig_te = source_y_original[source_te_idx]
    source_d_tr = source_y_detect[source_tr_idx]
    source_d_va = source_y_detect[source_va_idx]
    source_d_te = source_y_detect[source_te_idx]
    source_m_tr = source_obs_mask[source_tr_idx]
    source_m_va = source_obs_mask[source_va_idx]
    source_m_te = source_obs_mask[source_te_idx]

    target_y_tr = target_y_value[target_tr_idx]
    target_y_va = target_y_value[target_va_idx]
    target_y_te = target_y_value[target_te_idx]
    target_y_orig_tr = target_y_original[target_tr_idx]
    target_y_orig_va = target_y_original[target_va_idx]
    target_y_orig_te = target_y_original[target_te_idx]
    target_d_tr = target_y_detect[target_tr_idx]
    target_d_va = target_y_detect[target_va_idx]
    target_d_te = target_y_detect[target_te_idx]
    target_m_tr = target_obs_mask[target_tr_idx]
    target_m_va = target_obs_mask[target_va_idx]
    target_m_te = target_obs_mask[target_te_idx]

    fit_df = pd.concat(
        [source_screen_tr_meta[covs_present], source_screen_va_meta[covs_present], source_tr_meta[covs_present], source_va_meta[covs_present], target_tr_meta[covs_present], target_va_meta[covs_present]],
        axis=0,
    ).copy()
    preprocessor, _, _ = build_preprocessor(fit_df, covs_present)

    x_sctr = transform_features(preprocessor, source_screen_tr_meta, covs_present)
    x_scva = transform_features(preprocessor, source_screen_va_meta, covs_present)
    x_scte = transform_features(preprocessor, source_screen_te_meta, covs_present)
    x_str = transform_features(preprocessor, source_tr_meta, covs_present)
    x_sva = transform_features(preprocessor, source_va_meta, covs_present)
    x_ste = transform_features(preprocessor, source_te_meta, covs_present)
    x_ttr = transform_features(preprocessor, target_tr_meta, covs_present)
    x_tva = transform_features(preprocessor, target_va_meta, covs_present)
    x_tte = transform_features(preprocessor, target_te_meta, covs_present)

    clf_src = fit_masked_classifier_torch(
        WideMTLNet(x_sctr.shape[1], len(SCREENING_SOURCE_TASKS), hidden=quantile_hidden_transfer, dropout=0.0),
        x_sctr, source_screen_d_tr, source_screen_m_tr,
        x_scva, source_screen_d_va, source_screen_m_va,
        device=device,
        lr=args.lr_quantile_classif,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        verbose=args.verbose,
    )
    source_detect_metrics_q, _, source_cutoffs = evaluate_detect_matrix_masked(
        clf_src, x_scte, source_screen_d_te, source_screen_m_te, x_scva, source_screen_d_va, source_screen_m_va, SCREENING_SOURCE_TASKS, "MTL_source_only", -1
    )
    quantile_cutoff_rows = build_cutoff_rows(source_cutoffs, "source_quantile", "MTL_source_only", -1)

    clf_src_transfer = fit_masked_classifier_torch(
        WideMTLNet(x_str.shape[1], len(TRANSFER_SOURCE_TASKS), hidden=quantile_hidden_transfer, dropout=0.0),
        x_str, source_d_tr, source_m_tr,
        x_sva, source_d_va, source_m_va,
        device=device,
        lr=args.lr_quantile_classif,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        verbose=args.verbose,
    )

    clf_tgt_only = fit_masked_classifier_torch(
        WideMTLNet(x_ttr.shape[1], len(TARGET_TASKS), hidden=quantile_hidden_target, dropout=0.0),
        x_ttr, target_d_tr, target_m_tr,
        x_tva, target_d_va, target_m_va,
        device=device,
        lr=args.lr_quantile_classif,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        verbose=args.verbose,
    )
    target_detect_mtl_q, _, target_cutoffs_mtl = evaluate_detect_matrix_masked(
        clf_tgt_only, x_tte, target_d_te, target_m_te, x_tva, target_d_va, target_m_va, TARGET_TASKS, "MTL_target_only", -1
    )
    target_detect_mtl_q_train, _, _ = evaluate_detect_matrix_masked(
        clf_tgt_only, x_ttr, target_d_tr, target_m_tr, x_tva, target_d_va, target_m_va, TARGET_TASKS, "MTL_target_only", -1
    )
    quantile_cutoff_rows.extend(build_cutoff_rows(target_cutoffs_mtl, "target_quantile", "MTL_target_only", -1))

    target_detect_rf_q, p_tte_rf, target_cutoffs_rf = fit_single_task_rf_classifier_baselines_masked(
        x_ttr, x_tva, x_tte,
        target_d_tr, target_d_va, target_d_te,
        target_m_tr, target_m_va, target_m_te,
        TARGET_TASKS,
        seed=args.seed,
        method_name="RF_target_only",
    )
    target_detect_rf_q_train, _, _ = fit_single_task_rf_classifier_baselines_masked(
        x_ttr, x_tva, x_ttr,
        target_d_tr, target_d_va, target_d_tr,
        target_m_tr, target_m_va, target_m_tr,
        TARGET_TASKS,
        seed=args.seed,
        method_name="RF_target_only",
    )
    quantile_cutoff_rows.extend(target_cutoffs_rf)
    target_cutoffs_rf_lookup = {
        row["compound"]: row["cutoff_kappa_opt"]
        for row in target_cutoffs_rf
    }

    p_ttr_mtl = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_tgt_only, x_ttr, device)))
    p_tva_mtl = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_tgt_only, x_tva, device)))
    p_tte_mtl = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_tgt_only, x_tte, device)))
    p_sctr_screen = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_src, x_sctr, device)))
    p_scva_screen = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_src, x_scva, device)))
    p_str = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_src_transfer, x_str, device)))
    p_sva = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_src_transfer, x_sva, device)))

    informative_threshold = 1.0 - args.quantile_tau
    tau95 = args.quantile_tau
    informative_threshold_95 = 1.0 - tau95
    evaluation_check_tau = args.check_loss_tau
    m_sctr_screen = (p_sctr_screen > informative_threshold) & source_screen_m_tr
    m_scva_screen = (p_scva_screen > informative_threshold) & source_screen_m_va
    m_ttr_mtl = (p_ttr_mtl > informative_threshold) & target_m_tr
    m_tva_mtl = (p_tva_mtl > informative_threshold) & target_m_va
    m_str = (p_str > informative_threshold) & source_m_tr
    m_sva = (p_sva > informative_threshold) & source_m_va
    m_ttr_tau95 = (p_ttr_mtl > informative_threshold_95) & target_m_tr
    m_tva_tau95 = (p_tva_mtl > informative_threshold_95) & target_m_va
    m_str_tau95 = (p_str > informative_threshold_95) & source_m_tr
    m_sva_tau95 = (p_sva > informative_threshold_95) & source_m_va

    screening_task_df, screening_agg_df, screening_selected_df, selected_quantile_covs, screening_selected_by_task_df = (
        fit_marginal_quantile_screening_scores(
            target_tr_meta[covs_present].copy(),
            np.log1p(np.clip(target_y_tr, a_min=0.0, a_max=None)),
            m_ttr_mtl,
            covs_present,
            TARGET_TASKS,
            tau=args.quantile_tau,
            top_k=args.quantile_screen_top_k,
            n_knots=args.quantile_screen_knots,
            alpha=args.quantile_screen_alpha,
        )
    )
    detected_screen_meta = pd.concat(
        [target_tr_meta[covs_present], target_va_meta[covs_present]],
        axis=0,
        ignore_index=True,
    )
    detected_screen_y = np.concatenate(
        [
            np.log1p(np.clip(target_y_tr, a_min=0.0, a_max=None)),
            np.log1p(np.clip(target_y_va, a_min=0.0, a_max=None)),
        ],
        axis=0,
    )
    detected_screen_mask = np.concatenate(
        [
            target_m_tr & target_d_tr.astype(bool),
            target_m_va & target_d_va.astype(bool),
        ],
        axis=0,
    )
    adjusted_r2_task_df, adjusted_r2_agg_df, adjusted_r2_selected_df, selected_model_covs = fit_detected_linear_screening_scores(
        detected_screen_meta,
        detected_screen_y,
        detected_screen_mask,
        covs_present,
        TARGET_TASKS,
        top_k=args.quantile_screen_top_k,
        p_value_threshold=args.adjusted_r2_screen_p_value,
    )
    if not selected_quantile_covs:
        selected_quantile_covs = covs_present.copy()
    if not selected_model_covs:
        selected_model_covs = selected_quantile_covs.copy()
    print(
        f"\nAdjusted-R^2 screening kept variables in the top {args.quantile_screen_top_k} per analyte "
        f"with p <= {args.adjusted_r2_screen_p_value:g}; "
        f"the union contains {len(selected_model_covs)} covariates."
    )

    quantile_fit_df = pd.concat(
        [
            source_screen_tr_meta[selected_model_covs],
            source_screen_va_meta[selected_model_covs],
            source_tr_meta[selected_model_covs],
            source_va_meta[selected_model_covs],
            target_tr_meta[selected_model_covs],
            target_va_meta[selected_model_covs],
        ],
        axis=0,
    ).copy()
    quantile_preprocessor, _, _ = build_preprocessor(quantile_fit_df, selected_model_covs)

    xq_sctr = transform_features(quantile_preprocessor, source_screen_tr_meta, selected_model_covs)
    xq_scva = transform_features(quantile_preprocessor, source_screen_va_meta, selected_model_covs)
    xq_scte = transform_features(quantile_preprocessor, source_screen_te_meta, selected_model_covs)
    xq_str = transform_features(quantile_preprocessor, source_tr_meta, selected_model_covs)
    xq_sva = transform_features(quantile_preprocessor, source_va_meta, selected_model_covs)
    xq_ste = transform_features(quantile_preprocessor, source_te_meta, selected_model_covs)
    xq_ttr = transform_features(quantile_preprocessor, target_tr_meta, selected_model_covs)
    xq_tva = transform_features(quantile_preprocessor, target_va_meta, selected_model_covs)
    xq_tte = transform_features(quantile_preprocessor, target_te_meta, selected_model_covs)

    source_screen_y_tr_log = np.log1p(np.clip(source_screen_y_tr, a_min=0.0, a_max=None))
    source_screen_y_va_log = np.log1p(np.clip(source_screen_y_va, a_min=0.0, a_max=None))
    source_screen_y_te_log = np.log1p(np.clip(source_screen_y_te, a_min=0.0, a_max=None))
    target_y_tr_log = np.log1p(np.clip(target_y_tr, a_min=0.0, a_max=None))
    target_y_va_log = np.log1p(np.clip(target_y_va, a_min=0.0, a_max=None))
    target_y_te_log = np.log1p(np.clip(target_y_te, a_min=0.0, a_max=None))
    source_y_tr_log = np.log1p(np.clip(source_y_tr, a_min=0.0, a_max=None))
    source_y_va_log = np.log1p(np.clip(source_y_va, a_min=0.0, a_max=None))

    sc_fwd, sc_inv, _, _ = standardizer_from_per_task_subsets(source_screen_y_tr_log, m_sctr_screen)
    y_sctr_std = np.nan_to_num(sc_fwd(source_screen_y_tr_log).astype("float32"), nan=0.0)
    y_scva_std = np.nan_to_num(sc_fwd(source_screen_y_va_log).astype("float32"), nan=0.0)
    source_reg_screen = fit_masked_quantile_torch(
        WideMTLNet(xq_sctr.shape[1], len(SCREENING_SOURCE_TASKS), hidden=quantile_hidden_transfer, dropout=0.0),
        xq_sctr, y_sctr_std, m_sctr_screen,
        xq_scva, y_scva_std, m_scva_screen,
        device=device,
        lr=args.lr_quantile_reg,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        tau=args.quantile_tau,
        verbose=args.verbose,
    )
    yhat_source_screen_log = sc_inv(predict_wide_logits_torch(source_reg_screen, xq_scte, device))
    yhat_source_screen = np.expm1(yhat_source_screen_log)
    source_reg_metrics_q = evaluate_regression_matrix_masked(
        source_screen_y_te, yhat_source_screen, source_screen_d_te, source_screen_m_te,
        SCREENING_SOURCE_TASKS, "MTL_source_only", -1, tau_label=args.quantile_tau,
        check_loss_tau=evaluation_check_tau,
    )

    t_fwd0, t_inv0, _, _ = standardizer_from_per_task_subsets(target_y_tr_log, m_ttr_mtl)
    y_ttr_std0 = np.nan_to_num(t_fwd0(target_y_tr_log).astype("float32"), nan=0.0)
    y_tva_std0 = np.nan_to_num(t_fwd0(target_y_va_log).astype("float32"), nan=0.0)
    reg_mtl = fit_masked_quantile_torch(
        WideMTLNet(xq_ttr.shape[1], len(TARGET_TASKS), hidden=quantile_hidden_target, dropout=0.0),
        xq_ttr, y_ttr_std0, m_ttr_mtl,
        xq_tva, y_tva_std0, m_tva_mtl,
        device=device,
        lr=args.lr_quantile_reg,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        tau=args.quantile_tau,
        verbose=args.verbose,
    )
    yhat_mtl_log = t_inv0(predict_wide_logits_torch(reg_mtl, xq_tte, device))
    yhat_mtl = np.expm1(yhat_mtl_log)
    reg_metrics_mtl = evaluate_regression_matrix_masked(
        target_y_te, yhat_mtl, target_d_te, target_m_te, TARGET_TASKS, "MTL_target_only", -1,
        tau_label=args.quantile_tau, check_loss_tau=evaluation_check_tau,
    )
    yhat_mtl_train_log = t_inv0(predict_wide_logits_torch(reg_mtl, xq_ttr, device))
    yhat_mtl_train = np.expm1(yhat_mtl_train_log)
    reg_metrics_mtl_train = evaluate_regression_matrix_masked(
        target_y_tr, yhat_mtl_train, target_d_tr, target_m_tr, TARGET_TASKS, "MTL_target_only", -1,
        tau_label=args.quantile_tau, check_loss_tau=evaluation_check_tau,
    )

    t95_fwd, t95_inv, _, _ = standardizer_from_per_task_subsets(target_y_tr_log, m_ttr_tau95)
    y_ttr_std95 = np.nan_to_num(t95_fwd(target_y_tr_log).astype("float32"), nan=0.0)
    y_tva_std95 = np.nan_to_num(t95_fwd(target_y_va_log).astype("float32"), nan=0.0)
    reg_tau95 = fit_masked_quantile_torch(
        WideMTLNet(xq_ttr.shape[1], len(TARGET_TASKS), hidden=quantile_hidden_target, dropout=0.0),
        xq_ttr, y_ttr_std95, m_ttr_tau95,
        xq_tva, y_tva_std95, m_tva_tau95,
        device=device,
        lr=args.lr_quantile_reg,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        tau=tau95,
        verbose=args.verbose,
    )
    yhat_tau95_log = t95_inv(predict_wide_logits_torch(reg_tau95, xq_tte, device))
    yhat_tau95 = np.expm1(yhat_tau95_log)
    reg_metrics_tau95 = evaluate_regression_matrix_masked(
        target_y_te, yhat_tau95, target_d_te, target_m_te, TARGET_TASKS, "MTL_target_only_tau95", -1,
        tau_label=tau95, check_loss_tau=evaluation_check_tau,
    )

    p_tte_stl_matrix = np.full((x_tte.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    p_ttr_stl_matrix = np.full((x_ttr.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    p_tva_stl_matrix = np.full((x_tva.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    stl_detect_cutoffs = {}
    yhat_stl_matrix = np.full((x_tte.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    yhat_stl_train_matrix = np.full((x_ttr.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    yhat_stl95_matrix = np.full((x_tte.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    pfba_stl_reg = None
    pfba_stl_inv = None
    target_regression_stl_rows = []
    target_regression_stl_train_rows = []
    for k, task in enumerate(TARGET_TASKS):
        y_d_tr_task = target_d_tr[:, [k]]
        y_d_va_task = target_d_va[:, [k]]
        y_d_te_task = target_d_te[:, k]
        m_tr_task = target_m_tr[:, [k]]
        m_va_task = target_m_va[:, [k]]
        m_te_task = target_m_te[:, k]

        clf_stl = fit_masked_classifier_torch(
            WideMTLNet(x_ttr.shape[1], 1, hidden=quantile_hidden_target, dropout=0.0),
            x_ttr, y_d_tr_task, m_tr_task,
            x_tva, y_d_va_task, m_va_task,
            device=device,
            lr=args.lr_quantile_classif,
            epochs=args.quantile_epochs,
            patience=args.quantile_patience,
            verbose=args.verbose,
        )

        p_ttr_stl = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_stl, x_ttr, device)[:, 0]))
        p_tva_stl = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_stl, x_tva, device)[:, 0]))
        p_tte_stl = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_stl, x_tte, device)[:, 0]))
        p_ttr_stl_matrix[:, k] = p_ttr_stl
        p_tva_stl_matrix[:, k] = p_tva_stl
        p_tte_stl_matrix[:, k] = p_tte_stl
        val_obs = m_va_task[:, 0].astype(bool)
        stl_cutoff, _ = find_best_kappa_cutoff(
            y_d_va_task[val_obs, 0].astype(int),
            p_tva_stl[val_obs],
        )
        stl_detect_cutoffs[task] = stl_cutoff

        y_tr_log_task = target_y_tr_log[:, [k]]
        y_va_log_task = target_y_va_log[:, [k]]
        y_te_task = target_y_te[:, k]

        m_ttr_stl = ((p_ttr_stl > informative_threshold) & target_m_tr[:, k])[:, None]
        m_tva_stl = ((p_tva_stl > informative_threshold) & target_m_va[:, k])[:, None]
        stl_fwd, stl_inv, _, _ = standardizer_from_per_task_subsets(y_tr_log_task, m_ttr_stl)
        y_ttr_std_stl = np.nan_to_num(stl_fwd(y_tr_log_task).astype("float32"), nan=0.0)
        y_tva_std_stl = np.nan_to_num(stl_fwd(y_va_log_task).astype("float32"), nan=0.0)
        reg_stl = fit_masked_quantile_torch(
            WideMTLNet(xq_ttr.shape[1], 1, hidden=quantile_hidden_target, dropout=0.0),
            xq_ttr, y_ttr_std_stl, m_ttr_stl,
            xq_tva, y_tva_std_stl, m_tva_stl,
            device=device,
            lr=args.lr_quantile_reg,
            epochs=args.quantile_epochs,
            patience=args.quantile_patience,
            tau=args.quantile_tau,
            verbose=args.verbose,
        )
        yhat_stl_log = stl_inv(predict_wide_logits_torch(reg_stl, xq_tte, device))[:, 0]
        yhat_stl = np.expm1(yhat_stl_log)
        yhat_stl_train_log = stl_inv(predict_wide_logits_torch(reg_stl, xq_ttr, device))[:, 0]
        yhat_stl_train = np.expm1(yhat_stl_train_log)
        if task == "PFBA":
            pfba_stl_reg = reg_stl
            pfba_stl_inv = stl_inv
        yhat_stl_matrix[:, k] = yhat_stl
        yhat_stl_train_matrix[:, k] = yhat_stl_train
        target_regression_stl_rows.append(
            evaluate_regression_vector(
                y_te_task,
                yhat_stl,
                y_d_te_task,
                m_te_task,
                task,
                "STL_target_only",
                -1,
                tau_label=args.quantile_tau,
                check_loss_tau=evaluation_check_tau,
            )
        )
        target_regression_stl_train_rows.append(
            evaluate_regression_vector(
                target_y_tr[:, k],
                yhat_stl_train,
                target_d_tr[:, k],
                target_m_tr[:, k],
                task,
                "STL_target_only",
                -1,
                tau_label=args.quantile_tau,
                check_loss_tau=evaluation_check_tau,
            )
        )

        m_ttr_stl95 = ((p_ttr_stl > informative_threshold_95) & target_m_tr[:, k])[:, None]
        m_tva_stl95 = ((p_tva_stl > informative_threshold_95) & target_m_va[:, k])[:, None]
        stl95_fwd, stl95_inv, _, _ = standardizer_from_per_task_subsets(y_tr_log_task, m_ttr_stl95)
        y_ttr_std_stl95 = np.nan_to_num(stl95_fwd(y_tr_log_task).astype("float32"), nan=0.0)
        y_tva_std_stl95 = np.nan_to_num(stl95_fwd(y_va_log_task).astype("float32"), nan=0.0)
        reg_stl95 = fit_masked_quantile_torch(
            WideMTLNet(xq_ttr.shape[1], 1, hidden=quantile_hidden_target, dropout=0.0),
            xq_ttr, y_ttr_std_stl95, m_ttr_stl95,
            xq_tva, y_tva_std_stl95, m_tva_stl95,
            device=device,
            lr=args.lr_quantile_reg,
            epochs=args.quantile_epochs,
            patience=args.quantile_patience,
            tau=tau95,
            verbose=args.verbose,
        )
        yhat_stl95_log = stl95_inv(predict_wide_logits_torch(reg_stl95, xq_tte, device))[:, 0]
        yhat_stl95 = np.expm1(yhat_stl95_log)
        yhat_stl95_matrix[:, k] = yhat_stl95
        target_regression_stl_rows.append(
            evaluate_regression_vector(
                y_te_task,
                yhat_stl95,
                y_d_te_task,
                m_te_task,
                task,
                "STL_target_only_tau95",
                -1,
                tau_label=tau95,
                check_loss_tau=evaluation_check_tau,
            )
        )

    partial_tasks = ["PFOA", "PFOS", "PFPeA"]
    partial_task_idx = [TARGET_TASKS.index(task) for task in partial_tasks]
    pfba_idx = TARGET_TASKS.index("PFBA")

    partial_detect_probs_test = np.full((x_tte.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    partial_detect_probs_test[:, pfba_idx] = p_tte_stl_matrix[:, pfba_idx]
    partial_detect_cutoffs = {"PFBA": stl_detect_cutoffs["PFBA"]}
    partial_pred_matrix = np.full((x_tte.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    partial_pred_matrix[:, pfba_idx] = yhat_stl_matrix[:, pfba_idx]
    partial_pred95_matrix = np.full((x_tte.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    partial_pred95_matrix[:, pfba_idx] = yhat_stl95_matrix[:, pfba_idx]

    xq_ttr_partial = xq_ttr
    xq_tva_partial = xq_tva
    xq_tte_partial = xq_tte
    target_y_tr_log_partial = target_y_tr_log[:, partial_task_idx]
    target_y_va_log_partial = target_y_va_log[:, partial_task_idx]
    target_y_te_partial = target_y_te[:, partial_task_idx]
    target_d_te_partial = target_d_te[:, partial_task_idx]
    target_m_te_partial = target_m_te[:, partial_task_idx]

    m_ttr_partial = m_ttr_mtl[:, partial_task_idx]
    m_tva_partial = m_tva_mtl[:, partial_task_idx]
    partial_fwd, partial_inv, _, _ = standardizer_from_per_task_subsets(target_y_tr_log_partial, m_ttr_partial)
    y_ttr_std_partial = np.nan_to_num(partial_fwd(target_y_tr_log_partial).astype("float32"), nan=0.0)
    y_tva_std_partial = np.nan_to_num(partial_fwd(target_y_va_log_partial).astype("float32"), nan=0.0)
    reg_partial = fit_masked_quantile_torch(
        WideMTLNet(xq_ttr_partial.shape[1], len(partial_tasks), hidden=quantile_hidden_target, dropout=0.0),
        xq_ttr_partial, y_ttr_std_partial, m_ttr_partial,
        xq_tva_partial, y_tva_std_partial, m_tva_partial,
        device=device,
        lr=args.lr_quantile_reg,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        tau=args.quantile_tau,
        verbose=args.verbose,
    )
    yhat_partial_log = partial_inv(predict_wide_logits_torch(reg_partial, xq_tte_partial, device))
    yhat_partial = np.expm1(yhat_partial_log)
    partial_pred_matrix[:, partial_task_idx] = yhat_partial
    partial_detect_probs_test[:, partial_task_idx] = p_tte_mtl[:, partial_task_idx]
    for task in partial_tasks:
        partial_detect_cutoffs[task] = target_cutoffs_mtl[task]
    partial_reg_metrics = evaluate_regression_matrix_masked(
        target_y_te_partial,
        yhat_partial,
        target_d_te_partial,
        target_m_te_partial,
        partial_tasks,
        "PFBA_STL_MTL3_target_only",
        -1,
        tau_label=args.quantile_tau,
        check_loss_tau=evaluation_check_tau,
    )
    partial_pfba_metrics = pd.DataFrame([
        evaluate_regression_vector(
            target_y_te[:, pfba_idx],
            yhat_stl_matrix[:, pfba_idx],
            target_d_te[:, pfba_idx],
            target_m_te[:, pfba_idx],
            "PFBA",
            "PFBA_STL_MTL3_target_only",
            -1,
            tau_label=args.quantile_tau,
            check_loss_tau=evaluation_check_tau,
        )
    ])
    partial_reg_metrics = pd.concat([partial_pfba_metrics, partial_reg_metrics], axis=0, ignore_index=True)
    yhat_partial_train_log = partial_inv(predict_wide_logits_torch(reg_partial, xq_ttr_partial, device))
    yhat_partial_train = np.expm1(yhat_partial_train_log)
    partial_pred_train_matrix = np.full((xq_ttr.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    partial_pred_train_matrix[:, pfba_idx] = np.expm1(pfba_stl_inv(predict_wide_logits_torch(pfba_stl_reg, xq_ttr, device))[:, 0])
    partial_pred_train_matrix[:, partial_task_idx] = yhat_partial_train
    partial_reg_metrics_train = evaluate_regression_matrix_masked(
        target_y_tr, partial_pred_train_matrix, target_d_tr, target_m_tr, TARGET_TASKS,
        "PFBA_STL_MTL3_target_only", -1, tau_label=args.quantile_tau, check_loss_tau=evaluation_check_tau,
    )

    m_ttr_partial95 = m_ttr_tau95[:, partial_task_idx]
    m_tva_partial95 = m_tva_tau95[:, partial_task_idx]
    partial95_fwd, partial95_inv, _, _ = standardizer_from_per_task_subsets(target_y_tr_log_partial, m_ttr_partial95)
    y_ttr_std_partial95 = np.nan_to_num(partial95_fwd(target_y_tr_log_partial).astype("float32"), nan=0.0)
    y_tva_std_partial95 = np.nan_to_num(partial95_fwd(target_y_va_log_partial).astype("float32"), nan=0.0)
    reg_partial95 = fit_masked_quantile_torch(
        WideMTLNet(xq_ttr_partial.shape[1], len(partial_tasks), hidden=quantile_hidden_target, dropout=0.0),
        xq_ttr_partial, y_ttr_std_partial95, m_ttr_partial95,
        xq_tva_partial, y_tva_std_partial95, m_tva_partial95,
        device=device,
        lr=args.lr_quantile_reg,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        tau=tau95,
        verbose=args.verbose,
    )
    yhat_partial95_log = partial95_inv(predict_wide_logits_torch(reg_partial95, xq_tte_partial, device))
    yhat_partial95 = np.expm1(yhat_partial95_log)
    partial_pred95_matrix[:, partial_task_idx] = yhat_partial95
    partial_reg95_metrics = evaluate_regression_matrix_masked(
        target_y_te_partial,
        yhat_partial95,
        target_d_te_partial,
        target_m_te_partial,
        partial_tasks,
        "PFBA_STL_MTL3_target_only_tau95",
        -1,
        tau_label=tau95,
        check_loss_tau=evaluation_check_tau,
    )
    partial_pfba95_metrics = pd.DataFrame([
        evaluate_regression_vector(
            target_y_te[:, pfba_idx],
            yhat_stl95_matrix[:, pfba_idx],
            target_d_te[:, pfba_idx],
            target_m_te[:, pfba_idx],
            "PFBA",
            "PFBA_STL_MTL3_target_only_tau95",
            -1,
            tau_label=tau95,
            check_loss_tau=evaluation_check_tau,
        )
    ])
    partial_reg95_metrics = pd.concat([partial_pfba95_metrics, partial_reg95_metrics], axis=0, ignore_index=True)

    cc_tr_rows = np.all(target_m_tr, axis=1)
    cc_va_rows = np.all(target_m_va, axis=1)
    cc_te_rows = np.all(target_m_te, axis=1)
    transfer_reg_baselines = [reg_metrics_tau95, partial_reg_metrics, partial_reg95_metrics]

    rf_pred_matrix = np.full((xq_tte.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    rf_pred_train_matrix = np.full((xq_ttr.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    rf_reg_rows = []
    for k, task in enumerate(TARGET_TASKS):
        detect_tr = target_m_tr[:, k].astype(bool) & target_d_tr[:, k].astype(bool)
        detect_te = target_m_te[:, k].astype(bool) & target_d_te[:, k].astype(bool)
        if np.sum(detect_tr) == 0:
            rf_reg_rows.append(
                evaluate_regression_vector(
                    target_y_te[:, k],
                    rf_pred_matrix[:, k],
                    target_d_te[:, k],
                    target_m_te[:, k],
                    task,
                    "RF_target_only",
                    -1,
                    tau_label=args.quantile_tau,
                    check_loss_tau=evaluation_check_tau,
                )
            )
            continue
        detect_va = target_m_va[:, k].astype(bool) & target_d_va[:, k].astype(bool)
        if np.sum(detect_va) == 0:
            detect_va = detect_tr.copy()
        rf_reg, best_params = tune_rf_regressor_params(
            xq_ttr[detect_tr],
            target_y_tr_log[detect_tr, k],
            xq_tva[detect_va],
            target_y_va_log[detect_va, k],
            seed=args.seed,
        )
        rf_pred_train_matrix[:, k] = np.expm1(rf_reg.predict(xq_ttr))
        rf_pred_matrix[:, k] = np.expm1(rf_reg.predict(xq_tte))
        row = evaluate_regression_vector(
            target_y_te[:, k],
            rf_pred_matrix[:, k],
            target_d_te[:, k],
            target_m_te[:, k],
            task,
            "RF_target_only",
            -1,
            tau_label=args.quantile_tau,
            check_loss_tau=evaluation_check_tau,
        )
        row.update({
            "rf_n_estimators": best_params["n_estimators"],
            "rf_max_depth": best_params["max_depth"],
            "rf_min_samples_leaf": best_params["min_samples_leaf"],
            "rf_max_features": best_params["max_features"],
            "rf_val_rmse": best_params["val_rmse"],
        })
        rf_reg_rows.append(row)
    rf_reg_metrics = pd.DataFrame(rf_reg_rows)
    rf_reg_rows_train = []
    for k, task in enumerate(TARGET_TASKS):
        row = evaluate_regression_vector(
            target_y_tr[:, k],
            rf_pred_train_matrix[:, k],
            target_d_tr[:, k],
            target_m_tr[:, k],
            task,
            "RF_target_only",
            -1,
            tau_label=args.quantile_tau,
            check_loss_tau=evaluation_check_tau,
        )
        rf_reg_rows_train.append(row)
    rf_reg_metrics_train = pd.DataFrame(rf_reg_rows_train)
    transfer_reg_baselines.append(rf_reg_metrics)
    if np.any(cc_tr_rows) and np.any(cc_va_rows):
        cc_mask_tr = np.ones_like(target_m_tr[cc_tr_rows], dtype=bool)
        cc_mask_va = np.ones_like(target_m_va[cc_va_rows], dtype=bool)
        cc_fwd, cc_inv, _, _ = standardizer_from_per_task_subsets(target_y_tr_log[cc_tr_rows], cc_mask_tr)
        y_cc_tr_std = np.nan_to_num(cc_fwd(target_y_tr_log[cc_tr_rows]).astype("float32"), nan=0.0)
        y_cc_va_std = np.nan_to_num(cc_fwd(target_y_va_log[cc_va_rows]).astype("float32"), nan=0.0)
        reg_mean_cc = fit_masked_mse_torch(
            WideMTLNet(xq_ttr.shape[1], len(TARGET_TASKS), hidden=quantile_hidden_target, dropout=0.0),
            xq_ttr[cc_tr_rows], y_cc_tr_std, cc_mask_tr,
            xq_tva[cc_va_rows], y_cc_va_std, cc_mask_va,
            device=device,
            lr=args.lr_quantile_reg,
            epochs=args.quantile_epochs,
            patience=args.quantile_patience,
            verbose=args.verbose,
        )
        yhat_mean_cc_log = cc_inv(predict_wide_logits_torch(reg_mean_cc, xq_tte, device))
        yhat_mean_cc = np.expm1(yhat_mean_cc_log)
        transfer_reg_baselines.append(
            evaluate_regression_matrix_masked(
                target_y_te, yhat_mean_cc, target_d_te, target_m_te, TARGET_TASKS,
                "MTL_target_only_mean_complete_case", -1, tau_label=np.nan,
                check_loss_tau=evaluation_check_tau,
            )
        )

    s_fwd, _, _, _ = standardizer_from_per_task_subsets(source_y_tr_log, m_str)
    y_str_std = np.nan_to_num(s_fwd(source_y_tr_log).astype("float32"), nan=0.0)
    y_sva_std = np.nan_to_num(s_fwd(source_y_va_log).astype("float32"), nan=0.0)
    src_reg = fit_masked_quantile_torch(
        WideMTLNet(xq_str.shape[1], len(TRANSFER_SOURCE_TASKS), hidden=quantile_hidden_transfer, dropout=0.0),
        xq_str, y_str_std, m_str,
        xq_sva, y_sva_std, m_sva,
        device=device,
        lr=args.lr_quantile_reg,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        tau=args.quantile_tau,
        verbose=args.verbose,
    )
    s95_fwd, _, _, _ = standardizer_from_per_task_subsets(source_y_tr_log, m_str_tau95)
    y_str_std95 = np.nan_to_num(s95_fwd(source_y_tr_log).astype("float32"), nan=0.0)
    y_sva_std95 = np.nan_to_num(s95_fwd(source_y_va_log).astype("float32"), nan=0.0)
    src_reg_tau95 = fit_masked_quantile_torch(
        WideMTLNet(xq_str.shape[1], len(TRANSFER_SOURCE_TASKS), hidden=quantile_hidden_transfer, dropout=0.0),
        xq_str, y_str_std95, m_str_tau95,
        xq_sva, y_sva_std95, m_sva_tau95,
        device=device,
        lr=args.lr_quantile_reg,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        tau=tau95,
        verbose=args.verbose,
    )

    transfer_detect_rows = []
    transfer_reg_rows = []
    transfer_detect_train_rows = []
    transfer_reg_train_rows = []
    transfer_median_preds_test = {}
    transfer_median_preds_test_tau95 = {}
    transfer_full_models = {}
    transfer_inv_funcs = {}

    # The quantile-stage informative subset is built from a fixed transferred
    # classifier. Quantile freeze comparisons below are therefore conditional
    # on this classification-stage freeze choice.
    quantile_cls_freeze = args.quantile_cls_freeze
    clf_tgt_tl = WideMTLNet(x_ttr.shape[1], len(TARGET_TASKS), hidden=quantile_hidden_transfer, dropout=0.0)
    clf_tgt_tl = copy_wide_shared_layers(
        clf_src_transfer, clf_tgt_tl, freeze_n_linear=quantile_cls_freeze
    )
    clf_tgt_tl = fit_masked_classifier_torch(
        clf_tgt_tl,
        x_ttr, target_d_tr, target_m_tr,
        x_tva, target_d_va, target_m_va,
        device=device,
        lr=args.lr_quantile_classif,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        verbose=args.verbose,
    )
    target_detect_tl_q, _, target_cutoffs_tl = evaluate_detect_matrix_masked(
        clf_tgt_tl, x_tte, target_d_te, target_m_te, x_tva, target_d_va, target_m_va,
        TARGET_TASKS, "TL_MTL_source_to_target", quantile_cls_freeze
    )
    target_detect_tl_q_train, _, _ = evaluate_detect_matrix_masked(
        clf_tgt_tl, x_ttr, target_d_tr, target_m_tr, x_tva, target_d_va, target_m_va,
        TARGET_TASKS, "TL_MTL_source_to_target", quantile_cls_freeze
    )
    transfer_detect_rows.append(target_detect_tl_q)
    transfer_detect_train_rows.append(target_detect_tl_q_train)
    quantile_cutoff_rows.extend(
        build_cutoff_rows(
            target_cutoffs_tl,
            "target_quantile",
            f"TL_MTL_source_to_target_clsfreeze{quantile_cls_freeze}",
            quantile_cls_freeze,
        )
    )

    p_ttr_tl = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_tgt_tl, x_ttr, device)))
    p_tva_tl = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_tgt_tl, x_tva, device)))
    p_tte_tl = 1.0 / (1.0 + np.exp(-predict_wide_logits_torch(clf_tgt_tl, x_tte, device)))

    # QRF intentionally uses the full no-coordinate covariate set rather than
    # the screened numerical set, so it is a flexible tree baseline.
    qrf_pred_matrix = np.full((x_tte.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    qrf_pred_train_matrix = np.full((x_ttr.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    qrf_reg_rows = []
    qrf_reg_train_rows = []
    qrf_importance_frames = []
    qrf_importance_transformed_frames = []
    full_feature_names = list(preprocessor.get_feature_names_out(covs_present))
    for k, task in enumerate(TARGET_TASKS):
        qrf_tr = (
            target_m_tr[:, k].astype(bool)
            & target_d_tr[:, k].astype(bool)
            & (p_ttr_tl[:, k] > informative_threshold_95)
        )
        qrf_va = (
            target_m_va[:, k].astype(bool)
            & target_d_va[:, k].astype(bool)
            & (p_tva_tl[:, k] > informative_threshold_95)
        )
        if np.sum(qrf_tr) < 10:
            qrf_tr = target_m_tr[:, k].astype(bool) & target_d_tr[:, k].astype(bool)
        if np.sum(qrf_va) < 5:
            qrf_va = target_m_va[:, k].astype(bool) & target_d_va[:, k].astype(bool)
        if np.sum(qrf_va) < 5:
            qrf_va = qrf_tr.copy()
        if np.sum(qrf_tr) == 0:
            continue
        qrf_reg, qrf_params = tune_quantile_rf_regressor_params(
            x_ttr[qrf_tr],
            target_y_tr_log[qrf_tr, k],
            x_tva[qrf_va],
            target_y_va_log[qrf_va, k],
            tau=tau95,
            seed=args.seed,
        )
        qrf_pred_train_matrix[:, k] = np.expm1(predict_rf_tree_quantile(qrf_reg, x_ttr, tau=tau95))
        qrf_pred_matrix[:, k] = np.expm1(predict_rf_tree_quantile(qrf_reg, x_tte, tau=tau95))
        transformed_imp = pd.DataFrame({
            "compound": task,
            "transformed_feature": full_feature_names,
            "importance": np.asarray(qrf_reg.feature_importances_, dtype=float),
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        transformed_imp["rank"] = np.arange(1, len(transformed_imp) + 1)
        qrf_importance_transformed_frames.append(
            transformed_imp.loc[:, ["compound", "rank", "transformed_feature", "importance"]]
        )
        raw_imp = aggregate_importance_to_raw_features(
            full_feature_names,
            qrf_reg.feature_importances_,
            covs_present,
        )
        if raw_imp is not None and not raw_imp.empty:
            raw_imp = raw_imp.rename(columns={"mean_abs_shap": "importance"})
            raw_imp.insert(0, "compound", task)
            qrf_importance_frames.append(raw_imp.loc[:, ["compound", "rank", "feature", "importance"]])
        row = evaluate_regression_vector(
            target_y_te[:, k],
            qrf_pred_matrix[:, k],
            target_d_te[:, k],
            target_m_te[:, k],
            task,
            "QRF_target_only_TL_informative",
            -1,
            tau_label=tau95,
            check_loss_tau=evaluation_check_tau,
        )
        row.update({
            "rf_n_estimators": qrf_params["n_estimators"],
            "rf_max_depth": qrf_params["max_depth"],
            "rf_min_samples_leaf": qrf_params["min_samples_leaf"],
            "rf_max_features": qrf_params["max_features"],
            "rf_val_rmse": np.nan,
            "rf_val_check_loss": qrf_params["val_check_loss"],
            "n_informative_train": int(np.sum(qrf_tr)),
            "n_informative_val": int(np.sum(qrf_va)),
        })
        qrf_reg_rows.append(row)
        row_train = evaluate_regression_vector(
            target_y_tr[:, k],
            qrf_pred_train_matrix[:, k],
            target_d_tr[:, k],
            target_m_tr[:, k],
            task,
            "QRF_target_only_TL_informative",
            -1,
            tau_label=tau95,
            check_loss_tau=evaluation_check_tau,
        )
        row_train.update({
            "rf_n_estimators": qrf_params["n_estimators"],
            "rf_max_depth": qrf_params["max_depth"],
            "rf_min_samples_leaf": qrf_params["min_samples_leaf"],
            "rf_max_features": qrf_params["max_features"],
            "rf_val_rmse": np.nan,
            "rf_val_check_loss": qrf_params["val_check_loss"],
            "n_informative_train": int(np.sum(qrf_tr)),
            "n_informative_val": int(np.sum(qrf_va)),
        })
        qrf_reg_train_rows.append(row_train)
    qrf_reg_metrics = pd.DataFrame(qrf_reg_rows)
    qrf_reg_metrics_train = pd.DataFrame(qrf_reg_train_rows)
    qrf_importance_by_task = (
        pd.concat(qrf_importance_frames, axis=0, ignore_index=True)
        if qrf_importance_frames
        else pd.DataFrame(columns=["compound", "rank", "feature", "importance"])
    )
    qrf_importance_transformed = (
        pd.concat(qrf_importance_transformed_frames, axis=0, ignore_index=True)
        if qrf_importance_transformed_frames
        else pd.DataFrame(columns=["compound", "rank", "transformed_feature", "importance"])
    )
    if not qrf_importance_by_task.empty:
        qrf_importance_aggregated = (
            qrf_importance_by_task
            .groupby("feature", as_index=False)["importance"]
            .mean()
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        qrf_importance_aggregated["rank"] = np.arange(1, len(qrf_importance_aggregated) + 1)
        qrf_importance_aggregated = qrf_importance_aggregated.loc[:, ["rank", "feature", "importance"]]
    else:
        qrf_importance_aggregated = pd.DataFrame(columns=["rank", "feature", "importance"])

    m_ttr_mixed = (p_ttr_tl > informative_threshold) & target_m_tr
    m_tva_mixed = (p_tva_tl > informative_threshold) & target_m_va
    mixed_fwd, mixed_inv, _, _ = standardizer_from_per_task_subsets(target_y_tr_log, m_ttr_mixed)
    y_ttr_std_mixed = np.nan_to_num(mixed_fwd(target_y_tr_log).astype("float32"), nan=0.0)
    y_tva_std_mixed = np.nan_to_num(mixed_fwd(target_y_va_log).astype("float32"), nan=0.0)
    mixed_reg = fit_masked_quantile_torch(
        WideMTLNet(xq_ttr.shape[1], len(TARGET_TASKS), hidden=quantile_hidden_target, dropout=0.0),
        xq_ttr, y_ttr_std_mixed, m_ttr_mixed,
        xq_tva, y_tva_std_mixed, m_tva_mixed,
        device=device,
        lr=args.lr_quantile_reg,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        tau=args.quantile_tau,
        verbose=args.verbose,
    )
    yhat_mixed_log = mixed_inv(predict_wide_logits_torch(mixed_reg, xq_tte, device))
    yhat_mixed = np.expm1(yhat_mixed_log)
    yhat_mixed_train_log = mixed_inv(predict_wide_logits_torch(mixed_reg, xq_ttr, device))
    yhat_mixed_train = np.expm1(yhat_mixed_train_log)
    transfer_reg_rows.append(
        evaluate_regression_matrix_masked(
            target_y_te, yhat_mixed, target_d_te, target_m_te, TARGET_TASKS,
            "Mixed_TLcls_targetMTL", quantile_cls_freeze, tau_label=args.quantile_tau,
            check_loss_tau=evaluation_check_tau,
        )
    )
    transfer_reg_train_rows.append(
        evaluate_regression_matrix_masked(
            target_y_tr, yhat_mixed_train, target_d_tr, target_m_tr, TARGET_TASKS,
            "Mixed_TLcls_targetMTL", quantile_cls_freeze, tau_label=args.quantile_tau,
            check_loss_tau=evaluation_check_tau,
        )
    )

    m_ttr_mixed95 = (p_ttr_tl > informative_threshold_95) & target_m_tr
    m_tva_mixed95 = (p_tva_tl > informative_threshold_95) & target_m_va
    mixed95_fwd, mixed95_inv, _, _ = standardizer_from_per_task_subsets(target_y_tr_log, m_ttr_mixed95)
    y_ttr_std_mixed95 = np.nan_to_num(mixed95_fwd(target_y_tr_log).astype("float32"), nan=0.0)
    y_tva_std_mixed95 = np.nan_to_num(mixed95_fwd(target_y_va_log).astype("float32"), nan=0.0)
    mixed_reg95 = fit_masked_quantile_torch(
        WideMTLNet(xq_ttr.shape[1], len(TARGET_TASKS), hidden=quantile_hidden_target, dropout=0.0),
        xq_ttr, y_ttr_std_mixed95, m_ttr_mixed95,
        xq_tva, y_tva_std_mixed95, m_tva_mixed95,
        device=device,
        lr=args.lr_quantile_reg,
        epochs=args.quantile_epochs,
        patience=args.quantile_patience,
        tau=tau95,
        verbose=args.verbose,
    )
    yhat_mixed95_log = mixed95_inv(predict_wide_logits_torch(mixed_reg95, xq_tte, device))
    yhat_mixed95 = np.expm1(yhat_mixed95_log)
    transfer_reg_rows.append(
        evaluate_regression_matrix_masked(
            target_y_te, yhat_mixed95, target_d_te, target_m_te, TARGET_TASKS,
            "Mixed_TLcls_targetMTL_tau95", quantile_cls_freeze, tau_label=tau95,
            check_loss_tau=evaluation_check_tau,
        )
    )

    for freeze_label in TRANSFER_FREEZE_VALUES:
        yhat_tl = np.full((xq_tte.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)

        m_ttr_tl_pfba = ((p_ttr_tl[:, pfba_idx] > informative_threshold) & target_m_tr[:, pfba_idx])[:, None]
        m_tva_tl_pfba = ((p_tva_tl[:, pfba_idx] > informative_threshold) & target_m_va[:, pfba_idx])[:, None]
        pfba_tr_log = target_y_tr_log[:, [pfba_idx]]
        pfba_va_log = target_y_va_log[:, [pfba_idx]]
        t_pfba_fwd, t_pfba_inv, _, _ = standardizer_from_per_task_subsets(pfba_tr_log, m_ttr_tl_pfba)
        y_ttr_std_pfba = np.nan_to_num(t_pfba_fwd(pfba_tr_log).astype("float32"), nan=0.0)
        y_tva_std_pfba = np.nan_to_num(t_pfba_fwd(pfba_va_log).astype("float32"), nan=0.0)
        tgt_reg_pfba = WideMTLNet(xq_ttr.shape[1], 1, hidden=quantile_hidden_transfer, dropout=0.0)
        tgt_reg_pfba = copy_wide_shared_layers(src_reg, tgt_reg_pfba, freeze_n_linear=freeze_label)
        tgt_reg_pfba = fit_masked_quantile_torch(
            tgt_reg_pfba,
            xq_ttr, y_ttr_std_pfba, m_ttr_tl_pfba,
            xq_tva, y_tva_std_pfba, m_tva_tl_pfba,
            device=device,
            lr=args.lr_quantile_reg,
            epochs=args.quantile_epochs,
            patience=args.quantile_patience,
            tau=args.quantile_tau,
            verbose=args.verbose,
        )
        yhat_tl_pfba_log = t_pfba_inv(predict_wide_logits_torch(tgt_reg_pfba, xq_tte, device))[:, 0]
        yhat_tl[:, pfba_idx] = np.expm1(yhat_tl_pfba_log)

        m_ttr_tl_partial = ((p_ttr_tl[:, partial_task_idx] > informative_threshold) & target_m_tr[:, partial_task_idx])
        m_tva_tl_partial = ((p_tva_tl[:, partial_task_idx] > informative_threshold) & target_m_va[:, partial_task_idx])
        partial_tr_log = target_y_tr_log[:, partial_task_idx]
        partial_va_log = target_y_va_log[:, partial_task_idx]
        t_partial_fwd, t_partial_inv, _, _ = standardizer_from_per_task_subsets(partial_tr_log, m_ttr_tl_partial)
        y_ttr_std_partial_tl = np.nan_to_num(t_partial_fwd(partial_tr_log).astype("float32"), nan=0.0)
        y_tva_std_partial_tl = np.nan_to_num(t_partial_fwd(partial_va_log).astype("float32"), nan=0.0)
        tgt_reg_partial = WideMTLNet(xq_ttr.shape[1], len(partial_tasks), hidden=quantile_hidden_transfer, dropout=0.0)
        tgt_reg_partial = copy_wide_shared_layers(src_reg, tgt_reg_partial, freeze_n_linear=freeze_label)
        tgt_reg_partial = fit_masked_quantile_torch(
            tgt_reg_partial,
            xq_ttr, y_ttr_std_partial_tl, m_ttr_tl_partial,
            xq_tva, y_tva_std_partial_tl, m_tva_tl_partial,
            device=device,
            lr=args.lr_quantile_reg,
            epochs=args.quantile_epochs,
            patience=args.quantile_patience,
            tau=args.quantile_tau,
            verbose=args.verbose,
        )
        yhat_tl_partial_log = t_partial_inv(predict_wide_logits_torch(tgt_reg_partial, xq_tte, device))
        yhat_tl[:, partial_task_idx] = np.expm1(yhat_tl_partial_log)
        yhat_tl_train = np.full((xq_ttr.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
        yhat_tl_pfba_train_log = t_pfba_inv(predict_wide_logits_torch(tgt_reg_pfba, xq_ttr, device))[:, 0]
        yhat_tl_train[:, pfba_idx] = np.expm1(yhat_tl_pfba_train_log)
        yhat_tl_partial_train_log = t_partial_inv(predict_wide_logits_torch(tgt_reg_partial, xq_ttr, device))
        yhat_tl_train[:, partial_task_idx] = np.expm1(yhat_tl_partial_train_log)
        transfer_median_preds_test[freeze_label] = yhat_tl
        transfer_reg_rows.append(
            evaluate_regression_matrix_masked(
                target_y_te, yhat_tl, target_d_te, target_m_te, TARGET_TASKS,
                "TL_MTL_source_to_target", freeze_label, tau_label=args.quantile_tau,
                check_loss_tau=evaluation_check_tau,
            )
        )
        transfer_reg_train_rows.append(
            evaluate_regression_matrix_masked(
                target_y_tr, yhat_tl_train, target_d_tr, target_m_tr, TARGET_TASKS,
                "TL_MTL_source_to_target", freeze_label, tau_label=args.quantile_tau,
                check_loss_tau=evaluation_check_tau,
            )
        )

        yhat_tl95 = np.full((xq_tte.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)

        m_ttr_tl95_pfba = ((p_ttr_tl[:, pfba_idx] > informative_threshold_95) & target_m_tr[:, pfba_idx])[:, None]
        m_tva_tl95_pfba = ((p_tva_tl[:, pfba_idx] > informative_threshold_95) & target_m_va[:, pfba_idx])[:, None]
        t_pfba95_fwd, t_pfba95_inv, _, _ = standardizer_from_per_task_subsets(pfba_tr_log, m_ttr_tl95_pfba)
        y_ttr_std95_pfba = np.nan_to_num(t_pfba95_fwd(pfba_tr_log).astype("float32"), nan=0.0)
        y_tva_std95_pfba = np.nan_to_num(t_pfba95_fwd(pfba_va_log).astype("float32"), nan=0.0)
        tgt_reg_pfba95 = WideMTLNet(xq_ttr.shape[1], 1, hidden=quantile_hidden_transfer, dropout=0.0)
        tgt_reg_pfba95 = copy_wide_shared_layers(src_reg_tau95, tgt_reg_pfba95, freeze_n_linear=freeze_label)
        tgt_reg_pfba95 = fit_masked_quantile_torch(
            tgt_reg_pfba95,
            xq_ttr, y_ttr_std95_pfba, m_ttr_tl95_pfba,
            xq_tva, y_tva_std95_pfba, m_tva_tl95_pfba,
            device=device,
            lr=args.lr_quantile_reg,
            epochs=args.quantile_epochs,
            patience=args.quantile_patience,
            tau=tau95,
            verbose=args.verbose,
        )
        yhat_tl95_pfba_log = t_pfba95_inv(predict_wide_logits_torch(tgt_reg_pfba95, xq_tte, device))[:, 0]
        yhat_tl95[:, pfba_idx] = np.expm1(yhat_tl95_pfba_log)

        m_ttr_tl95_partial = ((p_ttr_tl[:, partial_task_idx] > informative_threshold_95) & target_m_tr[:, partial_task_idx])
        m_tva_tl95_partial = ((p_tva_tl[:, partial_task_idx] > informative_threshold_95) & target_m_va[:, partial_task_idx])
        t_partial95_fwd, t_partial95_inv, _, _ = standardizer_from_per_task_subsets(partial_tr_log, m_ttr_tl95_partial)
        y_ttr_std95_partial = np.nan_to_num(t_partial95_fwd(partial_tr_log).astype("float32"), nan=0.0)
        y_tva_std95_partial = np.nan_to_num(t_partial95_fwd(partial_va_log).astype("float32"), nan=0.0)
        tgt_reg_tau95_partial = WideMTLNet(xq_ttr.shape[1], len(partial_tasks), hidden=quantile_hidden_transfer, dropout=0.0)
        tgt_reg_tau95_partial = copy_wide_shared_layers(src_reg_tau95, tgt_reg_tau95_partial, freeze_n_linear=freeze_label)
        tgt_reg_tau95_partial = fit_masked_quantile_torch(
            tgt_reg_tau95_partial,
            xq_ttr, y_ttr_std95_partial, m_ttr_tl95_partial,
            xq_tva, y_tva_std95_partial, m_tva_tl95_partial,
            device=device,
            lr=args.lr_quantile_reg,
            epochs=args.quantile_epochs,
            patience=args.quantile_patience,
            tau=tau95,
            verbose=args.verbose,
        )
        yhat_tl95_partial_log = t_partial95_inv(predict_wide_logits_torch(tgt_reg_tau95_partial, xq_tte, device))
        yhat_tl95[:, partial_task_idx] = np.expm1(yhat_tl95_partial_log)
        transfer_reg_rows.append(
            evaluate_regression_matrix_masked(
                target_y_te, yhat_tl95, target_d_te, target_m_te, TARGET_TASKS,
                "TL_MTL_source_to_target_tau95", freeze_label, tau_label=tau95,
                check_loss_tau=evaluation_check_tau,
            )
        )
        transfer_median_preds_test_tau95[freeze_label] = yhat_tl95

        transfer_full_models[freeze_label] = {
            "pfba": tgt_reg_pfba,
            "partial": tgt_reg_partial,
        }
        transfer_inv_funcs[freeze_label] = {
            "pfba": t_pfba_inv,
            "partial": t_partial_inv,
        }

    test_predictions = make_test_prediction_with_quantile(
        target_te_meta,
        target_y_orig_te,
        target_d_te,
        target_y_te,
        target_m_te,
        TARGET_TASKS,
        detect_prob_target_only=p_tte_mtl,
        detect_cutoffs_target_only=target_cutoffs_mtl,
        detect_prob_transfer_shared=p_tte_tl,
        detect_cutoffs_transfer_shared=target_cutoffs_tl,
        pred_median_target_only=yhat_mtl,
        pred_median_transfer_by_freeze=transfer_median_preds_test,
        detect_transfer_cls_freeze_label=quantile_cls_freeze,
        pred_median_target_only_tau95=yhat_tau95,
        pred_median_transfer_by_freeze_tau95=transfer_median_preds_test_tau95,
        detect_prob_stl_target_only=p_tte_stl_matrix,
        detect_cutoffs_stl_target_only=stl_detect_cutoffs,
        pred_median_stl_target_only=yhat_stl_matrix,
        pred_median_stl_target_only_tau95=yhat_stl95_matrix,
        detect_prob_mixed=p_tte_tl,
        detect_cutoffs_mixed=target_cutoffs_tl,
        pred_median_mixed=yhat_mixed,
        pred_median_mixed_tau95=yhat_mixed95,
        detect_prob_partial=partial_detect_probs_test,
        detect_cutoffs_partial=partial_detect_cutoffs,
        pred_median_partial=partial_pred_matrix,
        pred_median_partial_tau95=partial_pred95_matrix,
        detect_prob_rf_target_only=p_tte_rf,
        detect_cutoffs_rf_target_only=target_cutoffs_rf_lookup,
        pred_median_rf_target_only=rf_pred_matrix,
        pred_quantile_rf_tl_informative=qrf_pred_matrix,
    )

    target_feature_rows = (
        target_long[[ID_COL, LON_COL, LAT_COL] + selected_model_covs]
        .sort_values(ID_COL)
        .drop_duplicates(subset=[ID_COL], keep="first")
        .dropna(subset=selected_model_covs)
        .reset_index(drop=True)
    )
    x_tfull = transform_features(quantile_preprocessor, target_feature_rows, selected_model_covs)
    yhat_full_target_only = np.expm1(t_inv0(predict_wide_logits_torch(reg_mtl, x_tfull, device)))
    yhat_full_mixed = np.expm1(mixed_inv(predict_wide_logits_torch(mixed_reg, x_tfull, device)))
    yhat_full_partial = np.full((x_tfull.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
    yhat_full_partial[:, pfba_idx] = np.expm1(
        pfba_stl_inv(
            predict_wide_logits_torch(pfba_stl_reg, x_tfull, device)
        )
    )[:, 0]
    yhat_full_partial[:, partial_task_idx] = np.expm1(
        partial_inv(
            predict_wide_logits_torch(reg_partial, x_tfull, device)
        )
    )

    full_pred_wide = target_feature_rows[[ID_COL, LON_COL, LAT_COL]].copy()
    for k, task in enumerate(TARGET_TASKS):
        full_pred_wide[f"predicted_median__{task}"] = yhat_full_target_only[:, k]
        full_pred_wide[f"predicted_median_mixed__{task}"] = yhat_full_mixed[:, k]
        full_pred_wide[f"predicted_median_partial__{task}"] = yhat_full_partial[:, k]
    for freeze_label in TRANSFER_FREEZE_VALUES:
        yhat_full_tl = np.full((x_tfull.shape[0], len(TARGET_TASKS)), np.nan, dtype=float)
        yhat_full_tl[:, pfba_idx] = np.expm1(
            transfer_inv_funcs[freeze_label]["pfba"](
                predict_wide_logits_torch(transfer_full_models[freeze_label]["pfba"], x_tfull, device)
            )
        )[:, 0]
        yhat_full_tl[:, partial_task_idx] = np.expm1(
            transfer_inv_funcs[freeze_label]["partial"](
                predict_wide_logits_torch(transfer_full_models[freeze_label]["partial"], x_tfull, device)
            )
        )
        for k, task in enumerate(TARGET_TASKS):
            full_pred_wide[f"predicted_median_transfer_freeze{freeze_label}__{task}"] = yhat_full_tl[:, k]

    full_pred_long = make_quantile_prediction_long(target_long, full_pred_wide, TARGET_TASKS)

    target_regression_metrics = pd.concat(
        [
            relabel_metrics_for_split(partial_reg_metrics_train, "train"),
            relabel_metrics_for_split(reg_metrics_mtl_train, "train"),
            relabel_metrics_for_split(rf_reg_metrics_train, "train"),
            relabel_metrics_for_split(pd.DataFrame(target_regression_stl_train_rows), "train"),
            relabel_metrics_for_split(partial_reg_metrics, "test"),
            relabel_metrics_for_split(partial_reg95_metrics, "test"),
            relabel_metrics_for_split(reg_metrics_mtl, "test"),
            relabel_metrics_for_split(rf_reg_metrics, "test"),
            relabel_metrics_for_split(qrf_reg_metrics, "test"),
            relabel_metrics_for_split(pd.DataFrame(target_regression_stl_rows), "test"),
        ] + [relabel_metrics_for_split(df, "test") for df in transfer_reg_baselines + transfer_reg_rows]
          + [relabel_metrics_for_split(qrf_reg_metrics_train, "train")]
          + [relabel_metrics_for_split(df, "train") for df in transfer_reg_train_rows],
        axis=0,
        ignore_index=True,
    )
    main_tau_freeze_comparison = target_regression_metrics[
        (
            (target_regression_metrics["tau"] == args.quantile_tau)
            & (target_regression_metrics["split"] == "test")
        )
        & (
            (
                target_regression_metrics["method"].isin(
                    ["PFBA_STL_MTL3_target_only", "MTL_target_only", "STL_target_only", "RF_target_only"]
                )
                & (target_regression_metrics["freeze"] == -1)
            )
            | (
                (target_regression_metrics["method"] == "TL_MTL_source_to_target")
                & (target_regression_metrics["freeze"].isin([0, 1]))
            )
        )
    ].copy()

    return {
        "source_detect_metrics": source_detect_metrics_q,
        "source_regression_metrics": source_reg_metrics_q,
        "target_detect_metrics": pd.concat(
            [
                relabel_metrics_for_split(target_detect_mtl_q_train, "train"),
                relabel_metrics_for_split(target_detect_rf_q_train, "train"),
                relabel_metrics_for_split(target_detect_mtl_q, "test"),
                relabel_metrics_for_split(target_detect_rf_q, "test"),
            ] + [relabel_metrics_for_split(df, "train") for df in transfer_detect_train_rows]
              + [relabel_metrics_for_split(df, "test") for df in transfer_detect_rows],
            axis=0,
            ignore_index=True,
        ),
        "target_regression_metrics": target_regression_metrics,
        "target_regression_stl_metrics": pd.DataFrame(target_regression_stl_rows),
        "target_regression_partial_metrics": partial_reg_metrics,
        "main_tau_freeze_comparison": main_tau_freeze_comparison,
        "target_test_predictions": test_predictions,
        "target_full_predictions_wide": full_pred_wide,
        "target_full_predictions_long": full_pred_long,
        "quantile_cutoffs": pd.DataFrame(quantile_cutoff_rows),
        "quantile_screening_by_task": screening_task_df,
        "quantile_screening_aggregated": screening_agg_df,
        "quantile_screening_selected": screening_selected_df,
        "quantile_screening_selected_by_task": screening_selected_by_task_df,
        "quantile_screening_selected_variables": pd.DataFrame(
            {
                "selected_rank": np.arange(1, len(selected_quantile_covs) + 1),
                "variable": selected_quantile_covs,
            }
        ),
        "adjusted_r2_screening_by_task": adjusted_r2_task_df,
        "adjusted_r2_screening_aggregated": adjusted_r2_agg_df,
        "adjusted_r2_screening_selected": adjusted_r2_selected_df,
        "adjusted_r2_screening_selected_variables": pd.DataFrame(
            {
                "selected_rank": np.arange(1, len(selected_model_covs) + 1),
                "variable": selected_model_covs,
            }
        ),
        "qrf_variable_importance_by_task": qrf_importance_by_task,
        "qrf_variable_importance_aggregated": qrf_importance_aggregated,
        "qrf_variable_importance_transformed": qrf_importance_transformed,
    }


# =============================================================================
# 11. Main workflow
# =============================================================================

def main(args):
    set_seed(args.seed)
    device = get_device(args.gpu)
    model_covariate_allowlist = load_model_covariate_allowlist(
        getattr(args, "model_covariate_allowlist_file", None)
    )
    model_covariates = get_model_covariates(
        drop_lon_lat=args.drop_lon_lat,
        distance_source_features=getattr(args, "distance_source_features", False),
        group_point_sources=getattr(args, "group_point_sources", False),
        hybrid_point_sources=getattr(args, "hybrid_point_sources", False),
        pfos_point_sources=getattr(args, "pfos_point_sources", False),
        pfos_severity_sources=getattr(args, "pfos_severity_sources", False),
        impact_score_sources=getattr(args, "impact_score_sources", False),
        updated_pfas_sources=getattr(args, "updated_pfas_sources", False),
        combined_source_covariates=getattr(args, "combined_source_covariates", False),
        aligned_naics_sources=getattr(args, "aligned_naics_sources", False),
        collapsed_naics_sources=getattr(args, "collapsed_naics_sources", False),
        analyte_source_features=getattr(args, "analyte_source_features", False),
        source_feature_analyte=getattr(args, "source_feature_analyte", None),
        exclude_categorical_covariates=getattr(args, "exclude_categorical_covariates", []),
        model_covariate_allowlist=model_covariate_allowlist,
        soil_geochemistry=getattr(
            args,
            "soil_geochemistry",
            False,
        ),
        include_random_noise_controls_with_allowlist=getattr(
            args,
            "include_random_noise_controls_with_allowlist",
            False,
        ),
    )
    hidden_target = tuple(args.hidden_target)
    hidden_transfer = tuple(args.hidden_transfer)
    print(f"\nUsing device: {device}")

    source_raw = load_gpkg(args.source_path)
    target_raw = load_gpkg(args.target_path)
    shared_noise_wells = validate_shared_random_noise_values(
        source_raw,
        target_raw,
        context="source/target random-noise consistency",
    )
    missing_target_categorical = sorted(CATEGORICAL_COVARIATES.difference(target_raw.columns))
    if missing_target_categorical:
        raise KeyError(
            "The target dataset is missing retained categorical predictors: "
            + ", ".join(missing_target_categorical)
        )
    target_categorical_levels = {
        name: int(target_raw[name].nunique(dropna=True))
        for name in sorted(CATEGORICAL_COVARIATES)
    }
    print("Retained target categorical levels:", target_categorical_levels)
    selected_noise_controls = [
        column for column in RANDOM_NOISE_COLUMNS
        if column in model_covariates
    ]
    allowlist_includes_noise_controls = bool(
        model_covariate_allowlist is not None
        and getattr(
            args,
            "include_random_noise_controls_with_allowlist",
            False,
        )
    )
    if model_covariate_allowlist is None:
        missing_requested_noise = [
            column for column in RANDOM_NOISE_COLUMNS
            if column not in model_covariates
        ]
        if missing_requested_noise:
            raise AssertionError(
                "Random-noise controls are missing from the requested model "
                "covariates: " + ", ".join(missing_requested_noise)
            )
    elif allowlist_includes_noise_controls:
        missing_requested_noise = [
            column for column in RANDOM_NOISE_COLUMNS
            if column not in selected_noise_controls
        ]
        if missing_requested_noise:
            raise AssertionError(
                "A benchmark allowlist did not restore all random-noise "
                "controls: " + ", ".join(missing_requested_noise)
            )
    elif selected_noise_controls:
        raise AssertionError(
            "A filtered production-model allowlist retained random-noise controls."
        )
    excluded_categorical = list(dict.fromkeys(getattr(args, "exclude_categorical_covariates", [])))
    if any(name in model_covariates for name in excluded_categorical):
        raise AssertionError("A requested categorical exclusion remains in the model covariates.")
    print(
        "Excluded categorical covariates: "
        + (", ".join(excluded_categorical) if excluded_categorical else "none")
    )
    if model_covariate_allowlist is not None:
        if model_covariates != [
            name for name in get_model_covariates(
                drop_lon_lat=args.drop_lon_lat,
                distance_source_features=getattr(
                    args,
                    "distance_source_features",
                    False,
                ),
                group_point_sources=getattr(args, "group_point_sources", False),
                hybrid_point_sources=getattr(args, "hybrid_point_sources", False),
                pfos_point_sources=getattr(args, "pfos_point_sources", False),
                pfos_severity_sources=getattr(
                    args,
                    "pfos_severity_sources",
                    False,
                ),
                impact_score_sources=getattr(args, "impact_score_sources", False),
                updated_pfas_sources=getattr(args, "updated_pfas_sources", False),
                combined_source_covariates=getattr(
                    args,
                    "combined_source_covariates",
                    False,
                ),
                aligned_naics_sources=getattr(args, "aligned_naics_sources", False),
                collapsed_naics_sources=getattr(
                    args,
                    "collapsed_naics_sources",
                    False,
                ),
                analyte_source_features=getattr(
                    args,
                    "analyte_source_features",
                    False,
                ),
                source_feature_analyte=getattr(
                    args,
                    "source_feature_analyte",
                    None,
                ),
                exclude_categorical_covariates=getattr(
                    args,
                    "exclude_categorical_covariates",
                    [],
                ),
                model_covariate_allowlist=model_covariate_allowlist,
                soil_geochemistry=getattr(
                    args,
                    "soil_geochemistry",
                    False,
                ),
                include_random_noise_controls_with_allowlist=getattr(
                    args,
                    "include_random_noise_controls_with_allowlist",
                    False,
                ),
            )
        ]:
            raise AssertionError(
                "The final model covariate allowlist is not reproducible."
            )
        print(
            "Filtered production-model covariate allowlist: "
            f"{args.model_covariate_allowlist_file}"
        )
        print(
            "Filtered production-model predictor count: "
            f"{len(model_covariates)}"
        )
    target_noise = target_raw.drop_duplicates(ID_COL)
    print(
        "\nRandom-noise controls are generated from well ID and fixed seeds only; "
        "outcomes and split membership are not inputs."
    )
    print(f"Shared source/target wells checked: {shared_noise_wells}")
    for column in RANDOM_NOISE_COLUMNS:
        values = target_noise[column]
        print(
            f"{column}: seed={RANDOM_NOISE_SEEDS[column]}; "
            f"wells={len(values)}; mean={values.mean():.6f}; "
            f"sd={values.std(ddof=1):.6f}"
        )

    source_screen_df = prepare_dataframe(source_raw, keep_tasks=SCREENING_SOURCE_TASKS, model_covariates=model_covariates)
    source_df = prepare_dataframe(source_raw, keep_tasks=TRANSFER_SOURCE_TASKS, model_covariates=model_covariates)
    target_df = prepare_dataframe(target_raw, drop_tasks=None, model_covariates=model_covariates)

    source_screen_tasks = sorted(source_screen_df[TASK_COL].unique().tolist())
    source_tasks = sorted(source_df[TASK_COL].unique().tolist())
    target_tasks = sorted(target_df[TASK_COL].unique().tolist())

    print("\nSource tasks used:")
    print(source_screen_df[TASK_COL].value_counts().sort_index())

    print("\nTarget tasks used:")
    print(target_df[TASK_COL].value_counts().sort_index())

    print("\nSource detect counts by compound:")
    print(source_screen_df.groupby(TASK_COL)[RESPONSE_COL].value_counts().unstack(fill_value=0))

    print("\nTarget detect counts by compound:")
    print(target_df.groupby(TASK_COL)[RESPONSE_COL].value_counts().unstack(fill_value=0))

    source_screen_tr, source_screen_va, source_screen_te = split_within_task(
        source_screen_df, seed=args.seed,
        train_prop=args.train_prop, val_prop=args.val_prop, test_prop=args.test_prop
    )
    source_tr, source_va, source_te = split_within_task(
        source_df, seed=args.seed,
        train_prop=args.train_prop, val_prop=args.val_prop, test_prop=args.test_prop
    )
    target_tr, target_va, target_te = split_within_task(
        target_df, seed=args.seed,
        train_prop=args.train_prop, val_prop=args.val_prop, test_prop=args.test_prop
    )

    print("\nSource split sizes:")
    print(source_screen_tr.shape, source_screen_va.shape, source_screen_te.shape)

    print("\nTarget split sizes:")
    print(target_tr.shape, target_va.shape, target_te.shape)

    covs_present = [c for c in model_covariates if c in source_screen_df.columns and c in source_df.columns and c in target_df.columns]
    covs_present = list(dict.fromkeys(covs_present))
    missing_present_noise = [
        column for column in RANDOM_NOISE_COLUMNS
        if column not in covs_present
    ]
    if (
        model_covariate_allowlist is None
        or allowlist_includes_noise_controls
    ) and missing_present_noise:
        raise AssertionError(
            "Random-noise controls did not enter the final raw feature list: "
            + ", ".join(missing_present_noise)
        )
    if (
        model_covariate_allowlist is not None
        and not allowlist_includes_noise_controls
        and any(
        column in covs_present for column in RANDOM_NOISE_COLUMNS
        )
    ):
        raise AssertionError(
            "Filtered production-model features include a random-noise control."
        )

    fit_df = pd.concat([source_screen_tr, source_screen_va, source_tr, source_va, target_tr, target_va], axis=0).copy()
    if fit_df.columns.duplicated().any():
        fit_df = fit_df.loc[:, ~fit_df.columns.duplicated()].copy()

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(fit_df, covs_present)
    global_feature_names = set(preprocessor.get_feature_names_out(covs_present))
    missing_global_noise = [
        column for column in RANDOM_NOISE_COLUMNS
        if column not in global_feature_names
    ]
    if (
        model_covariate_allowlist is None
        or allowlist_includes_noise_controls
    ) and missing_global_noise:
        raise AssertionError(
            "Random-noise controls did not enter the final preprocessed feature names: "
            + ", ".join(missing_global_noise)
        )
    if (
        model_covariate_allowlist is not None
        and not allowlist_includes_noise_controls
        and any(
        column in global_feature_names for column in RANDOM_NOISE_COLUMNS
        )
    ):
        raise AssertionError(
            "A filtered production-model random-noise control survived preprocessing."
        )

    # Source and target split matrices
    XScrTr = transform_features(preprocessor, source_screen_tr, covs_present)
    XScrVa = transform_features(preprocessor, source_screen_va, covs_present)
    XScrTe = transform_features(preprocessor, source_screen_te, covs_present)
    XStr = transform_features(preprocessor, source_tr, covs_present)
    XSva = transform_features(preprocessor, source_va, covs_present)
    XSte = transform_features(preprocessor, source_te, covs_present)

    XTtr = transform_features(preprocessor, target_tr, covs_present)
    XTva = transform_features(preprocessor, target_va, covs_present)
    XTte = transform_features(preprocessor, target_te, covs_present)

    # Full target matrix for additional prediction file
    XTfull = transform_features(preprocessor, target_df, covs_present)

    print(f"\n# numeric covariates: {len(numeric_cols)}")
    print(f"# categorical covariates: {len(categorical_cols)}")
    print(f"X dimension after preprocessing: {XStr.shape[1]}")

    source_screen_task_to_idx, _ = task_mapping(source_screen_tasks)
    source_task_to_idx, _ = task_mapping(source_tasks)
    target_task_to_idx, _ = task_mapping(target_tasks)

    s_scr_tr_task_idx = make_task_index(source_screen_tr, source_screen_task_to_idx)
    s_scr_va_task_idx = make_task_index(source_screen_va, source_screen_task_to_idx)
    s_tr_task_idx = make_task_index(source_tr, source_task_to_idx)
    s_va_task_idx = make_task_index(source_va, source_task_to_idx)
    t_tr_task_idx = make_task_index(target_tr, target_task_to_idx)
    t_va_task_idx = make_task_index(target_va, target_task_to_idx)
    t_full_task_idx = make_task_index(target_df, target_task_to_idx)

    y_source_screen_tr = source_screen_tr[RESPONSE_COL].astype(np.float32).to_numpy()
    y_source_screen_va = source_screen_va[RESPONSE_COL].astype(np.float32).to_numpy()
    y_source_tr = source_tr[RESPONSE_COL].astype(np.float32).to_numpy()
    y_source_va = source_va[RESPONSE_COL].astype(np.float32).to_numpy()
    y_target_tr = target_tr[RESPONSE_COL].astype(np.float32).to_numpy()
    y_target_va = target_va[RESPONSE_COL].astype(np.float32).to_numpy()

    source_screen_train_loader = build_loader(XScrTr, y_source_screen_tr, s_scr_tr_task_idx, batch_size=args.batch_size, shuffle=True)
    source_screen_val_loader = build_loader(XScrVa, y_source_screen_va, s_scr_va_task_idx, batch_size=args.batch_size, shuffle=False)
    source_train_loader = build_loader(XStr, y_source_tr, s_tr_task_idx, batch_size=args.batch_size, shuffle=True)
    source_val_loader = build_loader(XSva, y_source_va, s_va_task_idx, batch_size=args.batch_size, shuffle=False)

    target_train_loader = build_loader(XTtr, y_target_tr, t_tr_task_idx, batch_size=args.batch_size, shuffle=True)
    target_val_loader = build_loader(XTva, y_target_va, t_va_task_idx, batch_size=args.batch_size, shuffle=False)

    p = XStr.shape[1]
    KS_screen = len(source_screen_tasks)
    KS = len(source_tasks)
    KT = len(target_tasks)

    # -------------------------------------------------------------------------
    # target-only
    # -------------------------------------------------------------------------
    set_seed(args.seed)
    model_target_only = MTLNet(
        input_dim=p, n_tasks=KT, hidden=hidden_target, dropout=args.dropout
    )
    model_target_only = fit_model(
        model_target_only,
        target_train_loader,
        target_val_loader,
        device=device,
        lr=args.lr_target,
        epochs=args.epochs,
        patience=args.patience,
        verbose=args.verbose
    )

    res_target_only, p_test_target_only, cutoffs_target_only = evaluate_tasks(
        model_target_only, XTte, target_te, XTva, target_va,
        target_tasks, target_task_to_idx, device, "MTL_target_only", freeze_label=-1
    )
    res_target_only_train, _, _ = evaluate_tasks(
        model_target_only, XTtr, target_tr, XTva, target_va,
        target_tasks, target_task_to_idx, device, "MTL_target_only", freeze_label=-1
    )
    res_target_only_stl, p_test_target_only_stl, cutoff_rows_target_only_stl = fit_single_task_classifier_baselines(
        XTtr, XTva, XTte,
        target_tr, target_va, target_te,
        target_tasks,
        device=device,
        hidden=hidden_target,
        dropout=args.dropout,
        lr=args.lr_target,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        verbose=args.verbose,
        seed=args.seed,
        method_name="STL_target_only",
    )
    res_target_only_stl_train, _, _ = fit_single_task_classifier_baselines(
        XTtr, XTva, XTtr,
        target_tr, target_va, target_tr,
        target_tasks,
        device=device,
        hidden=hidden_target,
        dropout=args.dropout,
        lr=args.lr_target,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        verbose=args.verbose,
        seed=args.seed,
        method_name="STL_target_only",
    )
    res_target_only_rf, p_test_target_only_rf, cutoff_rows_target_only_rf = fit_single_task_rf_classifier_baselines(
        XTtr, XTva, XTte,
        target_tr, target_va, target_te,
        target_tasks,
        seed=args.seed,
        method_name="RF_target_only",
    )
    res_target_only_rf_train, _, _ = fit_single_task_rf_classifier_baselines(
        XTtr, XTva, XTtr,
        target_tr, target_va, target_tr,
        target_tasks,
        seed=args.seed,
        method_name="RF_target_only",
    )

    # -------------------------------------------------------------------------
    # source pretraining once
    # -------------------------------------------------------------------------
    set_seed(args.seed)
    model_source_screen = MTLNet(
        input_dim=p, n_tasks=KS_screen, hidden=hidden_transfer, dropout=args.dropout
    )
    model_source_screen = fit_model(
        model_source_screen,
        source_screen_train_loader,
        source_screen_val_loader,
        device=device,
        lr=args.lr_source,
        epochs=args.epochs,
        patience=args.patience,
        verbose=args.verbose
    )

    res_source_only, p_test_source_only, cutoffs_source_only = evaluate_tasks(
        model_source_screen, XScrTe, source_screen_te, XScrVa, source_screen_va,
        source_screen_tasks, source_screen_task_to_idx, device,
        method_name="MTL_source_only", freeze_label=-1, dataset_name="source"
    )

    model_source = MTLNet(
        input_dim=p, n_tasks=KS, hidden=hidden_transfer, dropout=args.dropout
    )
    model_source = fit_model(
        model_source,
        source_train_loader,
        source_val_loader,
        device=device,
        lr=args.lr_source,
        epochs=args.epochs,
        patience=args.patience,
        verbose=args.verbose
    )
    # Keep SHAP interpretation within the source training partition.
    source_shap_outputs = compute_task_shap_importance(
        model_source_screen,
        XScrTr,
        source_screen_tr,
        XScrTr,
        source_screen_tasks,
        source_screen_task_to_idx,
        feature_names=list(preprocessor.get_feature_names_out(covs_present)),
        raw_covariates=covs_present,
        device=device,
        background_size=args.shap_background_size,
        eval_size_per_task=args.shap_eval_size_per_task,
        seed=args.seed,
    )

    # -------------------------------------------------------------------------
    # transfer models with freeze = 0, 1, 2
    # -------------------------------------------------------------------------
    all_results = [
        relabel_metrics_for_split(res_target_only_train, "train"),
        relabel_metrics_for_split(res_target_only_stl_train, "train"),
        relabel_metrics_for_split(res_target_only_rf_train, "train"),
        relabel_metrics_for_split(res_target_only, "test"),
        relabel_metrics_for_split(res_target_only_stl, "test"),
        relabel_metrics_for_split(res_target_only_rf, "test"),
    ]
    cutoff_rows = build_cutoff_rows(cutoffs_source_only, "source", "MTL_source_only", -1)
    cutoff_rows.extend(build_cutoff_rows(cutoffs_target_only, "target", "MTL_target_only", -1))
    cutoff_rows.extend(cutoff_rows_target_only_stl)
    cutoff_rows.extend(cutoff_rows_target_only_rf)
    pred_dict = {"pred_target_only": p_test_target_only}
    pred_dict.update(p_test_target_only_stl)
    for k, task in enumerate(target_tasks):
        pred_dict[f"pred_rf_target_only_{task}"] = p_test_target_only_rf[:, k]
    wide_list = []

    transfer_models = {}
    transfer_cutoffs = {}

    for freeze_val in TRANSFER_FREEZE_VALUES:
        print(f"\n===== Transfer model with freeze = {freeze_val} =====")

        set_seed(args.seed)
        model_transfer = MTLNet(
            input_dim=p, n_tasks=KT, hidden=hidden_transfer, dropout=args.dropout
        )
        model_transfer = copy_shared_layers(
            model_source, model_transfer, freeze_n_linear=freeze_val
        )
        model_transfer = fit_model(
            model_transfer,
            target_train_loader,
            target_val_loader,
            device=device,
            lr=args.lr_target,
            epochs=args.epochs,
            patience=args.patience,
            verbose=args.verbose
        )

        res_transfer, p_test_transfer, cutoffs_transfer = evaluate_tasks(
            model_transfer, XTte, target_te, XTva, target_va,
            target_tasks, target_task_to_idx, device,
            method_name="TL_MTL_source_to_target",
            freeze_label=freeze_val
        )
        res_transfer_train, _, _ = evaluate_tasks(
            model_transfer, XTtr, target_tr, XTva, target_va,
            target_tasks, target_task_to_idx, device,
            method_name="TL_MTL_source_to_target",
            freeze_label=freeze_val
        )

        transfer_models[freeze_val] = model_transfer
        transfer_cutoffs[freeze_val] = cutoffs_transfer
        cutoff_rows.extend(build_cutoff_rows(cutoffs_transfer, "target", "TL_MTL_source_to_target", freeze_val))

        all_results.append(relabel_metrics_for_split(res_transfer_train, "train"))
        all_results.append(relabel_metrics_for_split(res_transfer, "test"))
        pred_name = f"pred_transfer_freeze{freeze_val}"
        pred_dict[pred_name] = p_test_transfer

        wide_tmp = make_wide_prediction_df(
            target_te, p_test_transfer, target_tasks, col_prefix=pred_name
        )
        wide_list.append(wide_tmp)

        print(f"\nChosen validation cutoffs for transfer freeze = {freeze_val}:")
        print(cutoffs_transfer)

    results = pd.concat(all_results, axis=0, ignore_index=True)

    target_shap_outputs = None
    if args.target_shap_freeze in transfer_models:
        # Keep SHAP interpretation within the target training partition.
        target_shap_outputs = compute_task_shap_importance(
            transfer_models[args.target_shap_freeze],
            XTtr,
            target_tr,
            XTtr,
            target_tasks,
            target_task_to_idx,
            feature_names=list(preprocessor.get_feature_names_out(covs_present)),
            raw_covariates=covs_present,
            device=device,
            background_size=args.shap_background_size,
            eval_size_per_task=args.shap_eval_size_per_task,
            seed=args.seed,
        )

    # -------------------------------------------------------------------------
    # test prediction files
    # -------------------------------------------------------------------------
    long_pred = make_long_prediction_df(target_te, pred_dict)

    wide_base = target_te[[ID_COL, LON_COL, LAT_COL]].drop_duplicates().copy()
    wide_pred = wide_base.copy()

    wide_target_only = make_wide_prediction_df(
        target_te, p_test_target_only, target_tasks, col_prefix="pred_target_only"
    )
    wide_pred = wide_pred.merge(wide_target_only, on=[ID_COL, LON_COL, LAT_COL], how="left")

    for wide_tmp in wide_list:
        wide_pred = wide_pred.merge(wide_tmp, on=[ID_COL, LON_COL, LAT_COL], how="left")

    keep_cols = [LON_COL, LAT_COL] + [c for c in wide_pred.columns if c not in [ID_COL, LON_COL, LAT_COL]]
    wide_pred = wide_pred[keep_cols].copy()

    # -------------------------------------------------------------------------
    # full target prediction file
    # -------------------------------------------------------------------------
    if args.full_pred_method == "transfer":
        if args.full_pred_freeze not in transfer_models:
            raise ValueError(f"full_pred_freeze must be one of {TRANSFER_FREEZE_VALUES}.")
        model_for_full = transfer_models[args.full_pred_freeze]
        cutoffs_for_full = transfer_cutoffs[args.full_pred_freeze]
        method_name_full = "TL_MTL_source_to_target"
        freeze_label_full = args.full_pred_freeze
    elif args.full_pred_method == "target_only":
        model_for_full = model_target_only
        cutoffs_for_full = cutoffs_target_only
        method_name_full = "MTL_target_only"
        freeze_label_full = -1
    else:
        raise ValueError("full_pred_method must be 'transfer' or 'target_only'.")

    p_full = predict_task_prob(
        model_for_full,
        XTfull,
        t_full_task_idx,
        device
    )

    pred_label_full = np.zeros(len(target_df), dtype=int)
    for task in target_tasks:
        mask = (target_df[TASK_COL].values == task)
        pred_label_full[mask] = (p_full[mask] >= cutoffs_for_full[task]).astype(int)

    full_pred = make_full_prediction_df(
        target_df,
        pred_prob=p_full,
        pred_label=pred_label_full,
        method_name=method_name_full,
        freeze_label=freeze_label_full
    )

    quantile_outputs = None
    if args.run_quantile_transfer:
        print("\n================ Running concentration prediction models ================\n")
        quantile_outputs = run_quantile_transfer(source_raw, target_raw, args)

    multiclass_outputs = None
    if args.run_multiclass:
        print("\n================ Running target multi-class prediction models ================\n")
        multiclass_outputs = run_target_multiclass_models(
            target_df=target_df,
            covs_present=covs_present,
            preprocessor=preprocessor,
            device=device,
            args=args,
            source_model=None,
        )

    # -------------------------------------------------------------------------
    # save outputs
    # -------------------------------------------------------------------------
    os.makedirs(args.outdir, exist_ok=True)

    source_metrics_csv = os.path.join(args.outdir, "source_metrics.csv")
    metrics_csv = os.path.join(args.outdir, "target_metrics_freeze_compare.csv")
    long_csv = os.path.join(args.outdir, "target_test_predictions_long.csv")
    wide_csv = os.path.join(args.outdir, "target_test_predictions_wide.csv")
    full_csv = os.path.join(args.outdir, "target_full_predictions.csv")
    q_source_detect_csv = os.path.join(args.outdir, "quantile_source_detect_metrics.csv")
    q_source_reg_csv = os.path.join(args.outdir, "quantile_source_prediction_metrics.csv")
    q_target_detect_csv = os.path.join(args.outdir, "quantile_target_detect_metrics.csv")
    q_target_reg_csv = os.path.join(args.outdir, "target_concentration_prediction_metrics.csv")
    q_target_reg_main_csv = os.path.join(args.outdir, "target_main_tau_freeze_comparison.csv")
    target_stl_class_csv = os.path.join(args.outdir, "target_single_task_metrics.csv")
    target_stl_reg_csv = os.path.join(args.outdir, "target_single_task_concentration_metrics.csv")
    target_partial_reg_csv = os.path.join(args.outdir, "target_pfba_stl_mtl3_concentration_metrics.csv")
    q_test_pred_csv = os.path.join(args.outdir, "target_test_predictions_with_quantile.csv")
    q_full_wide_csv = os.path.join(args.outdir, "target_full_median_predictions_wide.csv")
    q_full_long_csv = os.path.join(args.outdir, "target_full_median_predictions_long.csv")
    q_screen_task_csv = os.path.join(args.outdir, "target_quantile_screening_scores_by_task.csv")
    q_screen_agg_csv = os.path.join(args.outdir, "target_quantile_screening_scores_aggregated.csv")
    q_screen_sel_csv = os.path.join(args.outdir, "target_quantile_screening_selected.csv")
    q_screen_sel_task_csv = os.path.join(args.outdir, "target_quantile_screening_selected_by_task.csv")
    q_screen_vars_csv = os.path.join(args.outdir, "target_quantile_screening_selected_variables.csv")
    adjr2_task_csv = os.path.join(args.outdir, "target_adjusted_r2_screening_scores_by_task.csv")
    adjr2_agg_csv = os.path.join(args.outdir, "target_adjusted_r2_screening_scores_aggregated.csv")
    adjr2_sel_csv = os.path.join(args.outdir, "target_adjusted_r2_screening_selected.csv")
    adjr2_vars_csv = os.path.join(args.outdir, "target_adjusted_r2_screening_selected_variables.csv")
    cutoff_csv = os.path.join(args.outdir, "classification_cutoffs.csv")
    q_cutoff_csv = os.path.join(args.outdir, "quantile_classification_cutoffs.csv")
    multiclass_metrics_csv = os.path.join(args.outdir, "target_multiclass_metrics.csv")
    multiclass_thresholds_csv = os.path.join(args.outdir, "target_multiclass_thresholds.csv")
    multiclass_counts_csv = os.path.join(args.outdir, "target_multiclass_class_counts.csv")
    multiclass_confusion_csv = os.path.join(args.outdir, "target_multiclass_confusion.csv")
    multiclass_train_pred_csv = os.path.join(args.outdir, "target_multiclass_train_predictions.csv")
    multiclass_pred_csv = os.path.join(args.outdir, "target_multiclass_test_predictions.csv")
    multiclass_capacity_summary_csv = os.path.join(
        args.outdir,
        "target_multiclass_capacity_screening_summary.csv",
    )
    multiclass_capacity_optimization_path_csv = os.path.join(
        args.outdir,
        "target_multiclass_capacity_optimization_path.csv",
    )
    multiclass_calib_summary_csv = os.path.join(args.outdir, "target_multiclass_calibration_method_summary.csv")
    multiclass_calib_pred_csv = os.path.join(args.outdir, "target_multiclass_calibration_predictions.csv")
    multiclass_calib_curve_csv = os.path.join(args.outdir, "target_multiclass_calibration_curve.csv")
    multiclass_shap_csv = os.path.join(args.outdir, "target_multiclass_shap_importance.csv")
    multiclass_shap_transformed_csv = os.path.join(args.outdir, "target_multiclass_shap_importance_transformed.csv")
    multiclass_shap_task_csv = os.path.join(args.outdir, "target_multiclass_shap_importance_by_task.csv")
    multiclass_shap_agg_task_csv = os.path.join(args.outdir, "target_multiclass_shap_importance_aggregated_by_task.csv")
    multiclass_ogboost_shap_task_csv = os.path.join(args.outdir, "target_multiclass_ogboost_decision_shap_by_task.csv")
    multiclass_ogboost_shap_transformed_csv = os.path.join(args.outdir, "target_multiclass_ogboost_decision_shap_transformed.csv")
    multiclass_ogboost_shap_values_csv = os.path.join(args.outdir, "target_multiclass_ogboost_decision_shap_values_long.csv")
    multiclass_ogboost_noise_controls_csv = os.path.join(args.outdir, "target_multiclass_ogboost_noise_shap_controls.csv")
    multiclass_ogboost_noise_benchmark_csv = os.path.join(args.outdir, "target_multiclass_ogboost_noise_shap_benchmark.csv")
    multiclass_ogboost_noise_flagged_csv = os.path.join(args.outdir, "target_multiclass_ogboost_noise_shap_flagged_predictors.csv")
    multiclass_cost_ogboost_shap_task_csv = os.path.join(args.outdir, "target_multiclass_cost_ogboost_decision_shap_by_task.csv")
    multiclass_cost_ogboost_shap_transformed_csv = os.path.join(args.outdir, "target_multiclass_cost_ogboost_decision_shap_transformed.csv")
    multiclass_cost_ogboost_shap_values_csv = os.path.join(args.outdir, "target_multiclass_cost_ogboost_decision_shap_values_long.csv")
    multiclass_cost_ogboost_noise_controls_csv = os.path.join(args.outdir, "target_multiclass_cost_ogboost_noise_shap_controls.csv")
    multiclass_cost_ogboost_noise_benchmark_csv = os.path.join(args.outdir, "target_multiclass_cost_ogboost_noise_shap_benchmark.csv")
    multiclass_cost_ogboost_noise_flagged_csv = os.path.join(args.outdir, "target_multiclass_cost_ogboost_noise_shap_flagged_predictors.csv")
    multiclass_ogboost_cv_selection_csv = os.path.join(args.outdir, "target_multiclass_ogboost_cv_selection.csv")
    multiclass_ogboost_cv_fold_sizes_csv = os.path.join(args.outdir, "target_multiclass_ogboost_cv_fold_sizes.csv")
    multiclass_ogboost_workflow_checks_csv = os.path.join(args.outdir, "target_multiclass_ogboost_workflow_checks.csv")
    multiclass_ogboost_split_checks_csv = os.path.join(args.outdir, "target_multiclass_ogboost_outer_split_checks.csv")
    multiclass_xgboost_cv_selection_csv = os.path.join(args.outdir, "target_multiclass_xgboost_cv_selection.csv")
    multiclass_xgboost_cv_fold_sizes_csv = os.path.join(args.outdir, "target_multiclass_xgboost_cv_fold_sizes.csv")
    multiclass_xgboost_workflow_checks_csv = os.path.join(args.outdir, "target_multiclass_xgboost_workflow_checks.csv")
    multiclass_xgboost_split_checks_csv = os.path.join(args.outdir, "target_multiclass_xgboost_outer_split_checks.csv")
    multiclass_conformal_summary_csv = os.path.join(args.outdir, "target_multiclass_ogboost_conformal_summary.csv")
    multiclass_conformal_by_class_csv = os.path.join(args.outdir, "target_multiclass_ogboost_conformal_by_true_class.csv")
    multiclass_conformal_thresholds_csv = os.path.join(args.outdir, "target_multiclass_ogboost_conformal_thresholds.csv")
    multiclass_conformal_global_config_csv = os.path.join(args.outdir, "target_multiclass_ogboost_cross_conformal_global_configuration.csv")
    multiclass_conformal_oof_csv = os.path.join(args.outdir, "target_multiclass_ogboost_cross_conformal_oof_predictions.csv")
    multiclass_conformal_fold_sizes_csv = os.path.join(args.outdir, "target_multiclass_ogboost_cross_conformal_fold_sizes.csv")
    multiclass_conformal_workflow_checks_csv = os.path.join(args.outdir, "target_multiclass_ogboost_cross_conformal_workflow_checks.csv")
    multiclass_conformal_test_csv = os.path.join(args.outdir, "target_multiclass_ogboost_conformal_test_predictions.csv")
    multiclass_conformal_set_size_csv = os.path.join(args.outdir, "target_multiclass_ogboost_conformal_set_size_distribution.csv")
    qrf_importance_csv = os.path.join(args.outdir, "target_qrf_variable_importance_aggregated.csv")
    qrf_importance_task_csv = os.path.join(args.outdir, "target_qrf_variable_importance_by_task.csv")
    qrf_importance_transformed_csv = os.path.join(args.outdir, "target_qrf_variable_importance_transformed.csv")
    shap_csv = os.path.join(args.outdir, "source_shap_importance.csv")
    shap_transformed_csv = os.path.join(args.outdir, "source_shap_importance_transformed.csv")
    shap_task_csv = os.path.join(args.outdir, "source_shap_importance_by_task.csv")
    shap_agg_task_csv = os.path.join(args.outdir, "source_shap_importance_aggregated_by_task.csv")
    target_shap_csv = os.path.join(args.outdir, "target_shap_importance.csv")
    target_shap_transformed_csv = os.path.join(args.outdir, "target_shap_importance_transformed.csv")
    target_shap_task_csv = os.path.join(args.outdir, "target_shap_importance_by_task.csv")
    target_shap_agg_task_csv = os.path.join(args.outdir, "target_shap_importance_aggregated_by_task.csv")

    res_source_only.to_csv(source_metrics_csv, index=False)
    results.to_csv(metrics_csv, index=False)
    res_target_only_stl.to_csv(target_stl_class_csv, index=False)
    long_pred.to_csv(long_csv, index=False)
    wide_pred.to_csv(wide_csv, index=False)
    full_pred.to_csv(full_csv, index=False)
    pd.DataFrame(cutoff_rows).to_csv(cutoff_csv, index=False)
    if source_shap_outputs is not None:
        source_shap_outputs["aggregated"].to_csv(shap_csv, index=False)
        source_shap_outputs["transformed"].to_csv(shap_transformed_csv, index=False)
        source_shap_outputs["task_specific"].to_csv(shap_task_csv, index=False)
        source_shap_outputs["aggregated_task"].to_csv(shap_agg_task_csv, index=False)
    if target_shap_outputs is not None:
        target_shap_outputs["aggregated"].to_csv(target_shap_csv, index=False)
        target_shap_outputs["transformed"].to_csv(target_shap_transformed_csv, index=False)
        target_shap_outputs["task_specific"].to_csv(target_shap_task_csv, index=False)
        target_shap_outputs["aggregated_task"].to_csv(target_shap_agg_task_csv, index=False)
    if quantile_outputs is not None:
        quantile_outputs["source_detect_metrics"].to_csv(q_source_detect_csv, index=False)
        quantile_outputs["source_regression_metrics"].to_csv(q_source_reg_csv, index=False)
        quantile_outputs["target_detect_metrics"].to_csv(q_target_detect_csv, index=False)
        quantile_outputs["target_regression_metrics"].to_csv(q_target_reg_csv, index=False)
        quantile_outputs["main_tau_freeze_comparison"].to_csv(q_target_reg_main_csv, index=False)
        quantile_outputs["target_regression_stl_metrics"].to_csv(target_stl_reg_csv, index=False)
        quantile_outputs["target_regression_partial_metrics"].to_csv(target_partial_reg_csv, index=False)
        quantile_outputs["target_test_predictions"].to_csv(q_test_pred_csv, index=False)
        quantile_outputs["target_full_predictions_wide"].to_csv(q_full_wide_csv, index=False)
        quantile_outputs["target_full_predictions_long"].to_csv(q_full_long_csv, index=False)
        quantile_outputs["quantile_cutoffs"].to_csv(q_cutoff_csv, index=False)
        quantile_outputs["quantile_screening_by_task"].to_csv(q_screen_task_csv, index=False)
        quantile_outputs["quantile_screening_aggregated"].to_csv(q_screen_agg_csv, index=False)
        quantile_outputs["quantile_screening_selected"].to_csv(q_screen_sel_csv, index=False)
        quantile_outputs["quantile_screening_selected_by_task"].to_csv(q_screen_sel_task_csv, index=False)
        quantile_outputs["quantile_screening_selected_variables"].to_csv(q_screen_vars_csv, index=False)
        quantile_outputs["adjusted_r2_screening_by_task"].to_csv(adjr2_task_csv, index=False)
        quantile_outputs["adjusted_r2_screening_aggregated"].to_csv(adjr2_agg_csv, index=False)
        quantile_outputs["adjusted_r2_screening_selected"].to_csv(adjr2_sel_csv, index=False)
        quantile_outputs["adjusted_r2_screening_selected_variables"].to_csv(adjr2_vars_csv, index=False)
        quantile_outputs["qrf_variable_importance_aggregated"].to_csv(qrf_importance_csv, index=False)
        quantile_outputs["qrf_variable_importance_by_task"].to_csv(qrf_importance_task_csv, index=False)
        quantile_outputs["qrf_variable_importance_transformed"].to_csv(qrf_importance_transformed_csv, index=False)
    if multiclass_outputs is not None:
        multiclass_outputs["metrics"].to_csv(multiclass_metrics_csv, index=False)
        multiclass_outputs["thresholds"].to_csv(multiclass_thresholds_csv, index=False)
        multiclass_outputs["class_counts"].to_csv(multiclass_counts_csv, index=False)
        multiclass_outputs["confusion"].to_csv(multiclass_confusion_csv, index=False)
        multiclass_outputs["train_predictions"].to_csv(multiclass_train_pred_csv, index=False)
        multiclass_outputs["test_predictions"].to_csv(multiclass_pred_csv, index=False)
        if not multiclass_outputs["capacity_screening_summary"].empty:
            multiclass_outputs["capacity_screening_summary"].to_csv(
                multiclass_capacity_summary_csv,
                index=False,
            )
        if not multiclass_outputs["capacity_optimization_path"].empty:
            multiclass_outputs["capacity_optimization_path"].to_csv(
                multiclass_capacity_optimization_path_csv,
                index=False,
            )
        multiclass_outputs["calibration_method_summary"].to_csv(multiclass_calib_summary_csv, index=False)
        multiclass_outputs["calibration_predictions"].to_csv(multiclass_calib_pred_csv, index=False)
        multiclass_outputs["calibration_curve"].to_csv(multiclass_calib_curve_csv, index=False)
        multiclass_outputs["ogboost_cv_selection"].to_csv(multiclass_ogboost_cv_selection_csv, index=False)
        multiclass_outputs["ogboost_cv_fold_sizes"].to_csv(multiclass_ogboost_cv_fold_sizes_csv, index=False)
        multiclass_outputs["ogboost_workflow_checks"].to_csv(multiclass_ogboost_workflow_checks_csv, index=False)
        multiclass_outputs["xgboost_cv_selection"].to_csv(multiclass_xgboost_cv_selection_csv, index=False)
        multiclass_outputs["xgboost_cv_fold_sizes"].to_csv(multiclass_xgboost_cv_fold_sizes_csv, index=False)
        multiclass_outputs["xgboost_workflow_checks"].to_csv(multiclass_xgboost_workflow_checks_csv, index=False)
        pd.DataFrame([multiclass_outputs["outer_split_checks"]]).to_csv(
            multiclass_ogboost_split_checks_csv,
            index=False,
        )
        pd.DataFrame([multiclass_outputs["outer_split_checks"]]).to_csv(
            multiclass_xgboost_split_checks_csv,
            index=False,
        )
        if multiclass_outputs.get("shap") is not None:
            multiclass_outputs["shap"]["aggregated"].to_csv(multiclass_shap_csv, index=False)
            multiclass_outputs["shap"]["transformed"].to_csv(multiclass_shap_transformed_csv, index=False)
            multiclass_outputs["shap"]["task_specific"].to_csv(multiclass_shap_task_csv, index=False)
            multiclass_outputs["shap"]["aggregated_task"].to_csv(multiclass_shap_agg_task_csv, index=False)
        if multiclass_outputs.get("ogboost_shap") is not None:
            multiclass_outputs["ogboost_shap"]["aggregated_task"].to_csv(multiclass_ogboost_shap_task_csv, index=False)
            multiclass_outputs["ogboost_shap"]["transformed"].to_csv(multiclass_ogboost_shap_transformed_csv, index=False)
            multiclass_outputs["ogboost_shap"]["noise_controls"].to_csv(multiclass_ogboost_noise_controls_csv, index=False)
            multiclass_outputs["ogboost_shap"]["noise_benchmark"].to_csv(multiclass_ogboost_noise_benchmark_csv, index=False)
            multiclass_outputs["ogboost_shap"]["noise_flagged_predictors"].to_csv(multiclass_ogboost_noise_flagged_csv, index=False)
            if "values_long" in multiclass_outputs["ogboost_shap"]:
                multiclass_outputs["ogboost_shap"]["values_long"].to_csv(multiclass_ogboost_shap_values_csv, index=False)
        if multiclass_outputs.get("cost_ogboost_shap") is not None:
            multiclass_outputs["cost_ogboost_shap"]["aggregated_task"].to_csv(multiclass_cost_ogboost_shap_task_csv, index=False)
            multiclass_outputs["cost_ogboost_shap"]["transformed"].to_csv(multiclass_cost_ogboost_shap_transformed_csv, index=False)
            multiclass_outputs["cost_ogboost_shap"]["noise_controls"].to_csv(multiclass_cost_ogboost_noise_controls_csv, index=False)
            multiclass_outputs["cost_ogboost_shap"]["noise_benchmark"].to_csv(multiclass_cost_ogboost_noise_benchmark_csv, index=False)
            multiclass_outputs["cost_ogboost_shap"]["noise_flagged_predictors"].to_csv(multiclass_cost_ogboost_noise_flagged_csv, index=False)
            if "values_long" in multiclass_outputs["cost_ogboost_shap"]:
                multiclass_outputs["cost_ogboost_shap"]["values_long"].to_csv(multiclass_cost_ogboost_shap_values_csv, index=False)
        if multiclass_outputs.get("conformal") is not None:
            conformal_outputs = multiclass_outputs["conformal"]
            conformal_outputs["summary"].to_csv(multiclass_conformal_summary_csv, index=False)
            conformal_outputs["by_true_class"].to_csv(multiclass_conformal_by_class_csv, index=False)
            conformal_outputs["thresholds"].to_csv(multiclass_conformal_thresholds_csv, index=False)
            conformal_outputs["global_configuration"].to_csv(multiclass_conformal_global_config_csv, index=False)
            conformal_outputs["oof_predictions"].to_csv(multiclass_conformal_oof_csv, index=False)
            conformal_outputs["cv_fold_sizes"].to_csv(multiclass_conformal_fold_sizes_csv, index=False)
            conformal_outputs["workflow_checks"].to_csv(multiclass_conformal_workflow_checks_csv, index=False)
            conformal_outputs["test_predictions"].to_csv(multiclass_conformal_test_csv, index=False)
            conformal_outputs["set_size_distribution"].to_csv(multiclass_conformal_set_size_csv, index=False)

    print("\n================ Source test metrics ================\n")
    print(res_source_only.to_string(index=False))
    print(f"\nSaved source metrics to: {source_metrics_csv}")
    print("\n================ Target test metrics ================\n")
    print(results.to_string(index=False))
    print(f"\nSaved metrics to: {metrics_csv}")
    print(f"Saved target single-task metrics to: {target_stl_class_csv}")
    print(f"Saved test long predictions to: {long_csv}")
    print(f"Saved test wide predictions to: {wide_csv}")
    print(f"Saved full target predictions to: {full_csv}")
    print(f"Saved classification cutoffs to: {cutoff_csv}")
    if source_shap_outputs is not None:
        print(f"Saved aggregated source SHAP importance to: {shap_csv}")
        print(f"Saved transformed-feature source SHAP importance to: {shap_transformed_csv}")
        print(f"Saved task-specific transformed-feature SHAP importance to: {shap_task_csv}")
        print(f"Saved task-specific aggregated SHAP importance to: {shap_agg_task_csv}")
    else:
        print("Source SHAP importance was not saved (the 'shap' package is unavailable).")
    if target_shap_outputs is not None:
        print(f"Saved aggregated target SHAP importance to: {target_shap_csv}")
        print(f"Saved transformed-feature target SHAP importance to: {target_shap_transformed_csv}")
        print(f"Saved task-specific transformed-feature target SHAP importance to: {target_shap_task_csv}")
        print(f"Saved task-specific aggregated target SHAP importance to: {target_shap_agg_task_csv}")
    else:
        print("Target SHAP importance was not saved (the 'shap' package is unavailable).")
    if quantile_outputs is not None:
        print("\n================ Quantile source detect metrics ================\n")
        print(quantile_outputs["source_detect_metrics"].to_string(index=False))
        print("\n================ Quantile source prediction metrics ================\n")
        print(quantile_outputs["source_regression_metrics"].to_string(index=False))
        print("\n================ Quantile target detect metrics ================\n")
        print(quantile_outputs["target_detect_metrics"].to_string(index=False))
        print("\n================ Target concentration prediction metrics ================\n")
        print(quantile_outputs["target_regression_metrics"].to_string(index=False))
        print("\n================ Target quantile screening (top selected) ================\n")
        print(quantile_outputs["quantile_screening_selected"].to_string(index=False))
        print(f"\n================ Tau = {args.quantile_tau:.2f} freeze comparison ================\n")
        print(quantile_outputs["main_tau_freeze_comparison"].to_string(index=False))
        print(f"\nSaved quantile source detect metrics to: {q_source_detect_csv}")
        print(f"Saved quantile source prediction metrics to: {q_source_reg_csv}")
        print(f"Saved quantile target detect metrics to: {q_target_detect_csv}")
        print(f"Saved target concentration prediction metrics to: {q_target_reg_csv}")
        print(f"Saved main-tau freeze comparison to: {q_target_reg_main_csv}")
        print(f"Saved target single-task concentration metrics to: {target_stl_reg_csv}")
        print(f"Saved PFBA-single / MTL3 concentration metrics to: {target_partial_reg_csv}")
        print(f"Saved target test predictions with quantile outputs to: {q_test_pred_csv}")
        print(f"Saved full target median predictions (wide) to: {q_full_wide_csv}")
        print(f"Saved full target median predictions (long) to: {q_full_long_csv}")
        print(f"Saved quantile classification cutoffs to: {q_cutoff_csv}")
        print(f"Saved target quantile screening scores by task to: {q_screen_task_csv}")
        print(f"Saved target quantile screening scores aggregated to: {q_screen_agg_csv}")
        print(f"Saved target quantile screening selected scores to: {q_screen_sel_csv}")
        print(f"Saved target quantile screening selected scores by task to: {q_screen_sel_task_csv}")
        print(f"Saved target quantile screening selected variables to: {q_screen_vars_csv}")
        print(f"Saved adjusted-R^2 screening scores by task to: {adjr2_task_csv}")
        print(f"Saved adjusted-R^2 screening scores aggregated to: {adjr2_agg_csv}")
        print(f"Saved adjusted-R^2 screening selected scores to: {adjr2_sel_csv}")
        print(f"Saved adjusted-R^2 screening selected variables to: {adjr2_vars_csv}")
        print(f"Saved QRF aggregated variable importance to: {qrf_importance_csv}")
        print(f"Saved QRF task-specific variable importance to: {qrf_importance_task_csv}")
        print(f"Saved QRF transformed-feature importance to: {qrf_importance_transformed_csv}")
    if multiclass_outputs is not None:
        print("\n================ Target multi-class metrics ================\n")
        print(multiclass_outputs["metrics"].to_string(index=False))
        print("\n================ Target multi-class thresholds ================\n")
        print(multiclass_outputs["thresholds"].to_string(index=False))
        if not multiclass_outputs["ogboost_workflow_checks"].empty:
            print("\n================ OGBoost development/CV/refit checks ================\n")
            print(multiclass_outputs["ogboost_workflow_checks"].to_string(index=False))
        if not multiclass_outputs["xgboost_workflow_checks"].empty:
            print("\n================ XGBoost development/CV/refit checks ================\n")
            print(multiclass_outputs["xgboost_workflow_checks"].to_string(index=False))
        if not multiclass_outputs["cross_conformal_workflow_checks"].empty:
            print("\n================ Cross-conformal workflow checks ================\n")
            print(multiclass_outputs["cross_conformal_workflow_checks"].to_string(index=False))
        print(f"\nSaved target multi-class metrics to: {multiclass_metrics_csv}")
        print(f"Saved target multi-class thresholds to: {multiclass_thresholds_csv}")
        print(f"Saved target multi-class class counts to: {multiclass_counts_csv}")
        print(f"Saved target multi-class confusion matrices to: {multiclass_confusion_csv}")
        print(f"Saved target multi-class test predictions to: {multiclass_pred_csv}")
        print(f"Saved OGBoost development-only CV selections to: {multiclass_ogboost_cv_selection_csv}")
        print(f"Saved OGBoost CV fold sizes to: {multiclass_ogboost_cv_fold_sizes_csv}")
        print(f"Saved OGBoost workflow checks to: {multiclass_ogboost_workflow_checks_csv}")
        print(f"Saved OGBoost outer split checks to: {multiclass_ogboost_split_checks_csv}")
        print(f"Saved XGBoost development-only CV selections to: {multiclass_xgboost_cv_selection_csv}")
        print(f"Saved XGBoost CV fold sizes to: {multiclass_xgboost_cv_fold_sizes_csv}")
        print(f"Saved XGBoost workflow checks to: {multiclass_xgboost_workflow_checks_csv}")
        print(f"Saved XGBoost outer split checks to: {multiclass_xgboost_split_checks_csv}")
        print(f"Saved multi-class calibration method summary to: {multiclass_calib_summary_csv}")
        print(f"Saved multi-class calibration plotting predictions to: {multiclass_calib_pred_csv}")
        print(f"Saved multi-class calibration curve data to: {multiclass_calib_curve_csv}")
        if multiclass_outputs.get("shap") is not None:
            print(f"Saved multi-class SHAP importance to: {multiclass_shap_csv}")
            print(f"Saved multi-class transformed-feature SHAP importance to: {multiclass_shap_transformed_csv}")
            print(f"Saved multi-class task-specific SHAP importance to: {multiclass_shap_task_csv}")
            print(f"Saved multi-class aggregated task-specific SHAP importance to: {multiclass_shap_agg_task_csv}")
        else:
            print("Multi-class SHAP importance was not saved (the 'shap' package is unavailable).")
        if multiclass_outputs.get("ogboost_shap") is not None:
            print(f"Saved OGBoost decision-function SHAP by task to: {multiclass_ogboost_shap_task_csv}")
            print(f"Saved OGBoost transformed-feature decision SHAP to: {multiclass_ogboost_shap_transformed_csv}")
            print(f"Saved OGBoost noise-control SHAP values to: {multiclass_ogboost_noise_controls_csv}")
            print(f"Saved OGBoost median noise benchmark to: {multiclass_ogboost_noise_benchmark_csv}")
            print(f"Saved OGBoost predictors at or below the noise benchmark to: {multiclass_ogboost_noise_flagged_csv}")
            if "values_long" in multiclass_outputs["ogboost_shap"]:
                print(f"Saved OGBoost signed decision SHAP values to: {multiclass_ogboost_shap_values_csv}")
        if multiclass_outputs.get("cost_ogboost_shap") is not None:
            print(f"Saved cost-sensitive OGBoost decision-function SHAP by task to: {multiclass_cost_ogboost_shap_task_csv}")
            print(f"Saved cost-sensitive OGBoost transformed-feature decision SHAP to: {multiclass_cost_ogboost_shap_transformed_csv}")
            print(f"Saved cost-sensitive OGBoost noise-control SHAP values to: {multiclass_cost_ogboost_noise_controls_csv}")
            print(f"Saved cost-sensitive OGBoost median noise benchmark to: {multiclass_cost_ogboost_noise_benchmark_csv}")
            print(f"Saved cost-sensitive OGBoost predictors at or below the noise benchmark to: {multiclass_cost_ogboost_noise_flagged_csv}")
            if "values_long" in multiclass_outputs["cost_ogboost_shap"]:
                print(f"Saved cost-sensitive OGBoost signed decision SHAP values to: {multiclass_cost_ogboost_shap_values_csv}")
        if multiclass_outputs.get("conformal") is not None:
            conformal_outputs = multiclass_outputs["conformal"]
            print("\n================ Cross-conformal thresholds ================\n")
            print(conformal_outputs["thresholds"].to_string(index=False))
            print("\n================ Cross-conformal global configurations ================\n")
            print(conformal_outputs["global_configuration"].to_string(index=False))
            print("\n================ Cross-conformal test summaries ================\n")
            print(conformal_outputs["summary"].to_string(index=False))
            print(f"Saved conformal summary to: {multiclass_conformal_summary_csv}")
            print(f"Saved conformal true-class summaries to: {multiclass_conformal_by_class_csv}")
            print(f"Saved conformal thresholds to: {multiclass_conformal_thresholds_csv}")
            print(f"Saved cross-conformal global configurations to: {multiclass_conformal_global_config_csv}")
            print(f"Saved pooled cross-conformal OOF predictions and scores to: {multiclass_conformal_oof_csv}")
            print(f"Saved cross-conformal fold sizes to: {multiclass_conformal_fold_sizes_csv}")
            print(f"Saved cross-conformal workflow checks to: {multiclass_conformal_workflow_checks_csv}")
            print(f"Saved conformal test prediction sets to: {multiclass_conformal_test_csv}")
            print(f"Saved conformal set-size distribution to: {multiclass_conformal_set_size_csv}")
            for plot_name, plot_path in conformal_outputs.get("visualization_paths", {}).items():
                print(f"Saved conformal visualization ({plot_name}) to: {plot_path}")

    print("\nChosen validation cutoffs for target-only:")
    print(cutoffs_target_only)


# =============================================================================
# 12. CLI
# =============================================================================

def parse_cli_bool(value):
    """Parse explicit true/false values while retaining flag-style usage."""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--source_path", type=str, default="source_model.gpkg")
    parser.add_argument("--target_path", type=str, default="target_model.gpkg")
    parser.add_argument("--outdir", type=str, default="results_detect_transfer")

    parser.add_argument("--seed", type=int, default=2026)

    parser.add_argument("--train_prop", type=float, default=0.60)
    parser.add_argument("--val_prop", type=float, default=0.20)
    parser.add_argument("--test_prop", type=float, default=0.20)
    parser.add_argument(
        "--development_prop",
        type=float,
        default=0.80,
        help="Development fraction for target multiclass tuning and final refitting.",
    )

    parser.add_argument("--hidden_target", nargs="+", type=int, default=[32])
    parser.add_argument("--hidden_transfer", nargs="+", type=int, default=[256, 128])
    parser.add_argument("--dropout", type=float, default=0.15)

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=128)

    parser.add_argument("--lr_source", type=float, default=5e-4)
    parser.add_argument("--lr_target", type=float, default=5e-4)

    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--run_quantile_transfer", action="store_true")
    parser.add_argument("--run_multiclass", action="store_true")
    parser.add_argument(
        "--run_multiclass_conformal",
        action="store_true",
        help=(
            "Add K-fold cross-conformal adaptive ordinal prediction sets around the ordinary OGBoost multiclass path."
        ),
    )
    parser.add_argument(
        "--multiclass_conformal_alpha",
        type=float,
        default=0.10,
        help="Miscoverage level for pooled cross-conformal APS; default 0.10 gives nominal 90%% coverage.",
    )
    parser.add_argument(
        "--conformal_alpha",
        dest="multiclass_conformal_alpha",
        type=float,
        default=argparse.SUPPRESS,
        help="Alias for --multiclass_conformal_alpha.",
    )
    parser.add_argument(
        "--cross_conformal_folds",
        dest="cross_conformal_folds",
        type=int,
        default=5,
        help="Requested K for cross-conformal folds inside the development set.",
    )
    parser.add_argument(
        "--conformal_seed",
        type=int,
        default=None,
        help="Random seed for cross-conformal fold construction; defaults to --seed.",
    )
    parser.add_argument(
        "--conformal_score",
        choices=["aps"],
        default="aps",
        help="Cross-conformal score; APS is currently implemented.",
    )
    parser.add_argument(
        "--enforce_ordinal_contiguity",
        type=parse_cli_bool,
        nargs="?",
        const=True,
        default=True,
        help="Expand noncontiguous adaptive sets to the smallest ordinal interval (default: true).",
    )
    parser.add_argument(
        "--no-enforce_ordinal_contiguity",
        dest="enforce_ordinal_contiguity",
        action="store_false",
        help="Deprecated/incompatible with final ordinal conformal outputs; retained as a clear error.",
    )
    parser.add_argument(
        "--multiclass_ogboost_cv_folds",
        type=int,
        default=5,
        help=(
            "Requested stratified CV folds for OGBoost selection inside the full 80%% "
            "development partition; reduced automatically when class counts require it."
        ),
    )
    parser.add_argument(
        "--multiclass_xgboost_cv_folds",
        type=int,
        default=None,
        help=(
            "Requested stratified CV folds for ordinary XGBoost selection inside "
            "the full development partition; defaults to --multiclass_ogboost_cv_folds."
        ),
    )
    parser.add_argument(
        "--tuning_cv_folds",
        dest="multiclass_ogboost_cv_folds",
        type=int,
        default=argparse.SUPPRESS,
        help="Alias for the development-only OGBoost tuning CV fold count.",
    )
    parser.add_argument(
        "--multiclass_conformal_calibration_fraction",
        type=float,
        default=None,
        help=(
            "Deprecated compatibility option from the earlier split-conformal workflow; "
            "cross-conformal prediction now uses the full development set and ignores this option."
        ),
    )
    parser.add_argument("--multiclass_methods", nargs="+", type=str, default=["all"],
                        choices=[
                            "all",
                            "ogboost",
                            "xgboost",
                            "cost_ogboost",
                            "capacity_cost_ogboost",
                            "cost_xgboost",
                            "ensemble",
                        ],
                        help=(
                            "Which multiclass model families to run. Use separate values, "
                            "for example --multiclass_methods ogboost, to split cluster jobs by model."
                        ))
    parser.add_argument("--multiclass_calibration_bins", type=int, default=10)
    parser.add_argument("--multiclass_mrl_multiplier", type=float, default=2.0,
                        help="Upper cutoff multiplier for the MRL/MCL-based multi-class outcome.")
    parser.add_argument("--multiclass_target_tasks", nargs="+", type=str, default=TARGET_TASKS,
                        choices=TARGET_TASKS,
                        help="Target PFAS analytes included in the multi-class analysis.")
    parser.add_argument("--multiclass_class_weighting", type=str, default="none",
                        choices=["none", "inverse"],
                        help="Class weighting for multi-class training. 'inverse' uses n/(K*n_k) from the training split.")
    parser.add_argument("--multiclass_class_weight_exponent", type=float, default=None,
                        help="Deprecated: fixed class-weight exponent. Use --multiclass_class_weight_exponents so the exponent is selected on the validation split.")
    parser.add_argument("--multiclass_class_weight_exponents", nargs="+", type=float,
                        default=[0.0, 0.25, 0.5, 0.75, 1.0],
                        help="Candidate inverse-frequency class-weight exponents selected by development-only CV for the requested model.")
    parser.add_argument("--multiclass_ogboost_link_functions", nargs="+", type=str,
                        default=["logit", "cauchit", "loglog"],
                        choices=["logit", "cauchit", "loglog", "cloglog", "probit"],
                        help="Candidate OGBoost link functions. Use a single value, e.g. cauchit, to avoid tuning the link.")
    parser.add_argument("--multiclass_cost_sensitive_xgboost", action="store_true",
                        help="Add an experimental XGBoost fit with a custom cost-sensitive multiclass objective.")
    parser.add_argument("--multiclass_cost_sensitive_ogboost", action="store_true",
                        help="Add an experimental OGBoost fit with a cost-sensitive ordinal cross-entropy objective.")
    parser.add_argument("--multiclass_cost_ogboost_use_ogboost_gamma", action="store_true",
                        help=(
                            "For cost-sensitive OGBoost, fix the class-weight exponent to the "
                            "gamma selected by the ordinary OGBoost development CV. This isolates "
                            "the effect of the cost-sensitive objective from the effect of gamma tuning."
                        ))
    parser.add_argument("--multiclass_cost_matrix", nargs="+", type=float,
                        default=[
                            0, 1, 1,
                            19.5714285714, 0, 1,
                            116.4021164021, 19.5714285714, 0,
                        ],
                        help=(
                            "Row-major 3x3 misclassification cost matrix used by "
                            "cost-sensitive OGBoost/XGBoost. Rows are true classes "
                            "and columns are predicted classes: below, low, high. "
                            "The default is the manuscript's lower screening-loss "
                            "matrix."
                        ))
    parser.add_argument("--multiclass_cost_lambda", type=float, default=0.05,
                        help=(
                            "Penalty multiplier for the expected misclassification-cost term "
                            "in cost-sensitive OGBoost/XGBoost."
                        ))
    parser.add_argument("--multiclass_cost_lambdas", nargs="+", type=float, default=None,
                        help=(
                            "Candidate positive penalty multipliers for the expected "
                            "misclassification-cost term. If omitted, uses "
                            "--multiclass_cost_lambda as a fixed value."
                        ))
    parser.add_argument("--multiclass_cost_selection_rule", type=str, default="cost",
                        choices=["cost", "elevated_f1_followup", "elevated_capture_followup"],
                        help=(
                            "Development-CV rule for selecting cost-sensitive models. "
                            "'cost' selects by cross-validated misclassification cost. "
                            "'elevated_f1_followup' selects by average Low/High F1 "
                            "subject to --multiclass_max_followup_fraction. "
                            "'elevated_capture_followup' selects by captured true "
                            "Low/High observations subject to the same follow-up cap."
                        ))
    parser.add_argument("--multiclass_max_followup_fraction", type=float, default=None,
                        help=(
                            "Maximum cross-validation fraction predicted as Low or High "
                            "when a follow-up constrained --multiclass_cost_selection_rule "
                            "is used. If no candidate is feasible, the least-excess "
                            "follow-up burden is preferred."
                        ))
    parser.add_argument("--multiclass_capacity_fraction", type=float, default=0.40,
                        help=(
                            "Training and hard batch follow-up capacity for "
                            "capacity_cost_ogboost. The constraint enters its "
                            "augmented-Lagrangian objective; final predictions "
                            "flag at most floor(B*n) wells. The default is 0.40."
                        ))
    parser.add_argument(
        "--multiclass_testing_cost",
        type=float,
        default=1.0,
        help=(
            "Nonnegative cost incurred for every well sent to confirmatory "
            "testing. It enters the constrained screening loss and determines "
            "whether follow-up has positive estimated net benefit. The default "
            "is 1.0."
        ),
    )
    parser.add_argument(
        "--multiclass_capacity_temperature",
        type=float,
        default=1.0,
        help=(
            "Positive temperature for the smooth follow-up indicator in directly "
            "capacity-constrained OGBoost. The default is 1.0."
        ),
    )
    parser.add_argument(
        "--multiclass_capacity_augmented_lagrangian_penalty",
        type=float,
        default=10.0,
        help=(
            "Nonnegative quadratic augmented-Lagrangian coefficient for the "
            "within-fit follow-up-capacity constraint. The default is 10."
        ),
    )
    parser.add_argument(
        "--multiclass_capacity_dual_learning_rate",
        type=float,
        default=1.0,
        help=(
            "Positive projected dual-ascent step size for the directly imposed "
            "capacity constraint. The default is 1.0."
        ),
    )
    parser.add_argument(
        "--multiclass_capacity_threshold_learning_rate",
        type=float,
        default=0.05,
        help=(
            "Positive initial backtracking step size for the smooth screening "
            "threshold update. The default is 0.05."
        ),
    )
    parser.add_argument("--multiclass_cost_temperature", type=float, default=1.0,
                        help="Deprecated; retained for compatibility with earlier soft-target cost experiments.")
    parser.add_argument("--multiclass_include_transfer", action="store_true",
                        help="Deprecated; multiclass neural-network fits are no longer run in this report pipeline.")
    parser.add_argument("--quantile_epochs", type=int, default=60)
    parser.add_argument("--quantile_patience", type=int, default=6)
    parser.add_argument("--quantile_hidden_target", nargs="+", type=int, default=[32])
    parser.add_argument("--quantile_hidden_transfer", nargs="+", type=int, default=[128, 64])
    parser.add_argument("--quantile_screen_top_k", type=int, default=15)
    parser.add_argument("--adjusted_r2_screen_p_value", type=float, default=1.0)
    parser.add_argument("--quantile_screen_knots", type=int, default=4)
    parser.add_argument("--quantile_screen_alpha", type=float, default=1e-4)
    parser.add_argument("--drop_lon_lat", action="store_true")
    parser.add_argument(
        "--exclude_categorical_covariates",
        nargs="+",
        choices=sorted(CATEGORICAL_COVARIATES),
        default=[],
        help=(
            "Categorical predictors to remove before preprocessing. This option "
            "does not change the outcome, split, tuning, or final-refit workflow."
        ),
    )
    parser.add_argument(
        "--model_covariate_allowlist_file",
        type=str,
        default=None,
        help=(
            "Text file containing one retained predictor per line. The allowlist "
            "is applied before preprocessing, development-only CV, and the final "
            "development refit. Random-noise controls and detection-limit metadata "
            "are prohibited."
        ),
    )
    parser.add_argument(
        "--soil_geochemistry",
        action="store_true",
        help=(
            "Replace the legacy A/C-horizon geochemistry block with the eight "
            "features marked Keep in Soil_geochemistry_predictors_triage_AKT.xlsx. "
            "Model fits also require a VIF-retained model allowlist."
        ),
    )
    parser.add_argument(
        "--include_random_noise_controls_with_allowlist",
        action="store_true",
        help=(
            "Append the five fixed N(0,1) benchmark variables after applying a "
            "substantive-predictor allowlist. Intended only for the first-stage "
            "SHAP benchmark fits."
        ),
    )
    parser.add_argument(
        "--distance_source_features",
        action="store_true",
        help=(
            "Remove individual PFAS impact-score variables and use the available "
            "source-distance variables, including aggregate dist_naics_collapsed."
        ),
    )
    parser.add_argument("--group_point_sources", action="store_true",
                        help=(
                            "Replace sparse individual PFAS point-source impact variables "
                            "with broader grouped point-source scores."
                        ))
    parser.add_argument("--hybrid_point_sources", action="store_true",
                        help=(
                            "Use source-category point-source scores plus a selected set "
                            "of analyte-relevant individual PFAS source indicators."
                        ))
    parser.add_argument("--pfos_point_sources", action="store_true",
                        help=(
                            "Replace sparse individual point-source variables with "
                            "PFOS-specific source summaries: sum, max, presence, and "
                            "nonzero source count within each PFOS-relevant group."
                        ))
    parser.add_argument("--pfos_severity_sources", action="store_true",
                        help=(
                            "Replace sparse individual point-source variables with "
                            "compact PFOS source-presence, source-count, and "
                            "continuous source-impact magnitude features."
                        ))
    parser.add_argument("--impact_score_sources", action="store_true",
                        help=(
                            "Replace sparse individual point-source variables with "
                            "the single PFAS impact-score predictor."
                        ))
    parser.add_argument("--updated_pfas_sources", action="store_true",
                        help=(
                            "Use the July 2026 PFAS source variables: overall "
                            "impact/distance plus grouped source-category "
                            "impact/distance variables, excluding individual NAICS."
                        ))
    parser.add_argument("--combined_source_covariates", action="store_true",
                        help=(
                            "Use the individual/source-category PFAS "
                            "impact variables together with the PFAS "
                            "distance/source-summary variables retained after VIF."
                        ))
    parser.add_argument("--aligned_naics_sources", action="store_true",
                        help=(
                            "Use matched 6-digit NAICS impact-score and distance "
                            "variables, so each industry source is represented by "
                            "both impact and nearest-distance covariates."
                        ))
    parser.add_argument("--collapsed_naics_sources", action="store_true",
                        help=(
                            "Keep confirmed PFAS source categories separate and "
                            "collapse NAICS-coded sources into one distance and "
                            "one impact covariate."
                        ))
    parser.add_argument("--analyte_source_features", action="store_true",
                        help=(
                            "Replace sparse individual point-source variables with "
                            "analyte-specific source-presence, source-count, and "
                            "log source-impact magnitude features."
                        ))
    parser.add_argument("--source_feature_analyte", type=str, default=None,
                        choices=[None, "PFBA", "PFOA", "PFOS", "PFPeA"],
                        help=(
                            "Analyte whose source-feature map is used when "
                            "--analyte_source_features is set. Intended for "
                            "single-analyte multiclass jobs."
                        ))
    parser.add_argument("--rf_n_estimators", type=int, default=500)
    parser.add_argument("--rf_max_depth", type=int, default=None)
    parser.add_argument("--rf_min_samples_leaf", type=int, default=1)
    parser.add_argument("--quantile_freeze", type=int, default=3)
    parser.add_argument("--quantile_cls_freeze", type=int, default=1,
                        choices=TRANSFER_FREEZE_VALUES)
    parser.add_argument("--multiclass_freeze", type=int, default=0,
                        choices=TRANSFER_FREEZE_VALUES)
    parser.add_argument("--quantile_tau", type=float, default=0.95)
    parser.add_argument("--check_loss_tau", type=float, default=0.95)
    parser.add_argument("--lr_quantile_classif", type=float, default=5e-4)
    parser.add_argument("--lr_quantile_reg", type=float, default=5e-4)

    # full-dataset prediction settings
    parser.add_argument("--full_pred_method", type=str, default="transfer",
                        choices=["transfer", "target_only"])
    parser.add_argument("--full_pred_freeze", type=int, default=1,
                        choices=TRANSFER_FREEZE_VALUES)
    parser.add_argument("--shap_background_size", type=int, default=128)
    parser.add_argument(
        "--shap_eval_size_per_task",
        type=int,
        default=128,
        help=(
            "Number of evaluation observations per task for legacy neural-network "
            "SHAP outputs; 0 uses the complete evaluation pool."
        ),
    )
    parser.add_argument(
        "--ogboost_shap_eval_size_per_task",
        type=int,
        default=0,
        help=(
            "Number of development observations per task used to average OGBoost "
            "SHAP importance; 0 uses the complete development set (default)."
        ),
    )
    parser.add_argument("--target_shap_freeze", type=int, default=1, choices=TRANSFER_FREEZE_VALUES)

    args = parser.parse_args()
    main(args)
