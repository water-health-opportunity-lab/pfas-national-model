"""Soil-geochemistry predictors selected for model fitting."""

SOIL_GEOCHEMISTRY_COVARIATES = (
    "a_c_org",
    "c_ca",
    "c_tot_clay",
    "c_k",
    "c_al",
    "c_amorph",
    "c_calcite",
    "c_p",
)

EXCLUDED_SOIL_COVARIATES = (
    "avg_clay",
    "avg_sand",
    "wtdep_min",
)


def replace_legacy_soil_geochemistry(
    covariates,
    legacy_geochemistry,
):
    """Replace the legacy A/C-horizon block with the workbook-approved set."""
    excluded = set(legacy_geochemistry).union(EXCLUDED_SOIL_COVARIATES)
    selected = [name for name in covariates if name not in excluded]
    selected.extend(SOIL_GEOCHEMISTRY_COVARIATES)
    return list(dict.fromkeys(selected))


def append_noise_controls_with_allowlist(
    covariates,
    noise_controls,
    model_covariate_allowlist,
    enabled,
):
    """Add fixed benchmark controls only after a substantive allowlist."""
    if not enabled:
        return list(covariates)
    if model_covariate_allowlist is None:
        raise ValueError(
            "--include_random_noise_controls_with_allowlist requires "
            "--model_covariate_allowlist_file."
        )
    selected = list(covariates)
    selected.extend(noise_controls)
    return list(dict.fromkeys(selected))
