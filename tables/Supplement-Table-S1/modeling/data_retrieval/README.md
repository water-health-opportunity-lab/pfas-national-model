# Groundwater PFAS observations from WQP and UCMR 5

The Water Quality Portal (WQP) brings together well-water measurements
from monitoring organizations, while the Fifth Unregulated Contaminant
Monitoring Rule (UCMR 5) provides standardized measurements from public
water systems. The scripts prepare concentrations, analytical limits,
detection indicators, and locations for PFBA, PFPeA, PFOA, and PFOS.
WQP records use monitoring-location coordinates; UCMR system summaries use
service-area centroids.

## Retrieval and preparation scripts

| Script | Purpose |
| --- | --- |
| `fetch_wqp_data.R` | Queries WQP well-water results through `dataRetrieval` for PFOA, PFAS, Organics-PFAS, and PFOS. The query extracts are saved separately; the first three are combined and compound names recoded in `PFAS_combined.csv`. |
| `summarize_wqp_data.qmd` | Summarizes censoring and repeated measurements among routine samples after converting concentrations and analytical limits to ng/L. Analyte and date filters define the records used in descriptive tables and plots, with the most recent record per location and compound selected by analysis date. |
| `prepare_ucmr_data.R` | Prepares groundwater records from the final UCMR 5 occurrence release, using treatment information to exclude entries with granular activated carbon, ion exchange, or nanofiltration/reverse-osmosis treatment. Summaries for systems with fewer than five facilities in the contiguous United States are linked to service-area centroids and saved in `final_UCMR5_data_with_locations.csv`. |
| `combine_water_quality_data.R` | Harmonizes the prepared UCMR file and `PFAS_WQP.csv` into `UCMR_WQP_PFAS_combined.csv`, using UCMR system means and the most recent WQP concentrations. |

## Inputs and measurement fields

WQP extracts are under `data/02_WQP_PFAS/`. UCMR preparation uses
`data/ucmr5-occurrence-data_082026/` and the service-area boundary file
`CWS_2_0.gpkg`. Other source paths are specified in the scripts.

Concentrations and analytical limits are expressed in ng/L. Nondetections
are stored as zero with `DL_most_recent` and `ever_detected`; these
records represent left-censored measurements. The shared
`result_most_recent` column also holds UCMR system means. The combined
file is saved under `data/05_UCMR_WQP_PFAS_combined/` and subsequently
incorporated into `well_data.gpkg`. Covariate extraction and the
exclusion rule based on the study's method reporting limits (MRLs) are
described in `../covariate_preprocessing/README.md`.
