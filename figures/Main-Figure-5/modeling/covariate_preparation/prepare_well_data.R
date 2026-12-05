#!/usr/bin/env Rscript
# Prepare compound-specific well records and apply the detection-limit rule.
suppressPackageStartupMessages(library(sf))
root <- "/Users/jileilin/Desktop/Research/PFAS"
setwd(root)
incoming <- "/Users/jileilin/Downloads/wells_covars_merged_9.30.2026.gpkg"
out <- "output/report38_data"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
snapshot <- file.path(out, basename(incoming))
if (file.exists(snapshot)) {
  stopifnot(unname(tools::md5sum(incoming)) == unname(tools::md5sum(snapshot)))
} else stopifnot(file.copy(incoming, snapshot))
write.csv(data.frame(file = basename(snapshot), md5 = unname(tools::md5sum(snapshot))),
          file.path(out, "input_manifest.csv"), row.names = FALSE)
d <- st_read(snapshot, quiet = TRUE)
id <- "MonitoringLocationIdentifier"
stopifnot(!anyDuplicated(d[[id]]), !anyNA(d$c_al), all(is.finite(d$c_al)))
# Restore p_sand to the candidate list: the new data still need a fresh VIF run.
predictors <- unique(c(readLines("output/report36_covariates/report33_vif_retained_model_covariates.txt"), "p_sand"))
stopifnot(all(predictors %in% names(d)))
writeLines(predictors, file.path(out, "candidate_predictors_before_vif.txt"))
write.csv(data.frame(predictor = predictors,
                    missing_sites = colSums(is.na(st_drop_geometry(d[predictors])))),
          file.path(out, "predictor_missingness.csv"), row.names = FALSE)
caps <- c("dist_fed_known", "dist_fed_suspected", "dist_discharge",
          "dist_superfund_pfas", "dist_superfund_npl", "dist_spills",
          "dist_part139_airports", "dist_treatment_plants", "dist_onsite_systems")
write.csv(data.frame(predictor = caps, sites_above_cap = sapply(caps, function(k) sum(d[[k]] > 50000, na.rm = TRUE))),
          file.path(out, "distance_cap_audit.csv"), row.names = FALSE)
for (k in caps) d[[k]] <- pmin(d[[k]], 50000)
mr <- c(PFBA = 5, PFOA = 4, PFOS = 4, PFPeA = 3)
records <- counts <- classes <- list()
for (a in names(mr)) {
  suffix <- tolower(a)
  r <- d[[paste0("result_most_recent_", suffix)]]
  dl <- d[[paste0("DL_most_recent_", suffix)]]
  flag <- d[[paste0("ever_detected_", suffix)]]
  present <- !is.na(r)
  stopifnot(all(is.finite(r[present])), all(r[present] >= 0))
  paired <- present & !is.na(flag)
  stopifnot(all(flag[paired] == as.integer(r[paired] > 0)))
  # Preserve missing analytical detection limits.
  detected <- present & r > 0
  remove <- present & r == 0 & !is.na(dl) & dl > mr[[a]]
  unresolved <- present & r == 0 & is.na(dl)
  eligible <- detected | (present & r == 0 & !is.na(dl) & dl <= mr[[a]])
  eligible[is.na(eligible)] <- FALSE
  z <- d[eligible, c(id, "lon", "lat", predictors)]
  z$compound <- a
  z$result_most_recent <- r[eligible]
  z$DL_most_recent <- dl[eligible]
  z$detect <- as.integer(detected[eligible])
  z$ever_detected <- flag[eligible]
  stopifnot(!anyNA(st_drop_geometry(z[predictors])))
  records[[a]] <- z
  counts[[a]] <- data.frame(analyte = a, mrl_ng_L = mr[[a]],
    with_result = sum(present), excluded_nondetect_high_DL = sum(remove),
    unresolved_nondetect_DL = sum(unresolved),
    retained_detected_missing_DL = sum(detected & is.na(dl)), eligible = nrow(z))
  for (m in c(3, 2)) {
    y <- z$result_most_recent
    classes[[paste(a, m)]] <- data.frame(analyte = a, multiplier = m,
      below = sum(y <= mr[[a]]), low = sum(y > mr[[a]] & y <= m * mr[[a]]),
      high = sum(y > m * mr[[a]]))
  }
}
target <- do.call(rbind, records)
path <- file.path(out, "target_report38_pre_vif.gpkg")
st_write(target, path, layer = "target_report38_pre_vif", delete_layer = TRUE, quiet = TRUE)
write.csv(do.call(rbind, counts), file.path(out, "sample_counts.csv"), row.names = FALSE)
write.csv(do.call(rbind, classes), file.path(out, "class_counts.csv"), row.names = FALSE)
write.csv(data.frame(dataset = c("incoming", "eligible_target"),
  records = c(nrow(d), nrow(target)),
  wells = c(length(unique(d[[id]])), length(unique(target[[id]])))),
  file.path(out, "dimensions.csv"), row.names = FALSE)
print(do.call(rbind, counts))
print(do.call(rbind, classes))
cat("Eligible records:", nrow(target), "; wells:", length(unique(target[[id]])), "\n")
cat("This is pre-VIF staging data, not a fitted-model dataset. No jobs submitted.\n")
