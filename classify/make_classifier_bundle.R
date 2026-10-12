# ==============================================================================
# make_classifier_bundle.R
# ------------------------------------------------------------------------------
# Builds classify/classifier_bundle.rds, the compact model file used by
# classify_dicot.R, plus plain-text copies of the training tree and taxonomy.
#
# Run ONCE, in the same R session, AFTER Sections 1-5 of the analysis script
# (and 4.05b, which sets optimal_threshold). Users of the classifier never need
# to run this; they download the finished bundle.
#
# Objects expected in memory from the analysis script:
#   dicot_data, phy_tree, regression_models, scaling_params,
#   optimal_threshold, n_boot
# Files expected on disk:
#   results/draws_boot_<i>.rds, results/excluded_replicates.rds
# ==============================================================================

needed <- c("dicot_data", "phy_tree", "regression_models", "scaling_params",
            "optimal_threshold", "n_boot", "results_dir")
missing <- needed[!vapply(needed, exists, logical(1))]
if (length(missing)) stop("Run the analysis script first. Missing: ",
                          paste(missing, collapse = ", "))

dir.create("classify", showWarnings = FALSE)
dir.create("derived_data", showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------
# Posterior draws
# ------------------------------------------------------------------
# A stratified thin of the combined posterior: the same number of draws from
# every retained replicate, keeping each draw's full row (fixed effects,
# phylogenetic SD and all species random effects) intact. This preserves
# specimen-selection uncertainty, unlike a single replicate, at a size that
# fits on GitHub.

draws_per_rep <- 50
set.seed(149)

excluded <- readRDS(file.path(results_dir, "excluded_replicates.rds"))
included <- setdiff(seq_len(n_boot), excluded)

draws <- do.call(rbind, lapply(included, function(i) {
  d <- readRDS(file.path(results_dir, paste0("draws_boot_", i, ".rds")))
  d <- d[sample.int(nrow(d), draws_per_rep), setdiff(names(d), "bootstrap_rep")]
  as.matrix(d)
}))

stopifnot(all(c("b_Intercept", "b_logSD", "b_residual_logVD", "b_residual_logVF",
                "b_successive", "sd_species__Intercept") %in% colnames(draws)))
n_ranef <- sum(grepl("^r_species\\[", colnames(draws)))
cat("Draws:", nrow(draws), "from", length(included), "replicates |",
    "species random effects:", n_ranef, "\n")
stopifnot(n_ranef == ape::Ntip(phy_tree))

# ------------------------------------------------------------------
# Taxonomy of the tree tips, with growth habit
# ------------------------------------------------------------------
tx <- as.data.frame(dicot_data)[dicot_data$species %in% phy_tree$tip.label,
                                c("species", "genus", "family", "order", "habit")]
tx$species <- as.character(tx$species)
tx$habit   <- as.character(tx$habit)
tx <- tx[!duplicated(tx$species), ]
rownames(tx) <- NULL

# ------------------------------------------------------------------
# Assemble and save
# ------------------------------------------------------------------
bundle <- list(
  draws      = draws,
  tree       = phy_tree,
  taxonomy   = tx,
  regression = list(VD = unname(regression_models$coefficients$VD),
                    VF = unname(regression_models$coefficients$VF)),
  scaling    = scaling_params,
  threshold  = optimal_threshold,
  training_ranges = list(SD = range(dicot_data$SD),
                         VD = range(dicot_data$VD),
                         VF = range(dicot_data$VF)),
  meta = list(
    created        = Sys.Date(),
    n_replicates   = length(included),
    draws_per_rep  = draws_per_rep,
    R_version      = R.version.string,
    brms_version   = as.character(utils::packageVersion("brms")),
    units          = c(SD = "cm", VD = "um", VF = "vessels per mm2")
  )
)

saveRDS(bundle, file.path("classify", "classifier_bundle.rds"), compress = "xz")
cat("Bundle size:",
    round(file.size(file.path("classify", "classifier_bundle.rds")) / 1e6, 1), "MB\n")

# Plain-text copies for transparency and reuse outside R
ape::write.tree(phy_tree, file.path("derived_data", "training_tree.tre"))
utils::write.csv(tx, file.path("derived_data", "training_taxonomy.csv"), row.names = FALSE)

# ------------------------------------------------------------------
# Sanity check against the paper's results
# ------------------------------------------------------------------
# Trait-only medians from the bundle should match Section 8.01 to within
# Monte Carlo error (~0.01). Phylogeny-informed medians should match 8.03
# a little less closely, because the conditional-variance draws differ.
if (exists("fossil_predictions")) {
  source(file.path("classify", "classify_dicot.R"))
  fp <- as.data.frame(fossil_predictions)
  chk <- do.call(rbind, lapply(seq_len(nrow(fp)), function(i) {
    r <- classify_dicot(SD = fp$SD[i], VD = fp$VD[i], VF = fp$VF[i],
                        successive = fp$successive[i],
                        genus = fp$genus[i], family = fp$family[i], order = fp$order[i],
                        age_Ma = fp$Age[i], specimen = fp$species[i],
                        bundle = bundle, verbose = FALSE)$summary
    data.frame(species = fp$species[i],
               paper_trait  = fp$median_prob[i],  bundle_trait = r$trait_median,
               paper_phylo  = fp$median_prob_phylo[i], bundle_phylo = r$phylo_median)
  }))
  chk$diff_trait <- round(chk$bundle_trait - chk$paper_trait, 3)
  chk$diff_phylo <- round(chk$bundle_phylo - chk$paper_phylo, 3)
  print(chk, digits = 3, row.names = FALSE)
  cat("\nMax |trait difference|:", max(abs(chk$diff_trait)), "\n")
  cat("Max |phylo difference|:", max(abs(chk$diff_phylo), na.rm = TRUE), "\n")
}
