# ==============================================================================
# PHYLOGENETIC PREDICTION OF FOSSIL PLANT GROWTH HABITS
# ==============================================================================
#
# Project: Bayesian phylogenetic logistic regression for predicting 
#          self-supporting vs. non-self-supporting growth habits in 
#          dicots using vessel anatomy traits and phylogenetic relationships
#
# ==============================================================================
# WORKFLOW OVERVIEW
# ==============================================================================
#
# SECTION 1: DATA PREPARATION
#   1.01     Load and filter modern dicot vessel anatomy data
#   1.02     Filter to dicots, remove outliers (VF > 0.99, valid measurements)
#   1.03     Size correction: residualize VD and VF against SD
#   1.04     Calculate and save scaling parameters
#   1.05     Apply z-score standardization (mean=0, sd=1)
#   1.06     Visualize allometric relationships and residuals
#   1.07     Check standardization and check for missing values
#
# SECTION 2: BUILD PHYLOGENETIC TREE
#   2.01    Sample one specimen per species
#   2.02    Create phylogenetic tree 
#   2.03    Check phylogenetic tree
#   2.04    Create figures
#   2.05    Calculate phylogenetic signal in growth habit (phylogenetic D)
#
# SECTION 3: DATA EXPLORATION
#   3.01     Pairwise correlations and distributions (ggpairs)
#   3.02     Multicollinearity check
#   3.03     Cambial variant frequency table by growth habit
#
# SECTION 4: CROSS-VALIDATION FOR MODEL EVALUATION
#   4.01     Create stratified 5-fold species-level CV
#   4.02     Fit fold models with fold-specific pruned trees
#   4.03     Visualize parameter stability across folds
#   4.04     Summarize parameter estimates across folds
#   4.05     Threshold metrics from the full CV (single run)
#   4.05b    Threshold stability across 500 resampled fold assignments
#   4.05c    Surrogate validity and fold stratification checks
#   4.06     Threshold optimization plot (fig_threshold)
#   4.07     Confusion matrix at optimal threshold
#   4.08     ROC and precision-recall curves
#   4.09     Performance by stem-diameter bin
#   4.10     Calibration curve
#   4.11     Cross-validation of the phylogeny-informed pathway
#   4.12     Compare prediction pathways
#   
# SECTION 5: BOOTSTRAP ANALYSIS AND FINAL MODEL
#   5.01     Prepare covariance matrix
#   5.02     Bootstrap loop
#   5.03     Coefficient and phylogenetic variance summary
#   5.04     Bootstrap visualization  
#   5.05     Combined posterior draws
#   5.05b    Variance partitioning and phylogenetic signal (ICC)
#   5.06     Caterpillar plots: uncertainty comparison
#   5.07     Diagnostics for a representative model (first retained replicate)
#   5.08     Posterior predictive checks
#   5.09     Phylogenetic random effects and correlogram
#
# SECTION 6: LOAD AND PREPARE FOSSIL DATA
#   6.01     Load, transform, and scale fossil measurements
#
# SECTION 7: PROBABILITY SURFACE VISUALIZATION
#   7.01     Create prediction grid
#   7.02     Calculate probabilities across surface
#   7.03     Prepare training and fossil data for plotting
#   7.04     Build surface plot (legends below the panel)
#
# SECTION 8: PREDICT FOSSIL GROWTH HABITS
#   8.01     Trait-based predictions (fixed effects only)
#   8.02     Phylogenetic placement analysis
#   8.03     Age-informed phylogenetic predictions
#   8.04     Fossil prediction caterpillar plots and summary table
#
# SESSION INFORMATION
#
# The standalone classifier for new specimens is in classify/ (see README).
#
# ------------------------------------------------------------------------------
# New Phytologist figure specifications (see FIGURE STYLE below):
# - Built at 2x print size: one column = 170 mm, two columns = 340 mm
# - White background, no gridlines, Arial, panel labels (a), (b)
# - Text 9-11 pt and symbols ~3 mm after reduction
# - Shape = observed / author-interpreted habit (circle self, triangle
#   non-self); colour = habit (observed or predicted); square = all species
# - Saved as vector PDF (fonts embedded) for submission + 300 dpi PNG
# ------------------------------------------------------------------------------
#
# ==============================================================================
# DEPENDENCIES
# ==============================================================================
#
# Packages are loaded below. Exact versions are pinned in renv.lock; restore
# them with renv::restore().
#
# ==============================================================================
# DATA FILES
# ==============================================================================
#
# Input:
#   raw_data/VesselData_RO2014.csv        # Extant training data (Rosell & Olson 2014)
#                                         # Key columns: order, family, genus, sp,
#                                         #   SD, VD, VF, habit, groupID, mono.dico,
#                                         #   cambial-variant flags (0/1)
#   raw_data/FossilLianaData.csv          # Fossil specimens for prediction
#                                         # Same measurement columns + Age (Ma)
#
# Output:
#   results/regression_models.rds       # VD~SD and VF~SD regressions (for fossils)
#   results/scaling_params.rds          # Standardization parameters (for fossils)
#   results/fit_fold_*.rds              # Cross-validation fits (brms cache)
#   results/fit_boot_*.rds              # Bootstrap fits (brms cache)
#   results/draws_boot_*.rds            # Posterior draws per bootstrap replicate
#   results/excluded_replicates.rds     # Replicates failing convergence checks
#   results/combined_posterior_draws.rds
#   results/fossil_predictions.rds
#   figures/*.pdf, figures/*.png        # PDF for submission, PNG for drafts
#
# ==============================================================================
# Author: Nathan Jud
# Institution: William Jewell College
# Contact: nathan.jud14@gmail.com
# Date: October 2026
# R version 4.4.0 or later. Session details are printed at the end of the script.
# ==============================================================================
#
# -------------------------------------------------------------
# LOAD REQUIRED PACKAGES
# -------------------------------------------------------------

# Data manipulation and visualization
library(tidyverse)     # Data wrangling (dplyr, ggplot2, tidyr, purrr, etc.)
library(scales)        # Scale functions for visualization
library(patchwork)     # Combine multiple ggplots

# Phylogenetic analysis
library(ape)           # Phylogenetic tree manipulation and analysis
library(phytools)      # Phylogenetic comparative methods and signal testing
library(phangorn)      # Phylogenetic tree estimation and manipulation
library(V.PhyloMaker)  # Generate phylogenetic trees from species lists
library(ggtree)        # Visualize phylogenetic trees
library(caper)         # Phylogenetic comparative data handling

# Checking colinearity
library(car)           # Variance Inflation Factor (VIF) calculation

# Bayesian modeling
library(brms)          # Bayesian regression models with phylogenetic structure
library(posterior)     # Effective sample size diagnostics

# Model evaluation and validation
library(caret)         # Cross-validation (createFolds) and confusion matrices
library(pROC)          # ROC curves and AUC calculation
library(PRROC)         # Precision-recall curves

# Specialized plotting
library(GGally)        # Pairwise correlation plots (ggpairs)
library(ggrepel)       # Avoid overlapping text labels in ggplot2
library(ragg)          # PNG output with system fonts (Arial)


# -----------------------------------------------------
# 1. DATA PREPARATION
# -----------------------------------------------------

# DEFINE FILE PATHS
data_path   <- "raw_data/VesselData_RO2014.csv"
fossil_path <- "raw_data/FossilLianaData.csv"
model_path  <- "dicot_model.rds"
figure_dir  <- "figures"
results_dir <- "results/"
dir.create(results_dir, showWarnings = FALSE, recursive = TRUE)

# ==============================================================================
# FIGURE STYLE (New Phytologist; all figures built at 2x print size,
# printed size in brackets)
# ==============================================================================

dir.create(figure_dir, showWarnings = FALSE, recursive = TRUE)

# --- Font ---------------------------------------------------------------------
np_font <- "Arial"
# Check that R can find Arial (it should print a path ending in Arial.ttf or similar):
#   systemfonts::match_font("Arial")$path

# --- Line widths --------------------------------------------------------------
np_linewidth <- 1 / .pt   # 1 pt at 2x (0.5 pt printed); used for data geoms
np_axis_lw   <- 2 / .pt   # axes, ticks, panel border: 2 pt at 2x (1 pt, ~0.35 mm printed)

# --- Text sizes (pt at 2x) ----------------------------------------------------
np_txt   <- 18           # tick labels, legend text, strip text   (9 pt)
np_title <- 20           # axis titles, legend titles             (10 pt)
np_tag   <- 22           # panel labels (a), (b)                  (11 pt)
np_label <- 16 / .pt     # geom_text() / annotate(), in ggplot mm units (8 pt)

# --- Symbol sizes (ggplot size units, at 2x) ----------------------------------
np_point       <- 5      # ~2.5 mm printed (guidelines: ~3 mm)
np_point_dense <- 2.5    # scatterplots with hundreds of points

# --- Symbols: one scheme for the whole paper ----------------------------------
# Shape = habit as observed (training species) or as interpreted by the
#         original authors (fossils)
# Fill  = habit as observed (training) or as PREDICTED by the model (fossils)
np_shapes <- c("self" = 21, "non-self" = 24)             # open circle, triangle
np_colors <- c("self" = "#56B4E9", "non-self" = "#D55E00") # Okabe-Ito blue / vermilion
np_overall_shape <- 22                                # square: "all species" summaries

# --- Make every geom_text()/annotate() use Arial at one size ------------------
update_geom_defaults("text",  list(family = np_font, size = np_label))
update_geom_defaults("label", list(family = np_font, size = np_label))

# --- Shared theme -------------------------------------------------------------
# No gridlines; the panel border draws the axes, so axis.line is switched off
# (theme_classic() + panel.border otherwise draws each axis twice).
theme_np <- function() {
  theme_classic(base_size = np_txt, base_family = np_font) +
    theme(
      plot.background   = element_rect(fill = "white", colour = NA),
      panel.background  = element_rect(fill = "white", colour = NA),
      panel.border      = element_rect(colour = "black", fill = NA,
                                       linewidth = np_axis_lw),
      panel.grid        = element_blank(),
      axis.line         = element_blank(),
      axis.ticks        = element_line(colour = "black", linewidth = np_axis_lw),
      axis.text         = element_text(size = np_txt,   colour = "black"),
      axis.title        = element_text(size = np_title, colour = "black"),
      strip.text        = element_text(size = np_txt,   colour = "black"),
      strip.background  = element_rect(fill = "white", colour = "black",
                                       linewidth = np_axis_lw),
      legend.title      = element_text(size = np_title),
      legend.text       = element_text(size = np_txt),
      legend.background = element_rect(fill = "white", colour = NA),
      legend.key        = element_rect(fill = "white", colour = NA),
      plot.title        = element_blank(),
      plot.subtitle     = element_blank(),
      plot.tag          = element_text(size = np_tag, face = "bold"),
      plot.tag.position = "topleft"
    )
}

# Boxed legend placed inside the panel: add to theme_np() where needed
np_legend_inside <- function(x, y, just = c(0, 0)) {
  theme(
    legend.position        = "inside",
    legend.position.inside = c(x, y),
    legend.justification   = just,
    legend.background      = element_rect(fill = "white", colour = "black",
                                          linewidth = np_axis_lw),
    legend.margin          = margin(4, 6, 4, 6)
  )
}

# Panel labels in New Phytologist style: (a), (b), ...
np_tags <- patchwork::plot_annotation(tag_levels = "a",
                                      tag_prefix = "(", tag_suffix = ")")

# --- Saving -------------------------------------------------------------------
# PDF (vector, fonts embedded) for submission + PNG for the repo and drafts.
np_single <- 170   # one column at 2x
np_double <- 340   # two columns at 2x (prints 170 mm)

# PDF device: macOS's built-in Quartz device on a Mac (embeds Arial, no
# XQuartz needed); cairo_pdf elsewhere.
np_pdf_device <- if (Sys.info()[["sysname"]] == "Darwin") {
  function(filename, width, height, bg = "white", ...) {
    grDevices::quartz(type = "pdf", file = filename,
                      width = width, height = height, bg = bg)
  }
} else {
  grDevices::cairo_pdf
}

save_np <- function(plot, name, width, height) {
  ggsave(file.path(figure_dir, paste0(name, ".pdf")), plot,
         width = width, height = height, units = "mm",
         device = np_pdf_device)
  ggsave(file.path(figure_dir, paste0(name, ".png")), plot,
         width = width, height = height, units = "mm", dpi = 300,
         device = ragg::agg_png, bg = "white")
  invisible(plot)
}


# Set random seed for reproducibility
set.seed(149)

# -----------------------------------------------------
# 1.01 Read raw vessel anatomy data
# -----------------------------------------------------
# Contains vessel measurements for modern plant species with known growth habits
# Encoding set to latin1 to handle special characters in species names

vessel_data_raw <- read.csv(
  data_path,
  fileEncoding = "latin1"
)

# Inspect data structure
str(vessel_data_raw)

# -------------------------------------------------------
# 1.02 Filter to dicots
# -------------------------------------------------------

dicot_data <- vessel_data_raw %>%
  mutate(across(c(SD, VD, VF), as.numeric)) %>%
  
  # Restrict to dicots only (monocots have different anatomy)
  # Recognizing monocots should be a different project
  filter(mono.dico == "dico") %>%
  
  # Remove outliers
  filter(VF > 0.99) %>%
  
  # Ensure no zero values
  filter(VD > 0) %>%
  
  # Remove plants with very large stem diameters to reduce class imbalance
  # The largest known liana is 86.6 cm dbh (Schnitzer et al. 2025)
  # The largest liana in this dataset is 35.01 cm dbh
  # We don't need a model for plants with SD > 50 cm
  filter(SD > 0, SD < 50) %>%
  
  # Combine genus and species into standardized name
  mutate(species = paste(genus, sp, sep = "_")) %>%
  
  # Remove rows with missing data in key variables
  # SD = stem diameter (cm)
  # VD = vessel diameter (μm)
  # VF = vessel frequency (vessels/mm^2)
  # Anatomical features: successive cambia, included phloem, etc.
  drop_na(SD, VD, VF, successive, included.phloem, phloem.wedges, 
          medullary.bundles, peripheral.bundles, segments, groupID) %>%
  
  # Log-transform the variables
  mutate(
    logSD_raw = log(SD),  # Log stem diameter
    logVD_raw = log(VD),  # Log vessel diameter
    logVF_raw = log(VF)   # Log vessel frequency
  )

# Correct Known Taxonomic Errors
dicot_data <- dicot_data %>%
  mutate(
    family = ifelse(species == "Byrsonima_venusta", "Malpighiaceae", family),
    order = ifelse(species == "Byrsonima_venusta", "Malpighiales", order)
  )

# Display summary of prepared data
cat("\nPrepared dicot data dimensions:", dim(dicot_data), "\n")
cat("Number of unique species:", n_distinct(dicot_data$species), "\n")
head(dicot_data)

# Check our largest non-self-supporter
cat("Largest non-self:", dicot_data %>%
      filter(groupID == 1) %>%
      pull(SD) %>%
      max())

# ------------------------------------------------------------------------------
# 1.03 Size Correction: Residualize Against Stem Diameter
# ------------------------------------------------------------------------------
# Create size-independent vessel traits by regressing against stem diameter

# Model 1: Vessel diameter as a function of stem diameter,
# so residuals reflect vessel variation independent of plant size
model_VD <- lm(logVD_raw ~ logSD_raw, data = dicot_data)
dicot_data$residual_logVD_raw <- residuals(model_VD)

# Model 2: Vessel frequency as a function of stem diameter
model_VF <- lm(logVF_raw ~ logSD_raw, data = dicot_data)
dicot_data$residual_logVF_raw <- residuals(model_VF)

# Report both regressions — these coefficients and R^2 values are quoted
# in Methods S3 and are reused verbatim for fossil predictions
cat("\n--- Allometric regressions (natural log scale) ---\n")
cat(sprintf("log(VD) = %.3f + %.3f * log(SD)   R^2 = %.3f   n = %d\n",
            coef(model_VD)[1], coef(model_VD)[2],
            summary(model_VD)$r.squared, nobs(model_VD)))
cat(sprintf("log(VF) = %.3f + %.3f * log(SD)   R^2 = %.3f   n = %d\n",
            coef(model_VF)[1], coef(model_VF)[2],
            summary(model_VF)$r.squared, nobs(model_VF)))

# Save regression models for fossil predictions
regression_models <- list(
  VD_model = model_VD,
  VF_model = model_VF,
  coefficients = list(
    VD = coef(model_VD),
    VF = coef(model_VF)
  )
)

# Saved so fossil predictions use same regression coefficients as training data
saveRDS(regression_models, file.path(results_dir, "regression_models.rds"))


# --------------------------------------------------------------
# 1.04 Calculate and Save Scaling Parameters
# --------------------------------------------------------------
# z-score standardization parameters:
#   - logSD_raw: stem diameter
#   - residual_logVD_raw: vessel diameter independent of stem size
#   - residual_logVF_raw: vessel frequency independent of stem size

scaling_params <- list(
  mean = c(
    logSD = mean(dicot_data$logSD_raw, na.rm = TRUE),
    residual_logVD = mean(dicot_data$residual_logVD_raw, na.rm = TRUE),
    residual_logVF = mean(dicot_data$residual_logVF_raw, na.rm = TRUE)
  ),
  sd = c(
    logSD = sd(dicot_data$logSD_raw, na.rm = TRUE),
    residual_logVD = sd(dicot_data$residual_logVD_raw, na.rm = TRUE),
    residual_logVF = sd(dicot_data$residual_logVF_raw, na.rm = TRUE)
  )
)

cat("These parameters will be used for all predictions (training, CV, fossils)\n")
cat("Means:\n")
print(round(scaling_params$mean, 4))
cat("\nStandard Deviations:\n")
print(round(scaling_params$sd, 4))

# Saved so fossil standardization uses same parameters as training data
saveRDS(scaling_params, file.path(results_dir, "scaling_params.rds"))

# ------------------------------------------------------------
# Transformation helper
# ------------------------------------------------------------
# Applies the exact training-data transformation to any specimen(s):
#   log → residualize vessel traits on logSD → z-standardize.
# Uses the saved regression_models and scaling_params so training,
# fossils, and the classifier tool all transform identically.

transform_predictors <- function(SD, VD, VF,
                                 reg    = regression_models,
                                 scale  = scaling_params) {
  logSD_raw <- log(SD)
  logVD_raw <- log(VD)
  logVF_raw <- log(VF)
  
  residual_logVD_raw <- logVD_raw -
    (reg$coefficients$VD[1] + reg$coefficients$VD[2] * logSD_raw)
  residual_logVF_raw <- logVF_raw -
    (reg$coefficients$VF[1] + reg$coefficients$VF[2] * logSD_raw)
  
  data.frame(
    logSD          = (logSD_raw          - scale$mean["logSD"])          / scale$sd["logSD"],
    residual_logVD = (residual_logVD_raw - scale$mean["residual_logVD"]) / scale$sd["residual_logVD"],
    residual_logVF = (residual_logVF_raw - scale$mean["residual_logVF"]) / scale$sd["residual_logVF"]
  )
}

# --------------------------------------------------------------
# 1.05 Apply z-Score Standardization
# --------------------------------------------------------------

# make it numeric for modeling
dicot_data$successive <- as.numeric(dicot_data$successive)

# mutate to add standardized predictors and response variables
dicot_data <- dicot_data %>%
  dplyr::mutate(
    # Standardized predictors for modeling
    logSD = (logSD_raw - scaling_params$mean["logSD"]) / 
      scaling_params$sd["logSD"],
    residual_logVD = (residual_logVD_raw - scaling_params$mean["residual_logVD"]) / 
      scaling_params$sd["residual_logVD"],
    residual_logVF = (residual_logVF_raw - scaling_params$mean["residual_logVF"]) / 
      scaling_params$sd["residual_logVF"],
    
    # These are for visualization only
    logVD = (logVD_raw - mean(logVD_raw)) / sd(logVD_raw),
    logVF = (logVF_raw - mean(logVF_raw)) / sd(logVF_raw),
    
    # Response variables
    groupID = as.numeric(groupID),  # Numeric (0/1) for modeling
    # Built from groupID so the labels do not depend on the spelling in the raw
    # file (which uses "nonself")
    habit = factor(ifelse(groupID == 1, "non-self", "self"),
                   levels = c("self", "non-self"))  # Factor for interpretation
  ) %>%
  
  dplyr::select(
    # Taxonomic information
    order, family, genus, species,
    
    # Response variables
    groupID, habit,
    
    # Sample information
    variant,
    
    # Raw measurements (cm, μm, vessels/mm^2)
    SD, VD, VF,
    
    # Log-transformed raw values
    logSD_raw, logVD_raw, logVF_raw,
    
    # Size-corrected residuals (raw scale)
    residual_logVD_raw, residual_logVF_raw,
    
    # Standardized predictors (for modeling)
    logSD, residual_logVD, residual_logVF, logVD, logVF,
    
    # Anatomical features
    successive, included.phloem, phloem.wedges, 
    medullary.bundles, peripheral.bundles, segments
  )


# ------------------------------------------------------------
# 1.06 Visualize Allometric Relationship
# ------------------------------------------------------------
# Plot the regression used to create size-corrected vessel diameter residuals

VD_allometry <- ggplot(dicot_data, aes(x = logSD_raw, y = logVD_raw, color = habit)) +
  # Separate layers so self plots first
  geom_point(data = ~filter(., habit == "self"),    alpha = 0.6, size = 2) +
  geom_point(data = ~filter(., habit == "non-self"), alpha = 0.6, size = 2) +
  geom_smooth(method = "lm", se = TRUE, color = "black",
              fill = "gray70", alpha = 0.3, linewidth = 1) +
  scale_color_manual(values = c("self" = "#56B4E9", "non-self" = "#D55E00")) +
  annotate("text",
           x = max(dicot_data$logSD_raw) - 0.1,
           y = min(dicot_data$logVD_raw) + 0.3,
           label = sprintf("y = %.3f + %.3f·x\nR² = %.3f",
                           coef(model_VD)[1],
                           coef(model_VD)[2],
                           summary(model_VD)$r.squared),
           hjust = 1, size = 4) +
  labs(title = "Vessel Diameter vs Stem Diameter",
       x = "log(Stem Diameter)",
       y = "log(Vessel Diameter)",
       color = "Growth Habit") +
  theme_bw(base_size = 12) +
  theme(
    legend.position = "bottom",
    plot.title = element_text(hjust = 0.5)
  )
print(VD_allometry)

# Plot residuals to confirm size correction
VD_resid <- ggplot(dicot_data, aes(x = logSD_raw, y = residual_logVD_raw, color = habit)) +
  geom_point(data = ~filter(., habit == "self"),    alpha = 0.6, size = 2) +
  geom_point(data = ~filter(., habit == "non-self"), alpha = 0.6, size = 2) +
  geom_smooth(color = "gray40", method = "loess", 
              se = TRUE, linewidth = 1) +
  geom_smooth(method = "lm", se = TRUE, color = "black", 
              fill = "gray70", alpha = 0.3, linewidth = 1) +
  
  
  # Specify colors for each habit
  scale_color_manual(values = c("self" = "#56B4E9", "non-self" = "#D55E00")) +
  
  labs(title = "Size-Corrected Vessel Diameter Residuals",
       x = "log(Stem Diameter)",
       y = "Residual log(Vessel Diameter)",
       color = "Growth Habit") +
  theme_bw(base_size = 12) +
  theme(
    legend.position = "bottom",
    plot.title = element_text(hjust = 0.5)
  )

print(VD_resid)

# ------------------------------------------------------------
# 1.07 Confirm standardization and check for missing values
# ------------------------------------------------------------
cat("Standardized variables should have mean ≈ 0 and sd ≈ 1\n")
cat("logSD: mean =", sprintf("%.6f", mean(dicot_data$logSD)), 
    ", sd =", sprintf("%.6f", sd(dicot_data$logSD)), "\n")
cat("residual_logVD: mean =", sprintf("%.6f", mean(dicot_data$residual_logVD)), 
    ", sd =", sprintf("%.6f", sd(dicot_data$residual_logVD)), "\n")
cat("residual_logVF: mean =", sprintf("%.6f", mean(dicot_data$residual_logVF)), 
    ", sd =", sprintf("%.6f", sd(dicot_data$residual_logVF)), "\n")

# Check class balance
cat("Growth habit distribution:\n")
habit_table <- table(dicot_data$habit)
print(habit_table)

prop_nonself <- mean(dicot_data$groupID == 1)
print(prop_nonself * 100)
print((1 - prop_nonself) * 100)

# Specimens per species range — for reporting in methods
sp_counts <- table(dicot_data$species)
paste0(min(sp_counts), "–", max(sp_counts))


# ==========================================================
# SECTION 2: BUILD PHYLOGENETIC TREE
# ==========================================================

# ----------------------------------------------------------
# 2.01 Sample One Specimen Per Species
# ----------------------------------------------------------

# Set random seed for reproducibility
set.seed(149)

# Single species dataset
dicot_data_single <- dicot_data %>%
  group_by(species) %>%
  slice_sample(n = 1) %>%
  ungroup()

# Create species-level dataset (one row per species)
prepare_phy_data <- function(df, predictor_vars) {
  
  # Extract relevant columns
  splist <- df[predictor_vars]
  
  # Keep only unique species (remove duplicate rows)
  splist_reduced <- splist[!duplicated(splist$species), ]
  
  # Convert to data.frame (tibbles don't support rownames)
  splist_reduced <- as.data.frame(splist_reduced)
  
  # Set row names to species names (required by V.PhyloMaker)
  rownames(splist_reduced) <- splist_reduced$species
  
  # Remove any rows with missing taxonomic information
  na.omit(splist_reduced)
}

# Define taxonomic hierarchy needed for tree building
predictor_vars <- c("species", "genus", "family", "order")

# Create species-level dataset for phylogeny
phy_traits_species <- prepare_phy_data(dicot_data_single, predictor_vars)

cat("Number of unique species for tree building:", nrow(phy_traits_species), "\n")

# --------------------------------------------------------
# 2.02 Generate the tree
# --------------------------------------------------------

pm <- phylo.maker(phy_traits_species, scenarios = "S3")
phy_tree <- pm$scenario.3

# --------------------------------------------------------
# 2.03 Check Tree
# --------------------------------------------------------

# Create tip data matching tree tip labels to species traits
tip_data <- data.frame(
  label = phy_tree$tip.label,  # Tree tip labels
  stringsAsFactors = FALSE
) %>%
  left_join(
    dicot_data_single %>% dplyr::select(species, habit),
    by = c("label" = "species")
  )

# Check that all species in data are in tree
species_in_data <- unique(dicot_data_single$species)
species_in_tree <- phy_tree$tip.label

# Calculate set differences
missing_from_tree <- setdiff(species_in_data, species_in_tree)
missing_from_data <- setdiff(species_in_tree, species_in_data)

# Print checks
if (length(missing_from_tree) > 0) {
  cat("! WARNING: Species in data but not in tree:\n")
  print(missing_from_tree)
  cat("\n")
}

if (length(missing_from_data) > 0) {
  cat("! WARNING: Species in tree but not in data:\n")
  print(missing_from_data)
  cat("\n")
}

if (length(missing_from_tree) == 0 && length(missing_from_data) == 0) {
  cat(" All species match between data and tree\n")
}

# how many matched vs grafted, and at what level
table(pm$species.list$status)


# grafted species
sl <- pm$species.list
cat("\n--- Megatree matching ---\n")
cat("In megatree (prune):", sum(sl$status == "prune"), "\n")
cat("Grafted (bind):     ", sum(sl$status == "bind"), "\n")

megatree_genera <- unique(sub("_.*", "", sl$species[sl$status == "prune"]))
bound <- sl[sl$status == "bind", ]
bound$graft_level <- ifelse(bound$genus %in% megatree_genera, "genus", "family")
cat("\nGraft level:\n"); print(table(bound$graft_level))

cat("\nFamilies receiving the most family-level grafts:\n")
print(head(sort(table(bound$family[bound$graft_level == "family"]), decreasing = TRUE), 10))

# Do any of the nine mismatched families appear among family-level grafts?
mismatch <- c("Icacinaceae","Chenopodiaceae","Ulmaceae","Hydrophyllaceae","Huerteaceae",
              "Scrophulariaceae","Epacridaceae","Melianthaceae","Phytolaccaceae")
cat("\nMismatched families among family-level grafts:\n")
print(intersect(bound$family[bound$graft_level == "family"], mismatch))

# Non-species tips
cat("\nNon-species tips:", sum(grepl("_sp$|_x|_var_|_subsp_|_aff", sl$species)), "\n")

# tree structure
cat("\n--- Tree structure ---\n")
cat("Tips:", Ntip(phy_tree), "| internal nodes:", Nnode(phy_tree),
    "(fully bifurcating would be", Ntip(phy_tree) - 1, ")\n")
cat("Polytomies:", sum(tabulate(phy_tree$edge[,1]) > 2), "\n")
V <- vcv.phylo(phy_tree)
cat("Ultrametric:", is.ultrametric(phy_tree),
    "| max root-to-tip deviation:", format(max(abs(diag(V) - max(diag(V)))), digits = 3), "Ma\n")
cat("Root age:", round(max(node.depth.edgelength(phy_tree)), 1), "Ma\n")

# ---------------------------------------------------------------
# 2.04 Visualize the tree with growth habit mapped to tips
# ---------------------------------------------------------------

habit_colors <- c(
  "self"    = "#56B4E9",  # sky blue
  "non-self" = "#D55E00"   # vermilion
)

p_fan_color <- ggtree(phy_tree, layout = "fan", open.angle = 10,
                      linewidth = np_linewidth, color = "black") %<+% tip_data +
  geom_tippoint(aes(color = habit), size = 4, alpha = 0.75) +
  
  scale_color_manual(
    values   = habit_colors,
    name     = "Growth habit",
    na.value = "gray50",
    labels   = c("self" = "self-supporting", "non-self" = "non-self-supporting")
  ) +
  
  guides(
    color = guide_legend(
      nrow      = 1,
      direction = "horizontal",
      title.position = "top",
      title.hjust    = 0.5,
      override.aes   = list(size = np_point, alpha = 1)
    )
  ) +
  
  # ggtree has its own theme, so theme_np() is not used here (it would add
  # axes); only the font and text sizes are matched
  theme(
    text              = element_text(family = np_font),
    plot.background   = element_rect(fill = "white", colour = NA),
    panel.background  = element_rect(fill = "white", colour = NA),
    legend.position   = "bottom",
    legend.background = element_rect(fill = "white", colour = NA),
    legend.title      = element_text(size = np_title),
    legend.text       = element_text(size = np_txt),
    legend.spacing.x  = unit(0.3, "cm"),
    legend.margin     = margin(4, 6, 4, 6),
    legend.key        = element_rect(fill = "white", colour = NA),
    plot.title  = element_blank(),
    plot.margin = margin(t = 5, r = 5, b = 5, l = 5)
  )

save_np(p_fan_color, "fig_phylo_color", np_single, np_single)

# ------------------------------------------------------------------------------
# 2.05 Quantify Phylogenetic Signal in Growth Habit
# ------------------------------------------------------------------------------
# For binary traits, use phylogenetic D from Fritz & Purvis (2010)

# Prepare species-level data for phylogenetic D
species_habits_D <- dicot_data_single %>%
  filter(species %in% phy_tree$tip.label) %>%
  group_by(species) %>%
  summarise(
    groupID = first(groupID),  # 0=self, 1=non-self
    .groups = "drop"
  ) %>%
  as.data.frame()  # Convert tibble to data frame for caper

cat("Testing phylogenetic signal in growth habit...\n")
cat("Sample size:", nrow(species_habits_D), "species\n")
cat("  self-supporters (groupID=0):", sum(species_habits_D$groupID == 0), "\n")
cat("  non-self-supporters (groupID=1):", sum(species_habits_D$groupID == 1), "\n")

# Create a clean tree without node labels 
clean_tree <- phy_tree
clean_tree$node.label <- NULL  # Remove node labels
cat("Tree has", length(clean_tree$tip.label), "tips\n")

# Create comparative data object
comp_data <- caper::comparative.data(
  phy = clean_tree,
  data = species_habits_D,
  names.col = "species",
  vcv = TRUE,
  na.omit = FALSE,
  warn.dropped = TRUE
)

cat("Species in tree and data:", length(comp_data$phy$tip.label), "\n")

# Calculate phylogenetic D
set.seed(149)
phylo_D <- phylo.d(data = comp_data, 
                   binvar = groupID, 
                   permut = 10000)

# Print the D statistic
print(phylo_D)


# ===============================================================
# SECTION 3: DATA EXPLORATION
# ===============================================================
# Explore relationships and visualize distributions
# ---------------------------------------------------------------
# 3.01 Pairwise Trait Correlation Plot
# ---------------------------------------------------------------
# Visualize relationships between predictors and their association with growth habit
# Uses one specimen per species (dicot_data_single)

# Define color palette matching growth habit
habit_palette <- c(
  "self" = "#56B4E9",
  "non-self" = "#D55E00"
)

# Select variables for pairwise comparison
pair_vars <- c("logSD", "residual_logVD", "residual_logVF", "habit")

# Create pairwise plot
plot_pairwise <- ggpairs(
  dicot_data_single %>% dplyr::select(all_of(pair_vars)),
  mapping = aes(color = habit),
  
  # Diagonal panels: density distributions
  diag = list(
    continuous = wrap("densityDiag", alpha = 0.5, color = "black"),
    discrete = wrap("barDiag")
  ),
  
  # Upper triangle: correlation values
  upper = list(
    continuous = wrap("cor", size = np_label, color = "black", family = np_font)
  ),
  
  # Lower triangle: scatterplots
  lower = list(
    continuous = wrap("points", alpha = 0.3, size = 1)
  ),
  
  # Axis labels
  columnLabels = c(
    "log(SD)",
    "VD[res]",
    "VF[res]",
    "'Growth habit'"
  ),
  labeller = "label_parsed"
) +
  
  scale_color_manual(
    values = habit_palette,
    name = "Growth habit"
  ) +
  scale_fill_manual(
    values = habit_palette,
    name = "Growth habit"
  ) +
  theme_np()

# Display plot
print(plot_pairwise)

suppressWarnings(save_np(plot_pairwise, "fig_pairwise", np_single, np_single))

# ------------------------------------------------------------------------------
# 3.02 Check for Multicollinearity Among Predictors
# ------------------------------------------------------------------------------
# Correlation between model predictors can be an issue, but correlation 
# between residual VD and VF reflects expected biological covariation and 
# is not a problem.

# Calculate pairwise correlations between ALL predictors
cat("Pearson correlations between predictors:\n")
cor_vars <- c("logSD", "residual_logVD", "residual_logVF")
predictor_cor_matrix <- cor(dicot_data_single[, cor_vars])
print(round(predictor_cor_matrix, 3))

# Save for supplement (S2 multicollinearity table)
saveRDS(predictor_cor_matrix, file.path(results_dir, "predictor_cor_matrix.rds"))
write.csv(round(predictor_cor_matrix, 3),
          file.path(results_dir, "predictor_cor_matrix.csv"),
          row.names = TRUE)

# Variance Inflation Factor (VIF) analysis
vif_check_glm <- glm(groupID ~ logSD + residual_logVD + residual_logVF,
                     data = dicot_data_single, family = binomial())
vif_values <- vif(vif_check_glm)

# Well under 5 after residualization
print(round(vif_values, 2))

# Save VIFs alongside the correlation matrix for the same supplement table
saveRDS(vif_values, file.path(results_dir, "vif_values.rds"))
write.csv(data.frame(predictor = names(vif_values),
                     VIF = round(as.numeric(vif_values), 2)),
          file.path(results_dir, "vif_values.csv"),
          row.names = FALSE)


# ------------------------------------------------------------------------------
# 3.03 Table of Cambial Variants
# ------------------------------------------------------------------------------

# Variables representing presence/absence anatomical features
variant_vars <- c(
  "successive",
  "included.phloem",
  "medullary.bundles",
  "peripheral.bundles",
  "phloem.wedges",
  "segments"
)

# Create a count table: rows = variants, columns = habits
variant_table <- dicot_data %>%
  dplyr::select(habit, all_of(variant_vars)) %>%
  pivot_longer(
    cols = all_of(variant_vars),
    names_to = "variant",
    values_to = "present"
  ) %>%
  filter(present == 1) %>%  # Only count where variant is present
  group_by(variant, habit) %>%
  summarise(count = n(), .groups = "drop") %>%
  pivot_wider(
    names_from = habit,
    values_from = count,
    values_fill = 0  # Fill missing combinations with 0
  )

# Count stems with no variant (all five flags == 0), split by habit
none_row <- dicot_data %>%
  filter(if_all(all_of(variant_vars), ~ .x == 0)) %>%
  count(habit) %>%
  pivot_wider(names_from = habit, values_from = n, values_fill = 0) %>%
  mutate(variant = "none")

# Append to the variant table
variant_table <- bind_rows(variant_table, none_row)

# Add row totals
variant_table_totals <- variant_table %>%
  mutate(total = self + `non-self`)

cat("With totals:\n")
print(variant_table_totals, n = Inf)



# ==================================================================
# SECTION 4: CROSS-VALIDATION FOR MODEL EVALUATION
# ==================================================================
# NOTE: fold models are cached via brm(file = ...). If the predictors,
# priors, or data change, DELETE results/fit_fold_*.rds before re-running
# or brms will silently return the stale fits.

# ------------------------------------------------------------------
# 4.01 Create Cross-Validation Folds (Species-Level)
# ------------------------------------------------------------------

# brms requires these are factors
dicot_data_single$species <- factor(dicot_data_single$species)

# ------------------------------------------------------------------
# 4.02 Cross-Validation Loop with Median Predictions
# ------------------------------------------------------------------
# NOTE: We use median predictions as the primary point estimate because:
# 1. Median is guaranteed to be inside credible intervals (unlike mean)
# 2. For skewed/bimodal posteriors, median is more robust than mean
# 3. Consistent with fossil prediction workflow (Section 8)
#
# There is only one specimen per species in dicot_data_single, so folds
# are created directly on it. Folds are assigned at random at the species 
# level. The proportion of non-self-supporting species therefore varies 
# among folds (13-21 of 85); the threshold-selection procedure in 4.05b 
# averages over this variation by repeating the cross-validation with 
# new fold assignments.

set.seed(149)
species_folds <- createFolds(dicot_data_single$groupID, k = 5, list = TRUE)

cat("  Folds:", length(species_folds), "\n")

# Storage
cv_results <- list()
cv_params <- list()
cv_oof_prob <- numeric(nrow(dicot_data_single))

for (i in seq_along(species_folds)) {
  cat("-----------------\n")
  cat("Processing Fold", i, "of", length(species_folds), "\n")
  cat("-----------------\n")
  
  # Get test and train indices (direct indexing)
  test_indices <- species_folds[[i]]
  train_indices <- setdiff(1:nrow(dicot_data_single), test_indices)
  
  train_data <- dicot_data_single[train_indices, ]
  test_data <- dicot_data_single[test_indices, ]
  
  cat("Training:", nrow(train_data), "species\n")
  cat("Testing:", nrow(test_data), "species\n")
  
  # Create fold-specific phylogenetic tree to prevent phylogenetic information leakage
  fold_tree <- drop.tip(phy_tree, setdiff(phy_tree$tip.label, train_data$species))
  A_fold <- vcv.phylo(fold_tree, corr = TRUE)
  
  # Align training data to phylogenetic matrix
  train_data <- train_data %>%
    mutate(species = factor(species, levels = rownames(A_fold)))
  
  # Fit model (no specimen effect needed - one specimen per species).
  # Cached to results/; Section 4.11 reads these back rather than refitting.
  fit_fold <- brm(
    groupID ~ logSD + residual_logVD + residual_logVF + successive + 
      (1 | gr(species, cov = A_fold)),
    data = train_data,
    family = bernoulli(),
    seed = 149,
    data2 = list(A_fold = A_fold),
    chains = 4,
    iter = 2000,
    warmup = 1000,
    cores = 4,
    refresh = 0,
    control = list(adapt_delta = 0.95, max_treedepth = 12),
    file = file.path(results_dir, paste0("fit_fold_", i)),
    prior = c(
      prior(normal(0, 2), class = "b"),           # weakly informative
      prior(student_t(3, 0, 2.5), class = "sd")   # weakly informative
    )
  )
  
  # Extract posterior samples
  post_samples <- as_draws_df(fit_fold)
  
  # Store parameter estimates
  param_names <- c("b_Intercept", "b_logSD", "b_residual_logVD", 
                   "b_residual_logVF", "b_successive")
  fold_params <- data.frame()
  
  for (param in param_names) {
    param_samples <- post_samples[[param]]
    quant_95 <- quantile(param_samples, c(0.025, 0.975))
    quant_50 <- quantile(param_samples, c(0.25, 0.75))
    
    fold_params <- rbind(fold_params, data.frame(
      parameter = gsub("b_", "", param),
      Estimate = median(param_samples),
      lower_50 = quant_50[1],
      upper_50 = quant_50[2],
      lower_95 = quant_95[1],
      upper_95 = quant_95[2],
      fold = i
    ))
  }
  
  cv_params[[i]] <- fold_params
  
  # Predict on test species using fixed effects only.
  # Held-out species are absent from this fold's pruned tree, so the
  # phylogenetic random effect is set to zero. This is the trait-only
  # pathway; Section 4.11 validates the phylogeny-informed pathway.
  pred_prob <- numeric(nrow(test_data))
  
  for (j in 1:nrow(test_data)) {
    eta_j <- post_samples$b_Intercept + 
      post_samples$b_logSD * test_data$logSD[j] +
      post_samples$b_residual_logVD * test_data$residual_logVD[j] +
      post_samples$b_residual_logVF * test_data$residual_logVF[j] +
      post_samples$b_successive * test_data$successive[j]
    
    pred_prob[j] <- median(plogis(eta_j))
  }
  
  # Store out-of-fold predictions
  cv_oof_prob[test_indices] <- pred_prob
  
  # Store fold results
  cv_results[[i]] <- tibble(
    fold = i,
    species = test_data$species,
    truth = test_data$groupID,
    pred_prob = pred_prob
  )
  
  cat("Fold", i, "complete\n")
}

# Combine results
cv_all <- bind_rows(cv_results)
cv_params_all <- bind_rows(cv_params)

cat("Cross-validation complete\n")
cat("  Total species:", nrow(cv_all), "\n")
cat("  self-supporting:", sum(cv_all$truth == 0), "\n")
cat("  non-self-supporting:", sum(cv_all$truth == 1), "\n")

# ------------------------------------------------------------------
# 4.03 Visualize Parameter Stability Across Folds (fig_cv_params)
# ------------------------------------------------------------------

cv_params_plot <- cv_params_all %>%
  mutate(
    parameter = case_when(
      parameter == "Intercept"      ~ "Intercept",
      parameter == "logSD"          ~ "log(SD)",
      parameter == "residual_logVD" ~ "VD[res]",
      parameter == "residual_logVF" ~ "VF[res]",
      parameter == "successive"     ~ "'Successive cambia'",
      TRUE ~ parameter
    ),
    parameter = factor(
      parameter,
      levels = c("Intercept", "log(SD)", "VD[res]", "VF[res]", "'Successive cambia'")
    )
  )

p_cv_params <- ggplot(cv_params_plot,
                      aes(x = factor(fold), y = Estimate, group = parameter)) +
  
  # Reference line at zero
  geom_hline(yintercept = 0, linetype = "dashed",
             color = "black", linewidth = np_linewidth) +
  
  # 95% credible intervals (thin lines)
  geom_linerange(aes(ymin = lower_95, ymax = upper_95),
                 linewidth = np_linewidth * 3, color = "black") +
  
  # 50% credible intervals (thick lines)
  geom_linerange(aes(ymin = lower_50, ymax = upper_50),
                 linewidth = np_linewidth * 8, color = "black") +
  
  # Point estimates: closed circles, as for parameter estimates in every figure
  # (each parameter has its own labelled panel, so no shape coding is needed)
  geom_point(shape = 16, size = np_point, color = "black") +
  
  # Separate panel per parameter
  facet_wrap(~ parameter, scales = "free_y", ncol = 1, labeller = label_parsed) +
  
  # Labels — remove title for publication (put in caption)
  labs(
    title    = NULL,
    subtitle = NULL,
    x        = "Cross-validation fold",
    y        = "Coefficient estimate"
  ) +
  
  theme_np()

print(p_cv_params)

# One column at 2x; tall because each parameter has its own panel
save_np(p_cv_params, "fig_cv_params", np_single, 350)

# -----------------------------------------------------------------
# 4.04 Summary Statistics Across Folds
# -----------------------------------------------------------------

# Cross validation summary
param_cv_summary <- cv_params_all %>%
  group_by(parameter) %>%
  summarise(
    mean_estimate = mean(Estimate),
    sd_estimate = sd(Estimate),
    min_estimate = min(Estimate),
    max_estimate = max(Estimate),
    mean_lower_50 = mean(lower_50),
    mean_upper_50 = mean(upper_50),
    mean_lower_95 = mean(lower_95),
    mean_upper_95 = mean(upper_95),
    .groups = "drop"
  ) %>%
  mutate(across(where(is.numeric), ~round(., 3)))

# Add readable parameter names for display
param_cv_summary <- param_cv_summary %>%
  mutate(
    parameter_label = case_when(
      parameter == "Intercept" ~ "Intercept",
      parameter == "logSD" ~ "log(Stem Diameter)",
      parameter == "residual_logVD" ~ "Residual log(Vessel Diameter)",
      parameter == "residual_logVF" ~ "Residual log(Vessel Frequency)",
      parameter == "successive" ~ "Successive Cambia",
      TRUE ~ parameter
    )
  ) %>%
  dplyr::select(parameter_label, everything(), -parameter)

print(param_cv_summary)

# Check parameter stability using coefficient of variation (CV)
for (i in 1:nrow(param_cv_summary)) {
  param <- param_cv_summary$parameter_label[i]
  cv_sd <- param_cv_summary$sd_estimate[i]
  mean_est <- param_cv_summary$mean_estimate[i]
  
  if (abs(mean_est) > 0.1) {
    cv_coef <- abs(cv_sd / mean_est)
    cat("  ", param, ": CV =", round(cv_coef, 2))
    if (cv_coef < 0.2) {
      cat(" (STABLE)\n")
    } else if (cv_coef < 0.5) {
      cat(" (MODERATE)\n")
    } else {
      cat(" (VARIABLE)\n")
    }
  } else {
    cat("  ", param, ": Mean ≈ 0, SD =", round(cv_sd, 3), 
        "(stable null/weak effect)\n")
  }
}


# ------------------------------------------------------------------
# 4.05 Threshold metrics from the full cross-validation (single run)
# ------------------------------------------------------------------
# Computes precision, recall, F1, sensitivity, specificity and accuracy
# across a grid of thresholds, using the out-of-fold median predictions
# from the brms fold models (section 4.02). This is the single-run
# reference; the threshold actually adopted is chosen in 4.05b.

thresholds <- seq(0.01, 0.99, by = 0.01)
truth      <- dicot_data_single$groupID
n_sp       <- length(truth)

# Fast threshold sweep. caret::confusionMatrix is far too slow to call
# 500 x 99 times in 4.05b, so all metrics are computed here from cumulative
# counts over the probability-sorted vector. Returns one value per threshold.
metrics_at <- function(prob, truth, thresholds) {
  ord <- order(prob, decreasing = TRUE)
  p   <- prob[ord]
  y   <- truth[ord]
  
  P <- sum(y == 1L)   # total positives (non-self-supporting)
  N <- sum(y == 0L)   # total negatives (self-supporting)
  
  tp_cum <- cumsum(y == 1L)
  fp_cum <- cumsum(y == 0L)
  
  # number of species predicted positive at each threshold
  k <- vapply(thresholds, function(t) sum(p > t), integer(1))
  
  tp <- ifelse(k == 0L, 0L, tp_cum[pmax(k, 1L)])
  fp <- ifelse(k == 0L, 0L, fp_cum[pmax(k, 1L)])
  tn <- N - fp
  fn <- P - tp
  
  # precision is undefined when nothing is predicted positive
  precision   <- ifelse(tp + fp == 0L, NA_real_, tp / (tp + fp))
  recall      <- tp / P
  specificity <- tn / N
  accuracy    <- (tp + tn) / (P + N)
  f1 <- ifelse(is.na(precision) | (precision + recall) == 0, NA_real_,
               2 * precision * recall / (precision + recall))
  
  data.frame(threshold = thresholds, f1 = f1,
             precision = precision, recall = recall,
             sensitivity = recall, specificity = specificity,
             accuracy = accuracy)
}

metrics_data <- metrics_at(cv_oof_prob, truth, thresholds)

threshold_singlerun <- thresholds[which.max(metrics_data$f1)]
i_sr <- which.max(metrics_data$f1)

cat("--- Single-run threshold (full fold models) ---\n")
cat("Threshold:  ", sprintf("%.2f", threshold_singlerun), "\n")
cat("F1:         ", sprintf("%.3f", metrics_data$f1[i_sr]), "\n")
cat("Precision:  ", sprintf("%.3f", metrics_data$precision[i_sr]), "\n")
cat("Recall:     ", sprintf("%.3f", metrics_data$recall[i_sr]), "\n")
cat("Specificity:", sprintf("%.3f", metrics_data$specificity[i_sr]), "\n")
cat("Accuracy:   ", sprintf("%.3f", metrics_data$accuracy[i_sr]), "\n")


# ------------------------------------------------------------------
# 4.05b Threshold stability across resampled fold assignments
# ------------------------------------------------------------------
# The F1 curve is nearly flat across a broad range of thresholds, so the
# argmax from any single fold assignment is sensitive to the random split.
# We repeat the five-fold cross-validation 500 times, each time with a new
# random species-level fold assignment, using a logistic-regression
# surrogate for the fold models, and take the median F1-optimal threshold.


n_repeats <- 500

surrogate_formula <- groupID ~ logSD + residual_logVD +
  residual_logVF + successive

# Storage: one row per repeat, one column per threshold
n_t      <- length(thresholds)
f1_mat   <- matrix(NA_real_, n_repeats, n_t)
prec_mat <- matrix(NA_real_, n_repeats, n_t)
rec_mat  <- matrix(NA_real_, n_repeats, n_t)

thresh_reps <- numeric(n_repeats)
auc_reps    <- numeric(n_repeats)

set.seed(149)
rep_seeds <- sample.int(1e6, n_repeats)

for (r in seq_len(n_repeats)) {
  
  set.seed(rep_seeds[r])
  # Same call as 4.02 so fold construction matches the brms pipeline
  folds <- createFolds(truth, k = 5, list = TRUE)
  
  oof <- numeric(n_sp)
  for (k in seq_along(folds)) {
    test_i  <- folds[[k]]
    train_i <- setdiff(seq_len(n_sp), test_i)
    
    fit_k <- suppressWarnings(
      glm(surrogate_formula,
          data   = dicot_data_single[train_i, ],
          family = binomial())
    )
    oof[test_i] <- predict(fit_k,
                           newdata = dicot_data_single[test_i, ],
                           type    = "response")
  }
  
  m <- metrics_at(oof, truth, thresholds)
  f1_mat[r, ]   <- m$f1
  prec_mat[r, ] <- m$precision
  rec_mat[r, ]  <- m$recall
  
  thresh_reps[r] <- thresholds[which.max(m$f1)]
  auc_reps[r]    <- as.numeric(auc(roc(truth, oof, quiet = TRUE)))
  
  if (r %% 50 == 0) cat("  repeat", r, "of", n_repeats, "\n")
}

# Values reported in Methods S6
threshold_median <- median(thresh_reps)
threshold_iqr    <- quantile(thresh_reps, c(0.25, 0.75))
surrogate_auc    <- mean(auc_reps)

cat("\n--- Threshold across", n_repeats, "resampled CV runs ---\n")
cat("Median:  ", sprintf("%.2f", threshold_median), "\n")
cat("IQR:     [", sprintf("%.2f", threshold_iqr[1]), ", ",
    sprintf("%.2f", threshold_iqr[2]), "]\n", sep = "")
cat("Range:   [", sprintf("%.2f", min(thresh_reps)), ", ",
    sprintf("%.2f", max(thresh_reps)), "]\n", sep = "")
cat("Single-run value (4.05):", sprintf("%.2f", threshold_singlerun), "\n")
cat("Mean surrogate CV AUC:  ", sprintf("%.3f", surrogate_auc), "\n")

# Adopt the stable value for all downstream classification
optimal_threshold <- threshold_median

# Compare metrics at the adopted vs single-run threshold. Nearest grid point
# is used because the median of the 500 argmaxes need not land on the grid.
cat("\nMetrics at adopted threshold vs single-run threshold:\n")
idx <- c(which.min(abs(metrics_data$threshold - optimal_threshold)),
         which.min(abs(metrics_data$threshold - threshold_singlerun)))
print(metrics_data[idx, ] %>% mutate(across(where(is.numeric), ~round(., 3))),
      row.names = FALSE)

# 95% bands across repeats, for the figure
band <- function(mat, name) {
  data.frame(
    threshold = thresholds,
    median    = apply(mat, 2, median,   na.rm = TRUE),
    lo        = apply(mat, 2, quantile, 0.025, na.rm = TRUE),
    hi        = apply(mat, 2, quantile, 0.975, na.rm = TRUE),
    metric    = name
  )
}

metrics_bands <- rbind(
  band(rec_mat,  "Recall"),
  band(prec_mat, "Precision"),
  band(f1_mat,   "F1 Score")
) %>%
  mutate(metric = factor(metric,
                         levels = c("Recall", "Precision", "F1 Score")))

saveRDS(list(thresholds = thresh_reps, aucs = auc_reps,
             median = threshold_median, iqr = threshold_iqr,
             mean_auc = surrogate_auc, bands = metrics_bands),
        file.path(results_dir, "threshold_repeats.rds"))


# ------------------------------------------------------------------
# 4.05c Surrogate validity check (reported in Methods S6)
# ------------------------------------------------------------------
# Does the surrogate rank species comparably to the full phylogenetic
# model? Uses seed 149 so the folds match those in 4.02 exactly.

set.seed(149)
folds_ref <- createFolds(truth, k = 5, list = TRUE)

oof_ref <- numeric(n_sp)
for (k in seq_along(folds_ref)) {
  test_i  <- folds_ref[[k]]
  train_i <- setdiff(seq_len(n_sp), test_i)
  oof_ref[test_i] <- predict(
    suppressWarnings(glm(surrogate_formula,
                         data   = dicot_data_single[train_i, ],
                         family = binomial())),
    newdata = dicot_data_single[test_i, ], type = "response")
}

cat("\n--- Surrogate vs full model (same folds) ---\n")
cat("Spearman rank correlation:", 
    sprintf("%.3f", cor(oof_ref, cv_oof_prob, method = "spearman")), "\n")
cat("Surrogate AUC: ", sprintf("%.3f", auc(roc(truth, oof_ref,     quiet = TRUE))), "\n")
cat("Full model AUC:", sprintf("%.3f", auc(roc(truth, cv_oof_prob, quiet = TRUE))), "\n")

# Fold composition. createFolds() stratifies on factors, but `truth` is
# numeric and 89% zeros, so its internal quantile binning collapses to a
# single group and the folds are random species-level splits. The
# proportion of non-self-supporters therefore varies across folds.
cat("Proportion non-self per fold:",
    sprintf("%.3f", sapply(folds_ref, function(f) mean(truth[f] == 1))), "\n")
cat("Counts non-self per fold:",
    sapply(folds_ref, function(f) sum(truth[f] == 1)), "\n")


# ----------------------------------------------
# 4.06 Threshold Optimization Plot (fig_threshold)
# ----------------------------------------------

metric_linetypes <- c(
  "Recall"    = "dotted",
  "Precision" = "dashed",
  "F1 Score"  = "solid"
)

p_threshold <- ggplot(metrics_bands,
                      aes(x = threshold, y = median, linetype = metric)) +
  
  # 95% bands across the 500 resampled CV runs (drawn first, under lines)
  geom_ribbon(aes(ymin = lo, ymax = hi, group = metric),
              fill = "grey70", alpha = 0.35, colour = NA) +
  
  geom_line(linewidth = np_linewidth * 2, color = "black") +
  
  # Adopted threshold
  geom_vline(xintercept = optimal_threshold,
             linetype   = "longdash",
             color      = "black",
             linewidth  = np_linewidth) +
  
  scale_linetype_manual(
    values = metric_linetypes,
    name   = "Metric"
  ) +
  
  guides(linetype = guide_legend(ncol = 1)) +
  
  scale_x_continuous(breaks = seq(0, 1, 0.1), limits = c(0, 1)) +
  scale_y_continuous(
    breaks = seq(0, 1, 0.1),
    limits = c(0, 1),
    labels = scales::percent
  ) +
  
  coord_cartesian(ylim = c(0.3, 1)) +
  
  labs(
    title    = NULL,
    subtitle = NULL,
    x        = "Classification threshold",
    y        = "Performance metric"
  ) +
  
  theme_np() +
  np_legend_inside(0.55, 0.03)

# Threshold value for the figure legend
cat("Fig. legend: dashed vertical line = adopted threshold,",
    sprintf("%.2f", optimal_threshold), "\n")

print(p_threshold)

save_np(p_threshold, "fig_threshold", np_single, 150)

# -----------------------------------------------------------------
# 4.07 Confusion Matrix at Optimal Threshold (Table S2)
# -----------------------------------------------------------------

# Classify predictions using optimal threshold (median predictions)
cv_pred_class <- ifelse(cv_oof_prob > optimal_threshold, 1, 0)

# Generate confusion matrix
cv_cm <- confusionMatrix(
  factor(cv_pred_class, levels = c(0, 1),
         labels = c("self", "non-self")),
  factor(dicot_data_single$groupID, levels = c(0, 1),
         labels = c("self", "non-self")),
  positive = "non-self"
)

print(cv_cm)

# No-information rate for context: accuracy from always predicting the
# majority class. Reported in the Table S2 caption.
cat("\nNo-information rate (always predict self-supporting):",
    sprintf("%.3f", max(table(truth)) / n_sp), "\n")


# ------------------------------------------------------------------
# 4.08 ROC and Precision-Recall Curves (fig_ROCPR)
# ------------------------------------------------------------------

# Get true labels as numeric (0/1)
truth_numeric <- dicot_data_single$groupID

# Calculate ROC curve and AUC using MEDIAN predictions (aggregate)
roc_cv <- roc(truth_numeric, cv_oof_prob, quiet = TRUE)
auc_cv <- auc(roc_cv)

cat("ROC AUC (median):", round(auc_cv, 4), "\n")

# Calculate Precision-Recall curve
pr_cv <- pr.curve(
  scores.class0 = cv_oof_prob[truth_numeric == 1],
  scores.class1 = cv_oof_prob[truth_numeric == 0],
  curve = TRUE
)

cat("PR AUC:", round(pr_cv$auc.integral, 4), "\n")

np_theme <- theme_np()

# ROC Curve
roc_data <- data.frame(
  fpr = 1 - roc_cv$specificities,
  tpr = roc_cv$sensitivities
)

p_roc <- ggplot(roc_data, aes(x = fpr, y = tpr)) +
  geom_line(color = "black", linewidth = np_linewidth * 2) +
  geom_abline(slope = 1, intercept = 0,
              linetype  = "dashed",
              color     = "black",
              linewidth = np_linewidth) +
  labs(
    x = "False-positive rate",
    y = "True-positive rate"
  ) +
  scale_x_continuous(limits = c(0, 1)) +
  scale_y_continuous(limits = c(0, 1)) +
  coord_equal() +
  np_theme


# Precision-Recall Curve
pr_data <- data.frame(
  recall    = pr_cv$curve[, 1],
  precision = pr_cv$curve[, 2]
)

p_pr <- ggplot(pr_data, aes(x = recall, y = precision)) +
  geom_line(color = "black", linewidth = np_linewidth * 2) +
  geom_abline(slope = -1, intercept = 1,
              linetype  = "dashed",
              color     = "black",
              linewidth = np_linewidth) +
  labs(
    x = "Recall",
    y = "Precision"
  ) +
  scale_x_continuous(limits = c(0, 1)) +
  scale_y_continuous(limits = c(0, 1)) +
  coord_equal() +
  np_theme

# Combine with patchwork
p_rocpr <- p_roc | p_pr

# Panel labels (a), (b); AUC values go in the legend
p_rocpr <- p_rocpr + np_tags
cat(sprintf("Fig. legend: ROC AUC = %.3f; PR AUC = %.3f\n", auc_cv, pr_cv$auc.integral))

print(p_rocpr)

save_np(p_rocpr, "fig_ROCPR", np_double, 178)

# ------------------------------------------------------------------
# 4.09 Model Performance by Stem Diameter (fig_performance_sd)
# ------------------------------------------------------------------

n_sd_bins <- 6

dicot_data_single <- dicot_data_single %>%
  mutate(
    pred_class = ifelse(cv_oof_prob > optimal_threshold, 1, 0),
    correct    = pred_class == groupID,
    sd_bin     = cut(log10(SD), breaks = n_sd_bins, labels = FALSE)
  )

# Bin midpoints (geometric mean) and observed SD range within each bin
bin_info <- dicot_data_single %>%
  group_by(sd_bin) %>%
  summarise(
    bin_midpoint_SD = 10^mean(log10(SD), na.rm = TRUE),
    SD_min          = min(SD, na.rm = TRUE),
    SD_max          = max(SD, na.rm = TRUE),
    .groups = "drop"
  )

# Full per-bin summary: sensitivity, specificity, accuracy, and counts
bin_summary <- dicot_data_single %>%
  group_by(sd_bin) %>%
  summarise(
    n_total     = n(),
    n_nonself   = sum(groupID == 1),
    n_self      = sum(groupID == 0),
    sensitivity = if (any(groupID == 1)) mean(correct[groupID == 1]) else NA_real_,
    specificity = if (any(groupID == 0)) mean(correct[groupID == 0]) else NA_real_,
    accuracy    = mean(correct),
    .groups = "drop"
  ) %>%
  left_join(bin_info, by = "sd_bin") %>%
  arrange(sd_bin)

cat("\n--- Classification performance by stem-diameter bin ---\n")
cat("(bins evenly spaced on log10 SD; NA = no species of that class in bin)\n\n")
print(
  bin_summary %>%
    transmute(
      bin       = sd_bin,
      `SD range (cm)` = sprintf("%.2f-%.2f", SD_min, SD_max),
      midpoint  = round(bin_midpoint_SD, 2),
      n_nonself, n_self, n_total,
      sensitivity = round(sensitivity, 3),
      specificity = round(specificity, 3),
      accuracy    = round(accuracy, 3)
    ),
  row.names = FALSE
)

# Which class-bins fall below the plotting threshold of >5 observations
cat("\nClass-bins omitted from fig_performance_sd (n <= 5):\n")
omitted <- bin_summary %>%
  transmute(sd_bin,
            nonself_omitted = n_nonself <= 5,
            self_omitted    = n_self    <= 5) %>%
  filter(nonself_omitted | self_omitted)
if (nrow(omitted) == 0) cat("  none\n") else print(omitted, row.names = FALSE)

cat("\nSpecies represented in fig_performance_sd:",
    sum(bin_summary$n_nonself[bin_summary$n_nonself > 5]), "non-self of",
    sum(bin_summary$n_nonself), "and",
    sum(bin_summary$n_self[bin_summary$n_self > 5]), "self of",
    sum(bin_summary$n_self), "\n\n")

# ---- Plotting frames, derived from bin_summary ----

overall_accuracy <- bin_summary %>%
  filter(n_total > 5) %>%
  dplyr::select(sd_bin, accuracy, n = n_total, bin_midpoint_SD)

class_metrics <- bin_summary %>%
  dplyr::select(sd_bin, bin_midpoint_SD,
                `non-self` = sensitivity, self = specificity,
                n_nonself, n_self) %>%
  pivot_longer(c(`non-self`, self), names_to = "habit", values_to = "accuracy") %>%
  mutate(n = ifelse(habit == "non-self", n_nonself, n_self)) %>%
  filter(!is.na(accuracy), n > 5) %>%
  dplyr::select(sd_bin, habit, accuracy, n, bin_midpoint_SD)

# ---- Plot ----
# For the figure legend: orange triangles = sensitivity (non-self-supporting),
# blue circles = specificity (self-supporting), grey squares = overall
# accuracy; numbers = species per bin. Do not transpose these.

habit_colors <- c("self"    = "#56B4E9",
                  "non-self" = "#D55E00")
habit_shapes <- np_shapes   # circle = self, triangle = non-self
habit_fills  <- np_colors

p_performance <- ggplot() +
  
  # Overall accuracy (grey, behind other lines)
  geom_line(data = overall_accuracy,
            aes(x = bin_midpoint_SD, y = accuracy),
            color     = "gray60",
            linetype  = "dotted",
            linewidth = np_linewidth * 2) +
  
  geom_point(data = overall_accuracy,
             aes(x = bin_midpoint_SD, y = accuracy),
             shape = np_overall_shape,   # square = all species
             fill  = "gray60",
             color = "black",
             size  = np_point * 0.8,
             stroke = np_linewidth * 2) +
  
  # Sensitivity and Specificity
  geom_line(data = class_metrics,
            aes(x = bin_midpoint_SD, y = accuracy,
                color = habit, group = habit),
            linewidth = np_linewidth * 2) +
  
  # Points
  geom_point(data = class_metrics,
             aes(x = bin_midpoint_SD, y = accuracy,
                 shape = habit, fill = habit),
             color  = "black",
             size   = np_point * 0.8,
             stroke = np_linewidth * 2) +
  
  # Sample size labels: Specificity (self), centred directly above points
  geom_text(data = subset(class_metrics, habit == "self"),
            aes(x = bin_midpoint_SD, y = accuracy, label = n),
            vjust = -1.2,
            hjust = 0.5,
            color = "black") +
  
  # Sample size labels: Sensitivity (non-self), above and to the right
  geom_text(data = subset(class_metrics, habit == "non-self"),
            aes(x = bin_midpoint_SD, y = accuracy, label = n),
            vjust = -0.4,
            hjust = -0.6,
            color = "black") +
  
  # Scales
  scale_x_log10() +
  scale_y_continuous(labels = scales::percent) +
  
  scale_color_manual(
    values = habit_colors,
    labels = c("self"    = "Specificity (self)",
               "non-self" = "Sensitivity (non-self)"),
    name   = NULL
  ) +
  
  scale_shape_manual(
    values = habit_shapes,
    labels = c("self"    = "Specificity (self)",
               "non-self" = "Sensitivity (non-self)"),
    name   = NULL
  ) +
  
  scale_fill_manual(
    values = habit_fills,
    labels = c("self"    = "Specificity (self)",
               "non-self" = "Sensitivity (non-self)"),
    name   = NULL
  ) +
  
  # Identical names and labels, so colour, shape and fill merge into one legend
  
  # Labels
  labs(
    title    = NULL,
    subtitle = NULL,
    x        = "Stem diameter (cm, log scale)",
    y        = "Classification performance"
  ) +
  
  coord_cartesian(ylim = c(0.5, 1.05)) +
  
  theme_np() +
  np_legend_inside(0.02, 0.02) +
  theme(legend.key.size = unit(0.8, "cm"))

print(p_performance)

save_np(p_performance, "fig_performance_sd", np_single, 150)


# ------------------------------------------------------------------
# 4.10 Calibration Curve (fig_calibration)
# ------------------------------------------------------------------

# Use out-of-fold predictions (median)
calibration_data <- data.frame(
  predicted_prob = cv_oof_prob,
  observed = dicot_data_single$groupID
)

# Set bin number
n_bins <- 6
calibration_data$bin <- cut(calibration_data$predicted_prob,
                            breaks = seq(0, 1, length.out = n_bins + 1),
                            include.lowest = TRUE)

# Calculate observed frequency in each bin
calibration_binned <- calibration_data %>%
  group_by(bin) %>%
  summarise(
    mean_predicted = mean(predicted_prob),
    observed_freq = mean(observed),
    n = n(),
    .groups = "drop"
  )

# Nudge direction for the sample-size labels. CHECK THE FIGURE after any
# change to the threshold or predictions — these row indices are manual.
calibration_binned <- calibration_binned %>%
  mutate(
    text_hjust = ifelse(row_number() %in% c(3, 5), 1.5, -0.5)
  )

cat("Binned calibration:\n")
print(calibration_binned %>% mutate(across(where(is.numeric), ~round(., 3))))
cat("\n")


# Brier Score (lower is better, 0 = perfect).
# NOTE: dominated by the large number of easy negatives, so it looks
# excellent regardless; interpret alongside the binned curve, not alone.
brier_score <- mean((calibration_data$predicted_prob - calibration_data$observed)^2)
cat("Brier Score:", sprintf("%.4f", brier_score), "\n")
cat("  (0 = perfect, 0.25 = random)\n")


# Calibration Plot
p_calibration <- ggplot(calibration_binned,
                        aes(x = mean_predicted, y = observed_freq)) +
  
  # Perfect calibration line
  geom_abline(slope = 1, intercept = 0,
              linetype  = "dashed",
              color     = "black",
              linewidth = np_linewidth) +
  
  # Band expected under perfect calibration (Wald interval on the
  # predicted probability, given each bin's sample size). This is NOT a
  # confidence interval on the observed frequency.
  geom_ribbon(aes(
    ymin = pmax(0, mean_predicted - 1.96 * sqrt(mean_predicted * (1 - mean_predicted) / n)),
    ymax = pmin(1, mean_predicted + 1.96 * sqrt(mean_predicted * (1 - mean_predicted) / n))
  ),
  alpha = 0.15, fill = "black") +
  
  # Observed calibration line
  geom_line(color = "black", linewidth = np_linewidth * 2) +
  
  # Points - open squares (bins pool all species), fixed size
  # (labels carry the sample size)
  geom_point(color = "black", fill = "white",
             shape = np_overall_shape, size = np_point,
             stroke = np_linewidth * 2) +
  
  # Sample size labels
  geom_text(aes(label = n, hjust = text_hjust),
            vjust = 0.6,
            color = "black") +
  
  # Scales
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  coord_equal() +
  
  # Labels - no title for publication
  labs(
    title    = NULL,
    subtitle = NULL,
    x        = "Predicted P(non-self)",
    y        = "Observed frequency (non-self)"
  ) +
  
  theme_np() +
  theme(legend.position = "none")

# Brier score for the figure legend
cat(sprintf("Fig. legend: Brier score = %.3f\n", brier_score))

print(p_calibration)

save_np(p_calibration, "fig_calibration", np_single, np_single)  # square: coord_equal()


# ------------------------------------------------------------------
# 4.11 Cross-validation of the phylogeny-informed pathway
# ------------------------------------------------------------------
# Section 4.02 predicts held-out species from fixed effects alone, which
# validates the trait-only pathway used for fossils that cannot be placed
# on the tree. Here we validate the phylogeny-informed pathway by keeping
# held-out species on the FULL tree and estimating their phylogenetic
# effect by conditional multivariate normal prediction from the training
# species — exactly the procedure applied to fossils in Methods S6, but on
# extant species whose habits are known.
#
# Reads the cached fold models from 4.02 rather than refitting.
#
# Three sets of out-of-fold predictions are produced:
#   trait   : u_test = 0                          (reproduces 4.02)
#   condmn  : u_test = E[u_test | u_train]        (conditional mean only)
#   condfull: u_test drawn from the full conditional MVN
# The condmn/condfull comparison quantifies how much the conditional-mean
# approximation narrows the predictive intervals.

if (!exists("A_full")) A_full <- vcv.phylo(phy_tree, corr = TRUE)

sp_all <- as.character(dicot_data_single$species)
stopifnot(all(sp_all %in% rownames(A_full)))

ridge <- 1e-8   # numerical stabiliser for near-singular submatrices
check_A <- TRUE # set FALSE after the first clean run to skip the fold-tree check

oof_trait    <- numeric(n_sp)
oof_condmn   <- numeric(n_sp)
oof_condfull <- numeric(n_sp)
ci_condmn    <- matrix(NA_real_, n_sp, 2)
ci_condfull  <- matrix(NA_real_, n_sp, 2)

set.seed(149)
folds_ref <- createFolds(truth, k = 5, list = TRUE)   # same folds as 4.02

for (k in seq_along(folds_ref)) {
  
  cat("Fold", k, "of", length(folds_ref), "\n")
  
  test_i  <- folds_ref[[k]]
  train_i <- setdiff(seq_len(n_sp), test_i)
  
  test_data <- dicot_data_single[test_i, ]
  sp_train  <- sp_all[train_i]
  sp_test   <- sp_all[test_i]
  
  # The conditional prediction below uses submatrices of A_full, so confirm
  # the pruned-tree correlations match the corresponding block of A_full.
  if (check_A) {
    fold_tree <- drop.tip(phy_tree, setdiff(phy_tree$tip.label, sp_train))
    A_fold    <- vcv.phylo(fold_tree, corr = TRUE)
    cat("  max |A_fold - A_full[train,train]| =",
        format(max(abs(A_fold[sp_train, sp_train] - A_full[sp_train, sp_train])),
               digits = 3), "\n")
    rm(fold_tree, A_fold)
  }
  
  fit_fold <- readRDS(file.path(results_dir, paste0("fit_fold_", k, ".rds")))
  dr <- as_draws_df(fit_fold)
  
  # --- Fixed-effect contribution for held-out species ---
  X <- cbind(1,
             test_data$logSD,
             test_data$residual_logVD,
             test_data$residual_logVF,
             test_data$successive)
  B <- as.matrix(dr[, c("b_Intercept", "b_logSD", "b_residual_logVD",
                        "b_residual_logVF", "b_successive")])
  eta_fixed <- B %*% t(X)                       # draws x n_test
  
  # --- Training-species random effects, in A_full row order ---
  rcols   <- paste0("r_species[", sp_train, ",Intercept]")
  stopifnot(all(rcols %in% names(dr)))
  U_train <- as.matrix(dr[, rcols])             # draws x n_train
  
  # --- Conditional prediction blocks from the full tree ---
  S_ss <- A_full[sp_train, sp_train] + diag(ridge, length(sp_train))
  S_ts <- A_full[sp_test,  sp_train, drop = FALSE]
  S_tt <- A_full[sp_test,  sp_test,  drop = FALSE]
  
  W       <- S_ts %*% solve(S_ss)               # n_test x n_train
  U_condm <- U_train %*% t(W)                   # draws x n_test
  
  # Conditional covariance (correlation scale; scaled per draw by sigma^2)
  R <- S_tt - W %*% t(S_ts)
  R <- (R + t(R)) / 2 + diag(ridge, length(sp_test))
  L <- tryCatch(t(chol(R)), error = function(e) {
    ev <- eigen(R, symmetric = TRUE)
    ev$vectors %*% diag(sqrt(pmax(ev$values, 0)))
  })
  
  sig <- dr$sd_species__Intercept                       # draws
  Z   <- matrix(rnorm(nrow(U_condm) * length(sp_test)),
                nrow(U_condm), length(sp_test))
  U_condf <- U_condm + sig * (Z %*% t(L))
  
  # --- Probabilities, summarised per species ---
  p_trait <- plogis(eta_fixed)
  p_condm <- plogis(eta_fixed + U_condm)
  p_condf <- plogis(eta_fixed + U_condf)
  
  oof_trait[test_i]    <- apply(p_trait, 2, median)
  oof_condmn[test_i]   <- apply(p_condm, 2, median)
  oof_condfull[test_i] <- apply(p_condf, 2, median)
  ci_condmn[test_i, ]   <- t(apply(p_condm, 2, quantile, c(0.025, 0.975)))
  ci_condfull[test_i, ] <- t(apply(p_condf, 2, quantile, c(0.025, 0.975)))
  
  rm(fit_fold, dr, B, U_train, U_condm, U_condf,
     p_trait, p_condm, p_condf); gc()
}

# Sanity check: oof_trait should reproduce cv_oof_prob exactly, since both
# are fixed-effects-only medians from the same cached fold models.
cat("\nAgreement with 4.02 trait-only predictions: r =",
    sprintf("%.4f", cor(oof_trait, cv_oof_prob)), "\n\n")


# ------------------------------------------------------------------
# 4.12 Compare the two prediction pathways
# ------------------------------------------------------------------

summarise_pathway <- function(prob, truth, t, label) {
  pred <- as.integer(prob > t)
  tp <- sum(pred == 1 & truth == 1); fp <- sum(pred == 1 & truth == 0)
  fn <- sum(pred == 0 & truth == 1); tn <- sum(pred == 0 & truth == 0)
  prec <- tp / (tp + fp); rec <- tp / (tp + fn)
  data.frame(
    pathway     = label,
    AUC         = as.numeric(auc(roc(truth, prob, quiet = TRUE))),
    AUC_PR      = pr.curve(scores.class0 = prob[truth == 1],
                           scores.class1 = prob[truth == 0])$auc.integral,
    accuracy    = (tp + tn) / length(truth),
    precision   = prec,
    sensitivity = rec,
    specificity = tn / (tn + fp),
    F1          = 2 * prec * rec / (prec + rec),
    brier       = mean((prob - truth)^2)
  )
}

pathway_comparison <- rbind(
  summarise_pathway(oof_trait,    truth, optimal_threshold, "Trait-only"),
  summarise_pathway(oof_condmn,   truth, optimal_threshold, "Phylo (cond. mean)"),
  summarise_pathway(oof_condfull, truth, optimal_threshold, "Phylo (full cond.)")
)

cat("--- Out-of-fold performance by prediction pathway ---\n")
print(pathway_comparison %>% mutate(across(where(is.numeric), ~round(., 3))),
      row.names = FALSE)

# How many species change classification, and in which direction?
cls_t <- as.integer(oof_trait    > optimal_threshold)
cls_p <- as.integer(oof_condfull > optimal_threshold)

cat("\nClassification changes (trait-only -> phylogeny-informed):\n")
cat("  changed:", sum(cls_t != cls_p), "of", n_sp, "species\n")
cat("  corrected  (wrong -> right):", sum(cls_t != truth & cls_p == truth), "\n")
cat("  worsened   (right -> wrong):", sum(cls_t == truth & cls_p != truth), "\n")
print(mcnemar.test(table(trait = cls_t == truth, phylo = cls_p == truth)))

cat("\nMean shift in probability:", sprintf("%.4f", mean(oof_condfull - oof_trait)),
    "| mean absolute shift:", sprintf("%.4f", mean(abs(oof_condfull - oof_trait))), "\n")

# Interval width: conditional mean vs full conditional. The ratio quantifies
# how much the conditional-mean approximation understates uncertainty.
w_mn <- ci_condmn[, 2]   - ci_condmn[, 1]
w_fl <- ci_condfull[, 2] - ci_condfull[, 1]
cat("\nMedian 95% interval width — conditional mean:", sprintf("%.3f", median(w_mn)),
    "| full conditional:", sprintf("%.3f", median(w_fl)),
    "| ratio:", sprintf("%.2f", median(w_fl / w_mn)), "\n")

saveRDS(list(trait = oof_trait, condmn = oof_condmn, condfull = oof_condfull,
             ci_condmn = ci_condmn, ci_condfull = ci_condfull,
             comparison = pathway_comparison),
        file.path(results_dir, "pathway_cv.rds"))


# ==============================================================
# SECTION 5: BOOTSTRAP ANALYSIS AND FINAL MODEL
# ==============================================================
# Each replicate selects one specimen per species and fits the Bayesian
# phylogenetic model. Point estimates are stored for convergence checking
# and for the specimen-selection comparison; the full posterior draws are
# saved to disk and concatenated in 5.05 to give a combined posterior that
# reflects BOTH parameter uncertainty (within replicates) and
# specimen-selection uncertainty (across replicates).
#
# NOTE: models are cached via brm(file = ...). If predictors, priors, or
# data change, DELETE results/fit_boot_*.rds and results/draws_boot_*.rds
# before re-running or brms will silently return the stale fits.

# -----------------------------------------------------------------
# 5.01 Prepare covariance matrix for full model
# -----------------------------------------------------------------

# Build correlation matrix from tree branch lengths to use as random effect structure
A_full <- vcv.phylo(phy_tree, corr = TRUE)

# Make sure species in data are in same order as covariance matrix
dicot_data_single <- dicot_data_single %>%
  mutate(species = factor(species, levels = rownames(A_full)))

# -----------------------------------------------------------------
# 5.02 Bootstrap Loop
# -----------------------------------------------------------------
# Sampler: 4 chains x 4,000 iterations with 2,000 warmup = 8,000 post-warmup
# draws per replicate, thinned by 4 -> 2,000 draws retained per replicate.
# Across the retained replicates this gives the combined posterior used for
# all reported estimates (Table 2) and all fossil predictions (Section 8).

# Number of bootstrap replicates
n_boot <- 100

# Store results
bootstrap_results <- list()
excluded_replicates <- c()

# Parameters to extract for combined uncertainty visualization
draw_params <- c("b_Intercept", "b_logSD", "b_residual_logVD",
                 "b_residual_logVF", "b_successive", "sd_species__Intercept")

# Bootstrap loop
for (i in 1:n_boot) {
  cat("Bootstrap", i, "of", n_boot, "...\n")
  
  # Seeded per replicate so each is independently reproducible
  set.seed(1000 + i)
  dicot_data_boot <- dicot_data %>%
    group_by(species) %>%
    slice_sample(n = 1) %>%
    ungroup() %>%
    mutate(species = factor(species, levels = rownames(A_full)))
  
  fit_boot <- brm(
    groupID ~ logSD + residual_logVD + residual_logVF + successive +
      (1 | gr(species, cov = A_full)),
    data        = dicot_data_boot,
    family      = bernoulli(),
    seed        = 1000 + i,
    data2       = list(A_full = A_full),
    chains      = 4,
    iter        = 4000,
    warmup      = 2000,
    cores       = 4,
    control     = list(adapt_delta = 0.95, max_treedepth = 12),
    prior       = c(
      prior(normal(0, 2), class = "b"),
      prior(student_t(3, 0, 2.5), class = "sd")
    ),
    save_pars   = save_pars(all = TRUE),
    file        = file.path(results_dir, paste0("fit_boot_", i))
  )
  
  # Convergence check across all parameters, including every species
  # random effect (conservative: the worst parameter governs retention)
  max_rhat <- max(brms::rhat(fit_boot), na.rm = TRUE)
  min_ess  <- min(brms::neff_ratio(fit_boot), na.rm = TRUE)
  
  if (max_rhat > 1.01 || min_ess < 0.1) {
    cat("  Replicate", i, "excluded — R-hat:", round(max_rhat, 4),
        "| ESS ratio:", round(min_ess, 3), "\n")
    excluded_replicates <- c(excluded_replicates, i)
    rm(fit_boot); gc()
    next
  }
  
  # Store point estimates (posterior means) for the specimen-selection
  # comparison in 5.03. NOT used for reported estimates — those come from
  # the combined draws in 5.05.
  bootstrap_results[[i]] <- list(
    fixef    = fixef(fit_boot)[, "Estimate"],
    phylo_sd = posterior_summary(fit_boot, variable = "sd_species__Intercept")[, "Estimate"]
  )
  
  # Extract and save posterior draws (fixed effects + species random effects)
  ranef_params <- grep("^r_species\\[", variables(fit_boot), value = TRUE)
  
  draws_i <- bind_cols(
    suppressWarnings(posterior::as_draws_matrix(fit_boot, variable = draw_params)) %>%
      posterior::thin_draws(thin = 4) %>% as.data.frame(),
    suppressWarnings(posterior::as_draws_matrix(fit_boot, variable = ranef_params)) %>%
      posterior::thin_draws(thin = 4) %>% as.data.frame()
  ) %>%
    mutate(bootstrap_rep = i)
  
  saveRDS(draws_i, file.path(results_dir, paste0("draws_boot_", i, ".rds")))
  
  cat("  Phylo SD:", sprintf("%.3f", bootstrap_results[[i]]$phylo_sd),
      "| Fixed params:", length(draw_params),
      "| Species ranefs:", length(ranef_params),
      "| Draws saved:", nrow(draws_i), "\n")
  
  rm(fit_boot, draws_i); gc()
}

saveRDS(bootstrap_results,  file.path(results_dir, "bootstrap_results.rds"))
saveRDS(excluded_replicates, file.path(results_dir, "excluded_replicates.rds"))

# -----------------------------------------------------------------
# 5.03 Fixed-Effect Estimates Across Replicates
# -----------------------------------------------------------------
# Summarises the replicate-level POINT ESTIMATES. This captures
# specimen-selection spread only, not within-replicate parameter
# uncertainty. Reported estimates come from the combined posterior (5.05);
# this object exists for the comparison in 5.06.

# filter out replicates with convergence issues
valid_results <- Filter(Negate(is.null), bootstrap_results)

# Extract fixed effect estimates into a matrix for summary
boot_coefs <- do.call(rbind, lapply(valid_results, function(x) x$fixef))
colnames(boot_coefs) <- names(valid_results[[1]]$fixef)

# Create summary table for fixed effects
boot_coef_summary <- data.frame(
  Parameter = colnames(boot_coefs),
  Mean      = colMeans(boot_coefs),
  SD        = apply(boot_coefs, 2, sd),
  Median    = apply(boot_coefs, 2, median),
  Q025      = apply(boot_coefs, 2, quantile, 0.025),
  Q975      = apply(boot_coefs, 2, quantile, 0.975),
  Min       = apply(boot_coefs, 2, min),
  Max       = apply(boot_coefs, 2, max)
)

cat("\n=== FIXED EFFECTS ACROSS REPLICATE POINT ESTIMATES ===\n")
cat("(specimen-selection spread only — NOT the reported estimates)\n")
print(boot_coef_summary, digits = 3, row.names = FALSE)

# Specimen-selection spread in the phylogenetic SD, for the same comparison
boot_phylo_sd <- sapply(valid_results, function(x) x$phylo_sd)

# Coefficient correlation matrix
boot_coef_cor_matrix <- cor(boot_coefs)
cat("\n=== CORRELATION BETWEEN PARAMETER ESTIMATES ===\n")
cat("(across bootstrap replicate posterior means)\n")
print(round(boot_coef_cor_matrix, 3))
cat("\n")


# -----------------------------------------------------------------
# 5.04 Bootstrap Visualization (exploratory; not saved)
# -----------------------------------------------------------------

# Coefficient distributions across bootstrap point estimates
boot_coefs_long <- as.data.frame(boot_coefs) %>%
  mutate(replicate = 1:n()) %>%
  pivot_longer(-replicate, names_to = "parameter", values_to = "estimate")

# plot with boxplots and a dashed line at zero
p_box <- ggplot(boot_coefs_long, aes(x = parameter, y = estimate)) +
  geom_boxplot(fill = "grey50", alpha = 0.6, width = 0.67) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  coord_flip() +
  labs(
    title = "Fixed effect estimates across retained bootstrap replicates",
    x     = "Parameter",
    y     = "Estimate (log-odds scale)"
  ) +
  theme_bw(base_size = 12)

print(p_box)

# Phylogenetic SD distribution across replicate point estimates
p_phylo_sd <- ggplot(data.frame(phylo_sd = boot_phylo_sd), aes(x = phylo_sd)) +
  geom_histogram(bins = 30, fill = "grey50", alpha = 0.7, color = "black") +
  geom_vline(xintercept = mean(boot_phylo_sd),   color = "red",  linewidth = 1, linetype = "dashed") +
  geom_vline(xintercept = median(boot_phylo_sd), color = "blue", linewidth = 1, linetype = "dashed") +
  labs(
    title    = "Phylogenetic SD across bootstrap replicates",
    subtitle = "Red = mean, Blue = median (replicate point estimates)",
    x        = "Phylogenetic SD",
    y        = "Count"
  ) +
  theme_minimal(base_size = 12)

print(p_phylo_sd)


# -----------------------------------------------------------------
# 5.05 Combining Posterior Draws
# -----------------------------------------------------------------
# Concatenate the 2,000-draw posteriors from all retained replicates.
# This combined distribution reflects both parameter uncertainty (within
# each replicate) and specimen-selection uncertainty (across replicates),
# yielding a posterior marginalised over specimen choice.

# Replicates excluded for convergence failure
excluded_replicates <- readRDS(file.path(results_dir, "excluded_replicates.rds"))
included_replicates <- setdiff(1:n_boot, excluded_replicates)

cat("Including", length(included_replicates), "of", n_boot,
    "replicates (", length(excluded_replicates), "excluded for convergence)\n")

all_draws_list <- vector("list", length(included_replicates))

# loop through included replicates and load the draws
for (idx in seq_along(included_replicates)) {
  i <- included_replicates[idx]
  # Keep only the fixed effect columns for the combined draws object;
  # species random effects are per-replicate and are read directly in
  # Section 8 for the conditional fossil predictions
  draws_full <- readRDS(file.path(results_dir, paste0("draws_boot_", i, ".rds")))
  all_draws_list[[idx]] <- draws_full %>%
    dplyr::select(all_of(draw_params), bootstrap_rep)
  if (idx %% 10 == 0) cat("  Loaded", idx, "of", length(included_replicates), "draw files...\n")
}

# Combined draws: n_included replicates x 2,000 draws
combined_draws <- bind_rows(all_draws_list)
rm(all_draws_list, draws_full); gc()

saveRDS(combined_draws, file.path(results_dir, "combined_posterior_draws.rds"))
cat("Combined draws saved:", nrow(combined_draws), "total\n")


# -----------------------------------------------------------------
# 5.05b Variance Partitioning and Phylogenetic Signal (ICC)
# -----------------------------------------------------------------
# In a pGLMM on the latent liability scale the total latent variance
# partitions into a phylogenetic component (sigma^2_phy) and a residual
# component fixed at pi^2/3 (Ives & Garland 2010). The ICC is the
# proportion of latent variance NOT accounted for by the anatomical
# predictors that is attributable to shared ancestry.
#
# Computed draw-wise across the COMBINED posterior so that the interval
# reflects both parameter and specimen-selection uncertainty. The
# replicate-level version below is much narrower because it captures
# specimen selection only; it is retained solely for comparison.

residual_var <- pi^2 / 3

icc_draws <- combined_draws$sd_species__Intercept^2 /
  (combined_draws$sd_species__Intercept^2 + residual_var)

cat("\n=== VARIANCE COMPONENTS ===\n")
cat("Residual variance (fixed at pi^2/3):", round(residual_var, 3), "\n")
cat("N draws:", length(icc_draws), "\n\n")

cat("Phylogenetic SD, combined posterior:\n")
print(round(quantile(combined_draws$sd_species__Intercept,
                     c(.025, .25, .5, .75, .975)), 3))

cat("\nICC, combined posterior — REPORT THESE (Methods S5, Results):\n")
print(round(quantile(icc_draws, c(.025, .25, .5, .75, .975)), 3))

cat("\nICC from replicate point estimates — NOT for reporting:\n")
print(round(quantile(boot_phylo_sd^2 / (boot_phylo_sd^2 + residual_var),
                     c(.025, .5, .975)), 3))
cat("(The ratio of these two interval widths quantifies how much of the\n")
cat(" uncertainty comes from specimen selection vs parameter estimation.)\n\n")

# Phylogenetic signal distribution, combined posterior
p_ICC <- ggplot(data.frame(ICC = icc_draws), aes(x = ICC)) +
  geom_histogram(bins = 50, fill = "grey50", alpha = 0.7, color = "black") +
  geom_vline(xintercept = median(icc_draws), color = "blue",
             linewidth = 1, linetype = "dashed") +
  labs(
    title    = "Phylogenetic ICC, combined posterior",
    subtitle = "Blue = median",
    x        = "ICC (latent variance attributable to phylogeny)",
    y        = "Count"
  ) +
  theme_minimal(base_size = 12)

print(p_ICC)


# -----------------------------------------------------------------
# 5.06 Caterpillar Plots: Uncertainty Comparison (fig_caterpillar)
# -----------------------------------------------------------------
# Panel a: a single replicate (parameter uncertainty only)
# Panel b: the combined posterior (parameter + specimen selection)

# better parameter labels
param_labels <- c(
  "b_Intercept"           = "Intercept",
  "b_logSD"               = "log(SD)",
  "b_residual_logVD"      = "VD[res]",
  "b_residual_logVF"      = "VF[res]",
  "b_successive"          = "'Successive cambia'",
  "sd_species__Intercept" = "'Phylo. Std. dev.'"
)

# Helper: summarise a draws object into median and credible intervals
compute_intervals <- function(draws_df, probs = c(0.025, 0.25, 0.75, 0.975)) {
  draws_df %>%
    dplyr::select(all_of(draw_params)) %>%
    pivot_longer(everything(), names_to = "parameter", values_to = "value") %>%
    group_by(parameter) %>%
    summarise(
      median = median(value),
      lo95   = quantile(value, probs[1]),
      lo50   = quantile(value, probs[2]),
      hi50   = quantile(value, probs[3]),
      hi95   = quantile(value, probs[4]),
      .groups = "drop"
    ) %>%
    mutate(
      label = param_labels[parameter],
      label = factor(label, levels = rev(param_labels))
    )
}

# Representative single replicate: the first RETAINED one
rep_example <- included_replicates[1]
draws_single       <- readRDS(file.path(results_dir,
                                        paste0("draws_boot_", rep_example, ".rds")))
intervals_single   <- compute_intervals(draws_single)
intervals_combined <- compute_intervals(combined_draws)

# Shared x-axis range
x_min    <- min(intervals_single$lo95, intervals_combined$lo95)
x_max    <- max(intervals_single$hi95, intervals_combined$hi95)
x_buffer <- (x_max - x_min) * 0.05
x_limits <- c(x_min - x_buffer, x_max + x_buffer)

# Greyscale palette
col_point <- "grey10"
col_thick <- "grey10"
col_thin  <- "grey30"
col_vline <- "grey50"

np_theme_caterpillar <- theme_np()

# Panel a: single replicate
p_single <- ggplot(intervals_single, aes(y = label, x = median)) +
  geom_segment(aes(x = lo95, xend = hi95, yend = label),
               linewidth = np_linewidth * 4,   color = col_thin) +
  geom_segment(aes(x = lo50, xend = hi50, yend = label),
               linewidth = np_linewidth * 12,   color = col_thick) +
  geom_point(shape = 16, size = np_point, color = col_point) +
  geom_vline(xintercept = 0, linetype = "dashed",
             color = col_vline, linewidth = np_linewidth) +
  scale_x_continuous(limits = x_limits) +
  scale_y_discrete(labels = function(x) parse(text = x)) +
  labs(title = NULL, subtitle = NULL, x = "", y = NULL) +
  np_theme_caterpillar

# Panel b: combined posterior
p_combined_unc <- ggplot(intervals_combined, aes(y = label, x = median)) +
  geom_segment(aes(x = lo95, xend = hi95, yend = label),
               linewidth = np_linewidth * 4,   color = col_thin) +
  geom_segment(aes(x = lo50, xend = hi50, yend = label),
               linewidth = np_linewidth * 12,   color = col_thick) +
  geom_point(shape = 16, size = np_point, color = col_point) +
  geom_vline(xintercept = 0, linetype = "dashed",
             color = col_vline, linewidth = np_linewidth) +
  scale_x_continuous(limits = x_limits) +
  scale_y_discrete(labels = function(x) parse(text = x)) +
  labs(title = NULL, subtitle = NULL,
       x = "Estimate (log-odds scale)", y = NULL) +
  np_theme_caterpillar

p_caterpillar <- p_single / p_combined_unc

p_caterpillar <- p_caterpillar + np_tags

print(p_caterpillar)

save_np(p_caterpillar, "fig_caterpillar", np_double, 250)

cat("\n=== TABLE 2: PARAMETER ESTIMATES FROM THE COMBINED POSTERIOR ===\n")
cat("(posterior medians with 50% and 95% equal-tailed intervals;",
    nrow(combined_draws), "draws)\n")
print(
  intervals_combined %>%
    dplyr::select(label, median, lo50, hi50, lo95, hi95) %>%
    mutate(across(where(is.numeric), ~round(., 2))),
  row.names = FALSE
)

# Width comparison behind the fig_caterpillar caption claim
width_cmp <- data.frame(
  parameter = intervals_combined$label,
  w_single   = intervals_single$hi95   - intervals_single$lo95,
  w_combined = intervals_combined$hi95 - intervals_combined$lo95
) %>%
  mutate(ratio = round(w_combined / w_single, 2))
cat("\n95% interval width, combined vs single replicate:\n")
print(width_cmp %>% mutate(across(where(is.numeric), ~round(., 3))), row.names = FALSE)


# -----------------------------------------------------------------
# 5.07 Diagnostics for a Representative Model
# -----------------------------------------------------------------
# All diagnostics below use ONE retained replicate. Described in the
# supplement as a representative replicate, not as "the model".

fit_example <- readRDS(file.path(results_dir,
                                 paste0("fit_boot_", rep_example, ".rds")))

cat("Model summary (representative replicate", rep_example, "):\n")
print(summary(fit_example))
cat("\n")

# Divergent transitions and other sampler diagnostics for the supplement
np_diag <- nuts_params(fit_example)
cat("Divergent transitions:",
    sum(subset(np_diag, Parameter == "divergent__")$Value), "\n")
cat("Max treedepth hits:",
    sum(subset(np_diag, Parameter == "treedepth__")$Value >= 12), "\n\n")

# Trace plots for fixed effects and phylo SD
p_trace_fixed <- mcmc_plot(
  fit_example,
  type     = "trace",
  variable = c("b_Intercept", "b_logSD", "b_residual_logVD",
               "b_residual_logVF", "b_successive")
) +
  labs(
    title = paste0("MCMC trace plots - fixed effects (replicate ", rep_example, ")"),
    x     = "Iteration",
    y     = "Parameter value"
  ) +
  theme_minimal()

print(p_trace_fixed)

p_trace_phylo <- mcmc_plot(
  fit_example,
  type       = "trace",
  regex_pars = "sd_species__Intercept"
) +
  labs(
    title = paste0("MCMC trace plot - phylogenetic SD (replicate ", rep_example, ")"),
    x     = "Iteration",
    y     = "Phylogenetic SD"
  ) +
  theme_minimal()

print(p_trace_phylo)


# -----------------------------------------------------------------
# 5.08 Posterior Predictive Checks
# -----------------------------------------------------------------

# posterior predictive draws: 100 simulated datasets from the posterior
pp_draws <- posterior_predict(fit_example, ndraws = 100)

# PPC 1: Overall distribution
p_ppc_dist <- pp_check(fit_example, type = "dens_overlay", ndraws = 100) +
  labs(
    title    = "", #Posterior predictive check: overall distribution
    subtitle = "Dark line = observed data | Light lines = simulated datasets from posterior",
    x        = "Response (0 = self, 1 = non-self)",
    y        = "Density"
  ) +
  theme_linedraw(base_size = 13) +
  theme(
    plot.title    = element_text(hjust = 0.5, size = 14),
    plot.subtitle = element_text(hjust = 0.5, size = 10, color = "gray40")
  )

print(p_ppc_dist)
cat("Distribution check displayed\n")

# PPC 2: Family-level proportions
# Does the model capture family-level clustering of growth habits?

family_props_obs <- dicot_data_single %>%
  group_by(family) %>%
  summarise(
    prop_nonself_obs = mean(groupID),
    n                = n(),
    .groups          = "drop"
  ) %>%
  filter(n >= 5)   # exclude families with fewer than 5 species

family_props_sim <- data.frame()

for (i in 1:100) {
  sim_data <- dicot_data_single %>%
    mutate(sim_groupID = pp_draws[i, ])
  
  family_prop_i <- sim_data %>%
    group_by(family) %>%
    summarise(
      prop_nonself_sim = mean(sim_groupID),
      n                = n(),
      .groups          = "drop"
    ) %>%
    filter(n >= 5) %>%
    mutate(draw = i)
  
  family_props_sim <- rbind(family_props_sim, family_prop_i)
}

family_comparison <- family_props_obs %>%
  left_join(family_props_sim, by = "family")

p_ppc_groups <- ggplot(family_comparison,
                       aes(x = prop_nonself_obs, y = prop_nonself_sim)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "red") +
  geom_point(alpha = 0.1, color = "#56B4E9") +
  coord_equal() +
  labs(
    title    = "", #Posterior predictive check: family-level proportions
    subtitle = "Points should scatter around diagonal (100 simulated datasets)",
    x        = "Observed proportion non-self",
    y        = "Simulated proportion non-self"
  ) +
  theme_linedraw(base_size = 13) +
  theme(
    plot.title    = element_text(hjust = 0.5, size = 14),
    plot.subtitle = element_text(hjust = 0.5, size = 10, color = "gray40")
  )

print(p_ppc_groups)
cat("Family-level proportion check displayed\n")


# -----------------------------------------------------------------
# 5.09 Phylogenetic Random Effects and Correlogram (fig_correlogram)
# -----------------------------------------------------------------
# Uses the representative replicate. Under Brownian motion, differences
# between species' random effects should increase with phylogenetic
# distance; a flat pattern would indicate no residual phylogenetic signal.

random_effects <- ranef(fit_example)$species[, , "Intercept"]

species_effects <- data.frame(
  species      = rownames(random_effects),
  phylo_effect = random_effects[, "Estimate"],
  lower_95     = random_effects[, "Q2.5"],
  upper_95     = random_effects[, "Q97.5"]
)

# Pairwise phylogenetic distances and effect differences, binned
n_dist_bins    <- 20
phylo_dist     <- cophenetic(phy_tree)
species_list   <- species_effects$species
effect_values  <- species_effects$phylo_effect
phylo_dist_sub <- phylo_dist[species_list, species_list]
upper_idx      <- which(upper.tri(phylo_dist_sub), arr.ind = TRUE)

pairwise_data <- data.frame(
  phylo_distance = phylo_dist_sub[upper.tri(phylo_dist_sub)],
  effect_diff    = abs(effect_values[upper_idx[, 1]] - effect_values[upper_idx[, 2]])
) %>%
  mutate(distance_bin = cut(phylo_distance, breaks = n_dist_bins))

correlogram_data <- pairwise_data %>%
  group_by(distance_bin) %>%
  summarise(
    mean_distance = mean(phylo_distance),
    mean_diff     = mean(effect_diff),
    se_diff       = sd(effect_diff) / sqrt(n()),
    n             = n(),
    .groups       = "drop"
  )

p_correlogram <- ggplot(correlogram_data, aes(x = mean_distance, y = mean_diff)) +
  # Grey closed circles: these are distance bins, not species, so they avoid
  # the habit colours and habit shapes
  geom_point(aes(size = n), shape = 16, alpha = 0.6, color = "gray30") +
  geom_smooth(method = "loess", se = TRUE, color = "black",
              fill = "gray70", alpha = 0.3, linewidth = np_linewidth * 2) +
  scale_size_continuous(
    name   = "No. pairwise comparisons",
    range  = c(2, 10),
    breaks = scales::pretty_breaks(n = 5),
    labels = scales::comma,
    guide = guide_legend(
      title.position = "top",
      title.hjust    = 0.5
    )
  ) +
  scale_x_continuous(breaks = scales::pretty_breaks(n = 6), labels = scales::comma) +
  scale_y_continuous(breaks = scales::pretty_breaks(n = 6)) +
  labs(
    x     = "Phylogenetic distance (Myr)",
    y     = "Mean absolute difference in phylogenetic effect"
  ) +
  theme_np() +
  theme(
    legend.position        = "inside",
    legend.position.inside = c(0.98, 0.02),
    legend.justification   = c(1, 0),
    legend.background      = element_rect(fill = alpha("white", 0.85), colour = NA),
    legend.direction       = "vertical"
  )

print(p_correlogram)
cat("Phylogenetic correlogram displayed (", n_dist_bins, "distance bins )\n")
cat("  Flat pattern       = no phylogenetic signal in residuals\n")
cat("  Increasing pattern = closely related species are more similar\n")

save_np(p_correlogram, "fig_correlogram", np_single, np_single)

# ===================================================================
# SECTION 6: LOAD AND PREPARE FOSSIL DATA
# ===================================================================

# -------------------------------------------------------------------
# 6.01 Load and Prepare Fossil Data
# -------------------------------------------------------------------

# Load fossil measurements
fossil_data_raw <- read.csv(
  fossil_path,
  fileEncoding = "latin1"
)

# Coerce BEFORE filtering: a non-numeric `successive` (e.g. a variant name
# rather than a 0/1 flag) would otherwise pass the !is.na() test and become
# NA later, propagating NA probabilities into the predictions.
fossil_data <- fossil_data_raw %>%
  mutate(across(c(SD, VD, VF, successive), as.numeric)) %>%
  filter(!is.na(SD), !is.na(VD), !is.na(VF), !is.na(successive)) %>%
  filter(SD > 0, VD > 0, VF > 0) %>%
  mutate(groupID = if ("groupID" %in% names(.)) as.numeric(groupID) else NA)

# Transformation identical to training + classify_dicot() tool
fossil_data <- bind_cols(
  fossil_data,
  transform_predictors(fossil_data$SD, fossil_data$VD, fossil_data$VF)
)

# Summary
n_excluded <- nrow(fossil_data_raw) - nrow(fossil_data)
cat("Fossil data prepared:\n")
cat("  Valid specimens:", nrow(fossil_data), "\n")
cat("  Excluded (missing/invalid data):", n_excluded, "\n")

# Name any excluded fossils explicitly — with a set this small, every
# exclusion needs to be accounted for in the manuscript.
lost <- setdiff(fossil_data_raw$species, fossil_data$species)
if (length(lost) > 0) {
  cat("! Fossils excluded:\n")
  print(lost)
}

# Domain of applicability: are fossil trait values inside the range the
# model was trained on? Reported in Methods S1.
cat("\n--- Fossil values vs training range ---\n")
for (v in c("SD", "VD", "VF")) {
  r   <- range(dicot_data[[v]], na.rm = TRUE)
  out <- fossil_data$species[fossil_data[[v]] < r[1] | fossil_data[[v]] > r[2]]
  cat(sprintf("%s: training %.2f-%.2f | fossil %.2f-%.2f | outside: %s\n",
              v, r[1], r[2],
              min(fossil_data[[v]]), max(fossil_data[[v]]),
              if (length(out)) paste(out, collapse = ", ") else "none"))
}
cat("\n")

# Display fossils with raw and transformed predictors
print(fossil_data %>%
        dplyr::select(species, SD, VD, VF, successive,
                      logSD, residual_logVD, residual_logVF))

# Fossil numbering used in fig_surface. This follows row order in the
# input CSV, so re-sorting the file would desynchronise the figure caption.
# Print the key so the caption can be regenerated if the data change.
fossil_key <- fossil_data %>%
  dplyr::select(species) %>%
  mutate(fossil_number = row_number()) %>%
  dplyr::select(fossil_number, species)

cat("\nFossil number key for the fig_surface caption:\n")
print(fossil_key, row.names = FALSE)


# ==============================================================================
# SECTION 7: PROBABILITY SURFACE VISUALIZATION
# ==============================================================================
# Predicted probability of non-self-supporting habit across the observed
# trait space for stem diameter and size-corrected vessel diameter, with
# vessel frequency and successive cambia held at their training-data means
# (0 on the standardized scale).

if (!exists("combined_draws")) {
  f <- file.path(results_dir, "combined_posterior_draws.rds")
  if (file.exists(f)) {
    combined_draws <- readRDS(f)
    cat("Loaded combined_posterior_draws.rds\n")
  } else {
    stop("combined_draws not found — run Section 5 first.")
  }
}

# ----------------------------------------------------------------------------
# 7.01 Create Prediction Grid
# ----------------------------------------------------------------------------

cat("Preparing prediction grid...\n")

# Ranges taken from the single-specimen dataset, which is what is plotted
logSD_range   <- range(dicot_data_single$logSD)
residVD_range <- range(dicot_data_single$residual_logVD)

logSD_seq   <- seq(logSD_range[1]   - 0.2, logSD_range[2]   + 0.2, length.out = 100)
# y-axis runs from -4.5 (room for the two lower legends) to just above the
# highest species, so no point is clipped; the surface fills the whole panel
surf_ylim   <- c(-4.5, max(4, residVD_range[2] + 0.2))
residVD_seq <- seq(surf_ylim[1], surf_ylim[2], length.out = 100)

grid_data <- expand.grid(
  logSD          = logSD_seq,
  residual_logVD = residVD_seq
)

# Hold the other two predictors at the training mean. Both are standardized,
# so 0 is the mean; successive cambia is absent at 0.
grid_data$residual_logVF <- 0
grid_data$successive     <- 0

# ----------------------------------------------------------------------------
# 7.02 Calculate Probabilities Across Surface
# ----------------------------------------------------------------------------
# Posterior MEDIANS, matching the point estimate used for classification in
# Sections 4 and 8, so that the plotted decision contour corresponds to the
# rule actually applied to fossils.

median_coefs <- list(
  intercept      = median(combined_draws$b_Intercept),
  logSD          = median(combined_draws$b_logSD),
  residual_logVD = median(combined_draws$b_residual_logVD),
  residual_logVF = median(combined_draws$b_residual_logVF),
  successive     = median(combined_draws$b_successive)
)

grid_data$eta <- median_coefs$intercept +
  median_coefs$logSD          * grid_data$logSD +
  median_coefs$residual_logVD * grid_data$residual_logVD +
  median_coefs$residual_logVF * grid_data$residual_logVF +
  median_coefs$successive     * grid_data$successive

grid_data$probability <- plogis(grid_data$eta)

# ----------------------------------------------------------------------------
# 7.03 Prepare Data for Plotting
# ----------------------------------------------------------------------------

# Single frame with habit mapped to colour; ordered so self-supporters draw
# first and the rarer non-self-supporters sit on top
plot_data_training <- dicot_data_single %>%
  dplyr::select(logSD, residual_logVD, habit) %>%
  arrange(habit)

plot_data_fossils <- fossil_data %>%
  dplyr::select(species, groupID, logSD, residual_logVD) %>%
  mutate(fossil_number = row_number())

habit_palette <- c("self" = "#56B4E9", "non-self" = "#D55E00")

# ----------------------------------------------------------------------------
# 7.04 Build Surface Plot
# ----------------------------------------------------------------------------
# One column at 2x. Legend text is smaller than the axes. Training species:
# boxed, lower left. Author interpretation: boxed, lower right. Colour key
# for the surface: drawn directly
# on the plot (upper right), so it stays unboxed and shows the surface's real
# transparency.

# Point sizes for this figure: smaller than the shared sizes because ~800
# training species and 23 fossils share one single-column panel
surf_point_train  <- 2
surf_point_fossil <- 3.5

# Colour key for the probability surface, in data units, in the upper-right
# corner. Positioned from the panel edges, so it follows the axis limits.
key_right <- logSD_range[2] + 0.2 - 0.12      # 0.12 units in from the right edge
key_top   <- surf_ylim[2] - 0.50              # leaves room for the title above
key_x     <- c(key_right - 1.2, key_right)    # left and right ends of the bar
key_y     <- c(key_top - 0.18, key_top)       # bottom and top of the bar
key_tile <- data.frame(p = seq(0, 1, length.out = 100)) %>%
  mutate(x = key_x[1] + p * diff(key_x))
key_ticks <- c(0, 0.5, 1)

p_surface <- ggplot() +
  
  # Probability surface
  geom_raster(
    data = grid_data,
    aes(x = logSD, y = residual_logVD, fill = probability),
    alpha       = 0.5,
    interpolate = TRUE
  ) +
  
  # Decision boundary at the adopted classification threshold
  geom_contour(
    data = grid_data,
    aes(x = logSD, y = residual_logVD, z = probability),
    breaks    = optimal_threshold,
    color     = "gray60",
    linewidth = np_linewidth * 3,
    linetype  = "dashed"
  ) +
  
  # Training species, coloured by growth habit
  geom_point(
    data = plot_data_training,
    aes(x = logSD, y = residual_logVD, color = habit),
    size  = surf_point_train,
    alpha = 0.6
  ) +
  
  # Fossils: circle = self-supporting, triangle = liana (authors' interpretation)
  geom_point(
    data = plot_data_fossils,
    aes(x = logSD, y = residual_logVD, shape = factor(groupID)),
    fill   = "black",
    color  = "black",
    size   = surf_point_fossil,
    stroke = np_linewidth * 2
  ) +
  
  # Fossil numbers, pushed clear of the whole symbol
  geom_text_repel(
    data  = plot_data_fossils,
    aes(x = logSD, y = residual_logVD, label = fossil_number),
    size               = np_label,
    family             = np_font,
    point.size         = surf_point_fossil,
    box.padding        = 0.3,
    segment.color      = "gray40",
    segment.size       = np_linewidth,
    min.segment.length = 0.3,
    max.overlaps       = Inf,
    seed               = 42
  ) +
  
  scale_fill_gradient(
    low    = "white",
    high   = "#FFF176",
    name   = "P(non-self)",
    limits = c(0, 1),
    breaks = c(0, 0.5, 1),
    guide  = "none"          # drawn by hand below
  ) +
  
  # Colour key: same fill scale and transparency as the surface
  geom_tile(
    data = key_tile,
    aes(x = x, y = mean(key_y), fill = p),
    width = diff(key_x) / 99, height = diff(key_y), alpha = 0.5
  ) +
  annotate("rect", xmin = key_x[1], xmax = key_x[2],
           ymin = key_y[1], ymax = key_y[2],
           fill = NA, colour = "black", linewidth = np_linewidth) +
  annotate("segment",
           x = key_x[1] + key_ticks * diff(key_x), xend = key_x[1] + key_ticks * diff(key_x),
           y = key_y[1], yend = key_y[1] + diff(key_y) * 0.3,
           colour = "black", linewidth = np_linewidth) +
  annotate("text", x = key_x[1] + key_ticks * diff(key_x), y = key_y[1] - 0.06,
           label = c("0", "0.5", "1"), vjust = 1, size = (np_txt - 4) / .pt) +
  annotate("text", x = key_x[1], y = key_y[2] + 0.06,
           label = "P(non-self)", hjust = 0, vjust = 0, size = (np_txt - 2) / .pt) +
  
  scale_color_manual(
    values = habit_palette,
    labels = c("self" = "self", "non-self" = "non-self"),
    name   = "Training species",
    # No override.aes: the keys inherit the layer's size and alpha
    guide  = guide_legend(
      position = "inside", title.position = "top", nrow = 1,
      theme = theme(                                   # lower left
        legend.position.inside      = c(0.02, 0.02),
        legend.justification.inside = c(0, 0)
      )
    )
  ) +
  scale_shape_manual(
    values = c("0" = np_shapes[["self"]], "1" = np_shapes[["non-self"]]),
    labels = c("0" = "self", "1" = "non-self"),
    name   = "Author interpretation",
    guide  = guide_legend(
      position = "inside", title.position = "top", nrow = 1,
      theme = theme(                                   # lower right
        legend.position.inside      = c(0.98, 0.02),
        legend.justification.inside = c(1, 0)
      )
    )
  ) +
  
  scale_x_continuous(expand = c(0, 0)) +
  scale_y_continuous(expand = c(0, 0), breaks = seq(-4, 4, 2)) +
  coord_cartesian(ylim = surf_ylim, expand = FALSE) +
  
  labs(
    x = "Stem diameter (ln, z-score)",
    y = "Residual vessel diameter (z-score)"
  ) +
  
  theme_np() +
  theme(
    aspect.ratio    = 1,          # square panel, whatever the data ranges
    # Boxes for the two point legends (each positioned in its own guide)
    legend.background           = element_blank(),
    legend.key                  = element_blank(),
    legend.box.background       = element_rect(fill = "white", colour = "black",
                                               linewidth = np_axis_lw),
    legend.margin               = margin(2, 4, 2, 4),   # tighter boxes
    legend.box.margin           = margin(0, 0, 0, 0),
    legend.key.size             = unit(4, "mm"),
    legend.key.spacing.x        = unit(1.5, "mm"),
    # Smaller legend text than the axes: 8 pt titles, 7 pt labels when printed
    legend.title                = element_text(size = np_txt - 2),
    legend.text                 = element_text(size = np_txt - 4)
  )

print(p_surface)

# One column at 2x; square, as nothing sits outside the panel
save_np(p_surface, "fig_surface", np_single, np_single)



# ==============================================================================
# SECTION 8: PREDICT FOSSIL GROWTH HABITS
# ==============================================================================
# Applies the fitted model to fossil specimens using the retained bootstrap
# replicates, so predictions carry both parameter uncertainty (within
# replicates) and specimen-selection uncertainty (across replicates).
#
# Point estimates are posterior MEDIANS throughout, matching Sections 4 and 7.
#
# Two pathways:
#   Trait-only      — fixed effects alone; used for fossils that cannot be
#                     placed on the tree. Validated in Section 4.02.
#   Phylogeny-informed — adds the fossil's phylogenetic effect, drawn from the
#                     FULL conditional distribution given its relatives, not
#                     just the conditional mean. Validated in Section 4.11.
#
# CRITICAL: fossil predictors must use the same transformations and scaling
# constants as the training data (applied in Section 6 via transform_predictors).
# ==============================================================================

# Replicates excluded for convergence failure
excluded_replicates <- readRDS(file.path(results_dir, "excluded_replicates.rds"))
included_replicates <- setdiff(1:n_boot, excluded_replicates)

cat("Bootstrap replicates included:", length(included_replicates), "\n")
cat("Bootstrap replicates excluded:",
    if (length(excluded_replicates)) paste(excluded_replicates, collapse = ", ") else "none",
    "\n")

# ------------------------------------------------------------------------------
# 8.01 Trait-Based Predictions (Fixed Effects Only)
# ------------------------------------------------------------------------------
# Computed manually from the combined posterior draws rather than with
# posterior_epred(), which would require a single model object and so could
# not carry specimen-selection uncertainty.

# Load combined draws if not already in memory
if (!exists("combined_draws")) {
  f <- file.path(results_dir, "combined_posterior_draws.rds")
  if (file.exists(f)) {
    combined_draws <- readRDS(f)
    cat("Loaded combined_posterior_draws.rds\n")
  } else {
    stop("combined_draws not found — run Section 5 first.")
  }
}

n_draws   <- nrow(combined_draws)
n_fossils <- nrow(fossil_data)

cat("\n=== TRAIT-BASED FOSSIL PREDICTIONS ===\n")
cat("  Fixed effects only (phylogenetic random effect set to zero)\n")
cat("  Combined posterior draws across", length(included_replicates), "replicates\n")
cat("  Total draws:", n_draws, "\n")
cat("Generating trait-based predictions for", n_fossils, "fossils...\n")

# Linear predictor for each fossil x each draw -> n_draws x n_fossils
fossil_prob_matrix <- matrix(NA_real_, nrow = n_draws, ncol = n_fossils)

for (j in 1:n_fossils) {
  eta <- combined_draws$b_Intercept +
    combined_draws$b_logSD          * fossil_data$logSD[j] +
    combined_draws$b_residual_logVD * fossil_data$residual_logVD[j] +
    combined_draws$b_residual_logVF * fossil_data$residual_logVF[j] +
    combined_draws$b_successive     * fossil_data$successive[j]
  
  fossil_prob_matrix[, j] <- plogis(eta)
}

cat("Trait-based predictions complete\n")

# Summarise. Median is the point estimate: it is guaranteed to fall inside
# the credible interval and is robust for the skewed posteriors that arise
# near 0 and 1.
fossil_predictions <- fossil_data %>%
  mutate(
    median_prob = apply(fossil_prob_matrix, 2, median),
    lower_95    = apply(fossil_prob_matrix, 2, quantile, probs = 0.025),
    upper_95    = apply(fossil_prob_matrix, 2, quantile, probs = 0.975),
    lower_50    = apply(fossil_prob_matrix, 2, quantile, probs = 0.25),
    upper_50    = apply(fossil_prob_matrix, 2, quantile, probs = 0.75),
    sd_prob     = apply(fossil_prob_matrix, 2, sd),
    predicted_class     = ifelse(median_prob > optimal_threshold, "non-self", "self"),
    prediction_strength = abs(median_prob - optimal_threshold)
  )

cat("\n=== TRAIT-BASED PREDICTION SUMMARY ===\n")
cat("Total fossils:", nrow(fossil_predictions), "\n")
cat("Predicted non-self:",
    sum(fossil_predictions$predicted_class == "non-self"),
    sprintf("(%.1f%%)", 100 * mean(fossil_predictions$predicted_class == "non-self")), "\n")
cat("Predicted self:",
    sum(fossil_predictions$predicted_class == "self"),
    sprintf("(%.1f%%)", 100 * mean(fossil_predictions$predicted_class == "self")), "\n")

cat("Prediction uncertainty (parameter + specimen-selection):\n")
cat("  Median probability range: [",
    sprintf("%.3f", min(fossil_predictions$median_prob)), ", ",
    sprintf("%.3f", max(fossil_predictions$median_prob)), "]\n", sep = "")
cat("  Mean 95% interval width:",
    sprintf("%.3f", mean(fossil_predictions$upper_95 - fossil_predictions$lower_95)), "\n")

high_confidence <- fossil_predictions %>%
  filter(median_prob > 0.75 | median_prob < 0.25)
uncertain <- fossil_predictions %>%
  filter(median_prob > 0.4 & median_prob < 0.6)

cat("High confidence (P > 0.75 or P < 0.25):", nrow(high_confidence),
    sprintf("(%.1f%%)", 100 * nrow(high_confidence) / nrow(fossil_predictions)), "\n")
cat("Uncertain (0.4 < P < 0.6):", nrow(uncertain),
    sprintf("(%.1f%%)", 100 * nrow(uncertain) / nrow(fossil_predictions)), "\n")

cat("\nPredictions ranked by P(non-self):\n")
print(fossil_predictions %>%
        dplyr::select(species, median_prob, lower_95, upper_95, predicted_class) %>%
        arrange(desc(median_prob)) %>%
        as.data.frame(), row.names = FALSE)
cat("\n")


# ------------------------------------------------------------------------------
# 8.02 Phylogenetic Placement Analysis
# ------------------------------------------------------------------------------

cat("=== PHYLOGENETIC PLACEMENT ANALYSIS ===\n")

tree_taxonomy <- dicot_data %>%
  filter(species %in% phy_tree$tip.label) %>%
  dplyr::select(species, genus, family, order) %>%
  distinct()

tree_genera   <- unique(tree_taxonomy$genus)
tree_families <- unique(tree_taxonomy$family)
tree_orders   <- unique(tree_taxonomy$order)

cat("Training tree taxonomic coverage:\n")
cat("  ", length(tree_genera),   "genera\n")
cat("  ", length(tree_families), "families\n")
cat("  ", length(tree_orders),   "orders\n")

# Placement is attempted at the finest available level: genus, then family,
# then order. Fossils matching none are predicted from traits alone.
fossil_placements <- fossil_data %>%
  mutate(
    genus_in_tree  = !is.na(genus)  & genus  %in% tree_genera,
    family_in_tree = !is.na(family) & family %in% tree_families,
    order_in_tree  = !is.na(order)  & order  %in% tree_orders,
    placement_level = case_when(
      genus_in_tree  ~ "genus",
      family_in_tree ~ "family",
      order_in_tree  ~ "order",
      TRUE           ~ "none"
    ),
    placement_name = case_when(
      placement_level == "genus"  ~ genus,
      placement_level == "family" ~ family,
      placement_level == "order"  ~ order,
      TRUE                        ~ NA_character_
    )
  )

cat("\nFossil placement summary:\n")
print(table(fossil_placements$placement_level))

fossils_with_phylo <- fossil_placements %>%
  filter(placement_level != "none", !is.na(Age))

cat("\nFossils eligible for phylogeny-informed predictions:",
    nrow(fossils_with_phylo), "out of", nrow(fossil_data), "\n")

# Name the ineligible ones — the trait-only count is reported in Methods S6
ineligible <- fossil_placements$species[
  fossil_placements$placement_level == "none" | is.na(fossil_placements$Age)]
if (length(ineligible) > 0) {
  cat("Trait-only fossils (no placement or no age):\n")
  print(ineligible)
}
cat("\n")

if (nrow(fossils_with_phylo) == 0) {
  cat("! WARNING: No fossils have both phylogenetic placement and age data\n")
  cat("  Skipping phylogeny-informed predictions\n")
}


# -----------------------------------------------------------------
# 8.03 Age-Informed Phylogenetic Predictions Across Bootstrap Replicates
# -----------------------------------------------------------------
# For each retained replicate:
#   1. Load the draw file (fixed effects + species random effects)
#   2. For each eligible fossil, draw the fossil's phylogenetic effect from
#      the FULL conditional distribution given its relatives' effects
#   3. Add to the linear predictor and convert to a probability
# Draws are concatenated across replicates and summarised afterwards.
#
# The conditional distribution is
#   u_f | u_s ~ N( Sigma_fs Sigma_ss^-1 u_s ,
#                  sigma^2 (Sigma_ff - Sigma_fs Sigma_ss^-1 Sigma_sf) )
# Using only the mean would treat the fossil's own deviation as known and
# understate the interval; the variance term is included here.

if (nrow(fossils_with_phylo) > 0) {
  
  cat("=== AGE-INFORMED PHYLOGENETIC PREDICTIONS ===\n")
  cat("  Looping over", length(included_replicates), "retained replicates\n")
  cat("  Conditional MVN prediction, full conditional distribution\n")
  
  # Tree quantities that don't change across replicates
  original_tree_depth <- max(node.depth.edgelength(phy_tree))
  
  # Storage: one accumulating vector of draws per fossil
  phylo_prob_lists <- vector("list", n_fossils)
  for (j in 1:n_fossils) phylo_prob_lists[[j]] <- numeric(0)
  
  fossil_predictions <- fossil_predictions %>%
    mutate(
      median_prob_phylo  = NA_real_,
      lower_95_phylo     = NA_real_,
      upper_95_phylo     = NA_real_,
      lower_50_phylo     = NA_real_,
      upper_50_phylo     = NA_real_,
      placement_strategy = NA_character_,
      crown_age_mya      = NA_real_,
      n_related_species  = NA_integer_,
      phylo_effect_shift = NA_real_,
      phylo_effect_sd    = NA_real_
    )
  
  # --- Pre-compute fossil tree placements (identical across replicates) ---
  cat("\nPre-computing fossil tree placements...\n")
  
  fossil_tree_info <- vector("list", n_fossils)
  n_placement_fail <- 0
  
  for (i in 1:n_fossils) {
    
    if (fossil_placements$placement_level[i] == "none" || is.na(fossil_data$Age[i])) next
    
    fossil_name     <- fossil_data$species[i]
    fossil_age      <- fossil_data$Age[i]
    placement_level <- fossil_placements$placement_level[i]
    placement_name  <- fossil_placements$placement_name[i]
    
    taxon_species <- tree_taxonomy %>%
      filter(.data[[placement_level]] == placement_name) %>%
      pull(species) %>%
      unique()
    
    if (length(taxon_species) == 0) next
    
    # Crown age of the placement clade
    if (length(taxon_species) == 1) {
      crown_age <- 0
    } else {
      clade_mrca <- getMRCA(phy_tree, taxon_species)
      crown_age  <- original_tree_depth - node.depth.edgelength(phy_tree)[clade_mrca]
    }
    
    fossil_predictions$crown_age_mya[i] <- crown_age
    
    # A fossil older than 1.5x the crown age is treated as a stem-group
    # member, and its reference species are drawn from the parent clade
    # rather than the placement clade alone.
    if (fossil_age > crown_age * 1.5) {
      fossil_predictions$placement_strategy[i] <- "stem"
      
      if (length(taxon_species) > 1) {
        clade_node  <- getMRCA(phy_tree, taxon_species)
        parent_node <- phy_tree$edge[phy_tree$edge[, 2] == clade_node, 1]
        
        if (length(parent_node) > 0) {
          broader_clade   <- phangorn::Descendants(phy_tree, parent_node, type = "tips")[[1]]
          broader_species <- phy_tree$tip.label[broader_clade]
          broader_species <- broader_species[broader_species %in% tree_taxonomy$species]
          species_for_phylo <- if (length(broader_species) > length(taxon_species)) {
            broader_species
          } else {
            taxon_species
          }
        } else {
          species_for_phylo <- taxon_species
        }
      } else {
        species_for_phylo <- taxon_species
      }
    } else {
      fossil_predictions$placement_strategy[i] <- "crown"
      species_for_phylo <- taxon_species
    }
    
    fossil_predictions$n_related_species[i] <- length(species_for_phylo)
    
    # Build the tree with the fossil attached, and its covariance matrix
    placed <- tryCatch({
      
      if (length(species_for_phylo) == 1) {
        tip_idx       <- which(phy_tree$tip.label == species_for_phylo)
        edge_idx      <- which(phy_tree$edge[, 2] == tip_idx)
        branch_length <- phy_tree$edge.length[edge_idx]
        
        if (fossil_age > branch_length) {
          parent_node  <- phy_tree$edge[edge_idx, 1]
          parent_depth <- node.depth.edgelength(phy_tree)[parent_node]
          parent_age   <- original_tree_depth - parent_depth
          edge_to_fossil <- if (fossil_age > parent_age) 0.01 else parent_age - fossil_age
          fossil_tree <- bind.tip(phy_tree, fossil_name,
                                  where = parent_node, position = 0,
                                  edge.length = edge_to_fossil)
        } else {
          fossil_tree <- bind.tip(phy_tree, fossil_name,
                                  where = tip_idx, position = fossil_age,
                                  edge.length = 0.01)
        }
      } else {
        mrca_node  <- getMRCA(phy_tree, species_for_phylo)
        mrca_depth <- node.depth.edgelength(phy_tree)[mrca_node]
        mrca_age   <- original_tree_depth - mrca_depth
        
        if (fossil_age > mrca_age) {
          stem_position <- fossil_age - mrca_age
          branch_length_to_mrca <- phy_tree$edge.length[which(phy_tree$edge[, 2] == mrca_node)]
          # If the fossil predates the available branch, attach near the parent node
          if (stem_position > branch_length_to_mrca) stem_position <- branch_length_to_mrca * 0.9
          fossil_tree <- bind.tip(phy_tree, fossil_name,
                                  where = mrca_node, position = stem_position,
                                  edge.length = 0.01)
        } else {
          edge_to_fossil <- mrca_age - fossil_age
          fossil_tree <- bind.tip(phy_tree, fossil_name,
                                  where = mrca_node, position = 0,
                                  edge.length = edge_to_fossil)
        }
      }
      
      A_with_fossil <- vcv.phylo(fossil_tree, corr = TRUE)
      fossil_idx    <- which(rownames(A_with_fossil) == fossil_name)
      species_idx   <- match(species_for_phylo, rownames(A_with_fossil))
      
      list(
        fossil_name       = fossil_name,
        species_for_phylo = species_for_phylo,
        A_with_fossil     = A_with_fossil,
        fossil_idx        = fossil_idx,
        species_idx       = species_idx
      )
      
    }, error = function(e) {
      cat("! Tree placement error for fossil", i,
          "(", fossil_data$species[i], "):", conditionMessage(e), "\n")
      NULL
    })
    
    if (is.null(placed)) {
      n_placement_fail <- n_placement_fail + 1
    } else {
      fossil_tree_info[[i]] <- placed
    }
  }
  
  n_placed <- sum(!sapply(fossil_tree_info, is.null))
  cat("Tree placements complete:", n_placed, "succeeded,",
      n_placement_fail, "failed\n")
  cat("Running bootstrap loop across", length(included_replicates), "replicates...\n")
  
  # --- Outer loop: replicates. Inner loop: fossils. ---
  set.seed(2026)   # governs the conditional-variance draws below
  
  for (rep_idx in seq_along(included_replicates)) {
    
    b <- included_replicates[rep_idx]
    
    if (rep_idx %% 10 == 0 || rep_idx == 1) {
      cat("  Replicate", b, "(", rep_idx, "of", length(included_replicates), ")...\n")
    }
    
    draws_b   <- readRDS(file.path(results_dir, paste0("draws_boot_", b, ".rds")))
    n_draws_b <- nrow(draws_b)
    
    for (i in 1:n_fossils) {
      
      if (is.null(fossil_tree_info[[i]])) next
      
      info              <- fossil_tree_info[[i]]
      A_with_fossil     <- info$A_with_fossil
      fossil_idx        <- info$fossil_idx
      species_idx       <- info$species_idx
      species_for_phylo <- info$species_for_phylo
      
      # Species random effects for this replicate's draws
      ranef_cols        <- paste0("r_species[", species_for_phylo, ",Intercept]")
      keep              <- ranef_cols %in% names(draws_b)
      valid_cols        <- ranef_cols[keep]
      valid_species_idx <- species_idx[keep]
      
      if (length(valid_cols) == 0) next
      
      phylo_effects_matrix <- as.matrix(draws_b[, valid_cols, drop = FALSE])
      
      # Covariance submatrices, correlation scale
      Sigma_ff <- A_with_fossil[fossil_idx, fossil_idx]
      Sigma_fs <- A_with_fossil[fossil_idx, valid_species_idx, drop = FALSE]
      Sigma_ss <- A_with_fossil[valid_species_idx, valid_species_idx, drop = FALSE]
      
      phylo_sd <- draws_b$sd_species__Intercept
      
      # Weights do not depend on the draw: sigma^2 cancels in the conditional
      # mean and is applied only to the conditional variance.
      w             <- solve(Sigma_ss, as.vector(Sigma_fs))
      cond_var_unit <- max(Sigma_ff - sum(w * as.vector(Sigma_fs)), 0)
      
      cond_means <- as.vector(phylo_effects_matrix %*% w)
      fossil_phylo_effects <- cond_means +
        rnorm(n_draws_b, 0, phylo_sd * sqrt(cond_var_unit))
      
      eta_phylo <- draws_b$b_Intercept +
        draws_b$b_logSD          * fossil_data$logSD[i] +
        draws_b$b_residual_logVD * fossil_data$residual_logVD[i] +
        draws_b$b_residual_logVF * fossil_data$residual_logVF[i] +
        draws_b$b_successive     * fossil_data$successive[i] +
        fossil_phylo_effects
      
      phylo_prob_lists[[i]] <- c(phylo_prob_lists[[i]], plogis(eta_phylo))
    }
    
    rm(draws_b); gc()
  }
  
  cat("\nBootstrap phylogenetic predictions complete\n")
  
  # --- Summarise ---
  for (i in 1:n_fossils) {
    if (length(phylo_prob_lists[[i]]) == 0) next
    probs_i <- phylo_prob_lists[[i]]
    fossil_predictions$median_prob_phylo[i]  <- median(probs_i)
    fossil_predictions$lower_95_phylo[i]     <- quantile(probs_i, 0.025)
    fossil_predictions$upper_95_phylo[i]     <- quantile(probs_i, 0.975)
    fossil_predictions$lower_50_phylo[i]     <- quantile(probs_i, 0.25)
    fossil_predictions$upper_50_phylo[i]     <- quantile(probs_i, 0.75)
    fossil_predictions$phylo_effect_shift[i] <-
      median(probs_i) - fossil_predictions$median_prob[i]
    fossil_predictions$phylo_effect_sd[i]    <- sd(probs_i)
  }
  
  # --- Draw-count check: the two pathways assemble draws by different
  # --- routes and should agree on the total.
  j_chk <- which(!is.na(fossil_predictions$median_prob_phylo))[1]
  cat("\nDraws — combined_draws:", nrow(combined_draws),
      "| phylo path:", length(phylo_prob_lists[[j_chk]]), "\n")
  
  # --- Summary ---
  n_phylo <- sum(!is.na(fossil_predictions$median_prob_phylo))
  n_stem  <- sum(fossil_predictions$placement_strategy == "stem",  na.rm = TRUE)
  n_crown <- sum(fossil_predictions$placement_strategy == "crown", na.rm = TRUE)
  
  cat("\n=== PHYLOGENETIC PREDICTION SUMMARY ===\n")
  cat("Fossils with phylogenetic predictions:", n_phylo, "of", nrow(fossil_data), "\n")
  cat("  Crown group:", n_crown, "\n")
  cat("  Stem group:",  n_stem,  "\n")
  cat("  Related species used: median",
      median(fossil_predictions$n_related_species, na.rm = TRUE),
      "| range",
      paste(range(fossil_predictions$n_related_species, na.rm = TRUE), collapse = "-"), "\n")
  
  comparison <- fossil_predictions %>%
    filter(!is.na(median_prob_phylo)) %>%
    mutate(
      prob_difference        = median_prob_phylo - median_prob,
      classification_changed = (median_prob > optimal_threshold) !=
        (median_prob_phylo > optimal_threshold)
    )
  
  cat("\nImpact of phylogenetic information:\n")
  cat("  Mean probability shift:",
      sprintf("%+.3f", mean(comparison$prob_difference, na.rm = TRUE)), "\n")
  cat("  Mean absolute shift:   ",
      sprintf("%.3f", mean(abs(comparison$prob_difference), na.rm = TRUE)), "\n")
  cat("  Classifications changed:",
      sum(comparison$classification_changed, na.rm = TRUE), "of", nrow(comparison), "\n")
  
  if (any(comparison$classification_changed, na.rm = TRUE)) {
    cat("  Changed:\n")
    print(comparison %>%
            filter(classification_changed) %>%
            dplyr::select(species, median_prob, median_prob_phylo,
                          placement_strategy) %>%
            as.data.frame(), row.names = FALSE)
  }
  
  # --- Interval widening from including the conditional variance.
  # --- Stem-group fossils sit on longer branches and should widen more.
  widen <- fossil_predictions %>%
    filter(!is.na(median_prob_phylo)) %>%
    transmute(species, placement_strategy,
              width_trait = upper_95 - lower_95,
              width_phylo = upper_95_phylo - lower_95_phylo,
              ratio       = width_phylo / width_trait)
  
  cat("\n95% interval width, phylogeny-informed vs trait-only:\n")
  print(widen %>% mutate(across(where(is.numeric), ~round(., 3))) %>%
          as.data.frame(), row.names = FALSE)
  for (s in c("crown", "stem")) {
    r <- widen$ratio[widen$placement_strategy == s]
    if (length(r)) cat("  Median ratio,", s, "placements:", sprintf("%.2f", median(r)), "\n")
  }
  
  cat("\nPhylogenetic predictions ranked by P(non-self):\n")
  print(fossil_predictions %>%
          filter(!is.na(median_prob_phylo)) %>%
          dplyr::select(species, median_prob, median_prob_phylo,
                        lower_95_phylo, upper_95_phylo,
                        placement_strategy, n_related_species) %>%
          arrange(desc(median_prob_phylo)) %>%
          as.data.frame(), row.names = FALSE)
  cat("\n")
  
} else {
  cat("Skipping phylogenetic predictions (no eligible fossils)\n")
}

saveRDS(fossil_predictions, file.path(results_dir, "fossil_predictions.rds"))
cat("Fossil predictions saved to results/fossil_predictions.rds\n")


# ------------------------------------------------------------------
# 8.04 Fossil Prediction Caterpillar Plots
# ------------------------------------------------------------------

fossil_plot_base <- fossil_predictions %>%
  mutate(
    species_label         = species,
    predicted_class_trait = ifelse(median_prob > optimal_threshold, "non-self", "self")
  )

# Theme for New Phyt (shared theme + italic species names + boxed legend)
theme_caterpillar <- function() {
  theme_np() +
    np_legend_inside(0.98, 0.02, c(1, 0)) +
    theme(
      axis.text.y          = element_text(lineheight = 0.85, face = "italic"),
      legend.box           = "vertical",
      legend.key.size      = unit(0.6, "cm"),
      legend.spacing.y     = unit(0.4, "cm"),
      legend.key.spacing.y = unit(0.25, "cm")
    )
}

# ------------------------------------------------------------------
# PLOT 1: Trait-Based Predictions — All Fossils
# ------------------------------------------------------------------

cat("Creating Plot 1: trait-based predictions (all fossils)...\n")

plot1_data <- fossil_plot_base %>%
  arrange(desc(median_prob)) %>%
  mutate(species_label = factor(species_label, levels = rev(species_label)))

p_traits <- ggplot(plot1_data, aes(y = species_label)) +
  
  # 95% ETI — thin
  geom_segment(
    aes(x = lower_95, xend = upper_95, yend = species_label,
        color = predicted_class_trait),
    linewidth = np_linewidth * 4
  ) +
  
  # 50% ETI — thick
  geom_segment(
    aes(x = lower_50, xend = upper_50, yend = species_label,
        color = predicted_class_trait),
    linewidth = np_linewidth * 12
  ) +
  
  # Median point: fill = predicted habit, shape = author interpretation
  geom_point(
    aes(x     = median_prob,
        fill  = predicted_class_trait,
        shape = factor(groupID)),
    color  = "black",
    size   = np_point,
    stroke = np_linewidth * 3
  ) +
  
  geom_vline(xintercept = optimal_threshold,
             linetype = "dashed", color = "black",
             linewidth = np_linewidth) +
  
  scale_color_manual(
    values = c("non-self" = "#D55E00", "self" = "#56B4E9"),
    labels = c("self" = "self-supporting", "non-self" = "non-self-supporting"),
    name   = "Predicted habit",
    guide  = guide_legend(order = 1,
                          override.aes = list(linewidth = np_linewidth * 12))
  ) +
  scale_fill_manual(
    values = c("non-self" = "#D55E00", "self" = "#56B4E9"),
    guide  = "none"
  ) +
  scale_shape_manual(
    values = c("0" = 21, "1" = 24),
    labels = c("0" = "self-supporting", "1" = "liana"),
    name   = "Author interpretation",
    guide  = guide_legend(
      order = 2,
      override.aes = list(fill = "white", color = "black", size = np_point)
    )
  ) +
  
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  
  labs(title = NULL, subtitle = NULL, x = "P(non-self)", y = NULL) +
  
  
  theme_caterpillar()

print(p_traits)

save_np(p_traits, "fossil_trait_predictions", np_double, 178)

# ------------------------------------------------------------------
# PLOT 2: Trait-Based vs Phylogeny-Informed Predictions
# ------------------------------------------------------------------

cat("Creating Plot 2: phylogeny-informed predictions with trait background...\n")

phylo_fossils <- fossil_plot_base %>%
  filter(!is.na(median_prob_phylo)) %>%
  mutate(
    predicted_class_phylo = ifelse(median_prob_phylo > optimal_threshold,
                                   "non-self", "self")
  )

if (nrow(phylo_fossils) == 0) {
  cat("! No fossils with phylogenetic predictions — skipping Plot 2\n")
} else {
  
  plot2_data <- phylo_fossils %>%
    arrange(desc(median_prob_phylo)) %>%
    mutate(species_label = factor(species_label, levels = rev(species_label)))
  
  p_phylo <- ggplot(plot2_data, aes(y = species_label)) +
    
    # Layer 1: trait-only intervals, grey background
    geom_segment(
      aes(x = lower_95, xend = upper_95, yend = species_label),
      color = "gray75", linewidth = np_linewidth * 4
    ) +
    geom_segment(
      aes(x = lower_50, xend = upper_50, yend = species_label),
      color = "gray75", linewidth = np_linewidth * 12
    ) +
    geom_point(
      aes(x = median_prob, shape = factor(groupID)),
      fill = "gray75", color = "gray40",
      size = np_point, stroke = np_linewidth * 3
    ) +
    
    # Layer 2: arrows showing shift magnitude and direction
    geom_segment(
      data = ~ filter(., abs(median_prob_phylo - median_prob) >= 0.02),
      aes(
        x    = median_prob,
        xend = median_prob_phylo,
        y    = as.numeric(species_label) + 0.42,
        yend = as.numeric(species_label) + 0.42
      ),
      arrow     = arrow(length = unit(0.18, "cm"), type = "open"),
      color     = "black",
      linewidth = np_linewidth * 2
    ) +
    
    # Layer 3: phylogeny-informed intervals, coloured foreground
    geom_segment(
      aes(x = lower_95_phylo, xend = upper_95_phylo, yend = species_label,
          color = predicted_class_phylo),
      linewidth = np_linewidth * 4
    ) +
    geom_segment(
      aes(x = lower_50_phylo, xend = upper_50_phylo, yend = species_label,
          color = predicted_class_phylo),
      linewidth = np_linewidth * 12
    ) +
    geom_point(
      aes(x     = median_prob_phylo,
          fill  = predicted_class_phylo,
          shape = factor(groupID)),
      color  = "black",
      size   = np_point,
      stroke = np_linewidth * 3
    ) +
    
    geom_vline(xintercept = optimal_threshold,
               linetype = "dashed", color = "black",
               linewidth = np_linewidth) +
    
    scale_color_manual(
      values = c("non-self" = "#D55E00", "self" = "#56B4E9"),
      labels = c("self" = "self-supporting", "non-self" = "non-self-supporting"),
      name   = "Predicted habit",
      guide  = guide_legend(order = 1,
                            override.aes = list(linewidth = np_linewidth * 12))
    ) +
    scale_fill_manual(
      values = c("non-self" = "#D55E00", "self" = "#56B4E9"),
      guide  = "none"
    ) +
    scale_shape_manual(
      values = c("0" = 21, "1" = 24),
      labels = c("0" = "self-supporting", "1" = "liana"),
      name   = "Author interpretation",
      guide  = guide_legend(
        order = 2,
        override.aes = list(fill = "white", color = "black", size = np_point)
      )
    ) +
    
    scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
    
    labs(title = NULL, subtitle = NULL, x = "P(non-self)", y = NULL) +
    
    
    theme_caterpillar()
  
  print(p_phylo)
  
  save_np(p_phylo, "fossil_phylo_predictions", np_double, 178)
}

# ------------------------------------------------------------------
# FOSSIL PREDICTION SUMMARY TABLES
# ------------------------------------------------------------------

cat("\n=== FOSSIL PREDICTION SUMMARY TABLES ===\n")

fossil_summary_table <- fossil_predictions %>%
  dplyr::select(
    species,
    median_prob, lower_50, upper_50, lower_95, upper_95, predicted_class,
    median_prob_phylo, lower_50_phylo, upper_50_phylo,
    lower_95_phylo, upper_95_phylo, placement_strategy
  ) %>%
  mutate(
    predicted_class_phylo = case_when(
      is.na(median_prob_phylo)              ~ NA_character_,
      median_prob_phylo > optimal_threshold ~ "non-self",
      TRUE                                  ~ "self"
    ),
    across(where(is.numeric), ~ round(., 3))
  )

cat("\n--- Trait-Only Predictions ---\n")
trait_table <- fossil_summary_table %>%
  arrange(desc(median_prob)) %>%
  dplyr::select(species, median_prob, lower_50, upper_50,
                lower_95, upper_95, predicted_class) %>%
  rename(
    Species      = species,
    Median       = median_prob,
    `50% ETI Lo` = lower_50,
    `50% ETI Hi` = upper_50,
    `95% ETI Lo` = lower_95,
    `95% ETI Hi` = upper_95,
    Predicted    = predicted_class
  )
print(as.data.frame(trait_table), row.names = FALSE)

phylo_rows <- fossil_summary_table %>%
  filter(!is.na(median_prob_phylo)) %>%
  arrange(desc(median_prob_phylo))

if (nrow(phylo_rows) > 0) {
  cat("\n--- Trait + Phylogeny Predictions ---\n")
  phylo_table <- phylo_rows %>%
    dplyr::select(species, median_prob_phylo, lower_50_phylo, upper_50_phylo,
                  lower_95_phylo, upper_95_phylo, predicted_class_phylo,
                  placement_strategy) %>%
    rename(
      Species      = species,
      Median       = median_prob_phylo,
      `50% ETI Lo` = lower_50_phylo,
      `50% ETI Hi` = upper_50_phylo,
      `95% ETI Lo` = lower_95_phylo,
      `95% ETI Hi` = upper_95_phylo,
      Predicted    = predicted_class_phylo,
      Placement    = placement_strategy
    )
  print(as.data.frame(phylo_table), row.names = FALSE)
}


# ==============================================================================
# SESSION INFORMATION
# ==============================================================================
# Records the R and package versions used for this run (exact versions are
# also pinned in renv.lock).

sessionInfo()
