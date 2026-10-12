# ==============================================================================
# run_classifier.R — classify the specimens in a CSV file
# ------------------------------------------------------------------------------
# Run from the repository root:
#   Rscript classify/run_classifier.R                      # runs the example
#   Rscript classify/run_classifier.R my_specimens.csv     # your own data
#
# Outputs (in classifier_output/):
#   predictions.csv                  one row per specimen
#   predictions_caterpillar.pdf/png  posterior medians with 50% and 95% intervals
# ==============================================================================

source("classify/classify_dicot.R")

args  <- commandArgs(trailingOnly = TRUE)
input <- if (length(args) >= 1) args[1] else "classify/example_input.csv"

bundle  <- load_classifier("classify/classifier_bundle.rds")
results <- classify_dicot_csv(input, bundle, output_dir = "classifier_output")

print(results[, c("specimen", "trait_median", "trait_class",
                  "phylo_median", "phylo_class", "placement_taxon", "notes")],
      digits = 3, row.names = FALSE)

# To see where a specimen sits on the tree:
#   r <- classify_dicot(SD = 3.5, VD = 60, VF = 35, successive = 0,
#                       genus = "Dolichandra", family = "Bignoniaceae",
#                       order = "Lamiales", age_Ma = 17.5,
#                       specimen = "Dolichandra pacei", bundle = bundle)
#   plot_placement(r, bundle)
