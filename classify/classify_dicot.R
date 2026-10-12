# ==============================================================================
# classify_dicot.R
# ------------------------------------------------------------------------------
# Standalone classifier: predicts the probability that a dicot stem (fossil or
# extant, habit unknown) was non-self-supporting, from wood anatomy and,
# optionally, its phylogenetic position and age.
#
# Uses the fitted model from the accompanying paper, shipped as a pre-computed
# bundle (classifier_bundle.rds). No model fitting happens here.
#
# Main entry points
#   load_classifier()       read the model bundle
#   classify_dicot_csv()    classify every specimen in a CSV; writes a results
#                           table and a caterpillar plot
#   classify_dicot()        classify one specimen (used by the CSV function)
#   plot_placement()        draw a specimen's placement on the training tree
#
# The procedure mirrors Sections 6 and 8 of the analysis script exactly:
#   - the same log / residualize / z-score transformation, using the training
#     regression coefficients and scaling constants stored in the bundle;
#   - the same genus -> family -> order placement and 1.5 x crown-age stem rule;
#   - the phylogenetic effect drawn from the full conditional multivariate
#     normal distribution given the reference species' random effects.
#
# Dependencies: ape, phytools, phangorn, ggplot2
# ==============================================================================

suppressPackageStartupMessages({
  library(ape)
  library(phytools)   # bind.tip()
  library(phangorn)   # Descendants()
  library(ggplot2)
})

HABIT_COLOURS <- c("self" = "#56B4E9", "non-self" = "#D55E00")


# ------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------

load_classifier <- function(path = "classify/classifier_bundle.rds") {
  if (!file.exists(path)) {
    stop("Model bundle not found at '", path, "'. Download classifier_bundle.rds ",
         "(see README) and place it in the classify/ folder.", call. = FALSE)
  }
  b <- readRDS(path)
  required <- c("draws", "tree", "taxonomy", "regression", "scaling",
                "threshold", "training_ranges")
  missing <- setdiff(required, names(b))
  if (length(missing)) {
    stop("Bundle is missing components: ", paste(missing, collapse = ", "),
         call. = FALSE)
  }
  message(sprintf("Loaded classifier: %d posterior draws, %d species in tree, threshold = %.2f",
                  nrow(b$draws), ape::Ntip(b$tree), b$threshold))
  b
}


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

.missing <- function(x) {
  is.null(x) || length(x) == 0 || is.na(x[1]) ||
    trimws(as.character(x[1])) %in% c("", "NA", "na", "N/A")
}

.clean <- function(x) if (.missing(x)) NULL else trimws(as.character(x))

# Exact training-data transformation: log -> residualize on log(SD) -> z-score
transform_predictors <- function(SD, VD, VF, bundle) {
  reg <- bundle$regression
  sc  <- bundle$scaling
  logSD <- log(SD)
  res_VD <- log(VD) - (reg$VD[1] + reg$VD[2] * logSD)
  res_VF <- log(VF) - (reg$VF[1] + reg$VF[2] * logSD)
  c(logSD          = (logSD  - sc$mean[["logSD"]])          / sc$sd[["logSD"]],
    residual_logVD = (res_VD - sc$mean[["residual_logVD"]]) / sc$sd[["residual_logVD"]],
    residual_logVF = (res_VF - sc$mean[["residual_logVF"]]) / sc$sd[["residual_logVF"]])
}

# Fixed-effects linear predictor for every posterior draw
.linear_predictor <- function(z, successive, d) {
  d[, "b_Intercept"] +
    d[, "b_logSD"]          * z[["logSD"]] +
    d[, "b_residual_logVD"] * z[["residual_logVD"]] +
    d[, "b_residual_logVF"] * z[["residual_logVF"]] +
    d[, "b_successive"]     * successive
}

.summarise <- function(p, threshold) {
  q <- stats::quantile(p, c(0.025, 0.25, 0.75, 0.975), names = FALSE)
  med <- stats::median(p)
  list(median = med, lower_95 = q[1], lower_50 = q[2],
       upper_50 = q[3], upper_95 = q[4], sd = stats::sd(p),
       class = ifelse(med > threshold, "non-self", "self"))
}

# Finest available placement in the training tree: genus, then family, then order
find_placement <- function(genus, family, order, bundle) {
  tx <- bundle$taxonomy
  for (lvl in c("genus", "family", "order")) {
    val <- switch(lvl, genus = genus, family = family, order = order)
    if (!is.null(val) && val %in% tx[[lvl]]) {
      return(list(level = lvl, name = val,
                  species = unique(tx$species[tx[[lvl]] == val])))
    }
  }
  NULL
}

# Attach the specimen to the tree. Identical rules to Section 8.03.
place_on_tree <- function(tree, taxon_species, age, tip_name, tree_species) {
  tree_depth <- max(node.depth.edgelength(tree))

  if (length(taxon_species) == 1) {
    crown_age <- 0
  } else {
    crown_age <- tree_depth - node.depth.edgelength(tree)[getMRCA(tree, taxon_species)]
  }

  # Older than 1.5 x crown age -> stem group; reference set widens to the
  # parent clade
  if (age > crown_age * 1.5) {
    strategy <- "stem"
    species_for_phylo <- taxon_species
    if (length(taxon_species) > 1) {
      clade_node  <- getMRCA(tree, taxon_species)
      parent_node <- tree$edge[tree$edge[, 2] == clade_node, 1]
      if (length(parent_node) > 0) {
        broader <- tree$tip.label[phangorn::Descendants(tree, parent_node, type = "tips")[[1]]]
        broader <- broader[broader %in% tree_species]
        if (length(broader) > length(taxon_species)) species_for_phylo <- broader
      }
    }
  } else {
    strategy <- "crown"
    species_for_phylo <- taxon_species
  }

  if (length(species_for_phylo) == 1) {
    tip_idx       <- which(tree$tip.label == species_for_phylo)
    edge_idx      <- which(tree$edge[, 2] == tip_idx)
    branch_length <- tree$edge.length[edge_idx]
    if (age > branch_length) {
      parent_node <- tree$edge[edge_idx, 1]
      parent_age  <- tree_depth - node.depth.edgelength(tree)[parent_node]
      edge_len    <- if (age > parent_age) 0.01 else parent_age - age
      new_tree <- phytools::bind.tip(tree, tip_name, where = parent_node,
                                     position = 0, edge.length = edge_len)
    } else {
      new_tree <- phytools::bind.tip(tree, tip_name, where = tip_idx,
                                     position = age, edge.length = 0.01)
    }
  } else {
    mrca_node <- getMRCA(tree, species_for_phylo)
    mrca_age  <- tree_depth - node.depth.edgelength(tree)[mrca_node]
    if (age > mrca_age) {
      stem_pos   <- age - mrca_age
      branch_len <- tree$edge.length[which(tree$edge[, 2] == mrca_node)]
      if (stem_pos > branch_len) stem_pos <- branch_len * 0.9
      new_tree <- phytools::bind.tip(tree, tip_name, where = mrca_node,
                                     position = stem_pos, edge.length = 0.01)
    } else {
      new_tree <- phytools::bind.tip(tree, tip_name, where = mrca_node,
                                     position = 0, edge.length = mrca_age - age)
    }
  }

  list(tree = new_tree, species_for_phylo = species_for_phylo,
       strategy = strategy, crown_age = crown_age)
}


# ------------------------------------------------------------------------------
# Classify one specimen
# ------------------------------------------------------------------------------

classify_dicot <- function(SD, VD, VF,
                           successive = 0,
                           genus = NULL, family = NULL, order = NULL,
                           age_Ma = NULL,
                           specimen = "Unknown specimen",
                           bundle,
                           reference_species = NULL,
                           seed = 2026,
                           verbose = TRUE) {

  say <- function(...) if (verbose) cat(...)
  notes <- character(0)

  # --- Validation -------------------------------------------------------------
  vals <- suppressWarnings(as.numeric(c(SD, VD, VF)))
  if (any(is.na(vals)))  stop("SD_cm, VD_um and VF_per_mm2 must all be numbers")
  if (any(vals <= 0))    stop("SD_cm, VD_um and VF_per_mm2 must all be positive")
  SD <- vals[1]; VD <- vals[2]; VF <- vals[3]
  successive <- suppressWarnings(as.numeric(successive))
  if (is.na(successive) || !successive %in% c(0, 1)) {
    stop("successive must be 0 (absent) or 1 (present)")
  }
  genus  <- .clean(genus); family <- .clean(family); order <- .clean(order)
  age_Ma <- if (.missing(age_Ma)) NULL else as.numeric(age_Ma)
  if (!is.null(age_Ma) && (is.na(age_Ma) || age_Ma < 0)) {
    stop("age_Ma must be a non-negative number (millions of years) or blank")
  }

  set.seed(seed)
  d   <- bundle$draws
  thr <- bundle$threshold

  say("\n=== ", specimen, " ===\n", sep = "")

  # Domain-of-applicability check
  for (v in c("SD", "VD", "VF")) {
    r <- bundle$training_ranges[[v]]
    x <- get(v)
    if (x < r[1] || x > r[2]) {
      msg <- sprintf("%s = %g outside training range (%.2f-%.2f); extrapolation", v, x, r[1], r[2])
      notes <- c(notes, msg); say("  ! ", msg, "\n", sep = "")
    }
  }

  # --- Trait-only prediction --------------------------------------------------
  z <- transform_predictors(SD, VD, VF, bundle)
  eta_fixed <- .linear_predictor(z, successive, d)
  post_trait <- plogis(eta_fixed)
  trait <- .summarise(post_trait, thr)
  say(sprintf("  Traits only:        P(non-self) = %.3f [%.3f-%.3f] -> %s\n",
              trait$median, trait$lower_95, trait$upper_95, trait$class))

  # --- Phylogeny-informed prediction ------------------------------------------
  phylo <- NULL; post_phylo <- NULL; placement <- NULL; placed <- NULL
  has_taxon <- !is.null(genus) || !is.null(family) || !is.null(order)

  if (has_taxon && is.null(age_Ma)) {
    notes <- c(notes, "taxonomy given but no age_Ma; phylogeny-informed prediction skipped")
  }

  if (has_taxon && !is.null(age_Ma)) {
    placement <- find_placement(genus, family, order, bundle)

    if (is.null(placement)) {
      notes <- c(notes, "genus/family/order not found in training tree; traits only")
    } else {
      taxon_species <- placement$species
      if (!is.null(reference_species)) {
        bad <- setdiff(reference_species, bundle$tree$tip.label)
        if (length(bad)) stop("reference_species not in tree: ", paste(bad, collapse = ", "))
        taxon_species <- reference_species
        notes <- c(notes, "custom reference species set")
      }

      # Warn when every reference species has the same habit
      clade_habits <- unique(bundle$taxonomy$habit[bundle$taxonomy$species %in% taxon_species])
      if (length(clade_habits) == 1) {
        notes <- c(notes, paste0("all reference species are ", clade_habits,
                                 "; phylogenetic prediction is pulled toward that habit"))
      }

      tip_name <- paste0("SPECIMEN__", gsub("[^A-Za-z0-9]", "_", specimen))

      phylo_result <- tryCatch({
        placed <- place_on_tree(bundle$tree, taxon_species, age_Ma, tip_name,
                                bundle$taxonomy$species)
        sp   <- placed$species_for_phylo
        cols <- paste0("r_species[", sp, ",Intercept]")
        keep <- cols %in% colnames(d)
        if (!any(keep)) stop("no random-effect draws for the reference species")

        A  <- vcv.phylo(placed$tree, corr = TRUE)
        fi <- match(tip_name, rownames(A))
        si <- match(sp[keep], rownames(A))
        stopifnot(identical(rownames(A)[si], sp[keep]))   # alignment check

        S_fs <- A[fi, si]
        S_ss <- A[si, si, drop = FALSE]
        S_ff <- A[fi, fi]

        # u_f | u_s ~ N(S_fs S_ss^-1 u_s, sigma^2 (S_ff - S_fs S_ss^-1 S_sf))
        w        <- solve(S_ss, S_fs)
        cond_var <- max(S_ff - sum(w * S_fs), 0)
        U        <- d[, cols[keep], drop = FALSE]
        u_f      <- as.vector(U %*% w) +
          rnorm(nrow(d), 0, d[, "sd_species__Intercept"] * sqrt(cond_var))

        plogis(eta_fixed + u_f)
      }, error = function(e) {
        notes <<- c(notes, paste("phylogenetic placement failed:", conditionMessage(e)))
        NULL
      })

      if (!is.null(phylo_result)) {
        post_phylo <- phylo_result
        phylo <- .summarise(post_phylo, thr)
        say(sprintf("  Traits + phylogeny: P(non-self) = %.3f [%.3f-%.3f] -> %s  (%s %s, %s group, %d ref. species)\n",
                    phylo$median, phylo$lower_95, phylo$upper_95, phylo$class,
                    placement$level, placement$name, placed$strategy,
                    length(placed$species_for_phylo)))
        if (phylo$class != trait$class) {
          notes <- c(notes, "trait-only and phylogeny-informed classifications disagree; report both")
        }
      }
    }
  }

  if (length(notes) && verbose) for (n in notes) if (!grepl("outside training", n)) cat("  note:", n, "\n")

  na <- NA_real_
  summary_row <- data.frame(
    specimen         = specimen,
    SD_cm            = SD, VD_um = VD, VF_per_mm2 = VF, successive = successive,
    trait_median     = trait$median,
    trait_lower_50   = trait$lower_50, trait_upper_50 = trait$upper_50,
    trait_lower_95   = trait$lower_95, trait_upper_95 = trait$upper_95,
    trait_class      = trait$class,
    phylo_median     = if (is.null(phylo)) na else phylo$median,
    phylo_lower_50   = if (is.null(phylo)) na else phylo$lower_50,
    phylo_upper_50   = if (is.null(phylo)) na else phylo$upper_50,
    phylo_lower_95   = if (is.null(phylo)) na else phylo$lower_95,
    phylo_upper_95   = if (is.null(phylo)) na else phylo$upper_95,
    phylo_class      = if (is.null(phylo)) NA_character_ else phylo$class,
    placement_level  = if (is.null(phylo)) NA_character_ else placement$level,
    placement_taxon  = if (is.null(phylo)) NA_character_ else placement$name,
    placement_group  = if (is.null(phylo)) NA_character_ else placed$strategy,
    n_reference_spp  = if (is.null(phylo)) NA_integer_ else length(placed$species_for_phylo),
    threshold        = thr,
    notes            = paste(unique(notes), collapse = "; "),
    stringsAsFactors = FALSE
  )

  invisible(list(
    summary         = summary_row,
    posterior_trait = post_trait,
    posterior_phylo = post_phylo,
    placed_tree     = if (is.null(phylo)) NULL else placed$tree,
    tip_name        = if (is.null(phylo)) NULL else paste0("SPECIMEN__", gsub("[^A-Za-z0-9]", "_", specimen)),
    reference_species = if (is.null(phylo)) NULL else placed$species_for_phylo
  ))
}


# ------------------------------------------------------------------------------
# Classify every specimen in a CSV
# ------------------------------------------------------------------------------

classify_dicot_csv <- function(input_csv,
                               bundle,
                               output_dir = "classifier_output",
                               plot = TRUE,
                               seed = 2026) {

  x <- utils::read.csv(input_csv, stringsAsFactors = FALSE, strip.white = TRUE,
                       na.strings = c("", "NA"), check.names = FALSE,
                       fileEncoding = "UTF-8-BOM")
  names(x) <- trimws(names(x))

  required <- c("specimen", "SD_cm", "VD_um", "VF_per_mm2", "successive")
  missing  <- setdiff(required, names(x))
  if (length(missing)) {
    stop("Input is missing required columns: ", paste(missing, collapse = ", "),
         "\nSee classify/input_template.csv for the expected format.", call. = FALSE)
  }
  for (opt in c("genus", "family", "order", "age_Ma")) if (!opt %in% names(x)) x[[opt]] <- NA
  if (anyDuplicated(x$specimen)) stop("Specimen names must be unique", call. = FALSE)

  results <- vector("list", nrow(x))
  for (i in seq_len(nrow(x))) {
    results[[i]] <- tryCatch(
      classify_dicot(SD = x$SD_cm[i], VD = x$VD_um[i], VF = x$VF_per_mm2[i],
                     successive = x$successive[i],
                     genus = x$genus[i], family = x$family[i], order = x$order[i],
                     age_Ma = x$age_Ma[i], specimen = x$specimen[i],
                     bundle = bundle, seed = seed)$summary,
      error = function(e) {
        cat("  ! Skipped", x$specimen[i], ":", conditionMessage(e), "\n")
        NULL
      })
  }
  res <- do.call(rbind, results)
  if (is.null(res)) stop("No specimens could be classified", call. = FALSE)

  dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
  out_csv <- file.path(output_dir, "predictions.csv")
  utils::write.csv(res, out_csv, row.names = FALSE)
  cat("\nResults written to", out_csv, "\n")

  if (plot) {
    p <- plot_caterpillar(res)
    h <- max(3, 1 + 0.35 * nrow(res))
    ggsave(file.path(output_dir, "predictions_caterpillar.pdf"), p, width = 8, height = h)
    ggsave(file.path(output_dir, "predictions_caterpillar.png"), p, width = 8, height = h, dpi = 300)
    print(p)
    cat("Plot written to", file.path(output_dir, "predictions_caterpillar.pdf/.png"), "\n")
  }

  invisible(res)
}


# ------------------------------------------------------------------------------
# Caterpillar plot
# ------------------------------------------------------------------------------
# One row per specimen. The coloured interval is the phylogeny-informed
# prediction where available, otherwise the trait-only prediction. Where both
# exist, the trait-only prediction is drawn underneath in grey.

plot_caterpillar <- function(res) {
  thr <- res$threshold[1]
  has_phylo <- !is.na(res$phylo_median)
  pick <- function(a, b) ifelse(has_phylo, a, b)

  df <- data.frame(
    specimen  = res$specimen,
    has_phylo = has_phylo,
    method    = ifelse(has_phylo, "Traits + phylogeny", "Traits only"),
    med  = pick(res$phylo_median,   res$trait_median),
    l50  = pick(res$phylo_lower_50, res$trait_lower_50),
    u50  = pick(res$phylo_upper_50, res$trait_upper_50),
    l95  = pick(res$phylo_lower_95, res$trait_lower_95),
    u95  = pick(res$phylo_upper_95, res$trait_upper_95),
    cls  = pick(res$phylo_class,    res$trait_class),
    t_med = res$trait_median,
    t_l50 = res$trait_lower_50, t_u50 = res$trait_upper_50,
    t_l95 = res$trait_lower_95, t_u95 = res$trait_upper_95,
    stringsAsFactors = FALSE
  )
  df$specimen <- factor(df$specimen, levels = df$specimen[order(df$med)])
  bg <- df[df$has_phylo, , drop = FALSE]

  p <- ggplot(df, aes(y = specimen))

  if (nrow(bg) > 0) {
    p <- p +
      geom_segment(data = bg, aes(x = t_l95, xend = t_u95, yend = specimen),
                   colour = "grey80", linewidth = 0.8) +
      geom_segment(data = bg, aes(x = t_l50, xend = t_u50, yend = specimen),
                   colour = "grey80", linewidth = 2.6) +
      geom_point(data = bg, aes(x = t_med), shape = 22, fill = "grey80",
                 colour = "grey50", size = 2.4)
  }

  # Squares: model predictions. (In the paper, circles and triangles mean the
  # observed or author-interpreted habit, which users' specimens do not have.)
  p +
    geom_vline(xintercept = thr, linetype = "dashed", linewidth = 0.4) +
    geom_segment(aes(x = l95, xend = u95, yend = specimen, colour = cls), linewidth = 0.8) +
    geom_segment(aes(x = l50, xend = u50, yend = specimen, colour = cls), linewidth = 2.6) +
    geom_point(aes(x = med, fill = cls), shape = 22, colour = "black", size = 3) +
    scale_colour_manual(values = HABIT_COLOURS, guide = "none") +
    scale_fill_manual(values = HABIT_COLOURS, name = "Predicted habit",
                      labels = c("self" = "self-supporting", "non-self" = "non-self-supporting")) +
    scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
    labs(x = "P(non-self-supporting)", y = NULL,
         caption = paste0("Squares: posterior median. Thick/thin bars: 50%/95% credible intervals. ",
                          "Dashed line: threshold = ", sprintf("%.2f", thr), ".\n",
                          "Coloured: phylogeny-informed prediction where available, otherwise trait-only. ",
                          "Grey: trait-only prediction behind a phylogeny-informed one.")) +
    theme_classic(base_size = 12) +
    theme(axis.text.y = element_text(face = "italic", colour = "black"),
          axis.text.x = element_text(colour = "black"),
          axis.line   = element_blank(),
          panel.border = element_rect(colour = "black", fill = NA, linewidth = 0.5),
          legend.position = "bottom",
          plot.caption = element_text(hjust = 0, size = 8, colour = "grey30"))
}


# ------------------------------------------------------------------------------
# Placement plot for one specimen
# ------------------------------------------------------------------------------
# result: the list returned by classify_dicot() (not the CSV summary row)

plot_placement <- function(result, bundle, file = NULL) {
  if (is.null(result$placed_tree)) {
    message("No phylogenetic placement for this specimen.")
    return(invisible(NULL))
  }
  tr   <- result$placed_tree
  tips <- c(result$reference_species, result$tip_name)
  sub  <- ape::keep.tip(tr, tips)

  habit <- bundle$taxonomy$habit[match(sub$tip.label, bundle$taxonomy$species)]
  col   <- ifelse(sub$tip.label == result$tip_name, "black",
                  ifelse(habit == "non-self", HABIT_COLOURS[["non-self"]], HABIT_COLOURS[["self"]]))
  sub$tip.label[sub$tip.label == result$tip_name] <- result$summary$specimen
  sub$tip.label <- gsub("_", " ", sub$tip.label)

  if (!is.null(file)) {
    grDevices::pdf(file, width = 7, height = max(4, 0.18 * ape::Ntip(sub)))
    on.exit(grDevices::dev.off())
  }
  ape::plot.phylo(sub, cex = 0.6, tip.color = col, font = 3, label.offset = 0.5)
  ape::axisPhylo(backward = TRUE)
  graphics::mtext("Ma", side = 1, line = 2.5, cex = 0.8)
  graphics::legend("topleft", bty = "n", cex = 0.7, text.col = c("black", HABIT_COLOURS),
                   legend = c("Specimen", "self-supporting", "non-self-supporting"))
  invisible(sub)
}
