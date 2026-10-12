# Predicting climbing habit in fossil dicot wood

Code and data for **A model to predict growth habit in dicots from wood anatomy and detect lianas in the fossil record** (Jud et al., *in review*, [YEAR], [DOI]).

A Bayesian phylogenetic logistic regression (pGLMM) trained on the vessel anatomy of
extant dicots predicts the probability that a stem was **non-self-supporting**
(a liana or other climber) from four characters: stem diameter, mean vessel diameter,
vessel frequency, and the presence of successive cambia. If the specimen's genus,
family or order and its age are known, the prediction can also borrow information
from its relatives on a time-calibrated phylogeny.

This repository does two things:

1. **Reproduces the paper** (`analysis/`).
2. **Classifies new specimens** (`classify/`): users should put your measurements into a CSV file, run
   the script, and get predictions plus a plot. No model fitting is needed.

---

## Quick start: classify your own specimens

**1. Install R (≥ 4.4) and four packages**

```r
install.packages(c("ape", "phytools", "phangorn", "ggplot2"))
```

**2. Get the model file.** Download `classifier_bundle.rds` from [ZENODO DOI / GitHub release]
and put it in the `classify/` folder.

**3. Fill in a copy of `classify/input_template.csv`** (one row per specimen; see the
column table below).

**4. Run it** from the repository root:

```bash
Rscript classify/run_classifier.R my_specimens.csv
```

or in R:

```r
source("classify/classify_dicot.R")
bundle  <- load_classifier("classify/classifier_bundle.rds")
results <- classify_dicot_csv("my_specimens.csv", bundle)
```

Run it first on `classify/example_input.csv` to check your setup. Your results should match
[`classify/example_output/predictions.csv`](classify/example_output/predictions.csv).

**Outputs**, written to `classifier_output/`:

| File | Contents |
|---|---|
| `predictions.csv` | One row per specimen: posterior median and 50%/95% intervals for each prediction, the classification, how the specimen was placed on the tree, and any warnings |
| `predictions_caterpillar.pdf` / `.png` | Posterior medians and intervals for every specimen, with the classification threshold |

### Input columns

| Column | Required | Units / format | Notes |
|---|---|---|---|
| `specimen` | yes | text | Unique name for each row |
| `SD_cm` | yes | **cm** | Stem diameter (for fossils, the reconstructed diameter of the axis) |
| `VD_um` | yes | **µm** | Mean vessel lumen diameter |
| `VF_per_mm2` | yes | **vessels mm⁻²** | Vessel frequency |
| `successive` | yes | `0` or `1` | Successive cambia absent (0) or present (1) |
| `genus` | no | text | Matched against the training tree; extinct genera simply won't match |
| `family` | no | text | Used if the genus is not in the tree |
| `order` | no | text | Used if neither genus nor family is in the tree |
| `age_Ma` | no | millions of years | Needed, with at least one taxonomic level, for the phylogeny-informed prediction |

Leave optional cells blank (or `NA`) when unknown.

### How to measure

Measure vessels as in the training data (Rosell & Olson 2014): in the **outer wood of a
stem of known diameter**. Vessel diameter increases from the pith outward, so
measurements from wood near the pith, or from fragments of unknown radial position,
will underestimate vessel diameter and should be interpreted with caution.

### What the classifier does

1. **Transforms** the measurements exactly as the training data were transformed:
   natural log, then vessel diameter and frequency are **residualized against stem
   diameter** using the *training* regressions, then z-scored with the *training*
   means and SDs. These constants are stored in the bundle. Never refit them on
   your own specimens.
2. **Trait-only prediction**: the fixed effects alone, evaluated over the posterior.
3. **Phylogeny-informed prediction**, if age and taxonomy are given and a taxon
   matches the tree. The specimen is attached at the finest matching level (genus,
   then family, then order). If it is more than 1.5× the crown age of that clade it
   is treated as a stem-group member and its reference set widens to the parent
   clade. Its phylogenetic effect is drawn from the full conditional distribution
   given its relatives' estimated effects.
4. **Classification**: a specimen is called non-self-supporting when the posterior
   median exceeds the threshold ([THRESHOLD]), chosen to maximize F1 in
   cross-validation.

### Reading the results

- Report the **probability and its interval**, not only the class. Specimens with
  intervals that span the threshold are genuinely uncertain.
- When the trait-only and phylogeny-informed predictions **disagree**, report both.
  The `notes` column flags this.
- If every reference species in the matched clade has the same habit, the
  phylogeny-informed prediction is pulled toward that habit. The `notes` column
  flags this too.
- Measurements outside the training range are **extrapolations** and are flagged.
- The model was trained on extant dicots with stem diameter < 50 cm. It does not
  apply to monocots, gymnosperms or other woody groups.

For one specimen at a time, `classify_dicot()` returns the full posterior samples,
and `plot_placement()` draws the specimen on the tree with its relatives:

```r
r <- classify_dicot(SD = 3.5, VD = 60, VF = 35, successive = 0,
                    genus = "Dolichandra", family = "Bignoniaceae",
                    order = "Lamiales", age_Ma = 17.5,
                    specimen = "Dolichandra pacei", bundle = bundle)
plot_placement(r, bundle)
hist(r$posterior_phylo)
```

`classify_dicot()` also accepts `reference_species = c(...)` to use a custom set of
relatives instead of the whole matched clade.

**About the posterior.** The bundle holds a thinned sample of the combined posterior
([N] draws: an equal number from each of the [96] retained bootstrap replicates), so it
carries both parameter and specimen-selection uncertainty. Medians agree with the
paper's to within Monte Carlo error (about ±0.01).

---

## Reproducing the paper

```
analysis/dicot_classifier_analysis.R
```

The script runs top to bottom in nine numbered sections (data preparation, tree
building, exploration, cross-validation, final model, fossil predictions, figures, and
the classifier). It expects to be run from the repository root and writes to
`results/` and `figures/`.

**Runtime and storage.** The bootstrap (Section 5) fits [100] brms models; allow roughly
[X] hours on 4 cores and [X] GB of disk for the cached fits. To skip refitting, download the
fitted model objects from [ZENODO DOI] into `results/`; brms will load them from cache.

**Package versions.** Exact versions are recorded in `renv.lock`. To restore them:

```r
install.packages("renv")
renv::restore()
```

---

## Repository contents

```
README.md
LICENSE                      MIT (code)
CITATION.cff
renv.lock                    package versions used for the paper
analysis/
  dicot_classifier_analysis.R
raw_data/
  VesselData_RO2014.csv      extant training data (Rosell & Olson 2014)
  FossilLianaData.csv        fossil compilation with sources
derived_data/
  training_tree.tre          time-calibrated phylogeny of training species (Newick)
  training_taxonomy.csv      genus, family, order and habit of each tree tip
results/                     model fits and draws (download from Zenodo; not in Git)
figures/                     figures from the paper (PDF + PNG)
classify/
  classify_dicot.R           the classifier functions
  run_classifier.R           command-line runner
  make_classifier_bundle.R   builds the model bundle from the analysis (authors only)
  input_template.csv         blank input file
  example_input.csv          four fossils from the paper
  example_output/            expected output for the example
  classifier_bundle.rds      model bundle (download separately: see Quick start)
```

## Data

### Extant training data: `raw_data/VesselData_RO2014.csv`

Published by Rosell & Olson (2014); please cite that paper if you use these data.
Columns used in the analysis:

| Column | Description |
|---|---|
| `order`, `family`, `genus`, `sp` | Taxonomy (`species` is built as `genus_sp`) |
| `SD` | Stem diameter (cm) |
| `VD` | Mean vessel diameter (µm) |
| `VF` | Vessel frequency (vessels mm⁻²) |
| `habit`, `groupID` | Growth habit: `self` (0) or `nonself` (1); the analysis relabels 1 as `non-self` |
| `mono.dico` | Monocot / dicot; only `dico` rows are used |
| `successive`, `included.phloem`, `medullary.bundles`, `peripheral.bundles`, `phloem.wedges`, `segments` | Cambial variants (0/1) |
| `variant` | Cambial variant name |

Filtering applied in the analysis: dicots only, VF > 0.99, VD > 0, 0 < SD < 50 cm, and
complete cases for the measurements and cambial-variant columns. See Methods S1 for
definitions of the remaining columns.

### Fossil data: `raw_data/FossilLianaData.csv`

| Column | Description |
|---|---|
| `order`, `family`, `genus`, `species` | Taxonomy as assigned in the original description (`NA` if unassigned) |
| `Age` | Age (Ma) |
| `SD`, `VD`, `VF` | As above (cm, µm, vessels mm⁻²) |
| `groupID` | Habit as interpreted by the original authors: 0 = self-supporting, 1 = liana |
| `variant`, `successive`, … | Cambial variants as above |

Sources for each fossil are listed in Table [X] of the paper.

## Citation

If you use the code or the classifier, please cite the paper:

> [AUTHORS] ([YEAR]). [TITLE]. *New Phytologist* [VOL]: [PAGES]. [DOI]

and, for the training data:

> Rosell JA, Olson ME. 2014. Do lianas really have wide vessels? Vessel
> diameter–stem length scaling in non-self-supporting plants. *Perspectives in
> Plant Ecology, Evolution and Systematics* 16: 288–295.

GitHub's "Cite this repository" button uses `CITATION.cff`.

## License

Code is released under the MIT License (see `LICENSE`). The fossil compilation is released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The extant training data
remain subject to the terms of their original publication.

## Contact

Nathan Jud, William Jewell College: nathan.jud14@gmail.com.
Bug reports and questions are welcome as GitHub issues.
