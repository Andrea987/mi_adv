# R package mice with a subset of the variables, on the data sets of figure_cv_vs_ice_bayesian_ridge.py.
# Every regression is Gaussian linear (method norm.nob, the one closest to GSI, or norm = with draws of the parameters) and uses
#   k > 0   the k predictors with the largest criterion of mice::quickpred: max(|cor with the target|, |cor with its missingness|), on the
#           available pairs. As in quickpred they are chosen once, before the run. The selection is included in the time
#   k = 0   all the predictors
# Run from the repository root:  Rscript mice_subset.R <folder with in_*.csv> <k> <method> <sweeps> [name pattern]     (files made by mice_subset_data.py)
suppressPackageStartupMessages(library(mice))
a <- commandArgs(TRUE); folder <- a[1]; k <- as.integer(a[2]); method <- a[3]; sweeps <- as.integer(a[4])
wanted <- if (length(a) > 4) a[5] else ""                    # optional: only the runs whose name matches, e.g. ud_

top_k <- function(X, k) {                                  # predictorMatrix: row = target, column = predictor
  d <- ncol(X); R <- 1 * !is.na(X)
  v <- suppressWarnings(abs(cor(X, use = "pairwise.complete.obs")))
  u <- suppressWarnings(abs(cor(y = X, x = R, use = "pairwise.complete.obs")))
  v[is.na(v)] <- 0; u[is.na(u)] <- 0
  score <- pmax(v, u); diag(score) <- -1
  P <- matrix(0, d, d, dimnames = list(colnames(X), colnames(X)))
  for (j in 1:d) P[j, order(-score[j, ])[1:min(k, d - 1)]] <- 1
  P
}

for (f in list.files(folder, "^in_.*csv$", full.names = TRUE)) {
  out <- sub("in_", sprintf("out_%s_k%d_", method, k), f)
  if (file.exists(out) || !grepl(wanted, basename(f))) next
  X <- as.matrix(read.csv(f, header = FALSE)); d <- ncol(X)
  seed <- as.integer(gsub("[^0-9]", "", sub(".*_rep", "", f))) + 1000L * d
  m <- NULL
  time <- system.time(try({
    P <- if (k > 0) top_k(X, k) else 1 - diag(d)
    dimnames(P) <- list(colnames(X), colnames(X))
    m <- mice(X, m = 1, maxit = sweeps, method = method, predictorMatrix = P, seed = seed, printFlag = FALSE, remove.collinear = FALSE)
    Z <- as.matrix(complete(m))
  }))
  if (is.null(m)) { cat("FAILED", basename(f), method, k, "\n"); next }
  logged <- if (is.null(m$loggedEvents)) 0 else nrow(m$loggedEvents)
  write.table(Z, out, sep = ",", row.names = FALSE, col.names = FALSE)
  cat(sprintf("%s,%d,%s,%d,%.3f,%.3f,%d,%d\n", sub(".csv", "", sub("in_", "", basename(f))), k, method, sweeps,
              time[["elapsed"]], time[["user.self"]] + time[["sys.self"]], logged, sum(is.na(Z))),
      file = file.path(folder, "times.csv"), append = TRUE)
}
