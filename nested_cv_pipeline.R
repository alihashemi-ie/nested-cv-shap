#!/usr/bin/env Rscript
# =============================================================================
# nested_cv_pipeline.R
# Nested, repeated, stratified cross-validation for BINARY classification on
# tabular data (clinical prediction models, risk scores, screening models...).
#
# R counterpart of python/nested_cv_pipeline.py: same config keys, same design,
# same output file names, same SHAP interchange file.
#
# Models (choose with MODELS)
#   Baseline    logistic regression on ONE feature (BASELINE_FEATURE)
#   ElasticNet  penalised logistic regression, all predictors (glmnet)
#   XGBoost     shallow, regularised gradient boosting (optional package)
#   (+ optional simple rules "feature > cutoff", reported separately)
#   Note: the Python version additionally offers a RandomForest model.
#
# Leakage control
#   * Outer loop: repeated stratified K-fold; the outer test fold is used ONLY
#     to evaluate.
#   * Inner loop: stratified K-fold inside each outer-training set tunes
#     hyper-parameters and gives out-of-fold (OOF) predictions; those fit a
#     Platt recalibration and the decision threshold, applied ONCE to the
#     outer test fold.
#   * Imputation (median + missing indicators) is learned on training data only.
#
# Privacy
#   CSV outputs are aggregate. <out>/_local_only/ holds ROW-LEVEL SHAP data
#   (needed by shap_figures.R). Never commit or upload it.
#
# Usage
#   Rscript nested_cv_pipeline.R --demo --smoke
#   Rscript nested_cv_pipeline.R --data data.csv --target label --positive 1
#   Rscript nested_cv_pipeline.R --config ../config.example.json
#   Command-line options override the config file, which overrides DEFAULTS.
#   Run as a script (Rscript / `R -f`). In RStudio, source() it and call main().
#
# Packages: glmnet, data.table, jsonlite, ggplot2, pROC
#           optional: xgboost (XGBoost model), readxl (.xlsx input)
# =============================================================================

options(stringsAsFactors = FALSE)

# ------------------------------ CONFIGURATION --------------------------------
DEFAULTS <- list(
  # ---- data ----
  DATA_PATH        = NULL,            # .csv / .tsv / .xlsx / .xls, one row per sample
  SHEET            = 1,               # sheet name or index (Excel only)
  NA_STRINGS       = c("", "NA", "N/A"),
  TARGET           = "target",        # outcome column
  POSITIVE_VALUES  = c("1"),          # value(s) of TARGET meaning "positive class"
  PREDICTORS       = NULL,            # numeric columns; NULL = all except TARGET
  BASELINE_FEATURE = NULL,            # column for the single-feature baseline model
  RULE_FEATURE     = NULL,            # column for simple rules "feature > cutoff"
  RULE_CUTOFFS     = numeric(0),      # e.g. c(4, 5)

  # ---- models & tuning ----
  MODELS           = c("Baseline", "ElasticNet", "XGBoost"),
  N_XGB_CONFIGS    = 24,
  ENET_L1_RATIOS   = c(0, 0.5, 1),    # ridge, elastic net, lasso
  ENET_CS          = c(0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3),  # sklearn-style C

  # ---- resampling ----
  SEED             = 123,
  OUTER_K          = 5,
  OUTER_REPEATS    = 20,
  INNER_K          = 5,
  B_BOOT           = 1000,
  B_COEF           = 300,             # bootstrap refits for elastic-net coefficient CIs

  # ---- decision threshold ----
  THRESHOLD_RULE   = "sensitivity",   # "sensitivity" or "youden"
  TARGET_SENS      = 0.90,

  # ---- misc ----
  OUT_DIR          = "output",
  N_JOBS           = -1,              # parallel workers (<= 0 = all cores - 1)
  WRITE_PATIENT_LEVEL = FALSE         # also write row-level OOF predictions
)
SMOKE <- list(OUTER_REPEATS = 2, B_BOOT = 100, N_XGB_CONFIGS = 6, B_COEF = 30,
              ENET_CS = c(0.01, 0.1, 1), ENET_L1_RATIOS = c(0, 0.5))
# -----------------------------------------------------------------------------

METRICS    <- c("AUC", "Sensitivity", "Specificity", "PPV", "NPV", "MCC", "F1",
                "BalancedAccuracy", "Brier")
ALL_MODELS <- c("Baseline", "ElasticNet", "XGBoost")


# =============================================================================
# 1) CLI & configuration
# =============================================================================
parse_cli <- function(args) {
  out <- list(); key <- NULL
  for (a in args) {
    if (startsWith(a, "--")) {
      key <- sub("^--", "", a)
      out[[key]] <- character(0)
    } else if (!is.null(key)) {
      out[[key]] <- c(out[[key]], a)
    }
  }
  out
}

build_config <- function(cli) {
  cfg <- DEFAULTS
  if (!is.null(cli$config)) {
    raw <- jsonlite::fromJSON(cli$config[1], simplifyVector = TRUE)
    names(raw) <- toupper(names(raw))
    unknown <- setdiff(names(raw), names(DEFAULTS))
    if (length(unknown)) {
      stop("Unknown config key(s): ", paste(unknown, collapse = ", "),
           "\nValid keys: ", paste(names(DEFAULTS), collapse = ", "))
    }
    for (k in names(raw)) cfg[k] <- list(raw[[k]])
  }
  set_if <- function(key, val) if (!is.null(val) && length(val)) cfg[[key]] <<- val
  num <- function(x) if (is.null(x)) NULL else as.numeric(x)
  set_if("DATA_PATH",        cli$data[1])
  set_if("TARGET",           cli$target[1])
  set_if("POSITIVE_VALUES",  cli$positive)
  set_if("PREDICTORS",       cli$predictors)
  set_if("BASELINE_FEATURE", cli[["baseline-feature"]][1])
  set_if("RULE_FEATURE",     cli[["rule-feature"]][1])
  set_if("RULE_CUTOFFS",     num(cli[["rule-cutoffs"]]))
  set_if("MODELS",           cli$models)
  set_if("OUT_DIR",          cli$out[1])
  set_if("SEED",             num(cli$seed[1]))
  set_if("N_JOBS",           num(cli[["n-jobs"]][1]))
  if (!is.null(cli$sheet)) {
    cfg$SHEET <- if (grepl("^[0-9]+$", cli$sheet[1])) as.integer(cli$sheet[1]) else cli$sheet[1]
  }
  if (!is.null(cli$smoke)) for (k in names(SMOKE)) cfg[[k]] <- SMOKE[[k]]

  if (identical(cfg$THRESHOLD_RULE, "sens")) cfg$THRESHOLD_RULE <- "sensitivity"
  if (!cfg$THRESHOLD_RULE %in% c("sensitivity", "youden")) {
    stop("THRESHOLD_RULE must be 'sensitivity' or 'youden'.")
  }
  if (is.null(cfg$N_JOBS) || !is.finite(cfg$N_JOBS) || cfg$N_JOBS <= 0) {
    cfg$N_JOBS <- max(1L, parallel::detectCores() - 1L)
  }
  cfg
}

check_packages <- function(models) {
  need <- c("glmnet", "data.table", "jsonlite", "ggplot2", "pROC")
  if ("XGBoost" %in% models) need <- c(need, "xgboost")
  miss <- need[!vapply(need, requireNamespace, logical(1), quietly = TRUE)]
  if (length(miss)) {
    stop("Install missing packages first:\n  install.packages(c(",
         paste(sprintf('"%s"', miss), collapse = ", "), "))")
  }
}


# =============================================================================
# 2) Data
# =============================================================================
make_demo <- function(n = 600, p = 8, prevalence = 0.15, seed = 0) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  colnames(x) <- sprintf("feature_%02d", seq_len(p))
  z <- 1.2 * x[, 1] - 1.0 * x[, 2] + 0.8 * x[, 3] + 0.5 * x[, 4]   # first 4 informative
  lo <- -10; hi <- 5
  for (i in 1:60) {                                               # tune intercept
    mid <- (lo + hi) / 2
    if (mean(plogis(mid + z)) > prevalence) hi <- mid else lo <- mid
  }
  df <- as.data.frame(x)
  df$outcome <- rbinom(n, 1, plogis(mid + z))
  for (cn in tail(colnames(x), 3)) df[[cn]][runif(n) < 0.05] <- NA  # missingness
  df
}

normalize_value <- function(v) {
  if (length(v) == 0 || is.na(v)) return(NA_character_)
  s <- trimws(as.character(v))
  num <- suppressWarnings(as.numeric(s))
  if (!is.na(num)) {
    if (num == floor(num)) return(as.character(as.integer(num)))
    return(as.character(num))
  }
  tolower(s)
}

read_input_file <- function(path, sheet, na_strings) {
  if (!file.exists(path)) stop("Data file does not exist: ", path)
  ext <- tolower(tools::file_ext(path))
  if (ext %in% c("xlsx", "xls")) {
    if (!requireNamespace("readxl", quietly = TRUE)) {
      stop("Reading Excel needs the 'readxl' package: install.packages(\"readxl\")")
    }
    return(as.data.frame(readxl::read_excel(path, sheet = sheet, na = na_strings)))
  }
  if (ext %in% c("csv", "tsv", "txt", "tab")) {
    for (enc in c("UTF-8", "Latin-1")) {
      z <- tryCatch(
        data.table::fread(path, encoding = enc, na.strings = na_strings,
                          data.table = FALSE, check.names = FALSE),
        error = function(e) NULL)
      if (!is.null(z)) return(z)
    }
    stop("Could not read the file; re-save it as 'CSV UTF-8'.")
  }
  stop("Unsupported file type: ", ext)
}

load_data <- function(cfg, demo = FALSE) {
  if (demo) {
    df <- make_demo(seed = cfg$SEED)
    cfg$TARGET <- "outcome"; cfg$POSITIVE_VALUES <- "1"; cfg$PREDICTORS <- NULL
    if (is.null(cfg$BASELINE_FEATURE)) cfg$BASELINE_FEATURE <- "feature_01"
    message("DEMO MODE: synthetic data.")
  } else {
    if (is.null(cfg$DATA_PATH)) stop("No data file. Use --data PATH, DATA_PATH in a config, or --demo.")
    df <- read_input_file(cfg$DATA_PATH, cfg$SHEET, cfg$NA_STRINGS)
  }
  names(df) <- trimws(names(df))
  for (j in seq_along(df)) {                      # whitespace-only strings -> NA
    if (is.character(df[[j]])) df[[j]][grepl("^\\s*$", df[[j]])] <- NA_character_
  }

  target <- cfg$TARGET
  if (!target %in% names(df)) {
    stop("Target column '", target, "' not found.\nFound: ", paste(names(df), collapse = ", "))
  }
  predictors <- cfg$PREDICTORS
  if (is.null(predictors)) predictors <- setdiff(names(df), target)
  miss <- setdiff(predictors, names(df))
  if (length(miss)) stop("Predictor column(s) not found: ", paste(miss, collapse = ", "))
  df <- df[, c(predictors, target), drop = FALSE]

  message("\nDistinct values of outcome '", target, "' (check which one is the positive class):")
  print(table(df[[target]], useNA = "ifany"))
  df <- df[!is.na(df[[target]]), , drop = FALSE]

  pos <- unique(vapply(cfg$POSITIVE_VALUES, normalize_value, character(1)))
  y <- as.integer(vapply(df[[target]], normalize_value, character(1)) %in% pos)
  if (sum(y) == 0) stop("POSITIVE_VALUES matches no row. Set it to the value(s) of the positive class.")
  if (sum(y) == length(y)) stop("All rows are positive; check POSITIVE_VALUES.")

  Xdf <- df[, predictors, drop = FALSE]
  na_before <- colSums(is.na(Xdf))
  for (j in seq_along(Xdf)) Xdf[[j]] <- suppressWarnings(as.numeric(Xdf[[j]]))
  bad <- names(Xdf)[colSums(is.na(Xdf)) > na_before]
  if (length(bad)) {
    stop("Non-numeric entries (text, decimal comma, ...) in: ", paste(bad, collapse = ", "),
         ". Recode / one-hot encode them, or remove them via PREDICTORS.")
  }
  const <- names(Xdf)[vapply(Xdf, function(z) length(unique(z[!is.na(z)])) <= 1, logical(1))]
  for (key in c("BASELINE_FEATURE", "RULE_FEATURE")) {
    if (!is.null(cfg[[key]]) && cfg[[key]] %in% const) stop(key, " '", cfg[[key]], "' is constant or empty.")
  }
  if (length(const)) {
    message("Dropping constant / empty columns: ", paste(const, collapse = ", "))
    Xdf <- Xdf[, setdiff(names(Xdf), const), drop = FALSE]
  }
  for (key in c("BASELINE_FEATURE", "RULE_FEATURE")) {
    if (!is.null(cfg[[key]]) && !cfg[[key]] %in% names(Xdf)) {
      stop(key, " '", cfg[[key]], "' is not among the predictors.")
    }
  }
  list(Xdf = Xdf, y = y, cfg = cfg)
}


# =============================================================================
# 3) Helpers
# =============================================================================
clip01  <- function(p, eps = 1e-6) pmin(pmax(as.numeric(p), eps), 1 - eps)
safe_div <- function(a, b) ifelse(b == 0, NA_real_, a / b)

auc_fast <- function(y, s) {
  ok <- is.finite(y) & is.finite(s)
  y <- as.integer(y[ok]); s <- s[ok]
  n1 <- sum(y == 1); n0 <- sum(y == 0)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  r <- rank(s, ties.method = "average")
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

class_metrics <- function(y, p, yhat) {
  y <- as.integer(y); yhat <- as.integer(yhat); p <- as.numeric(p)
  # counts are coerced to double: integer products overflow to NA for n >~ 220
  tp <- as.double(sum(yhat == 1 & y == 1)); tn <- as.double(sum(yhat == 0 & y == 0))
  fp <- as.double(sum(yhat == 1 & y == 0)); fn <- as.double(sum(yhat == 0 & y == 1))
  sens <- safe_div(tp, tp + fn); spec <- safe_div(tn, tn + fp)
  ppv  <- safe_div(tp, tp + fp); npv  <- safe_div(tn, tn + fn)
  den  <- sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
  mcc  <- if (is.na(den) || den <= 0) NA_real_ else (tp * tn - fp * fn) / den
  c(AUC = auc_fast(y, p), Sensitivity = sens, Specificity = spec, PPV = ppv, NPV = npv,
    MCC = mcc, F1 = safe_div(2 * tp, 2 * tp + fp + fn),
    BalancedAccuracy = (sens + spec) / 2, Brier = mean((p - y)^2))
}

make_stratified_folds <- function(y, K, seed) {
  set.seed(seed)
  y <- as.integer(y)
  idx_pos <- sample(which(y == 1)); idx_neg <- sample(which(y == 0))
  pos_g <- split(idx_pos, rep(seq_len(K), length.out = length(idx_pos)))
  neg_g <- split(idx_neg, rep(seq_len(K), length.out = length(idx_neg)))
  lapply(seq_len(K), function(k) {
    test <- sort(c(pos_g[[as.character(k)]], neg_g[[as.character(k)]]))
    list(train = setdiff(seq_along(y), test), test = test)
  })
}

fit_platt <- function(y, p) {
  y <- as.integer(y); z <- qlogis(clip01(p))
  if (length(unique(y)) < 2L || length(unique(round(z, 12))) < 2L) {
    return(list(constant = clip01(mean(y))))
  }
  fit <- tryCatch(glm(y ~ z, family = binomial()), error = function(e) NULL)
  if (is.null(fit) || any(!is.finite(coef(fit)))) return(list(constant = clip01(mean(y))))
  fit
}

apply_platt <- function(fit, p) {
  if (!is.null(fit$constant)) return(rep(fit$constant, length(p)))
  as.numeric(predict(fit, newdata = data.frame(z = qlogis(clip01(p))), type = "response"))
}

choose_threshold <- function(y, p, rule, target) {
  y <- as.integer(y); p <- as.numeric(p)
  if (rule == "sensitivity") {
    pos <- sort(p[y == 1])
    if (length(pos) == 0) return(0.5)
    k <- floor(length(pos) * (1 - target) + 1e-9) + 1L
    return(as.numeric(pos[min(max(k, 1L), length(pos))]))
  }
  cand <- sort(unique(p)); pos <- p[y == 1]; neg <- p[y == 0]       # Youden's J
  j <- vapply(cand, function(t) mean(pos >= t) + mean(neg < t) - 1, numeric(1))
  as.numeric(cand[which.max(j)])
}


# =============================================================================
# 4) Models. Each fit_* returns list(predict, oof, info, model)
# =============================================================================
fit_baseline_basic <- function(Xtr, ytr, idx) {
  v <- Xtr[, idx]
  med <- median(v, na.rm = TRUE); if (!is.finite(med)) med <- 0
  v[is.na(v)] <- med
  fit <- glm(y ~ x, data = data.frame(y = ytr, x = v), family = binomial())
  function(Xnew) {
    e <- Xnew[, idx]; e[is.na(e)] <- med
    as.numeric(predict(fit, newdata = data.frame(x = e), type = "response"))
  }
}

fit_baseline <- function(Xtr, ytr, inner, ctx) {
  idx <- ctx$baseline_idx
  oof <- rep(NA_real_, length(ytr))
  for (sp in inner) {
    pr <- fit_baseline_basic(Xtr[sp$train, , drop = FALSE], ytr[sp$train], idx)
    oof[sp$test] <- pr(Xtr[sp$test, , drop = FALSE])
  }
  list(predict = fit_baseline_basic(Xtr, ytr, idx), oof = oof, info = list(), model = NULL)
}

# ---- Elastic net (glmnet) ----
make_design_matrix <- function(X) {
  X <- as.data.frame(X)
  medians <- vapply(X, function(z) { m <- median(z, na.rm = TRUE); if (is.finite(m)) m else 0 }, numeric(1))
  out <- X
  for (nm in names(X)) out[[paste0(nm, "_missing")]] <- as.integer(is.na(X[[nm]]))
  for (nm in names(X)) out[[nm]][is.na(out[[nm]])] <- medians[[nm]]
  mat <- as.matrix(out); storage.mode(mat) <- "double"
  center <- colMeans(mat); scale <- apply(mat, 2, sd)
  scale[!is.finite(scale) | scale == 0] <- 1
  list(x = sweep(sweep(mat, 2, center, "-"), 2, scale, "/"),
       medians = medians, center = center, scale = scale, names = colnames(mat))
}

apply_design_matrix <- function(X, prep) {
  out <- as.data.frame(X)
  orig <- names(prep$medians)
  for (nm in orig) out[[paste0(nm, "_missing")]] <- as.integer(is.na(out[[nm]]))
  for (nm in orig) out[[nm]][is.na(out[[nm]])] <- prep$medians[[nm]]
  mat <- as.matrix(out[, prep$names, drop = FALSE]); storage.mode(mat) <- "double"
  sweep(sweep(mat, 2, prep$center, "-"), 2, prep$scale, "/")
}

fit_enet_model <- function(Xtr, ytr, l1, C, seed) {
  prep <- make_design_matrix(Xtr)
  # sklearn's C multiplies the SUMMED loss; glmnet penalises the MEAN loss, so
  # the equivalent glmnet penalty is lambda = 1 / (C * n).
  lambda <- 1 / (C * nrow(Xtr))
  set.seed(seed)
  fit <- glmnet::glmnet(x = prep$x, y = ytr, family = "binomial", alpha = l1,
                        lambda = lambda, standardize = FALSE, intercept = TRUE)
  list(predict = function(Xnew) {
         as.numeric(predict(fit, newx = apply_design_matrix(Xnew, prep),
                            type = "response", s = lambda))
       },
       model = fit, prep = prep, l1 = l1, C = C, lambda = lambda)
}

enet_beta <- function(m) {                       # coefficients on the standardised scale
  b <- as.numeric(coef(m$model, s = m$lambda))
  names(b) <- c("(Intercept)", m$prep$names)
  b[-1]
}

fit_enet <- function(Xtr, ytr, inner, ctx) {
  cfg <- ctx$cfg; best <- NULL
  for (l1 in cfg$ENET_L1_RATIOS) for (C in cfg$ENET_CS) {
    oof <- rep(NA_real_, length(ytr))
    for (sp in inner) {
      f <- fit_enet_model(Xtr[sp$train, , drop = FALSE], ytr[sp$train], l1, C, cfg$SEED)
      oof[sp$test] <- f$predict(Xtr[sp$test, , drop = FALSE])
    }
    pp <- clip01(oof)
    ll <- -mean(ytr * log(pp) + (1 - ytr) * log(1 - pp))
    if (is.null(best) || ll < best$ll) best <- list(ll = ll, l1 = l1, C = C, oof = oof)
  }
  final <- fit_enet_model(Xtr, ytr, best$l1, best$C, cfg$SEED)
  list(predict = final$predict, oof = best$oof,
       info = list(enet_l1_ratio = best$l1, enet_C = best$C), model = final)
}

# ---- XGBoost (optional) ----
make_xgb_grid <- function(cfg, n_pos, n_neg) {
  ratio <- n_neg / n_pos
  spw <- sort(unique(c(1, round(sqrt(ratio), 2), round(ratio, 2))))
  grid <- expand.grid(max_depth = c(1, 2, 3), min_child_weight = c(1, 5), subsample = 0.8,
                      colsample_bytree = c(0.6, 1.0), reg_lambda = c(1, 10),
                      scale_pos_weight = spw, nrounds = c(50, 150, 300), learning_rate = 0.05,
                      KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  set.seed(cfg$SEED)
  grid[sample(seq_len(nrow(grid)), min(cfg$N_XGB_CONFIGS, nrow(grid))), , drop = FALSE]
}

fit_xgb_once <- function(Xtr, ytr, cfgrow, seed) {
  set.seed(seed)
  dtrain <- xgboost::xgb.DMatrix(data = as.matrix(Xtr), label = ytr, missing = NA)
  params <- list(objective = "binary:logistic", eval_metric = "logloss",
                 max_depth = as.integer(cfgrow$max_depth), min_child_weight = cfgrow$min_child_weight,
                 subsample = cfgrow$subsample, colsample_bytree = cfgrow$colsample_bytree,
                 reg_lambda = cfgrow$reg_lambda, scale_pos_weight = cfgrow$scale_pos_weight,
                 eta = cfgrow$learning_rate)
  fit <- xgboost::xgb.train(params = params, data = dtrain, nrounds = as.integer(cfgrow$nrounds),
                            verbose = 0, nthread = 1)
  list(predict = function(Xnew) {
         as.numeric(predict(fit, xgboost::xgb.DMatrix(data = as.matrix(Xnew), missing = NA)))
       },
       model = fit)
}

fit_xgb <- function(Xtr, ytr, inner, ctx) {
  seed <- ctx$cfg$SEED; grid <- ctx$xgb_grid
  best_auc <- -Inf; best <- NULL
  for (i in seq_len(nrow(grid))) {
    cr <- grid[i, , drop = FALSE]
    oof <- rep(NA_real_, length(ytr))
    for (sp in inner) {
      f <- fit_xgb_once(Xtr[sp$train, , drop = FALSE], ytr[sp$train], cr, seed)
      oof[sp$test] <- f$predict(Xtr[sp$test, , drop = FALSE])
    }
    a <- auc_fast(ytr, oof)
    if (is.finite(a) && a > best_auc) { best_auc <- a; best <- list(config = cr, oof = oof) }
  }
  if (is.null(best)) stop("XGBoost tuning failed: no valid inner-CV AUC.")
  final <- fit_xgb_once(Xtr, ytr, best$config, seed)
  info <- as.list(best$config); names(info) <- paste0("xgb_", names(info))
  list(predict = final$predict, oof = best$oof, info = info, model = final$model)
}

xgb_contrib <- function(model, X) {
  # exact TreeSHAP (log-odds) from xgboost; the last column is the bias term
  cm <- as.matrix(predict(model, xgboost::xgb.DMatrix(as.matrix(X), missing = NA),
                          predcontrib = TRUE))
  cm[, seq_len(ncol(cm) - 1), drop = FALSE]
}

FIT <- list(Baseline = fit_baseline, ElasticNet = fit_enet, XGBoost = fit_xgb)


# =============================================================================
# 5) One outer fold (may run in a worker process)
# =============================================================================
run_task <- function(task, X, y, ctx) {
  cfg <- ctx$cfg; r <- task$r; k <- task$k
  tr <- task$train; te <- task$test
  Xtr <- X[tr, , drop = FALSE]; ytr <- y[tr]; Xte <- X[te, , drop = FALSE]
  inner <- make_stratified_folds(ytr, cfg$INNER_K, cfg$SEED * 1000 + r * 10 + k)
  out <- list()
  for (m in ctx$models) {
    res <- FIT[[m]](Xtr, ytr, inner, ctx)
    cal <- fit_platt(ytr, res$oof)                                   # inner OOF only
    thr <- choose_threshold(ytr, apply_platt(cal, res$oof), cfg$THRESHOLD_RULE, cfg$TARGET_SENS)
    p_te <- apply_platt(cal, res$predict(Xte))                       # outer test used once
    out[[m]] <- list(p = p_te, yhat = as.integer(p_te >= thr), thr = thr, info = res$info)
    if (m == "XGBoost") out[[m]]$shap <- colMeans(abs(xgb_contrib(res$model, Xte)), na.rm = TRUE)
  }
  list(r = r, k = k, test = te, out = out)
}

calib_stats <- function(y, p) {
  z <- qlogis(clip01(p))
  fit <- tryCatch(glm(y ~ z, family = binomial()), error = function(e) NULL)
  slope <- if (is.null(fit)) NA_real_ else coef(fit)[["z"]]
  citl <- tryCatch(uniroot(function(a) sum(y - plogis(a + z)), c(-10, 10))$root,
                   error = function(e) NA_real_)
  c(slope, citl)
}


# =============================================================================
# 6) Main
# =============================================================================
main <- function(args = commandArgs(trailingOnly = TRUE)) {
  cli <- parse_cli(args)
  cfg <- build_config(cli)
  demo <- !is.null(cli$demo)

  models <- ALL_MODELS[ALL_MODELS %in% cfg$MODELS]
  unsupported <- setdiff(cfg$MODELS, ALL_MODELS)
  if (length(unsupported)) message("Not available in the R version, skipped: ", paste(unsupported, collapse = ", "))
  if (demo && is.null(cfg$BASELINE_FEATURE)) cfg$BASELINE_FEATURE <- "feature_01"
  if ("Baseline" %in% models && is.null(cfg$BASELINE_FEATURE)) {
    message("No BASELINE_FEATURE given: skipping the Baseline model.")
    models <- setdiff(models, "Baseline")
  }
  if (!length(models)) stop("No models to run.")
  check_packages(models)

  dir.create(cfg$OUT_DIR, recursive = TRUE, showWarnings = FALSE)
  out_file <- function(name) file.path(cfg$OUT_DIR, name)
  t0 <- proc.time()[["elapsed"]]

  dat <- load_data(cfg, demo = demo)
  cfg <- dat$cfg
  Xdf <- dat$Xdf; y <- dat$y
  feat <- names(Xdf)
  X <- as.matrix(Xdf); storage.mode(X) <- "double"
  n <- length(y); n_pos <- sum(y == 1); n_neg <- n - n_pos
  message(sprintf("\nN = %d | positives = %d (%.1f%%) | negatives = %d | predictors = %d",
                  n, n_pos, 100 * n_pos / n, n_neg, length(feat)))
  message("Predictors: ", paste(feat, collapse = ", "))

  data.table::fwrite(data.frame(variable = feat,
                                pct_missing = round(100 * colMeans(is.na(Xdf)), 1)),
                     out_file("data_audit_missingness.csv"))

  ctx <- list(cfg = cfg, models = models,
              baseline_idx = if (!is.null(cfg$BASELINE_FEATURE)) match(cfg$BASELINE_FEATURE, feat) else NA_integer_,
              xgb_grid = if ("XGBoost" %in% models) make_xgb_grid(cfg, n_pos, n_neg) else NULL)
  R <- cfg$OUTER_REPEATS
  message("Models: ", paste(models, collapse = ", "))
  message(sprintf("Nested CV: %d repeats x %d outer folds, inner %d folds",
                  R, cfg$OUTER_K, cfg$INNER_K))

  # ---------------- outer CV (optionally parallel) ----------------
  tasks <- list()
  for (r in seq_len(R)) {
    outer <- make_stratified_folds(y, cfg$OUTER_K, cfg$SEED + r - 1)
    for (k in seq_len(cfg$OUTER_K)) {
      tasks[[length(tasks) + 1L]] <- list(r = r, k = k, train = outer[[k]]$train, test = outer[[k]]$test)
    }
  }
  if (cfg$N_JOBS > 1 && length(tasks) > 1) {
    message("Running ", length(tasks), " outer folds on ", cfg$N_JOBS, " workers...")
    cl <- parallel::makeCluster(min(cfg$N_JOBS, length(tasks)))
    on.exit(parallel::stopCluster(cl), add = TRUE)
    parallel::clusterExport(cl, ls(envir = .GlobalEnv), envir = .GlobalEnv)
    results <- parallel::parLapplyLB(cl, tasks, function(t) run_task(t, X, y, ctx))
  } else {
    results <- lapply(seq_along(tasks), function(i) {
      message(sprintf("  repeat %d, fold %d", tasks[[i]]$r, tasks[[i]]$k))
      run_task(tasks[[i]], X, y, ctx)
    })
  }

  P  <- setNames(lapply(models, function(m) matrix(NA_real_, n, R)), models)
  YH <- setNames(lapply(models, function(m) matrix(NA_integer_, n, R)), models)
  fold_rows <- list(); shap_rows <- list()
  for (res in results) {
    for (m in models) {
      P[[m]][res$test, res$r]  <- res$out[[m]]$p
      YH[[m]][res$test, res$r] <- res$out[[m]]$yhat
      fold_rows[[length(fold_rows) + 1L]] <- c(
        list(repeat_id = res$r, fold = res$k, model = m, threshold = res$out[[m]]$thr),
        res$out[[m]]$info)
    }
    if (!is.null(res$out$XGBoost)) {
      shap_rows[[length(shap_rows) + 1L]] <- data.frame(
        repeat_id = res$r, fold = res$k, feature = feat,
        mean_abs_shap = as.numeric(res$out$XGBoost$shap))
    }
  }

  # ---------------- performance ----------------
  mor <- function(idx, m) {
    vals <- sapply(seq_len(R), function(r) class_metrics(y[idx], P[[m]][idx, r], YH[[m]][idx, r]))
    if (is.null(dim(vals))) vals <- matrix(vals, nrow = length(METRICS))
    vals
  }
  M_all <- setNames(lapply(models, function(m) mor(seq_len(n), m)), models)
  point <- lapply(M_all, rowMeans, na.rm = TRUE)

  data.table::fwrite(data.table::rbindlist(lapply(models, function(m) {
    data.frame(Model = m, Repeat = seq_len(R), t(M_all[[m]]), row.names = NULL)
  })), out_file("performance_by_repeat.csv"))

  message("\nBootstrap (", cfg$B_BOOT, " resamples)...")
  set.seed(cfg$SEED + 999)
  boot <- array(NA_real_, dim = c(cfg$B_BOOT, length(METRICS), length(models)),
                dimnames = list(NULL, METRICS, models))
  for (b in seq_len(cfg$B_BOOT)) {
    idx <- sample.int(n, n, replace = TRUE)
    for (m in models) boot[b, , m] <- rowMeans(mor(idx, m), na.rm = TRUE)
  }
  q <- function(z, p) as.numeric(quantile(z, p, na.rm = TRUE))

  summ <- data.table::rbindlist(lapply(models, function(m) {
    data.table::rbindlist(lapply(seq_along(METRICS), function(i) data.frame(
      Model = m, Metric = METRICS[i], Estimate = point[[m]][i],
      Lower95 = q(boot[, i, m], 0.025), Upper95 = q(boot[, i, m], 0.975),
      MinOverRepeats = min(M_all[[m]][i, ], na.rm = TRUE),
      MedianOverRepeats = median(M_all[[m]][i, ], na.rm = TRUE),
      MaxOverRepeats = max(M_all[[m]][i, ], na.rm = TRUE))))
  }))
  data.table::fwrite(summ, out_file("performance_summary.csv"))

  diffs <- list()                                      # every pair, later minus earlier
  for (ja in seq_along(models)) for (jb in seq_len(ja - 1)) {
    a <- models[ja]; b <- models[jb]
    for (mt in c("AUC", "Brier")) {
      i <- match(mt, METRICS); d <- boot[, i, a] - boot[, i, b]
      diffs[[length(diffs) + 1L]] <- data.frame(
        Comparison = paste(a, "minus", b), Metric = mt,
        Difference = point[[a]][i] - point[[b]][i], Lower95 = q(d, 0.025), Upper95 = q(d, 0.975))
    }
  }
  if (length(diffs)) data.table::fwrite(data.table::rbindlist(diffs), out_file("model_differences.csv"))

  # ---------------- simple threshold rules (optional) ----------------
  rule_v <- rule_y <- NULL
  if (!is.null(cfg$RULE_FEATURE) && length(cfg$RULE_CUTOFFS)) {
    v_all <- X[, match(cfg$RULE_FEATURE, feat)]; keep <- !is.na(v_all)
    rule_y <- y[keep]; rule_v <- v_all[keep]
    set.seed(cfg$SEED + 4242)
    rboot <- replicate(cfg$B_BOOT, sample.int(length(rule_y), length(rule_y), replace = TRUE), simplify = FALSE)
    rows <- list()
    for (cut in cfg$RULE_CUTOFFS) {
      rule_m <- function(ix) class_metrics(rule_y[ix], rep(0, length(ix)), as.integer(rule_v[ix] > cut))
      est <- rule_m(seq_along(rule_y)); bs <- sapply(rboot, rule_m)
      for (mt in c("Sensitivity", "Specificity", "PPV", "NPV", "MCC", "F1", "BalancedAccuracy")) {
        i <- match(mt, METRICS)
        rows[[length(rows) + 1L]] <- data.frame(
          Rule = paste0(cfg$RULE_FEATURE, " > ", format(cut)), Metric = mt,
          Estimate = est[i], Lower95 = q(bs[i, ], 0.025), Upper95 = q(bs[i, ], 0.975))
      }
    }
    ab <- vapply(rboot, function(ix) auc_fast(rule_y[ix], rule_v[ix]), numeric(1))
    rows[[length(rows) + 1L]] <- data.frame(
      Rule = paste(cfg$RULE_FEATURE, "as continuous score"), Metric = "AUC",
      Estimate = auc_fast(rule_y, rule_v), Lower95 = q(ab, 0.025), Upper95 = q(ab, 0.975))
    data.table::fwrite(data.table::rbindlist(rows), out_file("simple_rules_performance.csv"))
  }

  # ---------------- calibration & ROC ----------------
  data.table::fwrite(data.table::rbindlist(lapply(models, function(m) {
    v <- sapply(seq_len(R), function(r) calib_stats(y, P[[m]][, r]))
    data.frame(Model = m, CalibrationSlope = mean(v[1, ], na.rm = TRUE),
               CalibrationInTheLarge = mean(v[2, ], na.rm = TRUE))
  })), out_file("calibration_summary.csv"))

  pbar <- setNames(lapply(models, function(m) rowMeans(P[[m]], na.rm = TRUE)), models)

  cal_data <- data.table::rbindlist(lapply(models, function(m) {
    tmp <- data.frame(p = pbar[[m]], y = y,
                      q = cut(rank(pbar[[m]], ties.method = "random"), breaks = 10, labels = FALSE))
    g <- aggregate(cbind(p, y) ~ q, data = tmp, FUN = mean); g$model <- m; g
  }))
  lim <- max(0.01, cal_data$p, cal_data$y, na.rm = TRUE)
  ggplot2::ggsave(out_file("calibration_plot.png"),
    ggplot2::ggplot(cal_data, ggplot2::aes(p, y, group = model, linetype = model)) +
      ggplot2::geom_line() + ggplot2::geom_point() +
      ggplot2::geom_abline(intercept = 0, slope = 1, linetype = "dashed") +
      ggplot2::coord_equal(xlim = c(0, lim), ylim = c(0, lim)) +
      ggplot2::labs(x = "Predicted probability (decile mean)", y = "Observed proportion",
                    title = "Calibration (out-of-fold, recalibrated)") +
      ggplot2::theme_minimal(), width = 6, height = 6, dpi = 300, bg = "white")

  roc_df <- function(resp, pred, lab) {
    ro <- pROC::roc(response = resp, predictor = pred, quiet = TRUE, direction = "<")
    data.frame(fpr = 1 - ro$specificities, tpr = ro$sensitivities,
               model = sprintf("%s (AUC %.2f)", lab, as.numeric(pROC::auc(ro))))
  }
  roc_data <- data.table::rbindlist(c(
    lapply(models, function(m) roc_df(y, pbar[[m]], m)),
    if (!is.null(rule_v)) list(roc_df(rule_y, rule_v, paste(cfg$RULE_FEATURE, "alone")))))
  ggplot2::ggsave(out_file("roc_plot.png"),
    ggplot2::ggplot(roc_data, ggplot2::aes(fpr, tpr, linetype = model)) +
      ggplot2::geom_line() + ggplot2::geom_abline(intercept = 0, slope = 1, linetype = "dashed") +
      ggplot2::coord_equal() +
      ggplot2::labs(x = "1 - Specificity", y = "Sensitivity", title = "ROC (out-of-fold)") +
      ggplot2::theme_minimal(), width = 6.5, height = 6, dpi = 300, bg = "white")

  # ---------------- thresholds / hyper-parameters ----------------
  fl <- data.table::rbindlist(fold_rows, fill = TRUE)
  data.table::fwrite(fl, out_file("per_fold_thresholds_and_hyperparameters.csv"))
  data.table::fwrite(fl[, .(median = median(threshold, na.rm = TRUE),
                            min = min(threshold, na.rm = TRUE),
                            max = max(threshold, na.rm = TRUE)), by = model],
                     out_file("threshold_summary.csv"))
  if (isTRUE(cfg$WRITE_PATIENT_LEVEL)) {
    pred_df <- data.frame(row = seq_len(n), outcome = y)
    for (m in models) pred_df[[m]] <- pbar[[m]]
    data.table::fwrite(pred_df, out_file("row_level_oof_predictions.csv"))
  }

  # ---------------- SHAP stability across outer folds (XGBoost) ----------------
  if (length(shap_rows)) {
    sh <- data.table::rbindlist(shap_rows)
    sh[, rank := data.table::frank(-mean_abs_shap, ties.method = "average"), by = .(repeat_id, fold)]
    imp <- sh[, .(mean_abs_shap = mean(mean_abs_shap, na.rm = TRUE),
                  sd_across_folds = sd(mean_abs_shap, na.rm = TRUE),
                  median_rank = median(rank, na.rm = TRUE),
                  prop_in_top3 = mean(rank <= 3, na.rm = TRUE)), by = feature]
    data.table::setorder(imp, -mean_abs_shap)
    data.table::fwrite(imp, out_file("shap_importance_stability.csv"))
  }

  # ---------------- final models on ALL data (interpretation only) ----------------
  inner_all <- make_stratified_folds(y, cfg$INNER_K, cfg$SEED + 7)
  final <- list()
  for (m in intersect(c("XGBoost", "ElasticNet"), models)) final[[m]] <- FIT[[m]](X, y, inner_all, ctx)

  sv <- NULL; sv_model <- "none"
  if ("ElasticNet" %in% names(final)) {
    fe <- final$ElasticNet; em <- fe$model
    beta <- enet_beta(em)
    set.seed(cfg$SEED + 31)
    cb <- t(replicate(cfg$B_COEF, {
      ix <- sample.int(n, n, replace = TRUE)
      if (sum(y[ix]) == 0) rep(NA_real_, length(beta)) else
        enet_beta(fit_enet_model(X[ix, , drop = FALSE], y[ix], em$l1, em$C, cfg$SEED))
    }))
    lo <- apply(cb, 2, q, p = 0.025); hi <- apply(cb, 2, q, p = 0.975)
    sc <- em$prep$scale[names(beta)]
    data.table::fwrite(data.frame(
      variable = names(beta), coef_per_SD = beta,
      coef_per_SD_lo95 = lo, coef_per_SD_hi95 = hi,
      odds_ratio_per_SD = exp(beta), odds_ratio_per_SD_lo95 = exp(lo), odds_ratio_per_SD_hi95 = exp(hi),
      coef_per_unit = beta / sc, odds_ratio_per_unit = exp(beta / sc), row.names = NULL),
      out_file("elasticnet_final_coefficients.csv"))
    # exact linear SHAP (log-odds) = coefficient x standardised value
    Z <- apply_design_matrix(X, em$prep)
    sv_enet <- sweep(Z[, feat, drop = FALSE], 2, beta[feat], "*")
    sv <- sv_enet; sv_model <- "ElasticNet"
  }
  if ("XGBoost" %in% names(final)) {          # XGBoost overrides: primary SHAP source
    sv <- xgb_contrib(final$XGBoost$model, X); colnames(sv) <- feat; sv_model <- "XGBoost"
  }

  # ---------------- row-level SHAP in long format (KEEP PRIVATE) ----------------
  bdir <- file.path(cfg$OUT_DIR, "_local_only")
  dir.create(bdir, showWarnings = FALSE, recursive = TRUE)
  if (!is.null(sv)) {
    data.table::fwrite(data.frame(
      row = rep(seq_len(n), times = length(feat)), feature = rep(feat, each = n),
      feature_value = as.vector(X), shap_value = as.vector(sv)),
      file.path(bdir, "shap_values_long.csv"))
  }
  writeLines(c("shap_values_long.csv contains row-level data (predictors + SHAP values).",
               "Keep it private; do NOT upload or commit it.",
               paste("SHAP source model:", sv_model)), file.path(bdir, "README.txt"))

  # ---------------- text summary ----------------
  fmt <- function(m, mt) {
    r <- summ[Model == m & Metric == mt]
    sprintf("%.3f (95%% CI %.3f-%.3f)", r$Estimate[1], r$Lower95[1], r$Upper95[1])
  }
  lines <- c(
    sprintf("N = %d; positives = %d (%.1f%%); negatives = %d; predictors = %d",
            n, n_pos, 100 * n_pos / n, n_neg, length(feat)),
    sprintf("Design: %d x %d-fold stratified outer CV, %d-fold inner CV, %d bootstrap resamples",
            R, cfg$OUTER_K, cfg$INNER_K, cfg$B_BOOT),
    paste0("Threshold rule: ", cfg$THRESHOLD_RULE,
           if (cfg$THRESHOLD_RULE == "sensitivity")
             sprintf(" (target sensitivity %.2f on inner out-of-fold predictions)", cfg$TARGET_SENS) else ""),
    "")
  for (m in models) {
    lines <- c(lines, paste0("== ", m),
      paste0("  AUC ", fmt(m, "AUC"), " | Sens ", fmt(m, "Sensitivity"), " | Spec ", fmt(m, "Specificity")),
      paste0("  PPV ", fmt(m, "PPV"), " | NPV ", fmt(m, "NPV"), " | MCC ", fmt(m, "MCC")),
      paste0("  Brier ", fmt(m, "Brier")))
  }
  writeLines(lines, out_file("results_summary.txt"), useBytes = TRUE)
  writeLines(c(paste("R", getRversion()), paste("Platform", R.version$platform),
               vapply(c("glmnet", "xgboost", "data.table", "pROC", "ggplot2"), function(p)
                 if (requireNamespace(p, quietly = TRUE)) paste(p, as.character(packageVersion(p))) else paste(p, "(not installed)"),
                 character(1))), out_file("session_info.txt"))
  jsonlite::write_json(cfg, out_file("config_used.json"), auto_unbox = TRUE, pretty = TRUE, null = "null")

  cat("\n", paste(lines, collapse = "\n"), "\n\nFinished in ",
      sprintf("%.1f", (proc.time()[["elapsed"]] - t0) / 60), " minutes. Outputs are in '",
      cfg$OUT_DIR, "/'.\n", sep = "")
  invisible(NULL)
}

# Run only when executed as a script (Rscript), not when source()d
if (sys.nframe() == 0L) main()
