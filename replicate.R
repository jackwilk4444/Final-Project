#!/usr/bin/env Rscript
# BUAN / ECON 381 project: R replication script.
#
# Re-estimates every model on the page from the cleaned CSV files and the partition files that the page
# exports (data/partition_*_seed10.csv), then prints each number next to the value the page shows and
# flags any difference beyond 3 significant digits. Base R only (no packages needed).
#
# Usage:   Rscript replicate.R            or   Rscript replicate.R path/to/data   (default: current folder, ../data or ./data)
# Every step mirrors the page and replicate.py: standardization with the n-1 standard deviation computed
# on training rows, the same tie rules, and the fold assignment read from the partition file.

args <- commandArgs(trailingOnly = TRUE)
cands <- c(if (length(args) >= 1) args[1], ".", file.path("..", "data"), "data")
DATA <- Filter(function(d) file.exists(file.path(d, "airbnb_sd_clean.csv")), cands)[1]
if (is.na(DATA)) stop("Could not find airbnb_sd_clean.csv. Pass the folder that holds the CSV files as the first argument.")

# ---------------------------------------------------------------- values printed by the page at seed 10, 70% training, K = 5
PAGE <- list(`reg` = list(`Degree 1` = list(`ins` = 180.63082610414486, `cv` = 180.61415017493707, `ho` = 176.48331087338397), `Degree 2` = list(`ins` = 180.50370942573835, `cv` = 180.53402398326827, `ho` = 176.68742902566933), `Degree 3` = list(`ins` = 179.05458995794146, `cv` = 179.17595035880163, `ho` = 174.84877399222006), `Degree 4` = list(`ins` = 178.14061511810763, `cv` = 178.26416400758285, `ho` = 173.76014351545925), `Spline` = list(`ins` = 177.9525670936811, `cv` = 178.08722419475885, `ho` = 173.93632024994577), `Linear multivariate` = list(`ins` = 169.2051169938007, `cv` = 169.71412723853834, `ho` = 164.6798188996066), `kNN k=10` = list(`ins` = 152.25934456943406, `cv` = 169.12267653723438, `ho` = 162.28615013544177)), `polybeta` = list(c(343.1182, 174.4836), c(338.8785, 170.2174, 4.2404), c(324.7176, 178.0636, 24.6596, -6.2183), c(322.9369, 202.4273, 29.6061, -19.4567, 2.224)), `splknots` = c(1.0, 2.0, 3.0), `splbeta` = c(146.6206, -17.2241, 555.2456, -1056.0862, 502.2437), `mvbeta` = c(343.1182, 109.8259, 55.951, -42.6089, -22.8441, 12.4108, -0.5586, -22.8552, -10.9818), `best` = 4.0, `cls` = list(`M1 Linear probability` = list(`insacc` = 0.722753346080306, `insauc` = 0.7512736660929412, `cvacc` = 0.7235181644359464, `cvauc` = 0.7428393618307692, `hoacc` = 0.7107142857142857, `hoauc` = 0.7366471245419268, `TN` = 754.0, `FP` = 3.0, `FN` = 321.0, `TP` = 42.0), `M2 Logit` = list(`insacc` = 0.7502868068833652, `insauc` = 0.755820930781955, `cvacc` = 0.7437858508604207, `cvauc` = 0.7493153162182841, `hoacc` = 0.7428571428571429, `hoauc` = 0.7401989148116204, `TN` = 707.0, `FP` = 50.0, `FN` = 238.0, `TP` = 125.0), `M3 Probit` = list(`insacc` = 0.7521988527724666, `insauc` = 0.7539755661300679, `cvacc` = 0.7418738049713194, `cvauc` = 0.7470396600017208, `hoacc` = 0.7339285714285714, `hoauc` = 0.7405009625497192, `TN` = 717.0, `FP` = 40.0, `FN` = 258.0, `TP` = 105.0), `M4 Classification tree` = list(`insacc` = 0.7743785850860421, `insauc` = 0.777564037663258, `cvacc` = 0.7564053537284895, `cvauc` = 0.7456197669371097, `hoacc` = 0.74375, `hoauc` = 0.74694768023698, `TN` = 710.0, `FP` = 47.0, `FN` = 240.0, `TP` = 123.0)), `clsbeta` = list(c(0.3174, -0.12586, 0.03017, 0.03363, 0.03495, -0.04685, 0.14606, 0.03641, 0.04979, 0.02997, 0.03812), c(-1.01481, -1.18292, 0.15864, 0.37838, 0.26411, -0.33478, 0.82875, 0.25044, 0.33294, 0.18495, 0.24524), c(-0.57433, -0.55052, 0.05355, 0.17919, 0.14205, -0.17611, 0.45896, 0.1461, 0.19129, 0.10607, 0.14291)), `iters` = c(1.0, 7.0, 19.0), `clssel` = 4.0, `p4` = list(`poly ridge` = list(`tuned` = 0.001, `before` = 173.7601, `after` = 173.7985, `zeros` = 0.0), `poly lasso` = list(`tuned` = 0.13, `before` = 173.7601, `after` = 173.7769, `zeros` = 0.0), `spline` = list(`tuned` = 2.0, `before` = 173.9363, `after` = 173.9341, `zeros` = 0.0), `mv ridge` = list(`tuned` = 0.016, `before` = 164.6798, `after` = 164.6195, `zeros` = 0.0), `mv lasso` = list(`tuned` = 1.41, `before` = 164.6798, `after` = 164.6535, `zeros` = 1.0), `knn` = list(`tuned` = 100.0, `before` = 162.2862, `after` = 157.8072, `zeros` = 0.0)), `p8` = list(`M1 Linear probability ridge` = list(`tuned` = 0.00086, `before` = 0.7107, `acc` = 0.7107, `aucbefore` = 0.7366, `auc` = 0.7365, `zeros` = 0.0), `M1 Linear probability lasso` = list(`tuned` = 0.0, `before` = 0.7107, `acc` = 0.7107, `aucbefore` = 0.7366, `auc` = 0.7366, `zeros` = 0.0), `M2 Logit ridge` = list(`tuned` = 0.00086, `before` = 0.7429, `acc` = 0.7375, `aucbefore` = 0.7402, `auc` = 0.7394, `zeros` = 0.0), `M2 Logit lasso` = list(`tuned` = 0.0012, `before` = 0.7429, `acc` = 0.7375, `aucbefore` = 0.7402, `auc` = 0.7383, `zeros` = 0.0), `M3 Probit ridge` = list(`tuned` = 0.00086, `before` = 0.7339, `acc` = 0.7357, `aucbefore` = 0.7405, `auc` = 0.74, `zeros` = 0.0), `M3 Probit lasso` = list(`tuned` = 0.00046, `before` = 0.7339, `acc` = 0.7339, `aucbefore` = 0.7405, `auc` = 0.7399, `zeros` = 0.0), `tree` = list(`tuned` = 4.0, `before` = 0.7438, `acc` = 0.7438, `aucbefore` = 0.7469, `auc` = 0.7469, `zeros` = 0.0)))

out <- list()
check <- function(label, mine, page, rel = 1e-3) {
  s3 <- function(v) signif(v, 3)
  ok <- (s3(mine) == s3(page)) || abs(mine - page) <= rel * max(abs(page), 1e-12) || abs(mine - page) < 5e-5
  out[[length(out) + 1]] <<- list(label = label, mine = mine, page = page, ok = ok); invisible(ok)
}
check_lam <- function(label, mine, page) {          # tuning values are printed rounded, so compare within 5%
  ok <- if (page == 0) mine == 0 else abs(mine - page) <= 0.05 * abs(page)
  out[[length(out) + 1]] <<- list(label = label, mine = mine, page = page, ok = ok); invisible(ok)
}

# ---------------------------------------------------------------- shared tools
std_fit <- function(X) { mu <- colMeans(X); sd <- apply(X, 2, sd); sd[!is.finite(sd) | sd == 0] <- 1; list(mu = mu, sd = sd) }
std_apply <- function(X, s) sweep(sweep(X, 2, s$mu), 2, s$sd, "/")
soft <- function(v, t) sign(v) * max(abs(v) - t, 0)
load_data <- function(name, part) {
  d <- read.csv(file.path(DATA, name)); d <- d[order(d$row_id), ]
  p <- read.csv(file.path(DATA, part)); p <- p[order(p$row_id), ]
  stopifnot(all(d$row_id == p$row_id))
  tr <- which(p$set == "train"); ho <- which(p$set == "holdout"); K <- max(p$fold, na.rm = TRUE)
  list(d = d, tr = tr, ho = ho, folds = lapply(1:K, function(j) tr[p$fold[tr] == j]))
}
others <- function(folds, j) unlist(folds[-j])

# ================================================================= TASK 1: REGRESSION
A <- load_data("airbnb_sd_clean.csv", "partition_airbnb_seed10.csv"); air <- A$d
Y <- air$price_usd; RID <- air$row_id; X <- as.numeric(air$bedrooms)
NUM <- c("bedrooms", "accommodates", "minimum_nights", "number_of_reviews", "review_scores_rating")
M <- cbind(as.matrix(air[, NUM]), sapply(c("Hotel room", "Private room", "Shared room"), function(r) as.numeric(air$room_type == r)))
rmse <- function(idx, pred) sqrt(mean((Y[idx] - pred)^2))
ols <- function(F, y) solve(crossprod(F), crossprod(F, y))[, 1]

poly_fit <- function(d) function(tr) {
  mx <- mean(X[tr]); sx <- sd(X[tr]); f <- function(x) sapply(0:d, function(k) ((x - mx) / sx)^k)
  b <- ols(f(X[tr]), Y[tr]); list(beta = b, pred = function(idx) drop(f(X[idx]) %*% b))
}
spline_fit <- function(m) function(tr) {
  mx <- mean(X[tr]); sx <- sd(X[tr]); zs <- (X[tr] - mx) / sx; lo <- min(zs); hi <- max(zs)
  inner <- sort(unique(quantile(zs, (1:m) / (m + 1), names = FALSE, type = 7))); inner <- inner[inner > lo & inner < hi]
  xi <- c(lo, inner, hi); K <- length(xi); pos <- function(v) pmax(v, 0)
  d <- function(k, z) (pos(z - xi[k])^3 - pos(z - xi[K])^3) / (xi[K] - xi[k])
  f <- function(x) { z <- (x - mx) / sx; cbind(1, z, if (K > 2) sapply(1:(K - 2), function(k) d(k, z) - d(K - 1, z))) }
  b <- ols(f(X[tr]), Y[tr]); list(beta = b, knots = inner * sx + mx, pred = function(idx) drop(f(X[idx]) %*% b))
}
mv_fit <- function(tr) {
  s <- std_fit(M[tr, ]); F <- function(idx) cbind(1, std_apply(M[idx, , drop = FALSE], s))
  b <- ols(F(tr), Y[tr]); list(beta = b, pred = function(idx) drop(F(idx) %*% b))
}
KG <- c(1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300)
neighbours <- function(trn, qs, kmax = 300) {      # prices of the kmax nearest training rows; distance rounded to 9 decimals, ties to the smaller row_id
  s <- std_fit(M[trn, ]); T <- std_apply(M[trn, ], s); Q <- std_apply(M[qs, , drop = FALSE], s); rid <- RID[trn]; yt <- Y[trn]
  t(sapply(seq_len(nrow(Q)), function(i) {
    d <- rowSums(sweep(T, 2, Q[i, ])^2); d <- floor(d * 1e9 + 0.5) / 1e9
    yt[order(d, rid)[1:kmax]]
  }))
}
knn_err <- function(Ys, qs) sapply(KG, function(k) sqrt(mean((Y[qs] - rowMeans(Ys[, 1:k, drop = FALSE]))^2)))
eval_model <- function(fit, tr, folds, ho) {
  f <- fit(tr); cvs <- sapply(seq_along(folds), function(j) rmse(folds[[j]], fit(others(folds, j))$pred(folds[[j]])))
  list(ins = rmse(tr, f$pred(tr)), cv = mean(cvs), ho = rmse(ho, f$pred(ho)), fit = f)
}
cat("Regression: estimating the Part 3 candidates ...\n")
tr <- A$tr; ho <- A$ho; folds <- A$folds
polys <- lapply(1:4, function(d) eval_model(poly_fit(d), tr, folds, ho))
spl <- eval_model(spline_fit(3), tr, folds, ho); mvo <- eval_model(mv_fit, tr, folds, ho)
N_tr <- neighbours(tr, tr); N_ho <- neighbours(tr, ho); N_cv <- lapply(seq_along(folds), function(j) neighbours(others(folds, j), folds[[j]]))
k10 <- which(KG == 10)
knn <- list(ins = knn_err(N_tr, tr)[k10], ho = knn_err(N_ho, ho)[k10], cv = mean(sapply(seq_along(folds), function(j) knn_err(N_cv[[j]], folds[[j]])[k10])))
nm <- c("Degree 1", "Degree 2", "Degree 3", "Degree 4", "Spline", "Linear multivariate", "kNN k=10")
for (i in 1:7) { o <- c(polys, list(spl, mvo, knn))[[i]]
  check(paste0(nm[i], ": expected in-sample RMSE"), o$ins, PAGE$reg[[nm[i]]]$ins)
  check(paste0(nm[i], ": cross-validated RMSE"), o$cv, PAGE$reg[[nm[i]]]$cv)
  check(paste0(nm[i], ": holdout RMSE"), o$ho, PAGE$reg[[nm[i]]]$ho) }
for (d in 1:4) for (k in seq_along(polys[[d]]$fit$beta)) check(sprintf("Degree %d: coefficient beta%d", d, k - 1), polys[[d]]$fit$beta[k], PAGE$polybeta[[d]][k])
for (k in seq_along(spl$fit$beta)) check(sprintf("Spline: coefficient %d", k - 1), spl$fit$beta[k], PAGE$splbeta[k])
for (k in seq_along(spl$fit$knots)) check(sprintf("Spline: interior knot %d", k), spl$fit$knots[k], PAGE$splknots[k])
for (k in seq_along(mvo$fit$beta)) check(sprintf("Linear multivariate: coefficient %d", k - 1), mvo$fit$beta[k], PAGE$mvbeta[k])
cvs_p <- sapply(polys, function(o) o$cv); cvmin <- min(cvs_p); best <- which(cvs_p == cvmin)[1]
for (d in seq_len(best - 1)) if (cvs_p[d] <= cvmin * 1.005) { best <- d; break }
check("Selected polynomial degree", best, PAGE$best)

# ----- Part 4: tuning and regularization (regression)
LAM <- c(0, 10^(-3 + 6 * (0:40) / 40))
path_reg <- function(feat, typ) {
  prep <- function(trn, ev) { z <- feat(trn, ev); yb <- mean(Y[trn]); yc <- Y[trn] - yb; ye <- Y[ev] - yb
    list(n = length(trn), G = crossprod(z$Z), c = crossprod(z$Z, yc)[, 1], Ge = crossprod(z$Ze), ce = crossprod(z$Ze, ye)[, 1], sye = sum(ye^2), ne = length(ev), w = NULL) }
  full <- prep(tr, ho); fs <- lapply(seq_along(folds), function(j) prep(others(folds, j), folds[[j]]))
  solve_g <- function(g, lam) {
    p <- length(g$c); if (lam == 0) return(solve(g$G, g$c))
    if (typ == "ridge") return(solve(g$G + g$n * lam * diag(p), g$c))
    b <- if (is.null(g$w)) rep(0, p) else g$w; th <- g$n * lam / 2
    for (it in 1:20000) { mx <- 0
      for (j in 1:p) { if (g$G[j, j] < 1e-12) next
        r <- g$c[j] - sum(g$G[j, ] * b) + g$G[j, j] * b[j]; nb <- soft(r, th) / g$G[j, j]; mx <- max(mx, abs(nb - b[j])); b[j] <- nb }
      if (mx < 1e-10) break }
    b
  }
  err <- function(g, b) sqrt(max(g$sye - 2 * sum(b * g$ce) + drop(t(b) %*% g$Ge %*% b), 0) / g$ne)
  beta <- list(); hol <- numeric(); cv <- numeric()
  for (i in seq_along(LAM)) {
    b <- solve_g(full, LAM[i]); full$w <- b; beta[[i]] <- b; hol[i] <- err(full, b)
    es <- numeric()
    for (j in seq_along(fs)) { fs[[j]]$w <- solve_g(fs[[j]], LAM[i]); es[j] <- err(fs[[j]], fs[[j]]$w) }
    cv[i] <- mean(es)
  }
  tuned <- 1; for (i in seq_along(cv)) if (cv[i] <= cv[tuned] + 1e-9) tuned <- i     # lowest CV error; ties to the larger lambda
  list(beta = beta, ho = hol, cv = cv, tuned = tuned)
}
feat_poly <- function(d) function(trn, ev) {
  mx <- mean(X[trn]); sx <- sd(X[trn]); raw <- function(idx) sapply(1:d, function(k) ((X[idx] - mx) / sx)^k)
  s <- std_fit(raw(trn)); list(Z = std_apply(raw(trn), s), Ze = std_apply(raw(ev), s))
}
feat_mv <- function(trn, ev) { s <- std_fit(M[trn, ]); list(Z = std_apply(M[trn, ], s), Ze = std_apply(M[ev, , drop = FALSE], s)) }
cat("Regression: Part 4 tuning paths ...\n")
P4 <- list("poly ridge" = path_reg(feat_poly(best), "ridge"), "poly lasso" = path_reg(feat_poly(best), "lasso"),
           "mv ridge" = path_reg(feat_mv, "ridge"), "mv lasso" = path_reg(feat_mv, "lasso"))
sp <- lapply(1:5, function(m) eval_model(spline_fit(m), tr, folds, ho))
spT <- 1; for (i in 1:5) if (sp[[i]]$cv < sp[[spT]]$cv - 1e-9) spT <- i
cvk <- rowMeans(sapply(seq_along(folds), function(j) knn_err(N_cv[[j]], folds[[j]]))); hok <- knn_err(N_ho, ho)
kT <- 1; for (i in seq_along(KG)) if (cvk[i] < cvk[kT] - 1e-9) kT <- i
for (key in names(P4)) { o <- P4[[key]]; t <- o$tuned
  check_lam(paste0("Part 4 ", key, ": tuned lambda"), LAM[t], PAGE$p4[[key]]$tuned)
  check(paste0("Part 4 ", key, ": holdout RMSE after tuning"), o$ho[t], PAGE$p4[[key]]$after)
  if (grepl("lasso", key)) check(paste0("Part 4 ", key, ": coefficients set to 0"), sum(abs(o$beta[[t]]) < 1e-9), PAGE$p4[[key]]$zeros) }
check("Part 4 spline: tuned interior knots", spT, PAGE$p4$spline$tuned)
check("Part 4 spline: holdout RMSE after tuning", sp[[spT]]$ho, PAGE$p4$spline$after)
check("Part 4 kNN: tuned k", KG[kT], PAGE$p4$knn$tuned)
check("Part 4 kNN: holdout RMSE after tuning", hok[kT], PAGE$p4$knn$after)
check("lambda = 0 (ridge, polynomial) holdout RMSE equals unregularized", P4[["poly ridge"]]$ho[1], polys[[best]]$ho)
check("lambda = 0 (lasso, linear multivariate) holdout RMSE equals unregularized", P4[["mv lasso"]]$ho[1], mvo$ho)

# ================================================================= TASK 2: CLASSIFICATION
B <- load_data("hmda_ca_clean.csv", "partition_hmda_seed10.csv"); hm <- B$d
YC <- as.integer(hm$denied); RC <- hm$row_id
NUMN <- c("income", "loan_amount", "property_value", "loan_to_value_ratio", "loan_term")
PURP <- c("Home improvement", "Refinancing", "Cash-out refinancing", "Other purpose")
FC <- cbind(as.matrix(hm[, NUMN]), open_end_loc = hm$open_end_loc, sapply(PURP, function(q) as.numeric(hm$loan_purpose == q)))
trC <- B$tr; hoC <- B$ho; foC <- B$folds
MODN <- c("M1 Linear probability", "M2 Logit", "M3 Probit", "M4 Classification tree")
metric <- function(y, p) { P <- sum(y); Nn <- length(y) - P; r <- rank(p, ties.method = "average")     # AUC = Mann-Whitney statistic; ties count one half
  list(acc = mean(as.integer(p >= 0.5) == y), auc = (sum(r[y == 1]) - P * (P + 1) / 2) / (P * Nn)) }
solve_quad <- function(A, c, lam, typ, warm) {
  p <- length(c); if (lam == 0) return(solve(A, c))
  if (typ == "ridge") return(solve(A + diag(c(0, rep(2 * lam, p - 1))), c))
  b <- if (is.null(warm)) rep(0, p) else warm
  for (it in 1:20000) { mx <- 0
    for (j in 1:p) { if (A[j, j] < 1e-12) next
      r <- c[j] - sum(A[j, ] * b) + A[j, j] * b[j]; nb <- (if (j == 1) r else soft(r, lam)) / A[j, j]; mx <- max(mx, abs(nb - b[j])); b[j] <- nb }
    if (mx < 1e-13) break }
  b
}
fit_lpm <- function(Z, y, lam, typ, warm = NULL) { X1 <- cbind(1, Z); n <- length(y); list(beta = solve_quad(2 * crossprod(X1) / n, 2 * crossprod(X1, y)[, 1] / n, lam, typ, warm), iters = 1) }
clip <- function(m) pmin(pmax(m, 1e-12), 1 - 1e-12)
link_mu <- function(link, e) clip(if (link == "logit") 1 / (1 + exp(-e)) else pnorm(e))
fit_glm <- function(Z, y, link, lam, typ, warm = NULL) {
  X1 <- cbind(1, Z); n <- nrow(X1); p <- ncol(X1); b <- if (is.null(warm)) rep(0, p) else warm
  obj <- function(bb) { m <- link_mu(link, drop(X1 %*% bb)); s <- -mean(ifelse(y == 1, log(m), log(1 - m)))
    if (lam > 0) s <- s + if (typ == "ridge") lam * sum(bb[-1]^2) else lam * sum(abs(bb[-1])); s }
  cur <- obj(b); it <- 0
  while (it < 100) {
    e <- drop(X1 %*% b); m <- link_mu(link, e)
    if (link == "logit") { w <- m * (1 - m); s <- y - m } else { d <- dnorm(e); w <- d * d / (m * (1 - m)); s <- d * (y - m) / (m * (1 - m)) }
    wz <- w * e + s; G <- crossprod(X1 * (w / n), X1); cc <- crossprod(X1, wz)[, 1] / n
    nb <- solve_quad(G, cc, lam, typ, b); t <- 1; cand <- nb; co <- obj(cand)
    while (co > cur + 1e-14 && t > 1e-4) { t <- t / 2; cand <- b + t * (nb - b); co <- obj(cand) }      # step halving
    d_ <- max(abs(cand - b)); b <- cand; cur <- co; it <- it + 1
    if (d_ < 1e-10) break
  }
  list(beta = b, iters = it)
}
toprob <- function(kind, e) if (kind == "lpm") e else if (kind == "logit") 1 / (1 + exp(-e)) else pnorm(e)

# ---- classification tree (Gini impurity, binary splits on the raw inputs, minimum leaf 5, maximum depth 10)
ML <- 5; MAXD <- 10
grow <- function(rows) {
  gi <- function(n, pos) 2 * (pos / n) * (1 - pos / n)
  node <- function(idx, d) {
    n <- length(idx); pos <- sum(YC[idx]); nd <- list(n = n, pos = pos)
    if (d >= MAXD || pos == 0 || pos == n || n < 2 * ML) return(nd)
    best <- NULL; bv <- gi(n, pos) - 1e-12
    for (f in 1:ncol(FC)) {
      o <- idx[order(FC[idx, f], RC[idx])]; v <- FC[o, f]; lp <- cumsum(YC[o])
      k <- 1:(n - 1); nl <- k; nr <- n - nl; lpk <- lp[1:(n - 1)]
      ok <- (v[1:(n - 1)] != v[2:n]) & nl >= ML & nr >= ML
      val <- rep(Inf, n - 1); val[ok] <- (nl[ok] * gi(nl[ok], lpk[ok]) + nr[ok] * gi(nr[ok], pos - lpk[ok])) / n
      for (kk in which(val < bv - 1e-12)) if (val[kk] < bv - 1e-12) { bv <- val[kk]; best <- list(f = f, t = (v[kk] + v[kk + 1]) / 2) }   # same first-better-than-best rule as the page
    }
    if (is.null(best)) return(nd)
    nd$f <- best$f; nd$t <- best$t
    nd$l <- node(idx[FC[idx, best$f] <= best$t], d + 1); nd$r <- node(idx[FC[idx, best$f] > best$t], d + 1); nd
  }
  node(rows, 0)
}
tree_prob <- function(tree, idx, depth) {
  out <- numeric(length(idx))
  go <- function(nd, ii, pos, d) {
    if (length(ii) == 0) return(invisible())
    if (is.null(nd$l) || d >= depth) { out[pos] <<- nd$pos / nd$n; return(invisible()) }
    m <- FC[ii, nd$f] <= nd$t; go(nd$l, ii[m], pos[m], d + 1); go(nd$r, ii[!m], pos[!m], d + 1)
  }
  go(tree, idx, seq_along(idx), 0); out
}
eval_c <- function(kind, tr, folds, ho, depth = 4) {
  fit <- function(trn) {
    if (kind == "tree") { t <- grow(trn); return(list(pred = function(idx) tree_prob(t, idx, depth), tree = t)) }
    s <- std_fit(FC[trn, ]); Z <- std_apply(FC[trn, ], s); y <- as.numeric(YC[trn])
    f <- if (kind == "lpm") fit_lpm(Z, y, 0, "ridge") else fit_glm(Z, y, kind, 0, "ridge")
    list(beta = f$beta, iters = f$iters, pred = function(idx) toprob(kind, drop(cbind(1, std_apply(FC[idx, , drop = FALSE], s)) %*% f$beta)))
  }
  f <- fit(tr); cv <- lapply(seq_along(folds), function(j) metric(YC[folds[[j]]], fit(others(folds, j))$pred(folds[[j]])))
  list(ins = metric(YC[tr], f$pred(tr)), ho = metric(YC[ho], f$pred(ho)), p_ho = f$pred(ho), fit = f,
       cv = list(acc = mean(sapply(cv, `[[`, "acc")), auc = mean(sapply(cv, `[[`, "auc"))))
}
cat("Classification: estimating the Part 7 candidates ...\n")
ms <- lapply(c("lpm", "logit", "probit", "tree"), function(k) eval_c(k, trC, foC, hoC))
for (i in 1:4) { o <- ms[[i]]; pg <- PAGE$cls[[MODN[i]]]
  for (w in list(c("ins", "in-sample", "ins"), c("cv", "cross-validated", "cv"), c("ho", "holdout", "ho"))) for (me in c("acc", "auc"))
    check(paste0(MODN[i], ": ", w[2], " ", if (me == "acc") "accuracy" else "AUC"), o[[w[1]]][[me]], pg[[paste0(w[3], me)]])
  p <- o$p_ho >= 0.5; y <- YC[hoC]
  check(paste0(MODN[i], ": holdout confusion matrix TN"), sum(!p & y == 0), pg$TN); check(paste0(MODN[i], ": holdout confusion matrix FP"), sum(p & y == 0), pg$FP)
  check(paste0(MODN[i], ": holdout confusion matrix FN"), sum(!p & y == 1), pg$FN); check(paste0(MODN[i], ": holdout confusion matrix TP"), sum(p & y == 1), pg$TP) }
for (i in 1:3) { for (k in seq_along(ms[[i]]$fit$beta)) check(sprintf("%s: coefficient %d (standardized inputs)", MODN[i], k - 1), ms[[i]]$fit$beta[k], PAGE$clsbeta[[i]][k])
  check(paste0(MODN[i], ": iterations"), ms[[i]]$fit$iters, PAGE$iters[i]) }
best_acc <- max(sapply(ms, function(o) o$cv$acc)); sel <- which(sapply(ms, function(o) o$cv$acc >= best_acc - 0.001 - 1e-12))[1]
check("Selected classification model", sel, PAGE$clssel)

# ----- Part 8: tuning and regularization (classification)
LAMC <- c(0, 10^(-4 + 4 * (0:30) / 30))
path_c <- function(kind, typ) {
  sets <- c(list(list(trn = trC, ev = hoC)), lapply(seq_along(foC), function(j) list(trn = others(foC, j), ev = foC[[j]])))
  res <- lapply(sets, function(st) {
    s <- std_fit(FC[st$trn, ]); Z <- std_apply(FC[st$trn, ], s); y <- as.numeric(YC[st$trn]); Ze <- cbind(1, std_apply(FC[st$ev, , drop = FALSE], s)); w <- NULL
    lapply(LAMC, function(lam) { f <- if (kind == "lpm") fit_lpm(Z, y, lam, typ, w) else fit_glm(Z, y, kind, lam, typ, w); w <<- f$beta
      list(beta = f$beta, m = metric(YC[st$ev], toprob(kind, drop(Ze %*% f$beta)))) }) })
  cv <- sapply(seq_along(LAMC), function(i) mean(sapply(res[-1], function(r) r[[i]]$m$acc)))
  tuned <- 1; for (i in seq_along(cv)) if (cv[i] >= cv[tuned] - 1e-12) tuned <- i                  # ties to the larger lambda
  list(beta = lapply(res[[1]], `[[`, "beta"), ho = lapply(res[[1]], `[[`, "m"), cv = cv, tuned = tuned)
}
cat("Classification: Part 8 tuning paths ...\n")
KINDS <- c("lpm", "logit", "probit")
for (i in 1:3) for (t in c("ridge", "lasso")) {
  o <- path_c(KINDS[i], t); ti <- o$tuned; key <- paste(MODN[i], t); pg <- PAGE$p8[[key]]
  check_lam(paste0("Part 8 ", key, ": tuned lambda"), LAMC[ti], pg$tuned)
  check(paste0("Part 8 ", key, ": holdout accuracy after tuning"), o$ho[[ti]]$acc, pg$acc)
  check(paste0("Part 8 ", key, ": holdout AUC after tuning"), o$ho[[ti]]$auc, pg$auc)
  if (t == "lasso") check(paste0("Part 8 ", key, ": coefficients set to 0"), sum(abs(o$beta[[ti]][-1]) < 1e-9), pg$zeros)
  if (t == "ridge") for (k in seq_along(o$beta[[1]])) check(sprintf("%s: lambda = 0 coefficient %d equals Part 7", MODN[i], k - 1), o$beta[[1]][k], ms[[i]]$fit$beta[k])
}
tr_full <- grow(trC); tr_f <- lapply(seq_along(foC), function(j) grow(others(foC, j)))
cvT <- numeric(); hoT <- list()
for (d in 1:MAXD) { cvT[d] <- mean(sapply(seq_along(foC), function(j) metric(YC[foC[[j]]], tree_prob(tr_f[[j]], foC[[j]], d))$acc)); hoT[[d]] <- metric(YC[hoC], tree_prob(tr_full, hoC, d)) }
tT <- 1; for (i in seq_along(cvT)) if (cvT[i] > cvT[tT] + 1e-12) tT <- i
check("Part 8 tree: tuned depth", tT, PAGE$p8$tree$tuned)
check("Part 8 tree: holdout accuracy after tuning", hoT[[tT]]$acc, PAGE$p8$tree$acc)
check("Part 8 tree: holdout AUC after tuning", hoT[[tT]]$auc, PAGE$p8$tree$auc)

# ================================================================= report
cat(sprintf("\n%-72s %14s %14s %11s  %s\n", "Quantity", "R", "Page", "Difference", "3 sig. digits"))
for (r in out) cat(sprintf("%-72s %14.6g %14.6g %11.2e  %s\n", r$label, r$mine, r$page, r$mine - r$page, if (r$ok) "OK" else "DIFFERENT"))
bad <- Filter(function(r) !r$ok, out)
cat(sprintf("\n%d of %d quantities agree with the page to 3 significant digits.\n", length(out) - length(bad), length(out)))
if (length(bad)) { cat("Differences:\n"); for (r in bad) cat("  ", r$label, "\n") }
quit(status = if (length(bad)) 1 else 0)
