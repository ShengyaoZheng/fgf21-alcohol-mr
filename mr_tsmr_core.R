args <- commandArgs(trailingOnly = TRUE)
mr_file <- args[1]
out_dir <- args[2]
rlib <- Sys.getenv("R_EXTRA_LIB", "")
if (nzchar(rlib)) .libPaths(c(rlib, .libPaths()))
suppressPackageStartupMessages(library(TwoSampleMR))
suppressPackageStartupMessages(library(data.table))

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
options(digits = 17, stringsAsFactors = FALSE)
set.seed(20261230)

d <- as.data.frame(fread(mr_file, sep = "\t"))
stopifnot(nrow(d) > 0)
avail <- mr_method_list()$obj
want <- c("mr_ivw", "mr_ivw_mre", "mr_ivw_fe", "mr_weighted_median", "mr_egger_regression", "mr_weighted_mode", "mr_simple_mode")
use_ml <- intersect(want, avail)

sets <- sort(unique(d$set_id))
out_mr <- list()
out_het <- list()
out_ple <- list()
out_st <- list()

for (sid in sets) {
  sub <- d[d$set_id == sid, ]
  x <- data.frame(
    snp = as.character(sub$snp),
    beta.exposure = as.numeric(sub$beta.exposure),
    beta.outcome = as.numeric(sub$beta.outcome),
    se.exposure = as.numeric(sub$se.exposure),
    se.outcome = as.numeric(sub$se.outcome),
    pval.exposure = as.numeric(sub$pval.exposure),
    pval.outcome = as.numeric(sub$pval.outcome),
    id.exposure = rep(paste0(sub$prot_id[1], "_", sub$group_label[1]), nrow(sub)),
    id.outcome = rep(as.character(sub$out_id[1]), nrow(sub)),
    exposure = rep(as.character(sub$prot_id[1]), nrow(sub)),
    outcome = rep(as.character(sub$out_id[1]), nrow(sub)),
    samplesize.exposure = as.numeric(sub$samplesize.exposure),
    samplesize.outcome = as.numeric(sub$samplesize.outcome),
    mr_keep = rep(TRUE, nrow(sub)),
    stringsAsFactors = FALSE
  )
  k <- nrow(x)
  ml <- use_ml
  if (k == 1) ml <- intersect("mr_wald_ratio", avail)
  if (k == 2) ml <- intersect(c("mr_ivw", "mr_ivw_mre", "mr_ivw_fe", "mr_weighted_median"), ml)
  res <- tryCatch(TwoSampleMR::mr(x, method_list = ml), error = function(e) e)
  if (!inherits(res, "error") && !is.null(res) && nrow(res) > 0) {
    for (j in seq_len(nrow(res))) {
      b <- res$b[j]; se <- res$se[j]
      if (res$method[j] == "MR Egger" && k >= 3) {
        tc <- qt(0.975, df = k - 2)
        p_dist <- 2 * pt(-abs(b / se), df = k - 2)
      } else if (res$method[j] %in% c("Weighted mode", "Simple mode") && k >= 2) {
        tc <- qt(0.975, df = k - 1)
        p_dist <- 2 * pt(-abs(b / se), df = k - 1)
      } else {
        tc <- qnorm(0.975)
        p_dist <- 2 * pnorm(-abs(b / se))
      }
      if (is.finite(res$pval[j]) && res$pval[j] > 0) stopifnot(abs(p_dist / res$pval[j] - 1) < 1e-5)
      out_mr[[length(out_mr) + 1]] <- data.frame(
        set_id = sid, prot_id = sub$prot_id[1], group_label = sub$group_label[1],
        out_id = sub$out_id[1], method = res$method[j], nsnp = as.numeric(res$nsnp[j]),
        b = b, se = se, lo = b - tc * se, hi = b + tc * se,
        pval = res$pval[j], stringsAsFactors = FALSE
      )
    }
  }
  if (k >= 2) {
    ht <- tryCatch(TwoSampleMR::mr_heterogeneity(x, method_list = intersect(c("mr_ivw", "mr_egger_regression"), avail)), error = function(e) NULL)
    if (!is.null(ht) && nrow(ht) > 0) {
      for (j in seq_len(nrow(ht))) {
        out_het[[length(out_het) + 1]] <- data.frame(
          set_id = sid, method = ht$method[j], Q = ht$Q[j], Q_df = ht$Q_df[j], Q_pval = ht$Q_pval[j], stringsAsFactors = FALSE
        )
      }
    }
  }
  if (k >= 3) {
    pt <- tryCatch(TwoSampleMR::mr_pleiotropy_test(x), error = function(e) NULL)
    if (!is.null(pt) && nrow(pt) > 0) {
      out_ple[[length(out_ple) + 1]] <- data.frame(
        set_id = sid, egger_intercept = pt$egger_intercept[1], se = pt$se[1], pval = pt$pval[1], stringsAsFactors = FALSE
      )
    }
  }
  if (isTRUE(as.logical(sub$out_quant[1])) && k >= 2) {
    st <- tryCatch(TwoSampleMR::directionality_test(x), error = function(e) NULL)
    if (!is.null(st) && nrow(st) > 0) {
      out_st[[length(out_st) + 1]] <- data.frame(
        set_id = sid, nsnp = nrow(x), snp_r2_exposure = st$snp_r2.exposure[1], snp_r2_outcome = st$snp_r2.outcome[1],
        correct_causal_direction = st$correct_causal_direction[1], steiger_pval = st$steiger_pval[1], stringsAsFactors = FALSE
      )
    }
  }
}

proto_mr <- data.frame(set_id=character(), prot_id=character(), group_label=character(), out_id=character(), method=character(), nsnp=numeric(), b=numeric(), se=numeric(), lo=numeric(), hi=numeric(), pval=numeric())
fwrite(if (length(out_mr)) rbindlist(out_mr) else proto_mr, file.path(out_dir, "tsmr_mr.tsv"), sep = "\t", quote = FALSE, na = "NA")
proto_het <- data.frame(set_id=character(), method=character(), Q=numeric(), Q_df=numeric(), Q_pval=numeric())
fwrite(if (length(out_het)) rbindlist(out_het) else proto_het, file.path(out_dir, "tsmr_heterogeneity.tsv"), sep = "\t", quote = FALSE, na = "NA")
proto_ple <- data.frame(set_id=character(), egger_intercept=numeric(), se=numeric(), pval=numeric())
fwrite(if (length(out_ple)) rbindlist(out_ple) else proto_ple, file.path(out_dir, "tsmr_pleiotropy.tsv"), sep = "\t", quote = FALSE, na = "NA")
proto_st <- data.frame(set_id=character(), nsnp=integer(), snp_r2_exposure=numeric(), snp_r2_outcome=numeric(), correct_causal_direction=logical(), steiger_pval=numeric())
fwrite(if (length(out_st)) rbindlist(out_st) else proto_st, file.path(out_dir, "tsmr_steiger.tsv"), sep = "\t", quote = FALSE, na = "NA")
cat("TSMR done\n")
