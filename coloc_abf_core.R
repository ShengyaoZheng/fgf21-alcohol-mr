args <- commandArgs(trailingOnly = TRUE)
task_file <- args[1]
out_dir <- args[2]
rlib <- Sys.getenv("R_EXTRA_LIB", "")
if (nzchar(rlib)) .libPaths(c(rlib, .libPaths()))
suppressPackageStartupMessages(library(coloc))
suppressPackageStartupMessages(library(data.table))

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
options(digits = 17, stringsAsFactors = FALSE)

tasks <- as.data.frame(fread(task_file, sep = "\t"))
priors <- c(1e-6, 5e-6, 1e-5, 1e-4)
summ_list <- list()
post_list <- list()

for (i in seq_len(nrow(tasks))) {
  t <- tasks[i, ]
  d <- as.data.frame(fread(t$data_tsv, sep = "\t"))
  stopifnot(nrow(d) >= 20)
  stopifnot(!any(is.na(d$beta1)), !any(is.na(d$beta2)))
  snp_vec <- as.character(d$snp)
  pos_vec <- as.numeric(d$pos37)
  d1 <- list(beta = d$beta1, varbeta = d$varbeta1, snp = snp_vec, position = pos_vec, N = as.numeric(t$N1), MAF = pmin(d$maf1, 1 - d$maf1), type = "quant", sdY = as.numeric(t$sdY1))
  d2 <- list(beta = d$beta2, varbeta = d$varbeta2, snp = snp_vec, position = pos_vec, N = as.numeric(t$N2), MAF = pmin(d$maf2, 1 - d$maf2), type = as.character(t$type2), sdY = as.numeric(t$sdY2))
  if (d2$type == "cc") d2$s <- as.numeric(t$s2)
  for (p12 in priors) {
    ca <- coloc.abf(d1, d2, p1 = 1e-4, p2 = 1e-4, p12 = p12)
    s <- as.list(ca$summary)
    h3 <- as.numeric(s[["PP.H3.abf"]]); h4 <- as.numeric(s[["PP.H4.abf"]])
    lead_lab <- NA_character_; lead_pos <- NA_real_; lead_prob <- NA_real_
    rdf <- as.data.frame(ca$results)
    m_col <- match("SNP.PP.H4", colnames(rdf))
    snp_h4 <- if (!is.na(m_col)) as.numeric(rdf[, m_col]) else rep(NA_real_, nrow(rdf))
    best <- if (all(is.na(snp_h4))) 1 else which.max(snp_h4)
    if (abs(p12 - 1e-5) < 1e-12) {
      lead_lab <- as.character(d$rs_label[best]); lead_pos <- as.numeric(d$pos37[best]); lead_prob <- as.numeric(snp_h4[best])
    }
    summ_list[[length(summ_list) + 1]] <- data.frame(
      task_id = t$task_id, window_id = t$window_id, prot_id = t$prot_id, out_id = t$out_id,
      sdY_tag = t$sdY_tag, sdY1 = as.numeric(t$sdY1), p12 = p12, nsnps = as.numeric(s[["nsnps"]]),
      H0 = as.numeric(s[["PP.H0.abf"]]), H1 = as.numeric(s[["PP.H1.abf"]]), H2 = as.numeric(s[["PP.H2.abf"]]),
      H3 = h3, H4 = h4, cond_H4 = if ((h3 + h4) > 0) h4 / (h3 + h4) else NA_real_,
      lead_snp_pp_h4_label = lead_lab, lead_snp_pp_h4_pos37 = lead_pos, lead_snp_pp_h4_prob = lead_prob,
      stringsAsFactors = FALSE
    )
    if (abs(p12 - 1e-5) < 1e-12) {
      if (t$save_posterior[1] == 1) {
        post_list[[length(post_list) + 1]] <- data.frame(
          task_id = t$task_id, window_id = t$window_id, prot_id = t$prot_id, out_id = t$out_id,
          rs_label = as.character(d$rs_label), pos37 = as.numeric(d$pos37),
          p1 = d$p1, p2 = d$p2, beta1 = d$beta1, beta2 = d$beta2,
          snp_pp_h4 = snp_h4, stringsAsFactors = FALSE
        )
      }
    }
  }
}

summ_df <- rbindlist(summ_list)
fwrite(summ_df, file.path(out_dir, "coloc_abf_summary.tsv"), sep = "\t", quote = FALSE, na = "NA")
if (length(post_list)) {
  fwrite(rbindlist(post_list), file.path(out_dir, "coloc_abf_posterior_main.tsv"), sep = "\t", quote = FALSE, na = "NA")
}
cat("Coloc ABF done\n")
