"""
One per-site atlas of PTEN across every database in the project, and the sequence-distance
distributions that go with it.

This merges two lines of work that were built separately:

  * the natural / experimental side (`pten_k_sites.py`): UniRef90, UniRef100, BFD and MGnify
    alignments in four nested tiers, VAMP-seq abundance, Mighell activity;
  * the variant side (`pten_variants.py`): cBioPortal tumours, ClinVar, gnomAD, and the
    consensus damaging / tolerated calls built from them;

and puts the sampler's own per-site entropy next to both.

Two subcommands:

  hamming   sequence-distance distributions, one per database: the Hamming distance of every
            sequence to the PTEN reference, and the pairwise Hamming distance inside the
            database. For the alignments only columns where BOTH sequences carry a residue
            are counted, so a gap is never scored as a substitution; the number of comparable
            columns is reported alongside. For the single-variant databases (ClinVar, gnomAD)
            the distance to the reference is 1 by construction -- that is the point of
            drawing them on the same axis as the sampler.

  figures   every figure of the merged report. Entropy profiles per database, two overview
            figures (occurrences and entropy) that put all the sources on one axis, the
            pathogenic / benign contrasts, and the distance distributions.

Usage:  python pten_atlas.py hamming [--out-dir ...]
        python pten_atlas.py figures [--fig-dir ...]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pten_k_sites import reference_map, read_a3m, encode, GAP      # noqa: E402

DEF_NAT = os.path.join(HERE, "pten_natural")
DEF_VAR = os.path.join(HERE, "pten_variants")
DEF_OUT = os.path.join(HERE, "pten_atlas")
DEF_FIG = os.path.join(HERE, "..", "docs", "figures")
DEF_FRAMES = os.path.join(HERE, "energy_rmsd", "frames.tsv")
DEF_CONTROLS = os.path.join(HERE, "energy_rmsd", "controls.tsv")

# One ink per family of source, held across every figure in the report: the reader should be
# able to tell a tumour series from a population series from the sampler without the legend.
C_SAMPLED = "#2166ac"      # the sampler, cool
C_TUMOUR = "#b2182b"       # cBioPortal, recurrent tumours
C_CLINVAR = "#c2410c"      # ClinVar pathogenic
C_VUS = "#d9a441"          # ClinVar uncertain
C_POP = "#2a7f62"          # gnomAD, standing variation in healthy people
C_NAT = "#2a7f62"          # natural alignments (same green family: both are "tolerated")
C_FAMILY = "#4a6fa5"
C_ABU = "#3b6fb6"
C_ACT = "#8c6bb1"
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e8e8e8"

# Tier thresholds, the defaults of pten_k_sites.py build. Repeated rather than imported
# because they are argparse defaults there, not constants.
VERT_ID, ORTH_ID, MIN_COV, PDOM_COV = 0.9, 0.7, 0.8, 0.7


# --------------------------------------------------------------------------- distances ---

def tier_masks(X, pd_cols):
	"""The four nested tiers of pten_k_sites.py, recomputed from an encoded alignment."""
	aligned = X != GAP
	ident = ((X == X[0]) & aligned).sum(1) / np.maximum(aligned.sum(1), 1)
	cov = aligned.mean(1)
	full = cov >= MIN_COV
	return {"vertebrate": full & (ident >= VERT_ID), "orthologs": full & (ident >= ORTH_ID),
		"family": full, "pdomain": aligned[:, pd_cols].mean(1) >= PDOM_COV}


def to_ref(X, ref_row):
	"""Hamming distance of each row to the reference, over the columns both carry."""
	both = (X != GAP) & (ref_row != GAP)
	d = ((X != ref_row) & both).sum(1)
	return d.astype(float), both.sum(1).astype(float)


def pairwise(X, rng, cap):
	"""All pairwise Hamming distances, or a random subsample of rows if there are too many.
	Gap columns are excluded pair by pair, so the count is over comparable columns only."""
	if len(X) > cap:
		X = X[rng.choice(len(X), cap, replace=False)]
	ok = (X != GAP)
	d, n = [], []
	for i in range(len(X) - 1):
		both = ok[i] & ok[i + 1:]
		d.append(((X[i] != X[i + 1:]) & both).sum(1))
		n.append(both.sum(1))
	if not d:
		return np.zeros(0), np.zeros(0)
	return np.concatenate(d).astype(float), np.concatenate(n).astype(float)


def variant_rows(df, ref, site_col="site", mut_col="mut_aa"):
	"""Single-missense variants -> one encoded sequence each (the reference with one change)."""
	base = encode([ref], len(ref))[0]
	X = np.repeat(base[None, :], len(df), axis=0)
	aa = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
	for k, (s, m) in enumerate(zip(df[site_col].values, df[mut_col].values)):
		if 0 <= int(s) < len(ref) and m in aa:
			X[k, int(s)] = aa[m]
	return X


def cmd_hamming(args):
	ref, rmap = reference_map()
	L = len(ref)
	pd_cols = (rmap.domain == "phosphatase").values
	ref_row = encode([ref], L)[0]
	rng = np.random.default_rng(args.seed)
	sets, rows = {}, []

	def add(label, kind, X, note=""):
		dr, nr = to_ref(X, ref_row)
		dp, np_ = pairwise(X, rng, args.pair_cap)
		sets[label] = (dr, dp)
		rows.append({"database": label, "kind": kind, "sequences": len(X),
			"pairs_used": len(dp), "subsampled_for_pairs": len(X) > args.pair_cap,
			"median_cols_compared": float(np.median(nr)) if len(nr) else np.nan,
			"to_ref_median": float(np.median(dr)) if len(dr) else np.nan,
			"to_ref_p05": float(np.percentile(dr, 5)) if len(dr) else np.nan,
			"to_ref_p95": float(np.percentile(dr, 95)) if len(dr) else np.nan,
			"to_ref_max": float(dr.max()) if len(dr) else np.nan,
			"pair_median": float(np.median(dp)) if len(dp) else np.nan,
			"pair_p05": float(np.percentile(dp, 5)) if len(dp) else np.nan,
			"pair_p95": float(np.percentile(dp, 95)) if len(dp) else np.nan,
			"note": note})
		print(f"{label:28s} {kind:11s} n={len(X):5d}  to-ref median {rows[-1]['to_ref_median']:6.1f}"
			f"  pairwise median {rows[-1]['pair_median']:6.1f}", flush=True)

	# ---- natural alignments, four tiers each -------------------------------------------
	for src, fname in (("UniRef90", "1d5r_A_uniref90_hits.a3m"), ("BFD", "1d5r_A_bfd_uniclust_hits.a3m"),
			("MGnify", "1d5r_A_mgnify_hits.a3m")):
		path = os.path.join(args.raw_dir, fname)
		if not os.path.exists(path):
			print(f"skip {src}: {path} missing (run `python pten_k_sites.py fetch`)")
			continue
		X = encode(read_a3m(path, L)[1], L)
		masks = tier_masks(X, pd_cols)
		for tier in args.tiers:
			sub = X[masks[tier]]
			if len(sub) >= 3:
				add(f"{src} {tier}", "alignment", sub)
	u100 = os.path.join(args.nat_dir, "msa_sources", "uniref100_aligned.a3m")
	if os.path.exists(u100):
		X = encode(read_a3m(u100, L)[1], L)
		masks = tier_masks(X, pd_cols)
		for tier in args.tiers:
			sub = X[masks[tier]]
			if len(sub) >= 3:
				add(f"UniRef100 {tier}", "alignment", sub)

	# ---- variant databases --------------------------------------------------------------
	merged = pd.read_csv(os.path.join(args.var_dir, "pten_variants_merged.tsv"), sep="\t")
	merged = merged[merged.in_construct & merged.site.notna()]
	groups = [("ClinVar P/LP", merged[merged.clinvar_class.astype(str).str.startswith(("Pathogenic", "Likely_path"))]),
		("ClinVar VUS", merged[merged.clinvar_class.astype(str).str.contains("Uncertain", na=False)]),
		("ClinVar all", merged[merged.in_clinvar.fillna(False).astype(bool)]),
		("gnomAD all", merged[merged.in_gnomad.fillna(False).astype(bool)]),
		("gnomAD AC>=2", merged[merged.gnomad_ac.fillna(0) >= 2]),
		("cBioPortal variants", merged[merged.in_cbioportal.fillna(False).astype(bool)])]
	for label, g in groups:
		if len(g) >= 3:
			add(label, "single variants", variant_rows(g, ref), "one substitution per sequence by construction")

	# cBioPortal samples carry 1-5 PTEN missense each, so they are real multi-mutation sequences.
	cb = pd.read_csv(os.path.join(args.var_dir, "cbioportal_missense_clean.tsv"), sep="\t")
	cb = cb.merge(merged[["variant", "site"]], on="variant", how="inner")
	base = encode([ref], L)[0]
	aa = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
	samples = []
	for _, g in cb.groupby("sample"):
		row = base.copy()
		for s, m in zip(g.site.values, g.mut_aa.values):
			if 0 <= int(s) < L and m in aa:
				row[int(s)] = aa[m]
		samples.append(row)
	if len(samples) >= 3:
		add("cBioPortal samples", "tumour samples", np.array(samples),
			"one sequence per tumour sample, 1-5 missense each")

	# ---- the sampler and its random controls --------------------------------------------
	if os.path.exists(args.frames):
		fr = pd.read_csv(args.frames, sep="\t")
		add("sampler, all T", "sampled", encode(fr.seq.tolist(), L))
		for T, g in fr.groupby("T"):
			if len(g) >= 3:
				add(f"sampler T={T:g}", "sampled", encode(g.seq.tolist(), L))
	if os.path.exists(args.controls):
		ct = pd.read_csv(args.controls, sep="\t")
		ct = ct[ct.label.astype(str).str.startswith("mut")]
		if len(ct) >= 3:
			add("random mutants, all N", "control", encode(ct.seq.tolist(), L))

	os.makedirs(args.out_dir, exist_ok=True)
	pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "hamming_summary.tsv"), sep="\t", index=False)
	long = []
	for label, (dr, dp) in sets.items():
		if args.store_cap and len(dp) > args.store_cap:
			dp = rng.choice(dp, args.store_cap, replace=False)
		long += [{"database": label, "which": "to_reference", "distance": float(v)} for v in dr]
		long += [{"database": label, "which": "pairwise", "distance": float(v)} for v in dp]
	pd.DataFrame(long).to_csv(os.path.join(args.out_dir, "hamming_distances.tsv.gz"),
		sep="\t", index=False, compression="gzip")
	print(f"\nSaved -> {args.out_dir}/hamming_summary.tsv and hamming_distances.tsv.gz")


# ----------------------------------------------------------------------------- figures ---

def style(ax):
	ax.tick_params(labelsize=8, colors=MUTED)
	for sp in ("top", "right"):
		ax.spines[sp].set_visible(False)
	for sp in ("left", "bottom"):
		ax.spines[sp].set_color(MUTED)
	ax.grid(axis="y", color=GRID, lw=0.6)
	ax.set_axisbelow(True)


def domain_bands(ax, rmap, y=None):
	"""Faint bands behind the profile for the phosphatase and C2 domains."""
	for dom, colour in (("phosphatase", "#eef3f8"), ("C2", "#f6f1ea")):
		sub = rmap[rmap.domain == dom]
		if len(sub):
			ax.axvspan(sub.uniprot_pos.min(), sub.uniprot_pos.max(), color=colour, zorder=0, lw=0)


EQ_STATUS = os.path.join(HERE, "pten1d5r_study", "hot", "plots", "equilibrium_status.csv")
POOLED_ROWS = ("sampler, all T", "random mutants, all N")   # kept in the TSVs, out of figure 6
EQ_PASS = "PASS"   # plot_sweep writes "PASS" or "PASS (...)"; anything else is not a pass
C_NOT_EQ = "#b2182b"


def equilibrium_verdicts(path=EQ_STATUS):
	"""{temperature -> True if equilibrium is DEMONSTRATED} from plot_sweep.py's table.

	The test is agreement between a chain started from the reference and one started from
	the Drosophila rhopaloa homologue at Hamming 175: |z| < 2 on the difference of the two
	<U>, each standard error inflated by sqrt(tau_U/n), AND R-hat < 1.05 on at least one of
	the two ways of forming the comparison. R-hat alone is not enough because N_eff is only
	2-28 on this ladder, so its third digit is noise; <U> with a tau-corrected error is the
	part that is resolved. A temperature with a single start passes its own plateau test even
	when frozen (at T = 1, 222 of 324 sites never move in the whole post-t_eq window), so
	"no homologue chain" is NOT a pass. See docs/pten_equilibrium.md sections 2.5 and 2.7.
	Missing file -> no temperature is marked, which is the safe direction for a figure that
	is only labelling.
	"""
	if not os.path.exists(path):
		return {}
	d = pd.read_csv(path)
	return {float(r.T): str(r.verdict).startswith(EQ_PASS) for r in d.itertuples()}


def profile(ax, x, y, colour, label, kind="bar", lw=0.9):
	if kind == "bar":
		ax.bar(x, y, width=1.0, color=colour, linewidth=0, label=label)
	else:
		ax.plot(x, y, color=colour, lw=lw, label=label)


def load_tables(args):
	# The sampled side can come from another sweep: --sampled-table points at the
	# pten_site_table_sampled.csv that `pten_k_sites.py compare` wrote for it (the g(U_am)
	# sweep writes pten_natural/logrev/). Everything else -- the alignments, the variant
	# databases -- is the same whatever energy was sampled.
	nat = pd.read_csv(getattr(args, "sampled_table", None)
		or os.path.join(args.nat_dir, "matched16k", "pten_site_table_sampled.csv"))
	var = pd.read_csv(os.path.join(args.var_dir, "kset_profiles.tsv"), sep="\t")
	msa = pd.read_csv(os.path.join(args.nat_dir, "msa_sources", "msa_site_entropy.tsv"), sep="\t")
	t = nat.merge(var.drop(columns=[c for c in ("ref_aa", "uniprot_pos") if c in var]), on="site", how="left")
	t = t.merge(msa.drop(columns=[c for c in ("ref_aa", "uniprot_pos") if c in msa]), on="site", how="left")
	return t[t.native].copy()


# Everything the report draws a per-site entropy for, in one place: key -> (column, colour,
# Where each profile's numbers come from, printed in the figure titles so a figure can be
# traced to its source without the report. Matched by the longest key that the panel key or
# the column name starts with.
SOURCES = {
	"sampled": "ESM3 sampler, U_am chains in pten1d5r_study (this work)",
	"nat_vertebrate": "UniRef90 MSA of 1D5R_A (OpenProteinSet HHblits a3m), identity >= 0.90 tier",
	"nat_orthologs": "UniRef90 MSA of 1D5R_A (OpenProteinSet), identity >= 0.70 tier",
	"nat_family": "UniRef90 MSA of 1D5R_A (OpenProteinSet), coverage >= 0.8 tier",
	"nat_pdomain": "UniRef90 MSA of 1D5R_A (OpenProteinSet), phosphatase-domain tier",
	"uniref100": "UniRef100, UniProt 'pten' search realigned with pyhmmer (databases/pten_uniref100.fasta)",
	"bfd": "BFD + Uniclust30 MSA of 1D5R_A (OpenProteinSet HHblits a3m), coverage >= 0.8 tier",
	"mgnify": "MGnify MSA of 1D5R_A (OpenProteinSet jackhmmer a3m), coverage >= 0.8 tier",
	"cbio": "cBioPortal TCGA PanCancer missense (databases/cbioportal_pten.tsv)",
	"clinvar": "ClinVar download of 2026-11-18, canonical transcript NM_000314",
	"gnomad": "gnomAD v4.1 download, transcript ENST00000371953.8",
	"consensus": "cBioPortal + ClinVar + gnomAD merged (pten_variants_merged.tsv)",
	"tumour_only": "cBioPortal + ClinVar + gnomAD merged (pten_variants_merged.tsv)",
	"population_only": "cBioPortal + ClinVar + gnomAD merged (pten_variants_merged.tsv)",
}


# A variant "density" is NOT an entropy: it is, per site, the number of DISTINCT missense
# variants of that class observed there divided by the number of distinct amino acids a
# single base change can reach from that codon (5-7 of the 19). So it is the fraction of the
# site's one-base-reachable substitutions that the database has seen -- a number in [0, 1]
# that the genetic code cannot bias, which the raw count can. See pten_variants.py.
DENSITY_LABEL = "variant density\n[observed / SNV-reachable subs]"


def source_of(*keys):
	"""The data source behind these panel keys or column names, deduplicated and joined."""
	out = []
	for k in keys:
		hit = max((p for p in SOURCES if str(k).startswith(p)), key=len, default=None)
		if hit and SOURCES[hit] not in out:
			out.append(SOURCES[hit])
	return "; ".join(out)


# title). The report's per-database figures are generated by looping over this.
def sampler_temperatures(t):
	"""The temperatures the sampled table actually carries, coldest first.

	The U_am ladder has T4/T8/T16; the g(U_am) sweep has T_f 0.0012 to 0.206, so the three
	per-temperature entropy figures cannot be hard-coded. Columns are T<value>_entropy, and
	a second start is written as T<value>.c1_entropy, which is left out here.
	"""
	Ts = [c[1:-len("_entropy")] for c in t.columns
		if c.startswith("T") and c.endswith("_entropy") and ".c1" not in c]
	out = []
	for T in Ts:
		try:
			out.append((float(T), T))
		except ValueError:
			continue
	return [name for _, name in sorted(out)]


def entropy_panels(t):
	p = [(f"sampled_T{T}", f"T{T}_entropy", C_SAMPLED, f"Sampler, T = {T}")
		for T in sampler_temperatures(t)]
	p += [
		("nat_vertebrate", "nat_vertebrate_entropy", C_NAT, "Vertebrate orthologues"),
		("nat_orthologs", "nat_orthologs_entropy", C_NAT, "Orthologues"),
		("nat_family", "nat_family_entropy", C_FAMILY, "PTEN-like family (UniRef90)"),
		("nat_pdomain", "nat_pdomain_entropy", C_FAMILY, "Phosphatase-domain tier"),
		("uniref100_orthologs", "uniref100_orthologs", C_NAT, "Orthologues (UniRef100)"),
		("uniref100_family", "uniref100_family", C_FAMILY, "PTEN-like family (UniRef100)"),
		("bfd_family", "bfd_family", C_FAMILY, "PTEN-like family (BFD)"),
		("mgnify_family", "mgnify_family", C_FAMILY, "PTEN-like family (MGnify)"),
		("cbio_all", "cbio_all_subst_entropy", C_TUMOUR, "cBioPortal, all tumour missense"),
		("cbio_recurrent", "cbio_recurrent_subst_entropy", C_TUMOUR, "cBioPortal, recurrent variants"),
		("cbio_endometrial", "cbio_endometrial_subst_entropy", C_TUMOUR, "cBioPortal, endometrial"),
		("cbio_glioblastoma", "cbio_glioblastoma_subst_entropy", C_TUMOUR, "cBioPortal, glioblastoma"),
		("clinvar_all", "clinvar_all_subst_entropy", C_CLINVAR, "ClinVar, all missense"),
		("clinvar_PLP", "clinvar_PLP_subst_entropy", C_CLINVAR, "ClinVar pathogenic / likely pathogenic"),
		("clinvar_VUS", "clinvar_VUS_subst_entropy", C_VUS, "ClinVar, uncertain significance"),
		("gnomad_all", "gnomad_all_subst_entropy", C_POP, "gnomAD, all missense"),
		("gnomad_ac2", "gnomad_ac2_subst_entropy", C_POP, "gnomAD, allele count >= 2"),
		("consensus_damaging", "consensus_damaging_subst_entropy", C_TUMOUR, "Consensus damaging"),
		("consensus_tolerated", "consensus_tolerated_subst_entropy", C_POP, "Consensus tolerated"),
		("tumour_only", "tumour_only_subst_entropy", C_TUMOUR, "Seen in tumours only"),
		("population_only", "population_only_subst_entropy", C_POP, "Seen in the population only"),
	]
	return [(k, c, col, title) for k, c, col, title in p if c in t.columns and t[c].notna().any()]


def cmd_figures(args):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	ref, rmap = reference_map()
	t = load_tables(args)
	rm = rmap[rmap.native]
	x = t.uniprot_pos.values
	os.makedirs(args.fig_dir, exist_ok=True)
	made = []

	def save(fig, name):
		path = os.path.join(args.fig_dir, name)
		fig.savefig(path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
		plt.close(fig)
		made.append(name)
		print("  ", name, flush=True)

	# --------------------------------------------------- 1. the sampler's entropy profile
	temps = [c[1:-8] for c in t.columns if c.startswith("T") and c.endswith("_entropy") and ".c1" not in c]
	temps = [T for T in temps if f"T{T}_entropy" in t.columns]
	order = sorted(temps, key=float)
	fig, axes = plt.subplots(len(order), 1, figsize=(11, 1.05 * len(order)), sharex=True, layout="constrained")
	cmap = matplotlib.colormaps["Blues"](np.linspace(0.42, 0.95, len(order)))
	for ax, T, col in zip(np.atleast_1d(axes), order, cmap):
		style(ax); domain_bands(ax, rm)
		profile(ax, x, t[f"T{T}_entropy"].values, col, None)
		ax.set_ylabel(f"T = {T}", fontsize=8.5, color=INK, rotation=0, ha="right", va="center")
		ax.set_ylim(0, max(0.05, float(np.nanmax(t[[f'T{T}_entropy' for T in order]].values))))
	np.atleast_1d(axes)[-1].set_xlabel("UniProt position", fontsize=9.5, color=INK)
	fig.suptitle("Per-site sampled entropy along the temperature ladder   [nats]",
		fontsize=11, color=INK, ha="left", x=0.01)
	save(fig, "pten_atlas_entropy_sampled_ladder.png")

	# ----------------------------------------- 2. overview: occurrences, every source
	# An alignment deposits no "variants", so its occurrence-like quantity is the EFFECTIVE
	# number of amino acid types at the site, exp(H). It is on a different scale from the
	# counts above it and the row label says so; see pten_atlas_figures.md.
	for src in ("uniref90_orthologs", "uniref100_orthologs"):
		if src in t.columns:
			t[f"{src}_eff"] = np.exp(pd.to_numeric(t[src], errors="coerce"))
	occ = [("Sampler T = 4, accepted moves", "T4_accepted", C_SAMPLED),
		("Sampler T = 8, accepted moves", "T8_accepted", C_SAMPLED),
		("Orthologues UniRef90, eff. amino acids", "uniref90_orthologs_eff", C_NAT),
		("Orthologues UniRef100, eff. amino acids", "uniref100_orthologs_eff", C_NAT),
		("cBioPortal, tumour missense", "cbio_all_n", C_TUMOUR),
		("cBioPortal, recurrent", "cbio_recurrent_n", C_TUMOUR),
		("ClinVar, all missense", "clinvar_all_n", C_CLINVAR),
		("ClinVar pathogenic / likely", "clinvar_PLP_n", C_CLINVAR),
		("ClinVar uncertain", "clinvar_VUS_n", C_VUS),
		("gnomAD, population", "gnomad_all_n", C_POP),
		("Consensus damaging", "consensus_damaging_n", C_TUMOUR),
		("Consensus tolerated", "consensus_tolerated_n", C_POP)]
	occ = [o for o in occ if o[1] in t.columns]
	fig, axes = plt.subplots(len(occ), 1, figsize=(11.5, 1.0 * len(occ)), sharex=True, layout="constrained")
	for ax, (title, col, colour) in zip(axes, occ):
		style(ax); domain_bands(ax, rm)
		profile(ax, x, pd.to_numeric(t[col], errors="coerce").values, colour, None)
		ax.set_ylabel(title, fontsize=7.6, color=INK, rotation=0, ha="right", va="center")
	axes[-1].set_xlabel("UniProt position", fontsize=9.5, color=INK)
	fig.suptitle("Occurrences per site: what each database actually samples",
		fontsize=11.5, color=INK, ha="left", x=0.01)
	save(fig, "pten_atlas_overview_occurrences.png")

	# ----------------------------------------- 3. overview: entropy, every source
	ent = [("Sampler T = 4", "T4_entropy", C_SAMPLED), ("Sampler T = 8", "T8_entropy", C_SAMPLED),
		("Orthologues UniRef90", "nat_orthologs_entropy", C_NAT),
		("Orthologues UniRef100", "uniref100_orthologs", C_NAT),
		("PTEN-like family UniRef90", "nat_family_entropy", C_FAMILY),
		("PTEN-like family UniRef100", "uniref100_family", C_FAMILY),
		("Phosphatase tier UniRef90", "nat_pdomain_entropy", C_FAMILY),
		("cBioPortal, all", "cbio_all_subst_entropy", C_TUMOUR),
		("ClinVar, all missense", "clinvar_all_subst_entropy", C_CLINVAR),
		("ClinVar P/LP", "clinvar_PLP_subst_entropy", C_CLINVAR),
		("ClinVar VUS", "clinvar_VUS_subst_entropy", C_VUS),
		("gnomAD", "gnomad_all_subst_entropy", C_POP)]
	ent = [e for e in ent if e[1] in t.columns]
	fig, axes = plt.subplots(len(ent), 1, figsize=(11.5, 1.0 * len(ent)), sharex=True, layout="constrained")
	for ax, (title, col, colour) in zip(axes, ent):
		style(ax); domain_bands(ax, rm)
		profile(ax, x, pd.to_numeric(t[col], errors="coerce").values, colour, None)
		ax.set_ylabel(title, fontsize=7.6, color=INK, rotation=0, ha="right", va="center")
	axes[-1].set_xlabel("UniProt position", fontsize=9.5, color=INK)
	fig.suptitle("Substitution entropy per site  [nats]: the same sites, every source",
		fontsize=11.5, color=INK, ha="left", x=0.01)
	save(fig, "pten_atlas_overview_entropy.png")

	# ------------------------------- 3b. the same stack, with the sampler K-sites highlighted
	# The shading is the ZAMBON set -- zero entropy at every temperature below the transition,
	# the paper's own rule. The two sigma-cut sets are drawn in the strip on top for
	# comparison only; they do not contribute to the shading.
	kcols = [("K_zambon", "Zambon rule"), ("K_sampled_T4", "sigma cut, T = 4"),
		("K_sampled_T8", "sigma cut, T = 8")]
	kcols = [(c, lab) for c, lab in kcols if c in t.columns]
	if kcols and kcols[0][0] == "K_zambon":
		kmask = t["K_zambon"].fillna(False).astype(bool).values
		kpos = x[kmask]
		fig, axes = plt.subplots(len(ent) + 1, 1, figsize=(11.5, 1.0 * len(ent) + 1.1), sharex=True,
			layout="constrained", height_ratios=[0.75] + [1] * len(ent))
		# top strip: which rule puts each site in a K-set
		top = axes[0]
		style(top); domain_bands(top, rm)
		for i, (c, lab) in enumerate(kcols):
			m = t[c].fillna(False).astype(bool).values
			top.scatter(x[m], np.full(m.sum(), len(kcols) - 1 - i), s=9, marker="s",
				color=C_SAMPLED, alpha=1.0 if c == "K_zambon" else 0.42, linewidths=0)
		top.set_yticks(range(len(kcols))[::-1])
		top.set_yticklabels([lab for _, lab in kcols], fontsize=7.6, color=INK)
		top.set_ylim(-0.6, len(kcols) - 0.4)
		top.grid(False)
		top.set_ylabel("sampler\nK-sites", fontsize=7.6, color=INK, rotation=0, ha="right", va="center")
		for ax, (title, col, colour) in zip(axes[1:], ent):
			style(ax); domain_bands(ax, rm)
			for xp in kpos:
				ax.axvspan(xp - 0.5, xp + 0.5, color=C_SAMPLED, alpha=0.13, lw=0, zorder=0.5)
			profile(ax, x, pd.to_numeric(t[col], errors="coerce").values, colour, None)
			ax.set_ylabel(title, fontsize=7.6, color=INK, rotation=0, ha="right", va="center")
		axes[-1].set_xlabel("UniProt position", fontsize=9.5, color=INK)
		fig.suptitle(f"Substitution entropy per site  [nats], with the {int(kmask.sum())} sampler "
			"K-sites of the Zambon 2024 rule shaded in blue", fontsize=11.5, color=INK,
			ha="left", x=0.01)
		save(fig, "pten_atlas_overview_entropy_ksites.png")

	# ----------------------------------------- 4. one entropy figure per database
	for key, col, colour, title in entropy_panels(t):
		y = pd.to_numeric(t[col], errors="coerce").values
		fig, ax = plt.subplots(figsize=(11, 2.5), layout="constrained")
		style(ax); domain_bands(ax, rm)
		profile(ax, x, y, colour, None)
		n_ok = int(np.isfinite(y).sum())
		ax.set_xlabel("UniProt position", fontsize=9.5, color=INK)
		ax.set_ylabel("entropy  [nats]", fontsize=9.5, color=INK)
		ax.set_title(f"{title}   ({n_ok} sites with a value, mean {np.nanmean(y):.2f} nats)"
			f"\nsource: {source_of(key, col)}", fontsize=10.5, color=INK, loc="left")
		save(fig, f"pten_atlas_entropy_{key}.png")

	# ----------------------------------------- 5. pathogenic against benign
	pairs = [("clinvar_PLP_density", "gnomad_all_density", "ClinVar pathogenic", "gnomAD population",
		"pten_atlas_contrast_plp_vs_gnomad.png", DENSITY_LABEL),
		("consensus_damaging_density", "consensus_tolerated_density", "Consensus damaging",
		"Consensus tolerated", "pten_atlas_contrast_damaging_vs_tolerated.png", DENSITY_LABEL),
		("tumour_only_density", "population_only_density", "Tumour only", "Population only",
		"pten_atlas_contrast_tumour_vs_population.png", DENSITY_LABEL)]
	for a_col, b_col, a_lab, b_lab, name, ylab in pairs:
		if a_col not in t.columns or b_col not in t.columns:
			continue
		a = pd.to_numeric(t[a_col], errors="coerce").fillna(0).values
		b = pd.to_numeric(t[b_col], errors="coerce").fillna(0).values
		fig, ax = plt.subplots(2, 1, figsize=(11.5, 5.0), sharex=True, layout="constrained",
			height_ratios=[1.6, 1])
		style(ax[0]); domain_bands(ax[0], rm)
		ax[0].bar(x, a, width=1.0, color=C_TUMOUR, linewidth=0, label=a_lab)
		ax[0].bar(x, -b, width=1.0, color=C_POP, linewidth=0, label=b_lab)
		ax[0].axhline(0, color=MUTED, lw=0.8)
		ax[0].set_ylabel(ylab, fontsize=9.5, color=INK)
		ax[0].legend(fontsize=8.5, frameon=False, loc="upper right", labelcolor=INK, ncols=2)
		ax[0].set_title(f"{a_lab} against {b_lab}, mirrored"
			f"\nsource: {source_of(a_col, b_col)}", fontsize=10.5, color=INK, loc="left")
		style(ax[1]); domain_bands(ax[1], rm)
		diff = a - b
		ax[1].bar(x, diff, width=1.0, linewidth=0,
			color=np.where(diff >= 0, C_TUMOUR, C_POP))
		ax[1].axhline(0, color=MUTED, lw=0.8)
		ax[1].set_ylabel("difference", fontsize=9.5, color=INK)
		ax[1].set_xlabel("UniProt position", fontsize=9.5, color=INK)
		save(fig, name)

	# ----------------------------------------- 5b. the ceiling on a variant database's entropy
	ceil = [("cBioPortal, all", "cbio_all_n", "cbio_all_subst_entropy", C_TUMOUR),
		("ClinVar P/LP", "clinvar_PLP_n", "clinvar_PLP_subst_entropy", C_CLINVAR),
		("ClinVar VUS", "clinvar_VUS_n", "clinvar_VUS_subst_entropy", C_VUS),
		("gnomAD", "gnomad_all_n", "gnomad_all_subst_entropy", C_POP)]
	ceil = [c for c in ceil if c[1] in t.columns and c[2] in t.columns]
	if ceil:
		fig, axes = plt.subplots(1, len(ceil), figsize=(3.3 * len(ceil), 3.1), layout="constrained",
			sharey=True)
		for ax, (title, ncol, ecol, colour) in zip(np.atleast_1d(axes), ceil):
			style(ax)
			n = pd.to_numeric(t[ncol], errors="coerce").values
			e = pd.to_numeric(t[ecol], errors="coerce").values
			keep = np.isfinite(n) & np.isfinite(e) & (n > 0)
			jitter = np.random.default_rng(0).normal(0, 0.06, keep.sum())
			ax.scatter(n[keep] + jitter, e[keep], s=14, color=colour, alpha=0.55, linewidths=0)
			k = np.arange(1, max(2, int(np.nanmax(n[keep])) + 1))
			ax.plot(k, np.log(k), color=INK, lw=1, ls="--")
			ax.set_xlabel("variants observed at the site", fontsize=9, color=INK)
			ax.set_title(title, fontsize=10, color=INK, loc="left")
		np.atleast_1d(axes)[0].set_ylabel("substitution entropy  [nats]", fontsize=9, color=INK)
		fig.suptitle("A variant database's per-site entropy is capped by how many variants were "
			"deposited there (dashed: log n)", fontsize=10.5, color=INK, ha="left", x=0.01)
		save(fig, "pten_atlas_entropy_ceiling.png")

	# ----------------------------------------- 5c. how the profiles relate to each other
	prof = [(title, col) for _, col, _, title in entropy_panels(t)]
	prof += [(lab, c) for lab, c in (("cBioPortal density", "cbio_all_density"),
		("ClinVar P/LP density", "clinvar_PLP_density"), ("gnomAD density", "gnomad_all_density"),
		("VAMP-seq abundance", "abundance_mean"), ("Mighell activity", "activity_mean"),
		("Solvent accessibility", "rsa")) if c in t.columns]
	X = pd.DataFrame({lab: pd.to_numeric(t[c], errors="coerce") for lab, c in prof})
	C = X.corr(method="spearman", min_periods=args.min_overlap)
	os.makedirs(args.out_dir, exist_ok=True)
	C.round(4).to_csv(os.path.join(args.out_dir, "profile_correlations.tsv"), sep="\t")
	fig, ax = plt.subplots(figsize=(0.42 * len(C) + 4.0, 0.42 * len(C) + 3.2), layout="constrained")
	im = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1)
	ax.set_xticks(range(len(C))); ax.set_xticklabels(C.columns, rotation=90, fontsize=7.5, color=INK)
	ax.set_yticks(range(len(C))); ax.set_yticklabels(C.index, fontsize=7.5, color=INK)
	for sp in ax.spines.values():
		sp.set_visible(False)
	ax.tick_params(length=0)
	cb = fig.colorbar(im, ax=ax, shrink=0.6)
	cb.set_label("Spearman rho over the 322 native sites", fontsize=8.5, color=INK)
	cb.outline.set_visible(False)
	ax.set_title("Every per-site profile against every other", fontsize=11, color=INK, loc="left")
	save(fig, "pten_atlas_profile_correlations.png")

	# ----------------------------------------- 6. Hamming distributions
	hpath = os.path.join(args.out_dir, "hamming_distances.tsv.gz")
	if os.path.exists(hpath):
		h = pd.read_csv(hpath, sep="\t")
		summary = pd.read_csv(os.path.join(args.out_dir, "hamming_summary.tsv"), sep="\t")
		for which, name, title in (
				("to_reference", "pten_atlas_hamming_to_reference.png",
					"Hamming distance to the PTEN reference, database by database"),
				("pairwise", "pten_atlas_hamming_pairwise.png",
					"Pairwise Hamming distance inside each database")):
			sub = h[h.which == which]
			# The two POOLED rows are left out of these two figures (they stay in
			# hamming_summary.tsv and hamming_distances.tsv.gz). Neither is a distribution
			# of anything: "sampler, all T" mixes temperatures whose medians run from 19 to
			# 272 substitutions, so its violin is the shape of the temperature grid rather
			# than of an ensemble, and "random mutants, all N" pools the control's 18
			# mutation levels, which were chosen to span the range by construction.
			sub = sub[~sub.database.isin(POOLED_ROWS)]
			present = set(sub.database)
			kind = dict(zip(summary.database, summary.kind))
			# Grouped bottom-up: alignments, then the variant databases, then the control,
			# then the sampler by temperature, so the eye reads one family at a time.
			def grp(l):
				if l.startswith("sampler T="):
					return (4, float(l.split("=")[1]))
				return ({"alignment": 0, "single variants": 1, "tumour samples": 1,
					"control": 2, "sampled": 3}.get(kind.get(l), 5), 0.)
			labels = sorted([l for l in summary.database
				if l in present and l not in POOLED_ROWS], key=grp)
			fig, ax = plt.subplots(figsize=(11, 0.42 * len(labels) + 2.2), layout="constrained")
			style(ax)
			ax.grid(axis="x", color=GRID, lw=0.6)
			ax.grid(axis="y", visible=False)
			for i, lab in enumerate(labels):
				v = sub[sub.database == lab].distance.values
				k = kind.get(lab)
				colour = (C_SAMPLED if k == "sampled" else "#8a8a8a" if k == "control" else
					C_TUMOUR if "cBio" in lab else C_CLINVAR if "ClinVar" in lab else
					C_POP if "gnomAD" in lab else C_NAT)
				parts = ax.violinplot([v], positions=[i], orientation="horizontal", widths=0.85,
					showextrema=False, showmedians=True)
				for b in parts["bodies"]:
					b.set_facecolor(colour); b.set_alpha(0.55); b.set_edgecolor("none")
				parts["cmedians"].set_color(INK); parts["cmedians"].set_linewidth(1.0)
				# A single-variant database is a spike at 1 that a violin cannot show: mark it.
				if np.ptp(v) == 0:
					ax.plot([v[0]], [i], marker="|", color=colour, ms=14, mew=2.2)
			edges, acc = [], 0
			for g in range(4):
				acc += sum(grp(l)[0] == g for l in labels)
				if 0 < acc < len(labels):
					edges.append(acc - 0.5)
			for e in edges:
				ax.axhline(e, color=GRID, lw=1.0)
			ax.set_yticks(range(len(labels)))
			ax.set_yticklabels(labels, fontsize=8.5, color=INK)
			# A sampler temperature whose equilibrium is not demonstrated is labelled in red.
			# Every frame plotted here is already past t_eq (energy_rmsd/frames.tsv starts
			# well beyond it at every T); what the colour marks is the stronger question of
			# whether two different starts have met, not where the window begins.
			eq = equilibrium_verdicts(getattr(args, "eq_status", None) or EQ_STATUS)
			flagged = []
			for tick, lab in zip(ax.get_yticklabels(), labels):
				if not lab.startswith("sampler"):
					continue
				ok = eq.get(float(lab.split("=")[1]), False)
				if not ok:
					tick.set_color(C_NOT_EQ)
					flagged.append(lab)
			ax.set_xlabel("Hamming distance  [substitutions over the compared columns]",
				fontsize=9.5, color=INK)
			ax.set_title(title, fontsize=11.5, color=INK, loc="left")
			if flagged:
				fig.text(0.01, -0.012, "Red: equilibrium not demonstrated across two starts "
					"-- the two $\\langle U\\rangle$ differ by 2 s.e. or more, or R-hat is "
					"over 1.05; see docs/pten_equilibrium.md sections 2.5 and 2.7. All frames "
					"are inside the post-$t_{eq}$ window either way.",
					fontsize=8, color=C_NOT_EQ, ha="left", va="top")
			save(fig, name)

	print(f"\n{len(made)} figures -> {args.fig_dir}")


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)
	for name in ("hamming", "figures"):
		p = sub.add_parser(name)
		p.add_argument("--nat-dir", default=DEF_NAT)
		p.add_argument("--var-dir", default=DEF_VAR)
		p.add_argument("--out-dir", default=DEF_OUT)
	h = sub.choices["hamming"]
	h.add_argument("--raw-dir", default=os.path.join(DEF_NAT, "raw"))
	h.add_argument("--frames", default=DEF_FRAMES)
	h.add_argument("--controls", default=DEF_CONTROLS)
	h.add_argument("--tiers", nargs="+", default=["vertebrate", "orthologs", "family", "pdomain"])
	h.add_argument("--pair-cap", type=int, default=1200,
		help="rows kept for the pairwise distances; above this a seeded subsample is drawn")
	h.add_argument("--store-cap", type=int, default=120000, help="pairwise values written per database")
	h.add_argument("--seed", type=int, default=0)
	h.set_defaults(func=cmd_hamming)
	f = sub.choices["figures"]
	f.add_argument("--fig-dir", default=DEF_FIG)
	f.add_argument("--dpi", type=int, default=190)
	f.add_argument("--min-overlap", type=int, default=30,
		help="sites a pair of profiles must share before their correlation is reported")
	f.add_argument("--sampled-table", default=None,
		help="pten_site_table_sampled.csv of another sweep (default: the U_am ladder's "
			"matched16k table); the per-temperature figures follow its own columns")
	f.add_argument("--eq-status", default=None,
		help="equilibrium_status.csv keyed by temperature, for the red marks on the Hamming "
			"figures (default: the U_am ladder's)")
	f.set_defaults(func=cmd_figures)
	a = ap.parse_args()
	a.func(a)


if __name__ == "__main__":
	main()
