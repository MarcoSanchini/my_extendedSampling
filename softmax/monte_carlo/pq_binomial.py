"""p(q), the distribution of similarity between pairs of sampled sequences, and Zambon's
binomial model of it (Phys. Biol. 21 026002, figure 3 and equation 9).

Marco asked on 2026-12-31 whether that model makes sense for us. It does, and it is cheap:
q is the fraction of sites at which two SAMPLED sequences carry the same amino acid (not the
similarity to the reference, which is what our Hamming figures show), and the model says

    p(q) = C(N - Nf, qN - Nf) (1/naa)^{qN - Nf} (1 - 1/naa)^{N(1-q)}                      (9)

i.e. Nf sites are frozen and identical in every sequence and the other N - Nf are drawn
independently and uniformly from an effective alphabet of naa letters, so the number of
matches is Nf plus a Binomial(N - Nf, 1/naa). Two parameters, fitted here by maximum
likelihood: for each integer Nf the alphabet follows from the mean, and Nf is chosen by the
likelihood.

THE MODEL BUNDLES TWO ASSUMPTIONS, and our data can separate them, which Zambon's could not:
sites are independent, AND the variable ones are equivalent. So this script also fits a
SITE-RESOLVED null, the Poisson binomial built from our own measured per-site composition:
site i matches with probability qi = sum_alpha pi(alpha)^2, the matches are independent across
sites, mean = sum qi and variance = sum qi(1 - qi). If the measured p(q) is wider than that,
the excess is CORRELATION BETWEEN SITES -- the thing a binomial can never show, and the thing
an independent-site energy like U_am is not supposed to have.

Pairs are counted three ways because at the cold end it matters: within each chain, across the
two chains of a temperature (the honest number -- two chains that sit in different basins
cannot fake a narrow p(q)), and all pairs pooled, which is what the paper plots.

Usage, all CPU, from softmax/monte_carlo:
    python -u pq_binomial.py --frames energy_rmsd/logrev_frames.tsv --tag logrev \\
        --out-dir ../docs/figures/logrev/after_sampling
    python -u pq_binomial.py --frames energy_rmsd/frames.tsv --tag uam \\
        --out-dir ../docs/figures/thermo
"""
import argparse
import math
import os

import numpy as np
import pandas as pd
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
INK, COOL, WARM, GREY = "#1f2937", "#2563eb", "#c2622d", "#9ca3af"


def codes(seqs):
	"""(n_seq, N) uint8 array of the sequences."""
	return np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(len(seqs), -1)


def match_counts(A, B=None):
	"""Number of identical sites for every pair: within A, or between A and B."""
	if B is None:
		n = len(A)
		i, j = np.triu_indices(n, 1)
		return (A[i] == A[j]).sum(axis=1)
	out = np.empty(len(A) * len(B), dtype=np.int32)
	k = 0
	for a in A:
		out[k:k + len(B)] = (B == a).sum(axis=1)
		k += len(B)
	return out


def fit_binomial(m, N):
	"""Maximum-likelihood (Nf, naa) of equation (9) for observed match counts m.

	For a given Nf the binomial's success probability is fixed by the mean, so the likelihood
	is a one-dimensional scan over the integer Nf, which must not exceed the smallest observed
	match count (a frozen site matches in every pair, by definition).
	"""
	m = np.asarray(m, float)
	best = None
	for Nf in range(0, int(m.min()) + 1):
		M = N - Nf
		if M <= 0:
			continue
		p = (m.mean() - Nf) / M
		if not (1e-9 < p < 1 - 1e-9):
			continue
		k = m - Nf
		ll = float(np.sum(gammaln(M + 1) - gammaln(k + 1) - gammaln(M - k + 1)
			+ k * math.log(p) + (M - k) * math.log1p(-p)))
		if best is None or ll > best[0]:
			best = (ll, Nf, 1.0 / p)
	return best   # (loglik, Nf, naa)


def binom_pmf(N, Nf, naa, ks):
	M, p = N - Nf, 1.0 / naa
	k = np.asarray(ks, float) - Nf
	ok = (k >= 0) & (k <= M)
	out = np.zeros(len(k))
	kk = k[ok]
	out[ok] = np.exp(gammaln(M + 1) - gammaln(kk + 1) - gammaln(M - kk + 1)
		+ kk * math.log(p) + (M - kk) * math.log1p(-p))
	return out


def site_null(A):
	"""Mean and sd of the match count under independent sites with the MEASURED composition."""
	n, N = A.shape
	q = np.zeros(N)
	for i in range(N):
		_, c = np.unique(A[:, i], return_counts=True)
		f = c / c.sum()
		# unbiased estimate of the probability that two DIFFERENT draws agree
		q[i] = (np.sum(c * (c - 1))) / (c.sum() * (c.sum() - 1)) if c.sum() > 1 else 1.0
	return float(q.sum()), float(math.sqrt(np.sum(q * (1 - q)))), q


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--frames", default="energy_rmsd/logrev_frames.tsv")
	ap.add_argument("--out-dir", default="../docs/figures/logrev/after_sampling")
	ap.add_argument("--tag", default="logrev")
	ap.add_argument("--decimate", type=int, default=2,
		help="also fit on every k-th frame, the paper's check that long correlation times are "
			"not making p(q) look narrow")
	a = ap.parse_args()
	out = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(HERE, a.out_dir)
	os.makedirs(out, exist_ok=True)

	d = pd.read_csv(os.path.join(HERE, a.frames) if not os.path.isabs(a.frames) else a.frames,
		sep="\t")
	N = len(d.seq.iloc[0])
	print(f"{len(d)} frames, N = {N}, {d['T'].nunique()} temperatures\n")

	rows, curves = [], {}
	for T, g in d.groupby("T"):
		chains = [codes(list(s.seq)) for _, s in g.groupby("chain")] if "chain" in g else []
		chains = [c for c in chains if len(c) > 1]
		A = codes(list(g.seq))
		m_all = match_counts(A)
		m_within = np.concatenate([match_counts(c) for c in chains]) if chains else m_all
		m_cross = (match_counts(chains[0], chains[1]) if len(chains) == 2
			else np.array([], dtype=int))
		ll, Nf, naa = fit_binomial(m_all, N)
		mu_s, sd_s, _ = site_null(A)
		dec = fit_binomial(match_counts(A[::a.decimate]), N) if len(A) > 4 * a.decimate else None
		# the honest fit: pairs taken from DIFFERENT chains, which share no history
		if len(m_cross) > 10:
			llx, Nfx, naax = fit_binomial(m_cross, N)
			sdx = m_cross.std(ddof=1)
			sd_binx = math.sqrt((N - Nfx) * (1 / naax) * (1 - 1 / naax))
		else:
			Nfx, naax, sdx, sd_binx = np.nan, np.nan, np.nan, np.nan
		rows.append(dict(T=T, n_frames=len(A), n_pairs=len(m_all),
			q_mean=m_all.mean() / N, q_mode=np.bincount(m_all).argmax() / N,
			q_sd=m_all.std(ddof=1) / N,
			q_within=m_within.mean() / N,
			q_cross=(m_cross.mean() / N if len(m_cross) else float("nan")),
			Nf=Nf, naa=naa,
			Nf_cross=Nfx, naa_cross=naax,
			sd_cross=sdx / N, sd_binom_cross=sd_binx / N,
			wr_cross=(sdx / sd_binx if sd_binx and np.isfinite(sd_binx) else np.nan),
			Nf_dec=(dec[1] if dec else np.nan), naa_dec=(dec[2] if dec else np.nan),
			sd_binom=math.sqrt((N - Nf) * (1 / naa) * (1 - 1 / naa)) / N,
			q_site_null=mu_s / N, sd_site_null=sd_s / N,
			width_ratio=(m_all.std(ddof=1) / sd_s if sd_s > 0 else np.nan)))
		curves[T] = (m_all, Nf, naa, mu_s, sd_s, m_cross, Nfx, naax)

	r = pd.DataFrame(rows).sort_values("T")
	pd.set_option("display.width", 200)
	print(r.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
	r.to_csv(os.path.join(out, f"pq_fit_{a.tag}.csv"), index=False)
	figure(curves, r, N, os.path.join(out, f"pq_binomial_{a.tag}.png"), a.tag)


def figure(curves, r, N, path, tag):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	Ts = sorted(curves)
	cm = plt.get_cmap("viridis")
	fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
	for i, T in enumerate(Ts):
		m, Nf, naa, mu_s, sd_s, mx, Nfx, naax = curves[T]
		col = cm(i / max(len(Ts) - 1, 1))
		ks = np.arange(m.min(), m.max() + 1)
		h = np.bincount(m, minlength=int(m.max()) + 1)[ks] / len(m)
		ax[0].plot(ks / N, h * N, "-", color=col, lw=1.1, label=f"{T:g}")
		ax[0].plot(ks / N, binom_pmf(N, Nf, naa, ks) * N, ":", color=col, lw=1.0)
	ax[0].set_xlabel("$q$ (identity between two sampled sequences)", fontsize=9)
	ax[0].set_ylabel("$p(q)$", fontsize=9)
	ax[0].legend(fontsize=6, ncol=2, title="$T$", title_fontsize=6)
	ax[0].set_title("Measured (solid) and the binomial fit (dotted)", fontsize=10)

	ax[1].plot(r["T"], r["naa"], "o-", color=INK, ms=4, lw=1.3, label="$n_{aa}$ fitted")
	ax[1].axhline(20, color=GREY, lw=1, ls=":")
	ax[1].annotate("20: a free alphabet", xy=(0.03, 0.92), xycoords="axes fraction",
		fontsize=8, color="#4b5563")
	b = ax[1].twinx()
	b.plot(r["T"], r["Nf"], "s--", color=WARM, ms=4, lw=1.2, label="$N_f$")
	b.set_ylabel("$N_f$ (frozen sites)", fontsize=9, color=WARM)
	b.tick_params(labelsize=8, colors=WARM)
	ax[1].set_ylabel("$n_{aa}$ (effective alphabet)", fontsize=9)
	ax[1].set_title("The two fitted parameters", fontsize=10)

	ax[2].plot(r["T"], r["q_sd"] / r["sd_site_null"], "o-", color=INK, ms=4, lw=1.3,
		label="all pairs")
	ax[2].plot(r["T"], r["wr_cross"], "s--", color=COOL, ms=4, lw=1.2,
		label="pairs from different chains")
	ax[2].axhline(1.0, color=GREY, lw=1, ls=":")
	ax[2].annotate("1: independent sites with the measured composition",
		xy=(0.03, 0.92), xycoords="axes fraction", fontsize=8, color="#4b5563")
	ax[2].legend(fontsize=7)
	ax[2].set_ylabel("width of $p(q)$ / independent-site width", fontsize=9)
	ax[2].set_title("How much wider than independent sites", fontsize=10)

	for z in ax[1:]:
		z.set_xscale("log")
		z.set_xlabel("$T$", fontsize=9)
	for z in ax:
		z.grid(alpha=0.25, lw=0.5)
		z.tick_params(labelsize=8)
	fig.suptitle(f"$p(q)$ between sampled sequences and Zambon's binomial model ({tag}, "
		f"$N = {N}$)", fontsize=10.5)
	fig.tight_layout()
	fig.savefig(path, dpi=150, bbox_inches="tight")
	print(f"\nwrote {path}")


if __name__ == "__main__":
	main()
