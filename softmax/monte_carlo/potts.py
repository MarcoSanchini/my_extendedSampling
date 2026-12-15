"""
A Potts (DCA) model of the PTEN family, as an energy with no reference anchor.

WHY. U_am is a squared distance from ONE sequence, so its Boltzmann measure is a single basin
at every temperature and the natural homologues cannot be typical of it (they sit at the
99.7-100th percentile of the sampler's own frames at matched Hd). The decomposition of
2026-12-15 added that it is almost blind to the contact map and that its per-pair structure is
row redistribution, not coevolution. A Potts model is the standard object that has exactly
what U_am lacks: it is fitted to a FAMILY, so it is multi-modal and anchor-free, and its
couplings are pairwise and carry coevolution by construction.

    E(s) = - sum_i h_i(s_i) - sum_{i<j} J_ij(s_i, s_j)

It costs nothing to evaluate (a table lookup per pair, no GPU, no ESM3 forward), so it can
also serve as the CPU baseline the thesis needs: if a Potts model sampled at the right
temperature reproduces the K-sites and the per-site entropies, then the expensive energy has
to earn its cost against it.

METHODS
  mf   mean-field DCA (Morcos et al. 2011): J = -C^-1 on the reweighted, pseudocounted pair
       frequencies. One matrix inversion, about a minute on a laptop, no GPU. The default.
  plm  pseudo-likelihood maximisation (Ekeberg et al. 2013), the better fit, by minibatch
       Adam in torch. Minutes on a GPU, slow on CPU. Use --method plm --device cuda.

Subcommands
  fit      CPU (or GPU for plm). Reads the a3m, reweights at --theta identity, fits, writes an
           npz with h, J, the column map and the fitting metadata.
  score    CPU. Energies for a frames tsv or a scores csv, written as a new column.
  check    CPU. Sanity: the natural homologues against the sampler's frames and against random
           mutants, plus the contact-prediction AUC of the coupling norms against the
           reference decode's contact map -- the one external check that the couplings mean
           anything.

Usage
  python -u potts.py fit --msa pten_natural/msa_sources/uniref100_aligned.a3m \
      --out energy_rmsd/potts_uniref100.npz
  python -u potts.py score --model energy_rmsd/potts_uniref100.npz \
      --frames energy_rmsd/forms_frames.tsv --out energy_rmsd/potts_scores.csv
  python -u potts.py check --model energy_rmsd/potts_uniref100.npz
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.abspath(os.path.join(HERE, "..", "code"))
for _p in (HERE, CODE_DIR, os.path.join(CODE_DIR, "tests")):
	if _p not in sys.path:
		sys.path.insert(0, _p)

AA = "ACDEFGHIKLMNPQRSTVWY-"
Q = len(AA)
IDX = {c: i for i, c in enumerate(AA)}


def read_a3m(path, max_gap=0.2):
	"""The match columns of an a3m (upper case and '-'), which for this alignment are exactly
	the 324 columns of the construct, as the query is the construct itself."""
	names, seqs, buf, name = [], [], [], None
	with open(path) as fh:
		for line in fh:
			if line.startswith(">"):
				if buf:
					seqs.append("".join(buf)); buf = []
				names.append(line[1:].strip())
			else:
				buf.append(line.strip())
	if buf:
		seqs.append("".join(buf))
	keep = [i for i, c in enumerate(seqs[0]) if c.isupper() or c == "-"]
	L = len(keep)
	out, kept_names = [], []
	for nm, s in zip(names, seqs):
		row = [s[i] if i < len(s) else "-" for i in keep]
		row = [c.upper() if c.isalpha() else "-" for c in row]
		row = [c if c in IDX else "-" for c in row]
		if row.count("-") / L <= max_gap:
			out.append([IDX[c] for c in row])
			kept_names.append(nm)
	X = np.array(out, dtype=np.int8)
	print(f"{path}: {len(seqs)} sequences, {L} match columns, "
		f"{len(X)} kept at <= {max_gap:.0%} gaps")
	return X, kept_names, L


def reweight(X, theta=0.8):
	"""w_a = 1 / |{b : identity(a,b) >= theta}|, the standard DCA correction for the fact that
	a sequence database is not an independent sample."""
	N, L = X.shape
	oh = np.zeros((N, L * Q), dtype=np.float32)
	oh[np.arange(N)[:, None], np.arange(L)[None, :] * Q + X] = 1.0
	sim = oh @ oh.T / L
	w = 1.0 / np.maximum((sim >= theta).sum(1), 1)
	print(f"reweighting at {theta:.0%}: M_eff {w.sum():.1f} of {N} sequences")
	return w.astype(np.float64), oh


def frequencies(oh, w, L, pseudo=0.5):
	"""Reweighted single and pair frequencies with the standard DCA pseudocount: a weight
	`pseudo` x M_eff of a flat distribution, lam/Q on single sites and lam/Q^2 on pairs. The
	i == j blocks are not free -- f_ii(A,B) = f_i(A) delta_AB -- and setting them is what keeps
	the covariance invertible."""
	Meff = w.sum()
	lam = pseudo * Meff
	F = (oh * w[:, None]).T.astype(np.float64) @ oh.astype(np.float64)   # [LQ, LQ], weighted counts
	fi = np.diagonal(F).copy().reshape(L, Q)
	fi = (lam / Q + fi) / (Meff + lam)
	F = (lam / (Q * Q) + F) / (Meff + lam)
	for i in range(L):
		F[i * Q:(i + 1) * Q, i * Q:(i + 1) * Q] = np.diag(fi[i])
	return fi, F


def fit_mf(X, w, L, pseudo=0.5):
	"""Mean-field DCA: C = f_ij - f_i f_j on the first Q-1 states, J = -C^-1."""
	N = X.shape[0]
	oh = np.zeros((N, L * Q), dtype=np.float32)
	oh[np.arange(N)[:, None], np.arange(L)[None, :] * Q + X] = 1.0
	fi, fij = frequencies(oh, w, L, pseudo)
	# drop the last state (the gauge), giving a (L*(Q-1))^2 covariance
	keep = np.concatenate([np.arange(i * Q, i * Q + Q - 1) for i in range(L)])
	C = fij[np.ix_(keep, keep)] - np.outer(fi.reshape(-1)[keep], fi.reshape(-1)[keep])
	print(f"inverting a {C.shape[0]}x{C.shape[0]} covariance ...", flush=True)
	Jr = -np.linalg.inv(C.astype(np.float64))
	J = np.zeros((L * Q, L * Q))
	J[np.ix_(keep, keep)] = Jr
	J = J.reshape(L, Q, L, Q)
	for i in range(L):
		J[i, :, i, :] = 0.0
	# ising gauge, so the energies do not depend on an arbitrary reference state
	J = J - J.mean(1, keepdims=True) - J.mean(3, keepdims=True) + J.mean((1, 3), keepdims=True)
	# mean-field fields, with the same gauge
	h = np.log(np.maximum(fi, 1e-12))
	h = h - h.mean(1, keepdims=True)
	h = h - np.einsum("iajb,jb->ia", J, fi)
	h = h - h.mean(1, keepdims=True)
	return h, J


def fit_plm(X, w, L, l2=0.01, epochs=200, lr=0.05, device="cpu", batch=512, seed=0):
	"""Pseudo-likelihood maximisation, asymmetric then symmetrised. Slow on CPU."""
	import torch
	torch.manual_seed(seed)
	dev = torch.device(device)
	Xt = torch.as_tensor(X.astype(np.int64), device=dev)
	wt = torch.as_tensor(w / w.sum(), dtype=torch.float32, device=dev)
	N = len(Xt)
	J = torch.zeros(L, Q, L, Q, device=dev, requires_grad=True)
	h = torch.zeros(L, Q, device=dev, requires_grad=True)
	opt = torch.optim.Adam([J, h], lr=lr)
	oh_eye = torch.eye(Q, device=dev)
	for ep in range(epochs):
		perm = torch.randperm(N, device=dev)
		tot = 0.0
		for s in range(0, N, batch):
			b = perm[s:s + batch]
			oh = oh_eye[Xt[b]]                               # [B, L, Q]
			Js = 0.5 * (J + J.permute(2, 3, 0, 1))
			Js = Js - torch.diag_embed(                      # no self coupling
				torch.diagonal(Js.permute(1, 3, 0, 2), dim1=-2, dim2=-1)).permute(2, 0, 3, 1) \
				if False else Js
			logits = torch.einsum("blq,lqmr->bmr", oh, Js) + h
			# remove the self term each position contributes to its own logits
			self_term = torch.einsum("blq,lqlr->blr", oh, Js)
			logits = logits - self_term
			ll = torch.nn.functional.cross_entropy(
				logits.reshape(-1, Q), Xt[b].reshape(-1), reduction="none").reshape(len(b), L)
			loss = (ll.mean(1) * wt[b]).sum() * N + l2 * (Js.pow(2).sum() + h.pow(2).sum())
			opt.zero_grad(); loss.backward(); opt.step()
			tot += float(loss)
		if (ep + 1) % 20 == 0:
			print(f"  epoch {ep + 1}/{epochs}  loss {tot:.1f}", flush=True)
	with torch.no_grad():
		Js = 0.5 * (J + J.permute(2, 3, 0, 1))
		for i in range(L):
			Js[i, :, i, :] = 0.0
		Js = Js - Js.mean(1, True) - Js.mean(3, True) + Js.mean((1, 3), True)
		hh = h - h.mean(1, True)
	return hh.detach().cpu().numpy(), Js.detach().cpu().numpy()


def energy(seqs, h, J):
	"""E(s) = -sum_i h_i(s_i) - sum_{i<j} J_ij(s_i,s_j), vectorised over sequences.

	Returns the two terms separately as well, because they say different things: the field
	term is a per-site profile, which an independent-site model also has, and the COUPLING
	term is the part no independent-site model can imitate. The 2026-12-15 measurement: the
	natural homologues hold their coupling energy roughly constant out to Hd 200 while the
	U_am-sampled frames lose it at almost the rate random mutants do."""
	L = h.shape[0]
	tot = np.empty(len(seqs)); fld = np.empty(len(seqs)); cpl = np.empty(len(seqs))
	Jf = J.reshape(L * Q, L * Q)
	ar = np.arange(L)
	for n, s in enumerate(seqs):
		idx = np.array([IDX.get(c, Q - 1) for c in s])
		flat = ar * Q + idx
		fld[n] = -h[ar, idx].sum()
		cpl[n] = -np.triu(Jf[np.ix_(flat, flat)], 1).sum()
		tot[n] = fld[n] + cpl[n]
	return tot, fld, cpl


# --------------------------------------------------------------------------- commands
def cmd_fit(args):
	X, names, L = read_a3m(os.path.join(HERE, args.msa), args.max_gap)
	if args.exclude_seqs:
		# The scored homologues come out of this very alignment, so any test that uses them
		# against a model fitted on it is in-sample. This drops them, and everything within
		# --exclude-id identity of them, so the typicality test is honest.
		import pandas as pd
		ex = pd.read_csv(os.path.join(HERE, args.exclude_seqs), sep="\t")
		ex = ex[ex.get("spacing", ex.get("label", "")).astype(str).str.contains("natural")]
		E = np.array([[IDX.get(c, Q - 1) for c in s] for s in ex.seq], dtype=np.int8)
		if len(E):
			same = (X[:, None, :] == E[None, :, :]).mean(2).max(1)
			keep = same < args.exclude_id
			print(f"excluding {int((~keep).sum())} of {len(X)} alignment rows within "
				f"{args.exclude_id:.0%} identity of the {len(E)} scored homologues")
			X = X[keep]
	w, _ = reweight(X, args.theta)
	if args.method == "mf":
		h, J = fit_mf(X, w, L, args.pseudo)
	else:
		h, J = fit_plm(X, w, L, args.l2, args.epochs, args.lr, args.device)
	path = os.path.join(HERE, args.out)
	os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
	np.savez_compressed(path, h=h.astype(np.float32), J=J.astype(np.float32), AA=AA,
		method=args.method, theta=args.theta, pseudo=args.pseudo, n_seq=len(X), Meff=w.sum())
	fn = np.sqrt((J ** 2).sum((1, 3)))
	print(f"wrote {args.out}: h {h.shape}, J {J.shape}, "
		f"coupling norm mean {fn[np.triu_indices(L, 3)].mean():.4f}")


def cmd_score(args):
	import pandas as pd
	z = np.load(os.path.join(HERE, args.model), allow_pickle=True)
	h, J = z["h"].astype(np.float64), z["J"].astype(np.float64)
	p = os.path.join(HERE, args.frames)
	d = pd.read_csv(p, sep="\t" if p.endswith(".tsv") else ",", dtype={"T": str})
	if "seq" not in d.columns:
		raise SystemExit(f"{args.frames} has no seq column")
	print(f"scoring {len(d)} sequences ...", flush=True)
	d["U_potts"], d["E_field"], d["E_coupling"] = energy(d.seq.tolist(), h, J)
	keep = [c for c in ("frame_id", "label", "T", "Hd", "spacing", "U", "U_potts", "E_field",
		"E_coupling") if c in d.columns]
	out = os.path.join(HERE, args.out)
	d[keep].to_csv(out, index=False)
	print(d[keep].head().to_string(index=False))
	print(f"wrote {args.out}")


def cmd_check(args):
	from scipy.stats import spearmanr
	z = np.load(os.path.join(HERE, args.model), allow_pickle=True)
	h, J = z["h"].astype(np.float64), z["J"].astype(np.float64)
	L = h.shape[0]
	fn = np.sqrt((J ** 2).sum((1, 3)))
	fn = fn - fn.mean(0, keepdims=True) - fn.mean(1, keepdims=True) + fn.mean()  # APC
	if args.ref_cmap:
		c = np.load(os.path.join(HERE, args.ref_cmap), allow_pickle=True)["cmap_ref"]
		c = (c | c.T)
		iu = np.triu_indices(L, 6)
		y, s = c[iu].astype(int), fn[iu]
		from scipy.stats import rankdata
		r = rankdata(s)
		auc = (r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum()))
		top = np.argsort(-s)[:L]
		print(f"contact prediction from the coupling norms (|i-j| >= 6): AUC {auc:.3f}, "
			f"precision of the top L {y[np.argsort(-s)[:L]].mean():.3f} "
			f"({c[iu].mean():.3f} at random)")
	if args.scores:
		import pandas as pd
		d = pd.read_csv(os.path.join(HERE, args.scores))
		if "group" not in d.columns and "spacing" in d.columns:
			d = d.rename(columns={"spacing": "group"})
		print(d.groupby("group").U_potts.describe()[["count", "mean", "std", "min", "max"]]
			.to_string())
		if "E_coupling" in d.columns:
			d["bin"] = pd.cut(d.Hd, [0, 80, 160, 240, 330])
			print("\nthe two terms by Hamming distance (the coupling term is the one no "
				"independent-site model has):")
			print(d.pivot_table(index="bin", columns="group", values=["E_coupling", "E_field"],
				aggfunc="mean", observed=True).round(0).to_string())
		s = d[d.group == "sampled"]
		if "Hd" in d.columns:
			print(f"\nspearman(U_potts, Hd) on sampled frames: "
				f"{spearmanr(s.U_potts, s.Hd).statistic:+.3f}")


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)

	f = sub.add_parser("fit", help="fit the model on an a3m")
	f.add_argument("--msa", default="pten_natural/msa_sources/uniref100_aligned.a3m")
	f.add_argument("--method", choices=("mf", "plm"), default="mf")
	f.add_argument("--theta", type=float, default=0.8, help="reweighting identity")
	f.add_argument("--pseudo", type=float, default=0.5, help="pseudocount, relative to M_eff")
	f.add_argument("--max-gap", type=float, default=0.2)
	f.add_argument("--l2", type=float, default=0.01)
	f.add_argument("--epochs", type=int, default=200)
	f.add_argument("--lr", type=float, default=0.05)
	f.add_argument("--device", default="cpu")
	f.add_argument("--exclude-seqs", default="",
		help="a frames tsv whose natural rows (and their near neighbours) are held out")
	f.add_argument("--exclude-id", type=float, default=0.95)
	f.add_argument("--out", default="energy_rmsd/potts_uniref100.npz")
	f.set_defaults(fn=cmd_fit)

	s = sub.add_parser("score", help="energies for a frames tsv")
	s.add_argument("--model", default="energy_rmsd/potts_uniref100.npz")
	s.add_argument("--frames", default="energy_rmsd/forms_frames.tsv")
	s.add_argument("--out", default="energy_rmsd/potts_scores.csv")
	s.set_defaults(fn=cmd_score)

	c = sub.add_parser("check", help="contact AUC and the three populations")
	c.add_argument("--model", default="energy_rmsd/potts_uniref100.npz")
	c.add_argument("--ref-cmap", default="energy_rmsd/curve_maps.npz")
	c.add_argument("--scores", default="energy_rmsd/potts_scores.csv")
	c.set_defaults(fn=cmd_check)

	args = ap.parse_args()
	args.fn(args)


if __name__ == "__main__":
	main()
