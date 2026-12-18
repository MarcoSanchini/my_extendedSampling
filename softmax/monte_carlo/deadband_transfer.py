"""Does the deadband's parametrisation TRANSFER to another protein?

The point of the deadband over the fitted map g(U_am): g's three coefficients were fitted on
PTEN frames and carry PTEN's constants, so a new target needs a whole sweep and a fit before
the energy can be written down. The deadband's (tau, k, eta) are QUANTILES OF THE DEVIATION'S
OWN DISTRIBUTION, so in principle a new target needs one calibration pass and nothing else.
This script is that pass, and the test of whether the resulting numbers behave the same way.

WHAT IT MEASURES, per reference:
  q_0.5, q_0.9, q_0.999 of |delta| over single and multiple mutants, delta = log A - log A^ref
  over the upper triangle -- which fixes k = k_scaled / q_0.9 and eta = eta_frac * q_0.9, the
  convention sigmoid_ref.py used on PTEN (k_scaled 3, eta_frac 0.01 -> k 4.7515,
  eta 0.00631).
  Then, at those values and tau = 0:
    E(reference)             the floor, log(2)^2/k^2 * L(L+1)/2 -- the constant that cannot
                             affect sampling but sets the apparent dynamic range;
    dE/dHd and dU_am/dHd     over the mutant ladder, which is what fixes lambda;
    the span E_max/E_min and the spread of E about a cubic in U_am, i.e. how nearly the
                             energy is a function of U_am for THIS protein (on PTEN: 1.026).
  If those come out in the same proportions on a protein the parameters were not derived
  from, the parametrisation transfers and that is the claim worth making.

THE TARGETS are the non-viral proteins ESM3 predicted well (DEVLOG, structure_comparison.tex
section 14): topo1_1a36 (591 aa, pLDDT 91.3), p450cam (414, 91.9), nanh (381, 86.3), with
pten_1d5r (324, 93.8) as the control the parameters came from. protein_g is only 56 aa, too
short for the statistics to mean anything over its 1596 pairs.

GPU, on astaroth. One forward per sequence, --n-mut sequences per Hd level, so the default
grid is 4 levels x 12 = 48 forwards plus the reference, about a minute per protein at 324-591
residues.

    python -u deadband_transfer.py calibrate --ref pten_1d5r --out energy_rmsd/db_transfer.csv
    python -u deadband_transfer.py calibrate --ref p450cam   --out energy_rmsd/db_transfer.csv
    python -u deadband_transfer.py calibrate --ref nanh      --out energy_rmsd/db_transfer.csv
    python -u deadband_transfer.py calibrate --ref topo1_1a36 --out energy_rmsd/db_transfer.csv
    python -u deadband_transfer.py report energy_rmsd/db_transfer.csv     # CPU
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.abspath(os.path.join(HERE, "..", "code"))
CUSTOMS_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "customs"))
for _p in (HERE, CODE_DIR, CUSTOMS_DIR, os.path.join(CODE_DIR, "tests")):
	if _p not in sys.path:
		sys.path.insert(0, _p)

AA = "ACDEFGHIKLMNPQRSTVWY"
HD_LEVELS = (1, 10, 50, 150)
K_SCALED = 3.0
ETA_FRAC = 0.01


def cmd_calibrate(args):
	import math
	import numpy as np
	import pandas as pd
	import torch
	from references import get_reference
	from classes.rate_sampler import ExtendedProteinRateSampler
	from classes.ExtendedProtein import ExtendedProtein
	from utils.energies import compute_U_am, compute_U_softthresh

	_, ref = get_reference(args.ref)
	L = len(ref)
	device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
	if device.type != "cuda":
		raise SystemExit("no GPU: run this on astaroth.")
	sampler = ExtendedProteinRateSampler(config_settings={})
	sampler.model.to(device)
	model = sampler.model
	iu = torch.triu_indices(L, L, offset=0, device=device)
	n_pairs = L * (L + 1) // 2
	rng = np.random.default_rng(args.seed)

	def amap(seq):
		ep = ExtendedProtein(sequence=seq, requires_grad=False, device=device)
		ep.expand()
		with torch.no_grad():
			return model.predict_attention(sequence_probs=ep.get_probs()).float()

	def mutate(hd):
		"""hd substitutions at distinct random sites, each to a DIFFERENT residue, so the
		realised Hamming distance is exactly hd (it is recorded anyway)."""
		s = list(ref)
		for i in rng.choice(L, size=min(hd, L), replace=False):
			choices = [a for a in AA if a != s[i]]
			s[i] = choices[int(rng.integers(len(choices)))]
		return "".join(s)

	print(f"== {args.ref}: L = {L}, {n_pairs} upper-triangle pairs", flush=True)
	ref_am = amap(ref)
	ref_log = torch.log(ref_am[iu[0], iu[1]].clamp_min(1e-12))

	# Pass 1: the deviation's own distribution, which is what sets k and eta.
	devs, rows = [], []
	for hd in HD_LEVELS:
		for _ in range(args.n_mut):
			seq = mutate(hd)
			am = amap(seq)
			d = torch.log(am[iu[0], iu[1]].clamp_min(1e-12)) - ref_log
			devs.append(d.abs())
			rows.append({"hd_nominal": hd,
				"hd": sum(a != b for a, b in zip(seq, ref)),
				"U_am": float(compute_U_am(am, ref_am))})
			del am
	allabs = torch.cat(devs)
	q = {p: float(torch.quantile(allabs.float(), p)) for p in (0.5, 0.9, 0.999)}
	k = K_SCALED / q[0.9]
	eta = ETA_FRAC * q[0.9]
	floor = (math.log(2.) / k) ** 2 * n_pairs
	print(f"   q_0.5 {q[0.5]:.5f}  q_0.9 {q[0.9]:.5f}  q_0.999 {q[0.999]:.5f}"
		f"  -> k {k:.4f}  eta {eta:.5f}  floor {floor:.1f}", flush=True)

	# Pass 2: the energy at those values, on the same deviations (no further forwards).
	for rec, d in zip(rows, devs):
		rec.update({"ref_name": args.ref, "L": L, "n_pairs": n_pairs,
			"q50": q[0.5], "q90": q[0.9], "q999": q[0.999], "k": k, "eta": eta,
			"floor": floor,
			"E": float(compute_U_softthresh(d, tau=0.0, k=k, eta=eta, power=2.0))})
	df = pd.DataFrame(rows)
	out = os.path.join(HERE, args.out)
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	if os.path.exists(out) and not args.fresh:
		old = pd.read_csv(out)
		df = pd.concat([old[old["ref_name"] != args.ref], df], ignore_index=True)
	df.to_csv(out, index=False)
	print(f"   wrote {out} ({len(df)} rows over {df['ref_name'].nunique()} references)")


def cmd_report(args):
	import numpy as np
	import pandas as pd
	df = pd.read_csv(os.path.join(HERE, args.table))
	print(f"{'reference':12s} {'L':>4} {'q0.9':>8} {'k':>8} {'eta':>8} {'floor':>9} "
		f"{'E/floor':>8} {'span':>7} {'dE/dHd':>8} {'dUam/dHd':>9} {'lambda*':>8} {'f(U_am)':>8}")
	for name, g in df.groupby("ref_name"):
		g = g.sort_values("hd")
		r = g.iloc[0]
		span = g["E"].max() / max(g["E"].min(), 1e-12)
		sE = np.polyfit(g["hd"], g["E"], 1)[0]
		sU = np.polyfit(g["hd"], g["U_am"], 1)[0]
		ok = (g["U_am"] > 0) & (g["E"] > 0)
		x, y = np.log(g.loc[ok, "U_am"]), np.log(g.loc[ok, "E"])
		deg = 3 if ok.sum() > 8 else 1
		res = y - np.polyval(np.polyfit(x, y, deg), x) if ok.sum() > deg + 1 else np.array([0.])
		print(f"{name:12s} {int(r['L']):4d} {r['q90']:8.5f} {r['k']:8.4f} {r['eta']:8.5f} "
			f"{r['floor']:9.1f} {g['E'].max()/r['floor']:8.2f} {span:7.2f} {sE:8.2f} "
			f"{sU:9.2f} {sU/sE if sE else float('nan'):8.3f} "
			f"x{np.exp(res.std()):7.3f}")
	print("\nlambda* is the weight that matches the deadband's cost per substitution to U_am's;"
		"\nf(U_am) is the multiplicative spread of E about a monotone function of U_am alone"
		"\n(PTEN's 675-frame value was x1.026 -- near 1 means the energy IS U_am rescaled).")


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)
	c = sub.add_parser("calibrate", help="GPU: the deviation quantiles and the energy for one reference")
	c.add_argument("--ref", required=True, help="a reference name from code/tests/references.py")
	c.add_argument("--n-mut", type=int, default=12, help="mutants per Hamming level")
	c.add_argument("--seed", type=int, default=0)
	c.add_argument("--fresh", action="store_true", help="overwrite the table instead of merging")
	c.add_argument("--out", default="energy_rmsd/db_transfer.csv")
	c.set_defaults(func=cmd_calibrate)
	r = sub.add_parser("report", help="CPU: the comparison across references")
	r.add_argument("table", nargs="?", default="energy_rmsd/db_transfer.csv")
	r.set_defaults(func=cmd_report)
	args = ap.parse_args()
	args.func(args)


if __name__ == "__main__":
	main()
