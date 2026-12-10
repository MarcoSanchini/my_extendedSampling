"""
Exhaustive single-mutant scan of U_am on the PTEN reference: every one of the
324 x 19 = 6156 point mutants, each evaluated DIRECTLY from the reference
sequence (Hamming distance 1, no drift). The deep-mutational-scanning
counterpart of the sampler's energy, and so the thing that can be put next to
VAMP-seq abundance (Matreyek 2018/2021) and Mighell's activity variant by
variant rather than site by site.

Why it is interpretable at all: U = lambda_am * compute_U_am(am, ref_am) =
sum_{i<j} [log am_ij - log ref_am_ij]^2 with lambda_am = 1 and
lambda_structure_ce = 0 everywhere in this project. That is a squared
log-distance, so U >= 0 for every sequence and U(reference) = 0 is the global
minimum. Hence for a mutant of the reference

    dU = U(mutant) - U(reference) = U(mutant) >= 0,

i.e. the number this script writes is both the mutant's energy and its cost
relative to the reference, with no subtraction and no reference run needed.
Small dU = the sampler finds that substitution cheap = "tolerant"; large dU =
expensive = "the model thinks this residue cannot change". The sign convention
is therefore the OPPOSITE of the experimental scores (high VAMP-seq score =
tolerated), so pten_k_sites.py mutants correlates -dU with them.

Needs ESM3 and a GPU: 6156 forward passes. MEASURED on astaroth (RTX 4500
Ada, 2026-11-15): 0.032 s per mutant batched, so the whole scan is about ten
minutes either way. It is NOT runnable in the cloud session that wrote it (no
torch there).

MEASURED, 2026-11-15, and the reason --batch defaults to 1. Two forward
passes on the same sequence agree to 0.000e+00, so the single-sequence path
is bit-reproducible and U_am carries no run-to-run noise at all. The BATCHED
forward, however, disagreed with the sampler's own _exact_energy by up to
3.09 energy units at site 0, where the 19 mutants span 24.5 to 84.5. That is
a deterministic bias of the batched kernel (different reduction order in
bfloat16, amplified by log and by the ~53000 summed pairs), not noise, and it
is large enough to reorder mutants that sit close together -- which is
exactly what the within-site comparison in pten_k_sites.py mutants measures.
bench_batch.py's own check passed because it is RELATIVE (1e-2 of U) and ran
on zero_polymer where U is in the thousands; here U is 6 to 84, because
dU = U and the reference is the minimum, so the same error is 5-50%.
So: --batch 1 for anything that will be compared with the experiments.
Batching stays available for a quick survey, and a batched run now always
checks itself against _exact_energy at its first site and says so.

The run is resumable and crash-safe: the CSV is appended site by site and
flushed after each site, and re-running the same command skips every site
already complete in it (19 rows). Kill it and restart it freely.

Usage (from softmax/monte_carlo):

    nohup python -u scan_single_mutants.py --out pten_natural/pten_single_mutants.csv \
        > scan_single_mutants.log 2>&1 &

    # quick sanity run: 5 sites. --batch 19 --check compares the batched path
    # with the sampler's own _exact_energy on the first of them
    python -u scan_single_mutants.py --sites 0 1 2 3 4 --batch 19 --check \
        --out /tmp/scan_test.csv

Then compare with the papers and the natural alignments:

    python pten_k_sites.py mutants --mutants pten_natural/pten_single_mutants.csv
"""
import argparse
import csv
import os
import sys
import time
from collections import Counter

import numpy as np

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../code"))
CUSTOMS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../customs"))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, CUSTOMS_DIR)
sys.path.append(os.path.join(CODE_DIR, "tests"))

import torch

from classes.rate_sampler import ExtendedProteinRateSampler
from classes.ExtendedProtein import ExtendedProtein
from generator.custom_generator import CustomGenerator
from utils.energies import compute_U_am
from custom_esm.utils.custom import clean_and_symm
from custom_esm.utils.structure.affine3d import build_affine3d_from_coordinates
import custom_esm.utils.constants.esm3 as C

from references import get_reference

# The pars the whole PTEN study runs with (run_nsites.py). Only lambda_am and
# lambda_structure_ce enter _exact_energy; T and the proposal parameters are
# irrelevant here, since nothing is proposed or accepted.
PARS = {"T": 1.0, "M": 1.0, "T_sftm": 0.1, "lambda_am": 1.0,
	"lambda_structure_ce": 0.0, "lambda_S": 0.0, "eps": 1.0e-9, "n_quad": 40}
COLUMNS = "site,ref_aa,mut_aa,dU\n"
CE_COLUMNS = "site,ref_aa,mut_aa,dU,U_ce,dU_ce\n"


def batched_U(model, probs, ref_am):
	"""U_am for a (B, L, K) batch of sequence-probability tensors, in one forward
	pass. Lifted from code/tests/bench_batch.py, which checked it against
	_exact_energy sequence by sequence: ESM3's own predict_attention asserts
	batch 1, so the (1, L) default inputs are expanded to B by hand. Same
	bfloat16 autocast as predict_attention, so the numbers are the sampler's."""
	B, L = probs.shape[0], probs.shape[1] + 2
	tokens, _, _ = model._default(L, probs.device)
	tokens = tuple(t.expand(B, *t.shape[1:]) for t in tokens)
	coords = torch.full((B, L, 3, 3), float("nan"), dtype=torch.float, device=probs.device)
	affine, affine_mask = build_affine3d_from_coordinates(coords)
	with torch.no_grad():
		with torch.autocast(enabled=probs.device.type == "cuda", device_type=probs.device.type, dtype=torch.bfloat16):
			x = model.encoder.custom_forward(probs, *tokens)
			attention = model.transformer.last_attention(x, None, affine, affine_mask, None)
		am = clean_and_symm(attention)
		return torch.triu((torch.log(am) - torch.log(ref_am))**2.).sum(dim=(-2, -1))


def probs_of(seqs, device):
	out = []
	for s in seqs:
		e = ExtendedProtein(sequence=s, requires_grad=False, device=device)
		e.expand()
		out.append(e.get_probs())
	return torch.stack(out)


def done_sites(path, n_expected, header=COLUMNS):
	"""Sites already complete in an existing CSV, and whether it is well formed.
	A site is complete when it has all n_expected rows, so a run killed in the
	middle of a site simply redoes that site (its partial rows are dropped)."""
	if not os.path.exists(path):
		return set(), []
	keep, counts = [], {}
	with open(path) as f:
		head = f.readline()
		if head != header:
			raise SystemExit(f"{path} does not start with {header.strip()!r}; move it aside or pass another --out")
		for line in f:
			s = line.split(",", 1)[0]
			if s.isdigit():
				counts[int(s)] = counts.get(int(s), 0) + 1
				keep.append(line)
	full = {s for s, n in counts.items() if n == n_expected}
	return full, [l for l in keep if int(l.split(",", 1)[0]) in full]


def resolution_report(path):
	"""How many distinct values dU_ce actually takes, printed because it once took 26.

	U_am sums 52326 squared terms and comes out with a different value for every
	mutant. U_structure_ce is a single mean over L positions, so it is quantised by
	the dtype of its own output: computed under bfloat16 autocast it landed on
	multiples of 2**-6 = 0.015625 while the median mutation costs 0.031, i.e. two
	steps, and 38% of 6156 mutants shared one value (2026-11-18, fixed by the
	.float() in utils/energies.py:compute_U_structure_ce). Nothing downstream
	complains about that -- Spearman just quietly fills with ties -- so the scan
	says it out loud instead."""
	try:
		with open(path) as fh:
			rows = list(csv.DictReader(fh))
		vals = [float(r["dU_ce"]) for r in rows if r.get("dU_ce") not in (None, "")]
	except (OSError, KeyError, ValueError) as exc:
		print(f"# could not re-read {path} for the resolution check: {exc}", flush=True)
		return
	if not vals:
		return
	distinct = len(set(vals))
	top = max(Counter(vals).values())
	spread = np.subtract(*np.percentile(vals, [75, 25]))
	gaps = np.diff(np.unique(vals))
	step = float(gaps.min()) if len(gaps) else float("nan")
	print(f"# dU_ce resolution: {distinct} distinct values over {len(vals)} mutants, "
		f"largest tie {100 * top / len(vals):.1f}%, smallest gap {step:.3e}, IQR {spread:.3e}", flush=True)
	if distinct < len(vals) / 10 or step > spread / 8:
		print("# WARNING: dU_ce is coarse compared with its own spread, so the correlations "
			"below are a LOWER BOUND and are full of ties. This is what a bfloat16 scalar "
			"looks like: check that compute_U_structure_ce still casts its logits to float32.",
			flush=True)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--ref", default="pten_1d5r", help="reference name in code/tests/references.py (default pten_1d5r)")
	ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
		"pten_natural", "pten_single_mutants.csv"))
	ap.add_argument("--batch", type=int, default=1,
		help="mutants per forward pass. The default 1 calls the sampler's own _exact_energy and is the only "
			"path that reproduces the sampler's numbers exactly; see MEASURED, 2026-11-15 in this script's "
			"docstring before raising it. Above 1 the batched forward is used and the batch halves itself on "
			"an out-of-memory error")
	ap.add_argument("--sites", type=int, nargs="+", help="only these 0-based sites (default: all of them)")
	ap.add_argument("--device", default="cuda:0")
	ap.add_argument("--check", action="store_true",
		help="also compute the first scanned site with the sampler's _exact_energy, one sequence at a time, and print "
			"the largest disagreement with the batched path. Forced on whenever --batch > 1, since that is the "
			"only warning that the batched numbers are not the sampler's")
	ap.add_argument("--restart", action="store_true", help="ignore an existing --out and scan everything again")
	ap.add_argument("--from-seq",
		help="FILE holding ONE sequence (the last non-comment line, as run_nsites.py --start reads it): "
			"mutate THAT background instead of the reference. U_am is still measured against the "
			"reference -- only the sequence being mutated changes -- so the output's dU is "
			"U_am(background with this substitution) - U_am(background), i.e. exactly the dU a Monte "
			"Carlo move would see at that state. With the reference as background it reproduces the "
			"ordinary scan, because U_am(reference) = 0. Use it to measure how far the move-level dU "
			"drifts from the reference's own 324x19 table, which is what an additive surrogate assumes.")
	ap.add_argument("--structure-ce", action="store_true",
		help="also compute U_structure_ce for every mutant (lambda_structure_ce = 1): the cross-entropy of the "
			"predicted structure-token distribution against the reference's own structure tokens. This is the "
			"OTHER structural energy in energies.py, it needs no generate() and no decoding schedule, and it "
			"costs one extra forward through the structure head per mutant. Writes U_ce and dU_ce as well. "
			"Incompatible with --batch > 1, which only knows the attention path.")
	args = ap.parse_args()

	ref_name, ref_seq = get_reference(args.ref)
	L = len(ref_seq)
	bg_seq = ref_seq
	if args.from_seq:
		lines = [ln.strip() for ln in open(args.from_seq) if ln.strip() and not ln.startswith("#")]
		bg_seq = lines[-1]
		if len(bg_seq) != L:
			raise SystemExit(f"--from-seq {args.from_seq}: length {len(bg_seq)} but reference {args.ref} is {L}")
	device = torch.device(args.device if torch.cuda.is_available() else "cpu")
	vocab = C.SEQUENCE_USED_VOCAB

	print(f"# reference {ref_name}, L={L}", flush=True)
	print(f"# device {device}", flush=True)

	sampler = ExtendedProteinRateSampler(config_settings={})
	sampler.model.to(device)
	sampler.generator = CustomGenerator(seed=0, device=device)
	sampler._canonical_idx = sampler._canonical_idx.to(device)
	sampler.ref_eprot = ExtendedProtein(sequence=ref_seq, requires_grad=False, device=device)
	sampler.ref_eprot.expand()
	sampler.ref_eprot.am = sampler.model.predict_attention(sequence_probs=sampler.ref_eprot.get_probs())
	ref_am = sampler.ref_eprot.am

	# The resolution limit of every dU below: two forward passes on the SAME
	# sequence should give exactly 0, and anything above that is run-to-run
	# numerical noise in the bfloat16 attention (see the long comment in
	# code/tests/scan_U_am_landscape.py). dU values under this floor mean
	# nothing, whatever they are compared with.
	again = sampler.model.predict_attention(sequence_probs=sampler.ref_eprot.get_probs())
	floor = compute_U_am(again.to(ref_am.device), ref_am).item()
	print(f"# U_am(ref, ref) = {compute_U_am(ref_am, ref_am).item():.3e}   "
		f"noise floor (same sequence twice) = {floor:.3e}", flush=True)

	# The background's own energy. 0 when the background IS the reference, which is why the
	# ordinary scan can write dU = U; off the reference it must be subtracted, and it is large.
	U_bg = 0.0
	if args.from_seq:
		e_bg = ExtendedProtein(sequence=bg_seq, requires_grad=False, device=device)
		e_bg.expand()
		U_bg = float(compute_U_am(sampler.model.predict_attention(sequence_probs=e_bg.get_probs()), ref_am).item())
		hd = sum(x != y for x, y in zip(ref_seq, bg_seq))
		print(f"# background from {args.from_seq}: Hd {hd} from the reference, U_am(background) = {U_bg:.4f}. "
			f"Every dU below is U_am(background + substitution) - U_am(background) and MAY BE NEGATIVE.",
			flush=True)

	# U_structure_ce, when asked for. Two things make it unlike U_am and both are
	# traps worth stating in the output rather than in a comment:
	#   1. The target is the reference's OWN argmax structure tokens, exactly as
	#      rate_sampler._setup builds it, so this scan must build it the same way
	#      (the scan assembles the sampler by hand and never calls _setup).
	#   2. It is a cross-entropy, so U_ce(reference) is NOT zero and is not a
	#      global minimum either. dU = U only holds for U_am; here dU_ce has to be
	#      a difference, and it can come out NEGATIVE for a mutant the structure
	#      head likes better than the reference. Nothing downstream may assume
	#      dU_ce > 0.
	header = CE_COLUMNS if args.structure_ce else COLUMNS
	U_ce_ref = float("nan")
	if args.structure_ce:
		if args.batch > 1:
			raise SystemExit("--structure-ce needs --batch 1: the batched forward only computes the attention map.")
		PARS["lambda_structure_ce"] = 1.0
		with torch.no_grad():
			ref_logits = sampler.model.predict_structure_logits(sequence_probs=sampler.ref_eprot.get_probs())
			sampler.ref_structure_tokens = ref_logits.argmax(dim=-1)[1:-1]      # drop BOS/EOS, as _setup does
		e0 = ExtendedProtein(sequence=ref_seq, requires_grad=False, device=device)
		e0.expand()
		sampler._exact_energy(e0, PARS)
		U_ce_ref = e0.U_structure_ce.item()
		again_ce = ExtendedProtein(sequence=ref_seq, requires_grad=False, device=device)
		again_ce.expand()
		sampler._exact_energy(again_ce, PARS)
		print(f"# U_structure_ce(reference) = {U_ce_ref:.6f}, and NOT 0: it is the cross-entropy of the "
			f"reference's structure logits against their own argmax, so dU_ce = U_ce - {U_ce_ref:.6f} "
			f"and may be negative.", flush=True)
		print(f"# U_ce noise floor (same sequence twice) = "
			f"{abs(again_ce.U_structure_ce.item() - U_ce_ref):.3e}", flush=True)

	# 19 candidates per site: the 20 canonical residues minus the site's own.
	# _competition_indices is the sampler's own eligibility rule, so the scan
	# covers exactly the substitutions a move could ever propose (X, B, U, Z, O
	# are structurally absent from it).
	n_per_site = len(sampler._competition_indices(vocab.index(ref_seq[0])))
	sites = args.sites if args.sites is not None else list(range(L))
	if args.restart and os.path.exists(args.out):
		os.remove(args.out)
	have, kept = done_sites(args.out, n_per_site, header)
	todo = [s for s in sites if s not in have]
	print(f"# {n_per_site} mutants per site, {len(sites)} sites requested, "
		f"{len(have & set(sites))} already in {args.out}, {len(todo)} to do "
		f"({len(todo) * n_per_site} forward passes)", flush=True)

	os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
	with open(args.out, "w") as f:               # rewritten without the rows of any partial site
		f.write(header)
		f.writelines(kept)

	batch, t0, done = max(1, args.batch), time.perf_counter(), 0
	check = args.check or batch > 1           # a batched run always checks itself at its first site
	if batch > 1:
		print(f"# WARNING: --batch {batch} uses the batched forward, which was MEASURED to disagree with the "
			"sampler's own _exact_energy by up to 3 energy units on this reference (2026-11-15). The check at "
			"the first site below says whether that still holds. --batch 1 is the exact path.", flush=True)
	with open(args.out, "a") as out:
		for s in todo:
			cur = bg_seq[s]
			cand_idx = sampler._competition_indices(vocab.index(cur)).tolist()
			seqs = [bg_seq[:s] + vocab[j] + bg_seq[s + 1:] for j in cand_idx]
			dU, ce = [], []
			i = 0
			while i < len(seqs):
				chunk = seqs[i:i + batch]
				try:
					if batch == 1:
						e = ExtendedProtein(sequence=chunk[0], requires_grad=False, device=device)
						e.expand()
						# With lambda_structure_ce = 1 the first return value is the SUM of the two
						# energies, so U_am is taken from the second and the CE from the eprot.
						U_tot, U_am_one, e = sampler._exact_energy(e, PARS)
						dU.append(U_am_one if args.structure_ce else U_tot)
						if args.structure_ce:
							ce.append(e.U_structure_ce.item())
					else:
						dU += batched_U(sampler.model, probs_of(chunk, device), ref_am).float().tolist()
				except torch.cuda.OutOfMemoryError:
					torch.cuda.empty_cache()
					if batch == 1:
						raise
					batch = max(1, batch // 2)
					print(f"# out of memory, batch -> {batch}", flush=True)
					continue
				i += len(chunk)
			dU = [v - U_bg for v in dU]
			if args.structure_ce:
				for j, u, c in zip(cand_idx, dU, ce):
					out.write(f"{s},{cur},{vocab[j]},{u:.6f},{c:.6f},{c - U_ce_ref:+.6f}\n")
			else:
				for j, u in zip(cand_idx, dU):
					out.write(f"{s},{cur},{vocab[j]},{u:.6f}\n")
			out.flush()
			done += 1
			if check and done == 1 and batch > 1:
				ex = []
				for seq in seqs:
					e = ExtendedProtein(sequence=seq, requires_grad=False, device=device)
					e.expand()
					ex.append(sampler._exact_energy(e, PARS)[0])
				ex, got = np.array(ex), np.array(dU)
				d = np.abs(ex - got)
				rel = d / np.maximum(np.abs(ex), 1e-12)
				spread = np.sort(ex)
				gaps = np.diff(spread)
				print(f"# check at site {s}, batched against the sampler's own _exact_energy:", flush=True)
				print(f"#   max |difference| = {d.max():.3e}   max relative = {rel.max():.2%}   "
					f"noise floor of the single path = {floor:.3e}", flush=True)
				print(f"#   dU at this site: {ex.min():.3f} to {ex.max():.3f}, "
					f"smallest gap between two neighbouring mutants {gaps.min():.3e}", flush=True)
				if d.max() <= max(floor, 1e-6):
					print("#   VERDICT: the batched path matches. Carry on.", flush=True)
				else:
					print(f"#   VERDICT: THE BATCHED PATH DOES NOT MATCH. The single-sequence path is "
						f"reproducible to {floor:.1e}, so this is a bias of the batched forward, not noise. "
						f"It is {d.max() / max(gaps.min(), 1e-12):.0f}x the smallest gap between two mutants at "
						f"this site, so it can reorder them. Re-run with --batch 1 (the default) for any number "
						f"that will be compared with the experiments.", flush=True)
			if done % 10 == 0 or done == len(todo):
				el = time.perf_counter() - t0
				print(f"# {done}/{len(todo)} sites, {el / 60:.1f} min, "
					f"{el / done / n_per_site:.3f} s per mutant, "
					f"{(len(todo) - done) * el / done / 60:.1f} min left", flush=True)
			if done <= 3 or done % 50 == 0:
				print(f"site {s:3d} {cur}: dU min {min(dU):10.3f} ({vocab[cand_idx[int(np.argmin(dU))]]}) "
					f"median {np.median(dU):10.3f} max {max(dU):10.3f} "
					f"({vocab[cand_idx[int(np.argmax(dU))]]})", flush=True)

	if args.structure_ce:
		resolution_report(args.out)

	print(f"\n# done. {args.out}", flush=True)
	print("# next: python pten_k_sites.py mutants --mutants " + args.out, flush=True)


if __name__ == "__main__":
	main()
