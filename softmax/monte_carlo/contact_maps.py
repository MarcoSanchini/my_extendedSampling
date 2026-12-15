"""
Contact maps and attention maps of a few sequences spread along the U_am axis.

The supervisor's question of 2026-12-15: every sampled sequence decodes onto the PTEN fold
(2.0-2.3 A to the crystal over 10-270 substitutions), yet U_am varies over two orders of
magnitude across exactly those sequences. So what is U_am reading? This script lays the two
maps side by side for a handful of sequences chosen along the curve, and decomposes U_am over
the pairs so the answer is a measurement rather than an impression.

Subcommands
  pick   CPU. Joins every *_frames.tsv to its *_scores.csv, keeps frames that FOLD
         (rmsd_xtal < --max-rmsd), and writes two sets of --n sequences each: one spaced
         evenly in U_am, one spaced evenly in log U_am, nearest-neighbour matched to real
         frames. The reference is always row 0 of both. Output is a frames tsv that `maps`
         reads and that energy_vs_rmsd.py score would also accept.
  maps   GPU, on astaroth. For each sequence: decode (--num-steps, the same seed as
         energy_vs_rmsd.py so the structures are comparable), save the CA coordinates, the
         CA contact map at --ca-cutoff, the pLDDT, the RMSD to the reference's own decode and
         to the crystal, and the full LxL attention map. One .npz.
  plot   CPU. Four figures:
           contact_maps        per sequence: its contact map over the reference's
           contact_diff        per sequence: contacts gained and lost, on their own axes
           attention_diff      per sequence: the per-pair contribution to U_am,
                               (log A_ij - log A_ij^ref)^2, on the same axes
           decomposition       where U_am comes from: by sequence separation |i-j|, by
                               whether the pair is in contact, and against the number of
                               contacts that moved

Usage
  python -u contact_maps.py pick --out energy_rmsd/curve_frames.tsv
  nohup python -u contact_maps.py maps --ref pten_1d5r --frames energy_rmsd/curve_frames.tsv \\
      --out energy_rmsd/curve_maps.npz > curve_maps.log 2>&1 &
  python -u contact_maps.py plot --npz energy_rmsd/curve_maps.npz --out-dir ../docs/figures
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.abspath(os.path.join(HERE, "..", "code"))
CUSTOMS_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "customs"))
for _p in (HERE, CODE_DIR, CUSTOMS_DIR, os.path.join(CODE_DIR, "tests")):
	if _p not in sys.path:
		sys.path.insert(0, _p)

FRAME_COLS = ["frame_id", "label", "T", "chain", "move", "U", "Hd", "tau_U", "spacing", "seq"]


# --------------------------------------------------------------------------- pick
DROP = ("logquad", "matched_random", "controls", "block", "curve")
# logquad: its U_am column is the MAPPED energy in angstroms, not U_am (see the trap in
# logquad_scores.csv). matched_random / block / controls: constructed mutants, not sampled.
# curve: this script's own output.


def _keep(path, drop):
	b = os.path.basename(path)
	return not any(b.startswith(x) for x in drop)


def load_joined(frames_glob, scores_glob, drop=DROP):
	"""Every frame that has both a sequence and a scored U_am / rmsd_xtal."""
	import pandas as pd
	frames = []
	for p in [x for x in sorted(glob.glob(os.path.join(HERE, frames_glob))) if _keep(x, drop)]:
		try:
			d = pd.read_csv(p, sep="\t", dtype={"T": str})
		except Exception as e:  # noqa: BLE001
			print(f"  skipped {os.path.basename(p)}: {e}")
			continue
		if "seq" not in d.columns or "frame_id" not in d.columns:
			continue
		frames.append(d[["frame_id", "label", "T", "seq"]])
	scores = []
	for p in [x for x in sorted(glob.glob(os.path.join(HERE, scores_glob))) if _keep(x, drop)]:
		d = pd.read_csv(p, dtype={"T": str}, low_memory=False)
		if not {"frame_id", "U_am"} <= set(d.columns):
			continue
		keep = [c for c in ("frame_id", "U_am", "rmsd_xtal", "rmsd_ref", "plddt", "Hd") if c in d.columns]
		scores.append(d[keep])
	if not frames or not scores:
		raise SystemExit("no frames or no scores found; run from softmax/monte_carlo")
	f = pd.concat(frames, ignore_index=True).drop_duplicates("frame_id")
	s = pd.concat(scores, ignore_index=True).drop_duplicates("frame_id")
	d = f.merge(s, on="frame_id", how="inner")
	print(f"{len(f)} frames with sequences, {len(s)} scored, {len(d)} with both")
	return d


def nearest(d, targets, col):
	"""One frame per target, nearest in col, no repeats."""
	out, used = [], set()
	v = d[col].to_numpy()
	for t in targets:
		order = np.argsort(np.abs(v - t))
		for i in order:
			fid = d.frame_id.iloc[i]
			if fid not in used:
				used.add(fid)
				out.append((t, i))
				break
	return out


def cmd_pick(args):
	import pandas as pd
	from references import get_reference
	_, ref = get_reference(args.ref)
	drop = tuple(DROP) + (() if args.with_naturals else ("natural",))
	print("using every *_frames.tsv except those starting with: " + ", ".join(drop))
	d = load_joined(args.frames_glob, args.scores_glob, drop)
	d = d[d.seq.str.len() == len(ref)]
	d = d[d.frame_id != "reference"]
	if "rmsd_xtal" in d.columns:
		folded = d.rmsd_xtal < args.max_rmsd
		print(f"{int(folded.sum())} of {len(d)} decode within {args.max_rmsd} A of the crystal; "
			f"U_am there spans {d.U_am[folded].min():.0f} to {d.U_am[folded].max():.0f}")
		d = d[folded]
	d = d.sort_values("U_am").reset_index(drop=True)
	hi = float(np.percentile(d.U_am, args.top_percentile))
	lo = float(d.U_am.min())
	print(f"spanning U_am {lo:.0f} to {hi:.0f} (the {args.top_percentile}th percentile of the folded set)")

	lin = np.linspace(lo, hi, args.n)
	log = np.exp(np.linspace(np.log(lo), np.log(hi), args.n))
	rows = [dict(frame_id="reference", label="reference", T="-", chain="-", move=0, U=0.0,
		Hd=0, tau_U=np.nan, spacing="-", seq=ref)]
	for name, targets in (("lin", lin), ("log", log)):
		for k, (t, i) in enumerate(nearest(d, targets, "U_am")):
			r = d.iloc[i]
			rows.append(dict(frame_id=f"{name}{k}", label=f"{name}:target_U_am={t:.0f}", T=r["T"],
				chain=r.get("label", "-"), move=0, U=float(r.U_am), Hd=int(r.get("Hd", -1)),
				tau_U=np.nan, spacing=r.frame_id, seq=r.seq))
	out = pd.DataFrame(rows)[FRAME_COLS]
	os.makedirs(os.path.dirname(os.path.join(HERE, args.out)) or ".", exist_ok=True)
	out.to_csv(os.path.join(HERE, args.out), sep="\t", index=False)
	print(out[["frame_id", "label", "T", "U", "Hd", "spacing"]].to_string(index=False))
	print(f"\nwrote {args.out}: {len(out)} sequences "
		f"({out.seq.nunique()} distinct). Next, on astaroth:\n"
		f"  nohup python -u contact_maps.py maps --ref {args.ref} --frames {args.out} "
		f"--out energy_rmsd/curve_maps.npz > curve_maps.log 2>&1 &")


# --------------------------------------------------------------------------- maps
def cmd_maps(args):
	import pandas as pd
	import torch
	from bench_decode import contact_map
	from references import get_reference
	from energy_vs_rmsd import read_crystal_backbone, rmsd_tm
	from classes.rate_sampler import ExtendedProteinRateSampler
	from classes.ExtendedProtein import ExtendedProtein
	from utils.predictions import init_structure_config
	from utils.energies import compute_U_am
	from custom_esm.sdk.api import ESMProteinTensor

	_, ref = get_reference(args.ref)
	L = len(ref)
	frames = pd.read_csv(os.path.join(HERE, args.frames), sep="\t", dtype={"T": str})
	if (frames.seq.str.len() != L).any():
		raise SystemExit(f"{args.frames} holds sequences that are not {L} long: wrong --ref?")
	device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
	if device.type != "cuda":
		raise SystemExit("no GPU: run this on astaroth (see energy_vs_rmsd.py score for why "
			"the CPU path does not work).")
	bb_x = read_crystal_backbone(os.path.join(HERE, args.exp), os.path.join(HERE, args.pair_csv), L)
	paired = np.isfinite(bb_x).all((1, 2))

	sampler = ExtendedProteinRateSampler(config_settings={})
	sampler.model.to(device)
	model = sampler.model
	decoder = model.get_structure_decoder()
	cfg = init_structure_config(num_steps=args.num_steps)

	def probs(seq):
		ep = ExtendedProtein(sequence=seq, requires_grad=False, device=device)
		ep.expand()
		return ep.get_probs()

	def decode(seq):
		torch.manual_seed(args.seed)
		ep = ExtendedProtein(sequence=seq, requires_grad=False, device=device)
		ep.expand()
		with torch.no_grad():
			out = model.generate(input=ESMProteinTensor(sequence=ep.tokens), config=cfg)
			tok = out.structure if out.structure.dim() > 1 else out.structure.unsqueeze(0)
			dec = decoder.decode(tok)
		bb = dec["bb_pred"][0, 1:-1, :3].float().cpu().numpy()
		pl = dec["plddt"][0, 1:-1].float().cpu().numpy() if "plddt" in dec else np.full(L, np.nan)
		pl = pl * 100 if np.nanmax(pl) <= 1 else pl
		return bb, pl

	with torch.no_grad():
		ref_am = model.predict_attention(sequence_probs=probs(ref))
	ref_bb, ref_pl = decode(ref)
	ca_ref = ref_bb[:, 1]
	print(f"# {args.ref}, L={L}; reference decode: mean pLDDT {np.nanmean(ref_pl):.1f}, "
		f"{int(contact_map(ca_ref, args.ca_cutoff).sum())} CA contacts at {args.ca_cutoff} A", flush=True)

	ids, labels, Us, cas, cms, ams, plddts, rr, rx, hds = [], [], [], [], [], [], [], [], [], []
	for _, row in frames.iterrows():
		seq = row.seq
		with torch.no_grad():
			am = model.predict_attention(sequence_probs=probs(seq))
			u = compute_U_am(am, ref_am).item()
		bb, pl = decode(seq)
		ca = bb[:, 1]
		ids.append(row.frame_id)
		labels.append(row.label)
		Us.append(u)
		cas.append(ca)
		cms.append(contact_map(ca, args.ca_cutoff))
		ams.append(am.float().cpu().numpy())
		plddts.append(float(np.nanmean(pl)))
		rr.append(float(rmsd_tm(ca, ca_ref)[0]))
		rx.append(float(rmsd_tm(ca[paired], bb_x[paired][:, 1])[0]))
		hds.append(int(sum(a != b for a, b in zip(seq, ref))))
		print(f"{row.frame_id:>10s}  U_am {u:9.1f}  Hd {hds[-1]:3d}  pLDDT {plddts[-1]:5.1f}  "
			f"rmsd_ref {rr[-1]:5.2f}  rmsd_xtal {rx[-1]:5.2f}  contacts {int(cms[-1].sum())}", flush=True)

	out = os.path.join(HERE, args.out)
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	np.savez_compressed(out, frame_id=np.array(ids), label=np.array(labels), U_am=np.array(Us),
		ca=np.array(cas, dtype=np.float32), cmap=np.array(cms), amap=np.array(ams, dtype=np.float32),
		plddt=np.array(plddts), rmsd_ref=np.array(rr), rmsd_xtal=np.array(rx), Hd=np.array(hds),
		ca_ref=ca_ref.astype(np.float32), cmap_ref=contact_map(ca_ref, args.ca_cutoff),
		amap_ref=ref_am.float().cpu().numpy(), ca_cutoff=np.array(args.ca_cutoff),
		paired=paired, seq=frames.seq.to_numpy())
	print(f"\nwrote {args.out}")


# --------------------------------------------------------------------------- plot
INK, WARM, COOL, GREY = "#1a1a1a", "#b45309", "#0e7490", "#9ca3af"


def _load(npz):
	d = np.load(npz, allow_pickle=True)
	return {k: d[k] for k in d.files}


def _sel(d, kind):
	"""The reference first, then the rows of one spacing, in U_am order."""
	fid = [str(x) for x in d["frame_id"]]
	idx = [i for i, f in enumerate(fid) if f.startswith(kind)]
	idx.sort(key=lambda i: d["U_am"][i])
	ref = [i for i, f in enumerate(fid) if f == "reference"]
	return ref + idx


def fig_contact(d, kind, path):
	"""The maps themselves, each sequence on its own, the reference included as the first panel.
	903 contacts on a 324x324 grid are single pixels under imshow, so they are drawn as markers.
	The comparison with the reference lives in fig_contact_diff, not here."""
	import matplotlib.pyplot as plt
	idx = _sel(d, kind)
	cu = d["cmap_ref"].astype(bool)
	n = len(idx)
	fig, ax = plt.subplots(1, n, figsize=(2.35 * n, 3.1), sharex=True, sharey=True)
	ax = np.atleast_1d(ax)
	for k, i in enumerate(idx):
		cuu = d["cmap"][i].astype(bool)
		si, sj = np.nonzero(cuu)
		ax[k].scatter(np.r_[sj, si], np.r_[si, sj], s=1.4, color=INK, linewidths=0)
		head = "reference" if k == 0 else f"$U_{{am}}$ {d['U_am'][i]:.0f}"
		tail = f"{int(cuu.sum())} contacts" if k == 0 else (
			f"$Hd$ {d['Hd'][i]}, {int(cuu.sum())} contacts\n"
			f"{d['rmsd_xtal'][i]:.1f} Å to the crystal")
		ax[k].set_title(f"{head}\n{tail}", fontsize=7.5)
		ax[k].set_xlabel("residue")
		ax[k].set_xlim(0, cu.shape[0]); ax[k].set_ylim(0, cu.shape[0])
		ax[k].set_aspect("equal")
	ax[0].set_ylabel("residue")
	folded = np.nanmax([d["rmsd_xtal"][i] for i in idx[1:]]) < 3.0
	fig.suptitle(f"C$\\alpha$ contact maps at 8 \u00c5, {'evenly' if kind == 'lin' else 'logarithmically'} "
		f"spaced in $U_{{am}}$" + (" \u2014 every one of these sequences folds" if folded else
		" \u2014 the top of the range no longer folds"), fontsize=10, y=1.06)
	fig.savefig(path, dpi=190, bbox_inches="tight")
	plt.close(fig)
	print("wrote", path)


def fig_contact_diff(d, kind, path):
	"""Only what moved, which is the point and is invisible inside the full map."""
	import matplotlib.pyplot as plt
	idx = _sel(d, kind)[1:]
	cu = d["cmap_ref"].astype(bool)
	ri, rj = np.nonzero(cu)
	n = len(idx)
	fig, ax = plt.subplots(1, n, figsize=(2.55 * n, 3.2), sharex=True, sharey=True)
	ax = np.atleast_1d(ax)
	for k, i in enumerate(idx):
		cuu = d["cmap"][i].astype(bool)
		li, lj = np.nonzero(cu & ~cuu)
		gi, gj = np.nonzero(cuu & ~cu)
		ax[k].scatter(np.r_[rj, ri], np.r_[ri, rj], s=1.2, color="#e5e7eb", linewidths=0,
			label="kept" if k == 0 else None)
		ax[k].scatter(np.r_[lj, li], np.r_[li, lj], s=7, color=COOL, linewidths=0,
			label="lost" if k == 0 else None)
		ax[k].scatter(np.r_[gj, gi], np.r_[gi, gj], s=7, color=WARM, linewidths=0,
			label="gained" if k == 0 else None)
		ax[k].set_title(f"$U_{{am}}$ {d['U_am'][i]:.0f}, $Hd$ {d['Hd'][i]}\n"
			f"{len(li)} lost, {len(gi)} gained of {int(cu.sum())}", fontsize=8)
		ax[k].set_xlabel("residue")
		ax[k].set_xlim(0, cu.shape[0]); ax[k].set_ylim(0, cu.shape[0])
		ax[k].set_aspect("equal")
	ax[0].set_ylabel("residue")
	ax[0].legend(fontsize=7, loc="upper left", markerscale=3)
	fig.suptitle("What moved in the contact map, against the reference's own decode "
		f"({'even' if kind == 'lin' else 'logarithmic'} spacing in $U_{{am}}$)", fontsize=10, y=1.04)
	fig.savefig(path, dpi=190, bbox_inches="tight")
	plt.close(fig)
	print("wrote", path)


def fig_attention(d, kind, path):
	import matplotlib.pyplot as plt
	idx = _sel(d, kind)[1:]
	la_ref = np.log(d["amap_ref"])
	n = len(idx)
	fig, ax = plt.subplots(1, n, figsize=(2.55 * n, 3.2), sharex=True, sharey=True)
	ax = np.atleast_1d(ax)
	from matplotlib.colors import LogNorm
	D = [(np.log(d["amap"][i]) - la_ref) ** 2 for i in idx]
	# U_am spans two decades across these sequences, so a linear colour scale leaves the cold
	# panels black. One shared LOG scale, from the median of the weakest panel to the 99.9th
	# percentile of the strongest, keeps every panel readable and still comparable.
	vmin = max(float(np.median(D[0][D[0] > 0])), 1e-12)
	vmax = float(np.percentile(D[-1], 99.9))
	for k, i in enumerate(idx):
		im = ax[k].imshow(np.maximum(D[k], vmin), origin="lower", cmap="magma",
			norm=LogNorm(vmin=vmin, vmax=vmax), interpolation="nearest")
		ax[k].set_title(f"$U_{{am}}$ {d['U_am'][i]:.0f}, $Hd$ {d['Hd'][i]}\n"
			f"rmsd to crystal {d['rmsd_xtal'][i]:.2f} Å", fontsize=8)
		ax[k].set_xlabel("residue")
	ax[0].set_ylabel("residue")
	fig.colorbar(im, ax=list(ax), pad=0.015, fraction=0.025,
		label="$(\\log A_{ij} - \\log A^{ref}_{ij})^2$")
	fig.suptitle("Where $U_{am}$ comes from: the per-pair contribution, one shared log scale",
		fontsize=10, y=1.02)
	fig.savefig(path, dpi=190, bbox_inches="tight")
	plt.close(fig)
	print("wrote", path)


def fig_attention_raw(d, kind, path):
	"""The attention maps themselves, A_ij, reference included -- not the contribution to U_am.
	A is a softmax output spanning many decades, so the colour scale is logarithmic and shared."""
	import matplotlib.pyplot as plt
	from matplotlib.colors import LogNorm
	idx = _sel(d, kind)
	A = [d["amap_ref"] if k == 0 else d["amap"][i] for k, i in enumerate(idx)]
	n = len(idx)
	fig, ax = plt.subplots(1, n, figsize=(2.35 * n, 3.1), sharex=True, sharey=True)
	ax = np.atleast_1d(ax)
	stack = np.concatenate([a.ravel() for a in A])
	vmin = max(float(np.percentile(stack, 50)), 1e-12)
	vmax = float(np.percentile(stack, 99.99))
	for k, i in enumerate(idx):
		im = ax[k].imshow(np.maximum(A[k], vmin), origin="lower", cmap="magma",
			norm=LogNorm(vmin=vmin, vmax=vmax), interpolation="nearest")
		head = "reference" if k == 0 else f"$U_{{am}}$ {d['U_am'][i]:.0f}, $Hd$ {d['Hd'][i]}"
		ax[k].set_title(head, fontsize=8)
		ax[k].set_xlabel("residue")
	ax[0].set_ylabel("residue")
	fig.colorbar(im, ax=list(ax), pad=0.015, fraction=0.025, label="$A_{ij}$")
	fig.suptitle("The attention maps themselves, one shared log scale", fontsize=10, y=1.02)
	fig.savefig(path, dpi=190, bbox_inches="tight")
	plt.close(fig)
	print("wrote", path)


def fig_decomposition(d, path):
	import matplotlib.pyplot as plt
	fid = [str(x) for x in d["frame_id"]]
	idx = [i for i, f in enumerate(fid) if f != "reference"]
	idx.sort(key=lambda i: d["U_am"][i])
	la_ref = np.log(d["amap_ref"])
	cref = d["cmap_ref"].astype(bool)
	L = la_ref.shape[0]
	ii, jj = np.indices((L, L))
	sep = np.abs(ii - jj)
	# compute_U_am sums over torch.triu(..., k=0), so the diagonal counts and the shares below
	# add to 100 exactly. Panel (b) uses the strict upper triangle: a pair is i != j.
	full = np.triu(np.ones((L, L), bool), 0)
	up = np.triu(np.ones((L, L), bool), 1)
	bands = [(0, 4), (4, 12), (12, 24), (24, 48), (48, 96), (96, L)]

	fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
	U = np.array([d["U_am"][i] for i in idx])

	# (a) share of U_am by sequence separation
	tot = [float(((np.log(d["amap"][i]) - la_ref) ** 2)[full].sum()) for i in idx]
	for lo, hi in bands:
		m = full & (sep >= lo) & (sep < hi)
		sh = [float(((np.log(d["amap"][i]) - la_ref) ** 2)[m].sum() / t)
			for i, t in zip(idx, tot)]
		ax[0].plot(U, 100 * np.array(sh), "o-", lw=1.5, ms=4,
			label=("$i=j$ to 3" if lo == 0 else f"$|i-j|$ {lo}–{hi}"))
	ax[0].set_xscale("log")
	ax[0].set_xlabel("$U_{am}$")
	ax[0].set_ylabel("share of $U_{am}$ [%]")
	ax[0].set_title("By sequence separation", fontsize=10)
	ax[0].legend(fontsize=7, ncol=2)

	# (b) contacting vs non-contacting pairs, per pair so the counts do not decide it
	mc, mn = up & cref, up & ~cref
	for m, col, lab in ((mc, WARM, f"in contact in the reference (n={int(mc.sum())})"),
			(mn, COOL, f"not in contact (n={int(mn.sum())})")):
		y = [float(((np.log(d["amap"][i]) - la_ref) ** 2)[m].mean()) for i in idx]
		ax[1].plot(U, y, "o-", color=col, lw=1.6, ms=4, label=lab)
	ax[1].set_xscale("log"); ax[1].set_yscale("log")
	ax[1].set_xlabel("$U_{am}$")
	ax[1].set_ylabel("mean $(\\Delta \\log A_{ij})^2$ per pair")
	ax[1].set_title("Contacting pairs against the rest", fontsize=10)
	ax[1].legend(fontsize=7)

	# (c) the structure barely moves while U_am runs over decades
	cm = [int((d["cmap"][i].astype(bool) ^ cref).sum()) for i in idx]
	ax[2].plot(U, cm, "o", color=INK, ms=5, label="contacts moved")
	ax[2].plot(U, [d["Hd"][i] for i in idx], "s", color=GREY, ms=4, label="substitutions ($Hd$)")
	a2 = ax[2].twinx()
	a2.plot(U, [d["rmsd_xtal"][i] for i in idx], "^-", color=WARM, ms=5, lw=1.4,
		label="RMSD to the crystal")
	a2.set_ylabel("RMSD to the crystal [Å]", color=WARM)
	a2.set_ylim(0, max(4.0, float(np.nanmax([d["rmsd_xtal"][i] for i in idx])) * 1.2))
	ax[2].set_xscale("log")
	ax[2].set_xlabel("$U_{am}$")
	ax[2].set_ylabel("count")
	ax[2].set_title("What changes while $U_{am}$ runs over decades", fontsize=10)
	h1, l1 = ax[2].get_legend_handles_labels()
	h2, l2 = a2.get_legend_handles_labels()
	ax[2].legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
	for z in ax:
		z.grid(alpha=0.25, lw=0.5)
	fig.tight_layout()
	fig.savefig(path, dpi=190, bbox_inches="tight")
	plt.close(fig)
	print("wrote", path)


def cmd_plot(args):
	import matplotlib
	matplotlib.use("Agg")
	d = _load(os.path.join(HERE, args.npz))
	out = os.path.join(HERE, args.out_dir)
	os.makedirs(out, exist_ok=True)
	for kind in ("lin", "log"):
		if any(str(f).startswith(kind) for f in d["frame_id"]):
			fig_contact(d, kind, os.path.join(out, f"curve_contacts_{kind}{args.tag}.png"))
			fig_contact_diff(d, kind, os.path.join(out, f"curve_contactdiff_{kind}{args.tag}.png"))
			fig_attention(d, kind, os.path.join(out, f"curve_attention_{kind}{args.tag}.png"))
			fig_attention_raw(d, kind, os.path.join(out, f"curve_attentionmap_{kind}{args.tag}.png"))
	fig_decomposition(d, os.path.join(out, f"curve_decomposition{args.tag}.png"))

	fid = [str(x) for x in d["frame_id"]]
	idx = [i for i, f in enumerate(fid) if f != "reference"]
	idx.sort(key=lambda i: d["U_am"][i])
	cref = d["cmap_ref"].astype(bool)
	print(f"\n{'frame':>10s} {'U_am':>9s} {'Hd':>4s} {'rmsd_x':>7s} {'rmsd_r':>7s} {'pLDDT':>6s} "
		f"{'moved':>6s} {'%moved':>7s}")
	for i in idx:
		mv = int((d["cmap"][i].astype(bool) ^ cref).sum())
		print(f"{fid[i]:>10s} {d['U_am'][i]:9.1f} {d['Hd'][i]:4d} {d['rmsd_xtal'][i]:7.2f} "
			f"{d['rmsd_ref'][i]:7.2f} {d['plddt'][i]:6.1f} {mv:6d} {100 * mv / cref.sum():7.1f}")


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)

	p = sub.add_parser("pick", help="CPU: choose the sequences along the U_am axis")
	p.add_argument("--ref", default="pten_1d5r")
	p.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
	p.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
	p.add_argument("--n", type=int, default=6)
	p.add_argument("--with-naturals", action="store_true",
		help="also draw from the 879 scored natural homologues (default: sampled frames only)")
	p.add_argument("--max-rmsd", type=float, default=3.0,
		help="keep only frames whose decode is within this of the crystal (they all fold)")
	p.add_argument("--top-percentile", type=float, default=99.5,
		help="the top of the U_am range, as a percentile of the folded set")
	p.add_argument("--out", default="energy_rmsd/curve_frames.tsv")
	p.set_defaults(fn=cmd_pick)

	m = sub.add_parser("maps", help="GPU: decode each sequence and save both maps")
	m.add_argument("--ref", default="pten_1d5r")
	m.add_argument("--frames", default="energy_rmsd/curve_frames.tsv")
	m.add_argument("--exp", default="structure_compare/1D5R.pdb")
	m.add_argument("--pair-csv", default="structure_compare/pten_1d5r_vs_1D5R_per_residue.csv")
	m.add_argument("--num-steps", type=int, default=2,
		help="as energy_vs_rmsd.py score: 2 steps matched 128 against the crystal")
	m.add_argument("--ca-cutoff", type=float, default=8.0)
	m.add_argument("--seed", type=int, default=0)
	m.add_argument("--out", default="energy_rmsd/curve_maps.npz")
	m.set_defaults(fn=cmd_maps)

	q = sub.add_parser("plot", help="CPU: the figures")
	q.add_argument("--npz", default="energy_rmsd/curve_maps.npz")
	q.add_argument("--tag", default="",
		help="suffix for the figure names, e.g. _all for the run that includes unfolded frames")
	q.add_argument("--out-dir", default="../docs/figures")
	q.set_defaults(fn=cmd_plot)

	a = ap.parse_args()
	a.fn(a)


if __name__ == "__main__":
	main()
