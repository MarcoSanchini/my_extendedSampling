"""
One chain of the mutations-per-step study on zero_polymer (DEVLOG 2026-10-21).

The study has two phases, both run through this script (study_nsites.sh
launches them):

  equil  several chains per temperature, from the reference and from random
         sequences, long enough that they agree (analyze_nsites.py equil).
  scan   for each n_sites value, short chains started from the final state of
         the equilibrated chains, so every n_sites begins from the same
         equilibrium sequences.

This is main_rate.py with three additions:

1. Start sequence. --start reference | random | <run dir>. A run dir means
   "the last checkpoint of that run" (eprot/sequence_<move>.pt, or the one at
   --start-move). The sampler only knows ref + init_muts, so the start goes in
   through _mutate_canonical, which _setup calls only when init_muts > 0. The
   reference is still the energy reference. start.txt records the start.
2. Wall-clock time per move. data.dat's time column is process_time(), CPU
   time, which is not the GPU's time. _step is timed with perf_counter()
   between two torch.cuda.synchronize() calls and written to wall.dat
   (move, seconds), flushed at the same checkpoints as data.dat.
3. GPU memory. Peak allocated and reserved memory go to run_info.txt.

pars.txt is written by this script, since the sampler's restart check needs
it. --resume continues the run in --out to a larger --moves, from its last
checkpoint, as main_rate.py --extend does.

Not runnable without ESM3 (the cloud session that wrote it has no torch).

Usage:
    python -u run_nsites.py --T 100 --n-sites 1 --moves 20000 --seed 100 \
        --start reference --out nsites_study/equil/T100/chain0
    python -u run_nsites.py --T 100 --n-sites 8 --moves 5000 --seed 200 \
        --start nsites_study/equil/T100/chain0 --out nsites_study/scan/T100/N8/chain0
"""
import os
import sys
import glob
import time
import argparse
import math

import numpy as np

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../code"))
CUSTOMS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../customs"))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, CUSTOMS_DIR)
sys.path.append(os.path.join(CODE_DIR, "tests"))

import torch

from classes.rate_sampler import ExtendedProteinRateSampler, _NONCANONICAL_RESIDUES, one_pass_dt_scale
from utils.general import load_inputs
from references import get_reference, header
import custom_esm.utils.constants.esm3 as C


class TimedSampler(ExtendedProteinRateSampler):
	"""The rate sampler with a chosen start sequence and wall-clock timing.
	_step itself is unchanged; it is only wrapped."""

	start_seq = None
	start_note = ""

	def _mutate_canonical(self, ref_seq: str, mutations: int) -> str:
		return self.start_seq if self.start_seq is not None else super()._mutate_canonical(ref_seq, mutations)

	def _step(self, eprot, U_A, pars, sites=None):
		cuda = self.generator.device.type == "cuda"
		if cuda:
			torch.cuda.synchronize()
		t0 = time.perf_counter()
		out = super()._step(eprot, U_A, pars, sites)
		if cuda:
			torch.cuda.synchronize()
		self.wall_rows.append(time.perf_counter() - t0)
		return out

	# start.txt is written here, after _setup has cleared the directory of a
	# fresh run (it removes every file but pars.txt).
	def _setup(self, ref_seq, pars, settings=None):
		out = super()._setup(ref_seq, pars, settings)
		if not settings["restart"]:
			eprot = out[0]
			hd0 = sum(a != b for a, b in zip(eprot.sequence, ref_seq))
			with open(f'{settings["results_dir"]}/start.txt', "w") as f:
				f.write(f"# start: {self.start_note}\n# Hd_to_ref: {hd0}\n{eprot.sequence}\n")
			print(f"start: {self.start_note}  (Hd to ref {hd0})")
		return out

	# Checkpoints flush data.dat; wall.dat is flushed with them, so the two
	# files always end at the same move, also after a resume.
	def _save_log(self, eprot, data, settings):
		super()._save_log(eprot, data, settings)
		if self.wall_rows:
			first = data["move"] - len(self.wall_rows) + 1
			with open(f'{settings["results_dir"]}/wall.dat', "a") as f:
				for i, seconds in enumerate(self.wall_rows):
					f.write(f"{first + i}\t{seconds:.6f}\n")
			self.wall_rows = []


def dt_for_T(T, dt_at_t2, dt_exp, factor):
	# Same rule as sweep_temperature_zero_polymer.sh: dt/sqrt(T) fixed.
	return factor * dt_at_t2 * (T / 2.0) ** dt_exp


def last_checkpoint_sequence(run_dir, move=None):
	eprot_dir = os.path.join(run_dir, "eprot")
	if move is None:
		moves = [int(os.path.basename(f)[len("sequence_"):-3]) for f in glob.glob(f"{eprot_dir}/sequence_*.pt")]
		if not moves:
			raise FileNotFoundError(f"no eprot/sequence_*.pt checkpoint in {run_dir}")
		move = max(moves)
	seq = torch.load(f"{eprot_dir}/sequence_{move}.pt", weights_only=False)
	return seq, move


def random_canonical(L, seed):
	canonical = [c for c in C.SEQUENCE_USED_VOCAB if c not in _NONCANONICAL_RESIDUES]
	rng = np.random.default_rng(seed)
	return "".join(canonical[i] for i in rng.integers(0, len(canonical), L))


def write_pars(path, pars):
	with open(path, "w") as f:
		f.write("# parameters (written by run_nsites.py)\n\n## sampler\n")
		for k, v in pars.items():
			f.write(f"{k:<20}{v}\n")


def main(args):
	print(f"PID: {os.getpid()}\n")
	ref_name, ref_seq = get_reference(args.ref)
	print(header(ref_name, ref_seq))

	out = args.out.rstrip("/")
	os.makedirs(f"{out}/eprot", exist_ok=True)
	assert args.moves % args.log_step == 0, (
		f"--moves ({args.moves}) must be a multiple of --log-step ({args.log_step}): "
		"data.dat and wall.dat are only flushed at checkpoints.")

	T_rule = args.T if args.dt_T_equiv is None else args.dt_T_equiv
	dt = args.dt if args.dt is not None else dt_for_T(T_rule, args.dt_at_t2, args.dt_exp, args.dt_factor)
	if args.dt is None and args.grad_mode == "one_pass":
		# Same informedness as the site_soft rule: dt times c (docs/one_pass_move.tex, Section 5).
		dt *= one_pass_dt_scale(0.1)
	if args.dt is None and args.dt_T_equiv is not None:
		# A mapped energy U = f(U_am) at temperature T behaves, near its operating point, like U_am
		# at T_equiv = T / f'(U). Scaling energy and temperature by the same k = T / T_equiv leaves
		# the proposal unchanged only if dt goes as 1/sqrt(k): sigma = dt sqrt(T/M) and the drift
		# dt^2 grad U / 2M are then exactly those of the U_am chain at T_equiv.
		dt *= (args.dt_T_equiv / args.T) ** 0.5
	assert args.energy_map != "none" or args.dt_T_equiv is None, (
		"--dt-T-equiv only makes sense with a mapped energy (--energy-map logquad|logrev)")
	# The three map parameters mean different things in the two directions, so the defaults
	# follow the direction rather than the flag.
	_defaults = {"logquad": (6.731, 2.285, -0.3271), "logrev": (0.1216, -0.4698, 0.0660)}
	if args.energy_map != "none":
		d = _defaults[args.energy_map]
		for i, name in enumerate(("map_a", "map_b", "map_c")):
			if getattr(args, name) is None:
				setattr(args, name, d[i])
	if args.map_rfloor is not None:
		assert args.energy_map != "none", "--map-rfloor needs --energy-map logquad|logrev"
		if args.energy_map == "logrev":
			# invert ln r = a + b lnU + c ln^2 U on its increasing branch
			disc = args.map_b ** 2 - 4 * args.map_c * (args.map_a - math.log(args.map_rfloor))
			assert disc >= 0, f"--map-rfloor {args.map_rfloor} A is below the fit's minimum"
			args.map_ufloor = math.exp((-args.map_b + math.sqrt(disc)) / (2 * args.map_c))
		else:
			lr = math.log(args.map_rfloor)
			args.map_ufloor = math.exp(args.map_a + args.map_b * lr + args.map_c * lr * lr)
		print(f"--map-rfloor {args.map_rfloor} A -> u_floor {args.map_ufloor:.4g}")
	if args.energy_map == "logrev":
		# The direct fit turns over below U_am ~ 35 and the map clamps there regardless, so
		# record the floor the sampler will actually use (pars.txt is what --resume checks).
		u_min = math.exp(-args.map_b / (2 * args.map_c))
		if args.map_ufloor < u_min:
			print(f"u_floor raised to the direct fit's turnover: {u_min:.4f} "
				f"(r = {math.exp(args.map_a + args.map_b * math.log(u_min) + args.map_c * math.log(u_min) ** 2):.4f} A)")
			args.map_ufloor = u_min

	if args.resume:
		start_seq, start_note = None, "resume"
	elif args.start == "reference":
		start_seq, start_note = ref_seq, "reference"
	elif args.start == "random":
		start_seq, start_note = random_canonical(len(ref_seq), args.seed), f"random (numpy seed {args.seed})"
	elif args.start.endswith(".txt"):
		# A sequence file, e.g. analyze_pt.py's final_T<T>_<run>.txt: the last non-comment line.
		with open(args.start) as f:
			start_seq = [l.strip() for l in f if l.strip() and not l.startswith("#")][-1]
		start_note = os.path.abspath(args.start)
	else:
		start_seq, move = last_checkpoint_sequence(args.start, args.start_move)
		start_note = f"{os.path.abspath(args.start)} move {move}"

	assert (args.lambda_am > 0. or args.lambda_ce > 0. or args.lambda_potts > 0.
		or args.lambda_sigref > 0. or args.lambda_deadband > 0.), (
		"--lambda-am, --lambda-ce, --lambda-potts, --lambda-sigref and --lambda-deadband "
		"are all 0: there would be no energy to sample.")
	assert args.lambda_deadband <= 0. or (args.db_k > 0. and args.db_eta > 0.), (
		"--lambda-deadband needs a positive --db-k and --db-eta.")
	assert args.lambda_sigref <= 0. or args.sigref_a > 0., (
		"--lambda-sigref needs a positive --sigref-a.")
	assert args.lambda_potts <= 0. or args.potts_model, (
		"--lambda-potts needs --potts-model, the npz written by potts.py fit.")
	pars = {
		"moves": args.moves, "T": args.T, "dt": round(dt, 4) if args.grad_mode == "site_soft" else float(f"{dt:.6g}"), "M": 1.0, "T_sftm": 0.1,
		"lambda_am": args.lambda_am, "lambda_structure_ce": args.lambda_ce, "lambda_S": 0.0, "n_quad": 40,
		# init_muts=1 only routes start_seq through _mutate_canonical; no
		# random mutation is drawn. 0 starts at the reference itself.
		"init_muts": 0 if start_seq is None or start_seq == ref_seq else 1,
		"n_sites": args.n_sites, "eps": 1.0e-9, "seed": args.seed,
	}
	if args.lambda_potts > 0.:
		# Only written when in use, so pars.txt of earlier runs still match on --resume.
		pars["lambda_potts"] = args.lambda_potts
		pars["potts_model"] = os.path.abspath(args.potts_model)
	if args.lambda_deadband > 0.:
		# Same rule as the Potts term: absent from pars.txt unless in use.
		pars.update({"lambda_deadband": args.lambda_deadband, "db_tau": args.db_tau,
			"db_k": args.db_k, "db_eta": args.db_eta, "db_power": args.db_power})
	if args.lambda_sigref > 0.:
		# Same rule as the Potts term: absent from pars.txt unless it is in use, so no
		# existing --resume sees a changed parameter set.
		pars.update({"lambda_sigref": args.lambda_sigref, "sigref_x0": args.sigref_x0,
			"sigref_a": args.sigref_a, "sigref_p": args.sigref_p})
	if args.grad_mode != "site_soft":
		# Only written when not the default, so pars.txt of earlier runs still match on --resume.
		pars["grad_mode"] = args.grad_mode
	if args.energy_map != "none":
		# Same rule: absent from pars.txt for every U_am run.
		pars.update({"energy_map": args.energy_map, "map_a": args.map_a, "map_b": args.map_b,
			"map_c": args.map_c, "map_rcap": args.map_rcap, "map_ufloor": args.map_ufloor})
	if args.resume:
		# The sampler silently starts over (and clears the directory) when a
		# restart file is missing, so check them here, as main_rate.py --extend does.
		missing = [f for f in ["data.dat", "pars.txt", "generator.npy", "log.pt", "start.txt"] if not os.path.isfile(f"{out}/{f}")]
		n_eprot = len(glob.glob(f"{out}/eprot/*.pt"))
		assert not missing and n_eprot >= 4, f"--resume: {out} cannot be restarted (missing {missing}, {n_eprot} eprot files)."
		saved = load_inputs(f"{out}/pars.txt", start="## sampler", end="##")
		pars["init_muts"] = int(saved["init_muts"])
		same = lambda a, b: str(a) == str(b) if isinstance(b, str) else float(a) == float(b)
		changed = {k: (saved.get(k), v) for k, v in pars.items() if k != "moves" and (k not in saved or not same(saved[k], v))}
		assert not changed, f"--resume: parameters differ from {out}/pars.txt: {changed}"
	write_pars(f"{out}/pars.txt", pars)

	settings = {
		"results_dir": out, "eprot_dir": f"{out}/eprot",
		"log_step": args.log_step, "print_step": args.print_step,
		"restart": bool(args.resume), "device": args.device, "num_threads": 1,
	}
	sampler = TimedSampler(config_settings=load_inputs(args.cs_file))
	sampler.start_seq = start_seq
	sampler.start_note = start_note
	sampler.wall_rows = []

	t0 = time.perf_counter()
	sampler.sample(ref_seq=ref_seq, pars=pars, settings=settings)
	wall_total = time.perf_counter() - t0

	with open(f"{out}/run_info.txt", "a") as f:
		f.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')}  moves={args.moves}  resume={bool(args.resume)}\n")
		f.write(f"T {args.T}\nn_sites {args.n_sites}\ndt {pars['dt']}\ngrad_mode {args.grad_mode}\nseed {args.seed}\nstart {start_note}\n")
		# Which reference this run used. Without it the analysis has to be told
		# on the command line, and getting it wrong is silent or confusing.
		f.write(f"ref {ref_name}\nref_len {len(ref_seq)}\n")
		f.write(f"lambda_am {args.lambda_am}\nlambda_structure_ce {args.lambda_ce}\n")
		if args.lambda_potts > 0.:
			f.write(f"lambda_potts {args.lambda_potts}\npotts_model "
				f"{os.path.abspath(args.potts_model)}\n")
		if args.lambda_deadband > 0.:
			f.write(f"lambda_deadband {args.lambda_deadband}\ndb_tau {args.db_tau}\n"
				f"db_k {args.db_k}\ndb_eta {args.db_eta}\ndb_power {args.db_power}\n")
		if args.lambda_sigref > 0.:
			f.write(f"lambda_sigref {args.lambda_sigref}\nsigref_x0 {args.sigref_x0}\n"
				f"sigref_a {args.sigref_a}\nsigref_p {args.sigref_p}\n")
		f.write(f"energy_map {args.energy_map}\n")
		if args.energy_map != "none":
			_cap = f" r_cap {args.map_rcap}" if args.energy_map == "logquad" else ""
			f.write(f"map {args.map_a} {args.map_b} {args.map_c}{_cap} u_floor {args.map_ufloor}\n"
				f"r_floor {args.map_rfloor}\ndt_T_equiv {args.dt_T_equiv}\n")
		f.write(f"wall_total_s {wall_total:.1f}\n")
		if torch.cuda.is_available():
			f.write(f"gpu {torch.cuda.get_device_name(0)}\n")
			f.write(f"peak_allocated_MB {torch.cuda.max_memory_allocated() / 2**20:.0f}\n")
			f.write(f"peak_reserved_MB {torch.cuda.max_memory_reserved() / 2**20:.0f}\n")
		f.write("\n")
	print("\nSimulation completed!")


def create_parser():
	p = argparse.ArgumentParser()
	p.add_argument("--T", type=float, required=True)
	p.add_argument("--n-sites", type=int, default=1)
	p.add_argument("--moves", type=int, required=True)
	p.add_argument("--seed", type=int, required=True)
	p.add_argument("--start", type=str, default="reference",
		help="reference, random, a sequence .txt file, or a run directory whose last checkpoint is the start")
	p.add_argument("--start-move", type=int, default=None, help="checkpoint move to start from, with a run directory")
	p.add_argument("--out", type=str, required=True)
	p.add_argument("--resume", action="store_true", help="continue the run in --out to a larger --moves")
	p.add_argument("--dt", type=float, default=None, help="fixed dt; default is the sweep rule below")
	p.add_argument("--dt-at-t2", type=float, default=63.0)
	p.add_argument("--dt-exp", type=float, default=0.5)
	p.add_argument("--dt-factor", type=float, default=1.0)
	p.add_argument("--dt-T-equiv", type=float, default=None,
		help="with --energy-map: take dt from the rule at this U_am temperature, times sqrt(T_equiv/T), "
		"so the proposal is the one a U_am chain at T_equiv would make")
	p.add_argument("--energy-map", choices=["none", "logquad", "logrev"], default="none",
		help="sample U = the RMSD in angstroms the fit of 2026-12-11 predicts, so T is in "
		"angstroms too. logrev: the fit taken as r(U_am), which is the direction to use "
		"(fit_r_of_uam.py; docs/logquad_energy.tex 2.1). logquad: the original U_am(r) fit "
		"inverted, kept so the runs of 2026-12-12/14 can be reproduced")
	p.add_argument("--map-a", type=float, default=None,
		help="default 6.731 for logquad, 0.1216 for logrev")
	p.add_argument("--map-b", type=float, default=None,
		help="default 2.285 for logquad, -0.4698 for logrev")
	p.add_argument("--map-c", type=float, default=None,
		help="default -0.3271 for logquad, 0.0660 for logrev")
	p.add_argument("--map-rcap", type=float, default=25.0,
		help="above this RMSD the inverse is continued linearly (the fit has a maximum at 33 A)")
	p.add_argument("--map-ufloor", type=float, default=1.0)
	p.add_argument("--map-rfloor", type=float, default=None,
		help="set the floor in ANGSTROMS instead: the energy is flat below this deviation. "
		"With the default u_floor = 1 the map has infinite slope at the reference, and the "
		"cheapest single mutation (dU_am = 4.8) already costs e^17 at T_f = 0.0019, so a "
		"chain started at the reference never leaves it. A floor at r0 says the energy does "
		"not resolve deviations under r0, which is also where the fit itself stops being "
		"measurable (decode noise 0.05-0.17 A, and the cold chains leave the curve below 1 A).")
	p.add_argument("--grad-mode", choices=["site_soft", "one_pass"], default="site_soft",
		help="one_pass: docs/one_pass_move.tex. The dt rule above is then multiplied by one_pass_dt_scale() (4.5e-4); a fixed --dt is used as given")
	p.add_argument("--log-step", type=int, default=500)
	p.add_argument("--print-step", type=int, default=500)
	p.add_argument("--lambda-am", type=float, default=1.0,
		help="weight of U_am in U. 0 switches the attention term off entirely")
	p.add_argument("--lambda-ce", type=float, default=0.0,
		help="weight of U_structure_ce (cross-entropy of the structure logits against the "
		"reference's structure tokens). Its dU is ~1e3 times smaller than U_am's, so "
		"1e3 is the scale at which it moves acceptance at all; 0 leaves it off, as the "
		"whole project has run so far")
	p.add_argument("--lambda-potts", type=float, default=0.0,
		help="weight of the Potts (DCA) energy of the family, fitted by potts.py. It is the "
		"term with no reference sequence in it, so it is what can make the natural "
		"homologues typical of the ensemble; 0 leaves it off")
	p.add_argument("--potts-model", type=str, default="",
		help="npz written by `potts.py fit`, required by --lambda-potts")
	p.add_argument("--lambda-deadband", type=float, default=0.0,
		help="weight of the deadband on the attention map's deviation (Marco's soft "
			"threshold). 0 = off. FREE when on: it reuses the attention map U_am needs.")
	p.add_argument("--db-tau", type=float, default=0.0,
		help="the threshold, in units of |log A - log A_ref|; 0 reproduces a rescaled U_am")
	p.add_argument("--db-k", type=float, default=4.7515,
		help="softplus sharpness; the default is k_scaled 3 / q_0.9(|d|) measured on PTEN")
	p.add_argument("--db-eta", type=float, default=0.00631,
		help="the soft-absolute-value width; default eta_frac 0.01 of the same q_0.9")
	p.add_argument("--db-power", type=float, default=2.0,
		help="the exponent outside the softplus (2 is the form that contains U_am)")
	p.add_argument("--lambda-sigref", type=float, default=0.0,
		help="weight of the soft-threshold energy on the centred structure logits, "
		"sum |sigmoid((Z-x0)/a) - sigmoid((Z_ref-x0)/a)|^p. Measured 2026-12-16: it keeps "
		"U_am's structural signal and raises the naturals-vs-random AUC 0.75 -> 0.98; "
		"0 leaves it off")
	p.add_argument("--sigref-x0", type=float, default=15.25,
		help="the threshold, in centred-logit units (the reference's q(0.999) is 15.25, "
		"its q(0.9999) is 18.89)")
	p.add_argument("--sigref-a", type=float, default=4.168,
		help="the width, in the same units; required when --lambda-sigref > 0")
	p.add_argument("--sigref-p", type=float, default=1.0,
		help="the power; 1 beat 2 at every grid point measured")
	p.add_argument("--ref", type=str, default="zero_polymer")
	p.add_argument("--device", type=str, default="cuda:0")
	p.add_argument("--cs-file", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../CONSTANTS.txt"))
	return p


if __name__ == "__main__":
	main(create_parser().parse_args())
