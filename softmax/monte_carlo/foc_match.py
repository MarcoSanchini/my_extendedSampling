"""Which DIFFERENTIABLE energy best reproduces Zambon's contact-map energy FoC?

A pure function-fitting question on the committed tables -- no GPU, no new scoring pass.
Target: `FoC` in `energy_rmsd/all_energies.csv`, the paper's own energy
    FoC = sum_{|i-j|>2} |C_ij - C^r_ij| / sum (C_ij + C^r_ij)
on the deterministic argmax decode, over the 675 frames that carry every column.

THE METRIC.  Linearity is free (any monotone re-reading of an energy linearises its mean
relation and changes no ordering), so a candidate is scored by the SCATTER that is left
after it is allowed its best monotone re-reading:

    fit on the training folds:  log FoC ~ a + sum_k b_k log U_k   (a product of powers,
                                differentiable in the inputs by construction)
                                followed by an isotonic calibration of the prediction
    score S = sd of the residual on the HELD-OUT fold, in natural-log FoC units.

exp(S) is the multiplicative error on FoC.  The folds are whole temperature blocks plus
the whole natural and random groups, so a form is only credited if it extrapolates off the
temperatures it was fitted on.

Subcommands:
  single   every differentiable column in the tables, scored one at a time
  combo    forward selection of a product of powers
  bounds   the three limiting cases that explain the answer
  figure   the chosen energies against FoC, log-log, by group

Non-differentiable columns (U_cm, FoC, U_D*, rmsd, plddt) are excluded as candidates and
appear only in `bounds`, where they are the point.
"""
import os, sys, argparse, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "energy_rmsd")

# needs a decode, or is not an energy at all
NON_DIFF = {"U_cm", "FoC", "U_D", "U_D_inv", "U_D_contacts", "dRMSD", "rmsd_argmax_ref",
            "rmsd_argmax_xtal", "plddt"}
META = {"frame_id", "label", "T", "group", "U_am_logged", "U_logged"}


def load():
    d = pd.read_csv(os.path.join(TAB, "all_energies.csv"), low_memory=False)
    for extra in ("sigref_scores.csv", "newforms_scores.csv"):
        f = os.path.join(TAB, extra)
        if not os.path.exists(f):
            continue
        s = pd.read_csv(f, low_memory=False)
        new = [c for c in s.columns if c not in d.columns or c == "frame_id"]
        d = d.merge(s[new], on="frame_id", how="left")
    return d.dropna(subset=["FoC"]).reset_index(drop=True)


def folds(d):
    """Whole temperature blocks, then the whole natural and random groups."""
    T, g = d["T"].values, d.group.values
    out, uT = [], sorted(set(T[g == "sampled"]))
    for i in range(0, len(uT), 4):
        blk = set(uT[i:i + 4])
        out.append(np.array([(x == "sampled") and (t in blk) for x, t in zip(g, T)]))
    for grp in ("natural", "random"):
        out.append(g == grp)
    return out


def design(d, cols):
    M = []
    for c in cols:
        v = d[c].values.astype(float)
        M.append(np.log(np.clip(v, 1e-12, None)) if (v > 0).all() else v)
    return np.column_stack(M + [np.ones(len(d))])


def cv_resid(d, cols, FO=None):
    from sklearn.isotonic import IsotonicRegression
    lf, A = np.log(d.FoC.values), design(d, cols)
    pred = np.full(len(d), np.nan)
    for te in (FO or folds(d)):
        tr = ~te
        b, *_ = np.linalg.lstsq(A[tr], lf[tr], rcond=None)
        ir = IsotonicRegression(out_of_bounds="clip").fit(A[tr] @ b, lf[tr])
        pred[te] = ir.predict(A[te] @ b)
    return lf - pred


def S(d, cols, FO=None):
    return float(np.nanstd(cv_resid(d, cols, FO)))


def S_in(d, cols):
    from sklearn.isotonic import IsotonicRegression
    lf, A = np.log(d.FoC.values), design(d, cols)
    b, *_ = np.linalg.lstsq(A, lf, rcond=None)
    return float(np.std(lf - IsotonicRegression(out_of_bounds="clip").fit_transform(A @ b, lf)))


def candidates(d):
    return [c for c in d.columns if c not in NON_DIFF and c not in META
            and np.issubdtype(d[c].dtype, np.number) and d[c].notna().all()]


def cmd_single(args):
    from scipy.stats import spearmanr
    d, FO = load(), None
    FO = folds(d)
    f = d.FoC.values
    rows = [dict(energy=c, S_cv=S(d, [c], FO), S_in=S_in(d, [c]),
                 rho=spearmanr(d[c].values, f).statistic) for c in candidates(d)]
    t = pd.DataFrame(rows).sort_values("S_cv")
    out = os.path.join(TAB, "foc_single.csv")
    t.to_csv(out, index=False)
    print(t.head(args.top).to_string(index=False))
    print("\nwrote", out)


def cmd_combo(args):
    d, FO = load(), None
    FO = folds(d)
    cand, chosen = candidates(d), []
    for step in range(args.terms):
        res = sorted((S(d, chosen + [c], FO), c) for c in cand if c not in chosen)
        s, c = res[0]
        chosen.append(c)
        print(f"step {step+1}: + {c:30s} CV {s:.4f}  in-sample {S_in(d, chosen):.4f}", flush=True)
        print("   next:", ", ".join(f"{x[1]} {x[0]:.4f}" for x in res[1:4]), flush=True)
    A = design(d, chosen)
    b, *_ = np.linalg.lstsq(A, np.log(d.FoC.values), rcond=None)
    print("\nexponents:", dict(zip(chosen + ["const"], np.round(b, 4))))
    # paired bootstrap against U_am
    ref, r = cv_resid(d, ["U_am"], FO), cv_resid(d, chosen, FO)
    rng, n = np.random.default_rng(0), len(d)
    bs = np.array([(lambda i: r[i].std() - ref[i].std())(rng.integers(0, n, n))
                   for _ in range(2000)])
    print(f"against U_am: {r.std():.4f} vs {ref.std():.4f}, difference "
          f"{r.std()-ref.std():+.4f}, 95% CI [{np.percentile(bs,2.5):+.4f}, "
          f"{np.percentile(bs,97.5):+.4f}]")


def cmd_bounds(args):
    """The three limits that explain why nothing beats U_am."""
    from sklearn.linear_model import Ridge
    from sklearn.isotonic import IsotonicRegression
    d = load(); FO = folds(d); lf = np.log(d.FoC.values)

    print("-- reference points, one column at a time")
    for c in ["U_am", "U_cm", "U_D", "U_slogit_centred", "Hd", "U_pll", "U_potts"]:
        print(f"   {c:20s} CV {S(d,[c],FO):.4f}   in-sample {S_in(d,[c]):.4f}")

    print("\n-- the decode's own geometry, as an oracle (NOT differentiable)")
    for k, cols in {
        "distance map alone": ["U_D"],
        "three distance maps": ["U_D", "U_D_inv", "U_D_contacts"],
        "+ rmsd + plddt": ["U_D", "U_D_inv", "U_D_contacts", "rmsd_argmax_ref", "plddt"],
        "+ U_am + logits + Hd": ["U_D", "U_D_inv", "U_D_contacts", "rmsd_argmax_ref",
                                 "plddt", "U_am", "U_slogit_centred", "Hd"],
        "the same contact map (U_cm)": ["U_cm"],
    }.items():
        print(f"   {k:30s} CV {S(d,cols,FO):.4f}   in-sample {S_in(d,cols):.4f}")

    print("\n-- best POSSIBLE reference-free pairwise form, U = sum_ij f(A_ij), f free")
    z = np.load(os.path.join(TAB, "forms_scores_hist.npz"), allow_pickle=True)
    idx = {x: i for i, x in enumerate(z["frame_id"])}
    H = z["hist"].astype(float)[[idx[x] for x in d.frame_id]]
    for name, X in {"counts": H, "fractions": H / H.sum(1, keepdims=True),
                    "log1p counts": np.log1p(H)}.items():
        best = None
        for al in [1e-3, 1e-1, 1, 10, 1e2, 1e3, 1e4, 1e6]:
            pred = np.full(len(d), np.nan)
            for te in FO:
                tr = ~te
                m = Ridge(alpha=al).fit(X[tr], lf[tr])
                pred[te] = IsotonicRegression(out_of_bounds="clip").fit(
                    m.predict(X[tr]), lf[tr]).predict(m.predict(X[te]))
            s = float(np.std(lf - pred))
            best = (s, al) if best is None or s < best[0] else best
        print(f"   f free on {name:14s} CV {best[0]:.4f}  (ridge alpha {best[1]:g})")

    print("\n-- best POSSIBLE convex even form in the deviation (the deadband basis:")
    print("   E(tau) = sum (|delta|-tau)_+^2, and every convex even f is a non-negative")
    print("   mixture of those, so the seven taus span the family)")
    def ridge_cv(cols):
        X = d[cols].values.astype(float); best = None
        for al in [1e-6, 1e-3, 1, 1e2, 1e4]:
            pred = np.full(len(d), np.nan)
            for te in FO:
                tr = ~te
                m = Ridge(alpha=al).fit(X[tr], lf[tr])
                pred[te] = IsotonicRegression(out_of_bounds="clip").fit(
                    m.predict(X[tr]), lf[tr]).predict(m.predict(X[te]))
            s = float(np.std(lf - pred))
            best = (s, al) if best is None or s < best[0] else best
        return best[0]
    taus = ["0", "0.5", "0.8", "0.9", "0.95", "0.99", "0.999"]
    for space in ("dam", "dsclogit", "dslogprob"):
        got = []
        for k in ("3", "30", "300"):
            for e in ("0.01", "0.1"):
                c = [f"{space}_t{t}_k{k}_e{e}" for t in taus
                     if f"{space}_t{t}_k{k}_e{e}" in d.columns]
                if len(c) >= 5:
                    got.append(ridge_cv(c))
        if got:
            print(f"   {space:10s} best over (k, eta): CV {min(got):.4f}")
    print(f"   U_am under the same machinery:      CV {ridge_cv(['U_am']):.4f}")


def cmd_figure(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    d = load(); FO = folds(d)
    cols = args.y.split(",")
    colour = {"natural": "#d97757", "random": "#b0a9a0", "sampled": "#2d6a8e"}
    nc = 3; nr = -(-len(cols) // nc)
    fig, axg = plt.subplots(nr, nc, figsize=(4.0 * nc, 3.6 * nr), squeeze=False)
    ax = [a for row in axg for a in row]
    for a in ax[len(cols):]:
        a.axis("off")
    for k, y in enumerate(cols):
        for g, sub in d.groupby("group"):
            ax[k].scatter(sub.FoC, sub[y], s=9, alpha=0.7, linewidths=0,
                          color=colour.get(g, "#555"), label=g if k == 0 else None)
        ax[k].set_xscale("log")
        ax[k].set_yscale("log" if (d[y] > 0).all() else "symlog")
        ax[k].set_xlabel("FoC (Zambon)", fontsize=9)
        ax[k].set_ylabel(y.replace("_", " "), fontsize=9)
        tag = "" if y in NON_DIFF else f", S {S(d,[y],FO):.3f}"
        ax[k].set_title(f"$\\rho$ {spearmanr(d[y], d.FoC).statistic:+.4f}{tag}", fontsize=9)
        ax[k].tick_params(labelsize=8)
    ax[0].legend(fontsize=8, markerscale=2)
    fig.suptitle("candidate energies against the paper's contact energy, 675 frames", fontsize=11)
    fig.tight_layout(h_pad=2.0)
    out = os.path.join(HERE, args.out)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    print("wrote", out)


def cmd_score(args):
    """GPU, astaroth: the NON-ELEMENTWISE forms, which no stored column can give.

    One attention forward per frame, then on CPU: the spectrum of the map with its
    near-diagonal band removed, its spectral moments, and two controls that separate
    "the band" and "the APC correction" from "the spectrum".  ~0.11 s a frame for the
    forward and 6 ms for the algebra, so the whole of forms_frames.tsv is ~4 minutes.
    """
    import torch
    sys.path[:0] = [os.path.join(HERE, "..", "code"), os.path.join(HERE, "..", "..", "customs"),
                    os.path.join(HERE, "..", "code", "tests")]
    from references import get_reference
    from classes.rate_sampler import ExtendedProteinRateSampler
    from classes.ExtendedProtein import ExtendedProtein

    _, ref = get_reference(args.ref)
    L = len(ref)
    frames = pd.read_csv(os.path.join(HERE, args.frames), sep="\t", dtype={"T": str})
    if (frames.seq.str.len() != L).any():
        raise SystemExit(f"{args.frames} holds sequences that are not {L} long: wrong --ref?")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("no GPU: run this on astaroth.")
    sampler = ExtendedProteinRateSampler(config_settings={})
    sampler.model.to(device)
    model = sampler.model

    bands = [int(b) for b in args.bands.split(",")]
    ks = [int(k) for k in args.ks.split(",")]
    idx = torch.arange(L, device=device)
    masks = {b: ((idx[:, None] - idx[None, :]).abs() > b).float() for b in bands}

    def attention(seq):
        ep = ExtendedProtein(sequence=seq, requires_grad=False, device=device)
        ep.expand()
        with torch.no_grad():
            return model.predict_attention(sequence_probs=ep.get_probs()).float()

    def apc(M):
        r = M.mean(1, keepdim=True); c = M.mean(0, keepdim=True)
        return M - r * c / M.mean()

    def row(am, am_ref, ev_ref, mom_ref):
        out = {}
        la, lr = torch.log(am.clamp_min(1e-12)), torch.log(am_ref.clamp_min(1e-12))
        for b, m in masks.items():
            ev = torch.linalg.eigvalsh(am * m)
            for k in ks:
                out[f"U_spec_b{b}_k{k}"] = float(((ev[-k:] - ev_ref[b][-k:]) ** 2).sum())
            out[f"U_am_band{b}"] = float((torch.triu((la - lr) ** 2) * torch.triu(m)).sum())
            out[f"U_apc_band{b}"] = float(
                (torch.triu((apc(am * m) - apc(am_ref * m)) ** 2)).sum())
            P, Pm, t = am * m, am * m, 0.0
            for j, tr in enumerate(mom_ref[b]):
                P = P @ Pm
                t += float(((torch.diagonal(P).sum() - tr) / abs(tr)) ** 2)
                out[f"U_spec_mom_b{b}_m{j+2}"] = t
        return out

    am_ref = attention(ref)
    ev_ref, mom_ref = {}, {}
    for b, m in masks.items():
        ev_ref[b] = torch.linalg.eigvalsh(am_ref * m)
        P, Pm, mom_ref[b] = am_ref * m, am_ref * m, []
        for _ in range(2, args.mmax + 1):
            P = P @ Pm
            mom_ref[b].append(float(torch.diagonal(P).sum()))

    recs = []
    for i, r in frames.iterrows():
        rec = {"frame_id": r.frame_id}
        rec.update(row(attention(r.seq), am_ref, ev_ref, mom_ref))
        recs.append(rec)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(frames)}", flush=True)
    out = os.path.join(TAB, "newforms_scores.csv")
    pd.DataFrame(recs).to_csv(out, index=False)
    print("wrote", out, len(recs), "frames")


# ---------------------------------------------------------------- the pilot on 16 maps
def pilot_energies():
    """Every NON-ELEMENTWISE candidate, computed on the 16 full attention maps stored in
    curve_maps_all.npz. They carry their own contact maps, so FoC is exact and no GPU pass
    is needed. Returns (table, FoC, rmsd_ref, Hd, labels)."""
    z = np.load(os.path.join(TAB, "curve_maps_all.npz"), allow_pickle=True)
    A, Ar = z["amap"].astype(np.float64), z["amap_ref"].astype(np.float64)
    C, Cr = z["cmap"], z["cmap_ref"]
    L = A.shape[1]
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    far = sep > 2
    FoC = np.array([(np.abs(c.astype(float) - Cr) * far).sum() / ((c + Cr) * far).sum()
                    for c in C])

    def apc(M):
        return M - M.mean(1, keepdims=True) * M.mean(0, keepdims=True) / M.mean()

    def band(M, w):
        return M * (sep > w)

    lA, lAr = np.log(A), np.log(Ar)
    E = {}
    E["U_am"] = np.array([((l - lAr) ** 2)[far].sum() for l in lA])
    E["U_am_contacts"] = np.array([((l - lAr) ** 2)[far & Cr].sum() for l in lA])
    E["U_am_band3"] = np.array([((l - lAr) ** 2)[sep > 3].sum() for l in lA])
    apcr = apc(Ar)
    E["U_apc"] = np.array([((apc(a) - apcr) ** 2)[far].sum() for a in A])
    for w, k in ((None, 20), (3, 40), (3, 80)):
        # w None keeps the whole matrix, diagonal included; w = 3 is FoC's own exclusion
        pr = Ar if w is None else band(Ar, w)
        evr = np.linalg.eigvalsh(pr)[-k:]
        nm = f"U_spec_full_k{k}" if w is None else f"U_spec_b{w}_k{k}"
        E[nm] = np.array([((np.linalg.eigvalsh(a if w is None else band(a, w))[-k:]
                            - evr) ** 2).sum() for a in A])

    def moments(M, mmax=8):
        P, out = M.copy(), []
        for _ in range(2, mmax + 1):
            P = P @ M
            out.append(np.trace(P))
        return np.array(out)
    for w in (0, 3):
        mr = moments(Ar if w == 0 else band(Ar, w))
        MM = np.array([moments(a if w == 0 else band(a, w)) for a in A])
        E[f"U_spec_mom_b{w}"] = (((MM - mr) / np.abs(mr)) ** 2).sum(1)
    # the reference frame has FoC = 0 and every energy 0: it cannot go in a log plot
    keep = np.arange(len(A)) != 0
    E = {k: v[keep] for k, v in E.items()}
    return E, FoC[keep], z["rmsd_ref"][keep], z["Hd"][keep], z["label"][keep]


def pilot_scatter(v, FoC):
    """The pilot metric: scatter of log FoC about the candidate's best POWER LAW. 16 points
    will not support the isotonic fit the full-table metric uses."""
    lf, v = np.log(FoC), np.asarray(v, float)
    ok = v > 0
    b, a = np.polyfit(lf[ok], np.log(v[ok]), 1)
    return float(np.std(np.log(v[ok]) - (a + b * lf[ok])) / abs(b)), b, a


def _logx_ticks(ax, lo, hi):
    """matplotlib labels log MINOR ticks when the range spans less than a decade or two,
    and on a 4-inch panel they overlap into mush. Fix decade ticks by hand."""
    import matplotlib.ticker as mt
    ax.xaxis.set_major_locator(mt.LogLocator(base=10.0))
    ax.xaxis.set_major_formatter(mt.LogFormatterMathtext())
    ax.xaxis.set_minor_locator(mt.LogLocator(base=10.0, subs=(0.2, 0.5), numticks=12))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())


def cmd_pilot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    E, FoC, rmsd, Hd, lab = pilot_energies()
    order = sorted(E, key=lambda k: pilot_scatter(E[k], FoC)[0])
    print(f"{'form':18s} {'scatter':>8s} {'slope':>7s} {'rho(FoC)':>9s}")
    for k in order:
        s, b, _ = pilot_scatter(E[k], FoC)
        print(f"{k:18s} {s:8.4f} {b:7.3f} {spearmanr(E[k], FoC).statistic:+9.4f}")

    # figure 1: every candidate against FoC, with its fitted power law
    cols = order
    nc = 4
    nr = -(-len(cols) // nc)
    fig, axg = plt.subplots(nr, nc, figsize=(3.5 * nc, 3.3 * nr), squeeze=False)
    ax = [a for row in axg for a in row]
    for a in ax[len(cols):]:
        a.axis("off")
    xs = np.logspace(np.log10(FoC.min()), np.log10(FoC.max()), 50)
    for i, k in enumerate(cols):
        s, b, a0 = pilot_scatter(E[k], FoC)
        ax[i].scatter(FoC, E[k], s=26, color="#2d6a8e", linewidths=0, zorder=3)
        ax[i].plot(xs, np.exp(a0 + b * np.log(xs)), color="#d97757", lw=1.2, zorder=2)
        ax[i].set_xscale("log"); ax[i].set_yscale("log")
        ax[i].set_xlabel("FoC (Zambon)", fontsize=9)
        ax[i].set_ylabel(k.replace("_", " "), fontsize=9)
        ax[i].set_title(f"scatter {s:.3f}, slope {b:.2f}"
                        + ("   <- the sampler's energy" if k == "U_am" else ""), fontsize=9)
        ax[i].tick_params(labelsize=8)
        _logx_ticks(ax[i], FoC.min(), FoC.max())
    fig.suptitle("the non-elementwise candidates against the paper's contact energy, "
                 f"{len(FoC)} stored maps (pilot)", fontsize=11)
    fig.tight_layout(h_pad=2.0)
    o1 = os.path.join(HERE, args.out)
    fig.savefig(o1, dpi=170, bbox_inches="tight")
    plt.close(fig)

    # figure 2: the project's usual reading -- each candidate against the decode deviation,
    # with FoC itself as the first panel, so the shapes are compared on one axis
    cols2 = ["FoC"] + order
    vals = dict(E); vals["FoC"] = FoC
    fig, axg = plt.subplots(-(-len(cols2) // nc), nc,
                            figsize=(3.5 * nc, 3.3 * (-(-len(cols2) // nc))), squeeze=False)
    ax = [a for row in axg for a in row]
    for a in ax[len(cols2):]:
        a.axis("off")
    for i, k in enumerate(cols2):
        ax[i].scatter(rmsd, vals[k], s=26, linewidths=0, zorder=3,
                      color="#000000" if k == "FoC" else "#2d6a8e")
        ax[i].set_xscale("log"); ax[i].set_yscale("log")
        ax[i].set_xlabel("rmsd to the reference decode (A)", fontsize=9)
        ax[i].set_ylabel(k.replace("_", " "), fontsize=9)
        t = f"$\\rho$ {spearmanr(rmsd, vals[k]).statistic:+.4f}"
        if k != "FoC":
            t += f", scatter vs FoC {pilot_scatter(vals[k], FoC)[0]:.3f}"
        ax[i].set_title(t + ("   <- Zambon" if k == "FoC" else ""), fontsize=9)
        ax[i].tick_params(labelsize=8)
        _logx_ticks(ax[i], rmsd.min(), rmsd.max())
    fig.suptitle("the same candidates against the decode deviation, beside FoC itself",
                 fontsize=11)
    fig.tight_layout(h_pad=2.0)
    o2 = os.path.join(HERE, args.out2)
    fig.savefig(o2, dpi=170, bbox_inches="tight")
    print("wrote", o1, "and", o2)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("single"); a.add_argument("--top", type=int, default=25)
    a.set_defaults(fn=cmd_single)
    b = sub.add_parser("combo"); b.add_argument("--terms", type=int, default=4)
    b.set_defaults(fn=cmd_combo)
    c = sub.add_parser("bounds"); c.set_defaults(fn=cmd_bounds)
    sc = sub.add_parser("score", help="GPU: the non-elementwise forms (spectrum, moments)")
    sc.add_argument("--ref", default="pten_1d5r")
    sc.add_argument("--frames", default="energy_rmsd/forms_frames.tsv")
    sc.add_argument("--bands", default="0,3,6")
    sc.add_argument("--ks", default="10,20,40,80")
    sc.add_argument("--mmax", type=int, default=8)
    sc.set_defaults(fn=cmd_score)
    pl = sub.add_parser("pilot", help="CPU: the non-elementwise forms on the 16 stored maps")
    pl.add_argument("--out", default="../docs/figures/foc_spectral_vs_foc.png")
    pl.add_argument("--out2", default="../docs/figures/foc_spectral_vs_rmsd.png")
    pl.set_defaults(fn=cmd_pilot)
    g = sub.add_parser("figure")
    g.add_argument("--y", default="U_cm,U_am,am_q0.5_f0.003_p2,U_slogit_centred,U_D,U_pll")
    g.add_argument("--out", default="../docs/figures/foc_match.png")
    g.set_defaults(fn=cmd_figure)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
