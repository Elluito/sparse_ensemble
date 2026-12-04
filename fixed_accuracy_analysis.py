"""
Fixed-accuracy experiments (fixe_accuracy_sat_acc_pruned_all_models.csv): every run was trained with lr > 0.003 until
its test accuracy reached the lr = 0.003 dense accuracy of its model and RF level, so dense accuracy is (nearly) fixed
within each model x RF cell and only the learning rate varies.

Part 1, OLS per RF level and model (plus all four models pooled with model fixed effects):
  Q1  dense saturation ~ log10(lr)                     (one row per run)
  Q2  dense saturation ~ dense accuracy                (one row per run; also with log10(lr) as a covariate)
  Q3  scaled_delta     ~ dense saturation              (per pruning rate)
  Q4  scaled_delta     ~ log10(lr)                     (per pruning rate)
  HC3 standard errors.

Part 2, mediation per model and pruning rate with two exposures, learning rate (L = log10 lr) and kernel size
(K = rf_level + 1), and dense saturation S as the mediator of both:
  mediator  S = a0 + aL L + aK K
  outcome   additive     D = b0 + cL L + cK K + bS S
            interaction  D = b0 + cL L + cK K + bS S + bLS L S + bKS K S
  For exposure E (other exposure held at its sample mean), contrast E0 -> E1 (lr 0.005 -> 0.2, RF 1 -> RF 4):
     NDE = f(E1, S(E0)) - f(E0, S(E0)),  NIE = f(E1, S(E1)) - f(E1, S(E0)),  TE = NDE + NIE
  (additive: NDE = cE dE, NIE = aE bS dE). 2000 bootstrap reps stratified by RF level x lr, percentile intervals.
  General dominance of {L, K, S} for R^2 of D.

Run sets: reached (target accuracy reached; the 11 runs that did not, or have no summary, are dropped) and
reached_no_collapse (also pruned accuracy > 11%).

Outputs in statistical_analysis_saturation_prunability/fixed_accuracy/:
  fixed_accuracy_ols_questions.csv, fixed_accuracy_mediation_results.json, images/*.png
"""
import itertools
import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = "fixe_accuracy_sat_acc_pruned_all_models.csv"
OUT = "statistical_analysis_saturation_prunability/fixed_accuracy"
MODELS = ["resnet50", "resnet18", "vgg19", "diracnet50"]
LABEL = {"resnet50": "ResNet-50", "resnet18": "ResNet-18", "vgg19": "VGG-19", "diracnet50": "DiracNet-50"}
COLOR = {"resnet50": "#3E5C9A", "resnet18": "#D9693A", "vgg19": "#B5487A", "diracnet50": "#1B7F79"}
CHANCE = 11.0
LR0, LR1 = 0.005, 0.2
N_BOOT = 2000


def load(variant="reached"):
    d = pd.read_csv(CSV)
    d = d[d["target_reached"] == True].copy()  # noqa: E712 (NaN = missing summary -> dropped)
    if variant == "reached_no_collapse":
        d = d[d["pruned_acc"] > CHANCE]
    d["L"] = np.log10(d["lr"])
    d["K"] = d["rf_level"] + 1.0
    d["S"] = d["dense_saturation_mean"]
    d["D"] = d["scaled_delta"]
    return d.reset_index(drop=True)


def runs(d):
    """One row per trained run (dense quantities do not depend on the pruning rate)."""
    return d.drop_duplicates("name").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- part 1: OLS
def ols(df, formula, term):
    fit = smf.ols(formula, df).fit(cov_type="HC3")
    return {"slope": float(fit.params[term]), "se": float(fit.bse[term]), "p": float(fit.pvalues[term]),
            "lo": float(fit.conf_int().loc[term, 0]), "hi": float(fit.conf_int().loc[term, 1]),
            "R2": float(fit.rsquared), "n": int(fit.nobs)}


QUESTIONS = {
    "Q1": ("S ~ L", "L", "dense saturation ~ log10(lr)"),
    "Q2": ("S ~ dense_acc", "dense_acc", "dense saturation ~ dense accuracy"),
    "Q2_ctrl_lr": ("S ~ dense_acc + L", "dense_acc", "dense saturation ~ dense accuracy + log10(lr)"),
    "Q3": ("D ~ S", "S", "scaled_delta ~ dense saturation"),
    "Q4": ("D ~ L", "L", "scaled_delta ~ log10(lr)"),
}


def part1(d):
    rows = []
    for q, (formula, term, desc) in QUESTIONS.items():
        per_pr = q in ("Q3", "Q4")
        prs = sorted(d["pruning_rate"].unique()) if per_pr else [None]
        for pr in prs:
            base = d[d["pruning_rate"] == pr] if per_pr else runs(d)
            for rf in range(1, 5):
                cell = base[base["rf_level"] == rf]
                for m in MODELS:
                    c = cell[cell["model"] == m]
                    if len(c) < 5:
                        continue
                    r = ols(c, formula, term)
                    r.update(question=q, description=desc, rf_level=rf, model=m, pruning_rate=pr,
                             x_sd=float(c[term].std()), y_sd=float(c[formula.split(" ~")[0]].std()))
                    rows.append(r)
                # pooled across the models present (model fixed effects, common slope)
                if cell["model"].nunique() > 1:
                    r = ols(cell, formula + " + C(model)", term)
                    r.update(question=q, description=desc + " + model FE", rf_level=rf, model="pooled", pruning_rate=pr,
                             x_sd=np.nan, y_sd=np.nan)
                    rows.append(r)
    t = pd.DataFrame(rows)
    # standardized slope (per-model rows): change in SDs of y per SD of x
    t["beta_std"] = t["slope"] * t["x_sd"] / t["y_sd"]
    return t[["question", "description", "model", "rf_level", "pruning_rate", "n", "slope", "se", "lo", "hi", "p", "R2",
              "beta_std"]]


def scatter_grid(d, x, y, fname, xlabel, ylabel, logx=False, title=""):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9), sharey=True)
    for rf, ax in zip(range(1, 5), axes):
        c = d[d["rf_level"] == rf]
        for m in MODELS:
            cm = c[c["model"] == m]
            if cm.empty:
                continue
            ax.scatter(cm[x], cm[y], s=14, alpha=0.55, color=COLOR[m], label=LABEL[m], edgecolor="none")
            xs = np.log10(cm[x]) if logx else cm[x]
            b = np.polyfit(xs, cm[y], 1)
            g = np.linspace(xs.min(), xs.max(), 50)
            ax.plot(10 ** g if logx else g, np.polyval(b, g), color=COLOR[m], lw=2)
        if logx:
            ax.set_xscale("log")
        ax.set_title(f"RF level {rf} (kernel size {rf + 1})", fontsize=12)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    lo, hi = d[y].min(), d[y].max()
    axes[0].set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))  # data range (OLS lines may extrapolate past it)
    axes[0].set_ylabel(ylabel, fontsize=11)
    axes[0].legend(fontsize=9, frameon=False)
    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{OUT}/images/{fname}.png", dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- part 2: mediation
def design(L, K, S, kind):
    cols = [np.ones_like(L), L, K, S]
    if kind == "interaction":
        cols += [L * S, K * S]
    return np.column_stack(cols)


def fit_effects(L, K, S, D, contrasts):
    Xm = np.column_stack([np.ones_like(L), L, K])
    a = np.linalg.lstsq(Xm, S, rcond=None)[0]
    med = lambda l, k: a[0] + a[1] * l + a[2] * k  # noqa: E731
    out = {"mediator": {"a0": a[0], "aL": a[1], "aK": a[2]}}
    for kind in ("additive", "interaction"):
        b = np.linalg.lstsq(design(L, K, S, kind), D, rcond=None)[0]
        f = lambda l, k, s: (design(np.atleast_1d(l), np.atleast_1d(k), np.atleast_1d(s), kind) @ b)[0]  # noqa: E731
        res = {"coef": b.tolist()}
        for e, (e0, e1) in contrasts.items():
            other = {"L": L.mean(), "K": K.mean()}
            p0, p1 = dict(other), dict(other)
            p0[e], p1[e] = e0, e1
            s0, s1 = med(p0["L"], p0["K"]), med(p1["L"], p1["K"])
            nde = f(p1["L"], p1["K"], s0) - f(p0["L"], p0["K"], s0)
            nie = f(p1["L"], p1["K"], s1) - f(p1["L"], p1["K"], s0)
            res[e] = {"NDE": nde, "NIE": nie, "TE": nde + nie}
        out[kind] = res
    return out


def r2(X, y):
    X = np.column_stack([np.ones(len(y))] + list(X))
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - r @ r / ((y - y.mean()) @ (y - y.mean()))


def dominance(preds, y):
    names = list(preds)
    R = {(): 0.0}
    for k in range(1, len(names) + 1):
        for sub in itertools.combinations(names, k):
            R[sub] = r2([preds[n] for n in sub], y)
    gd = {}
    for n in names:
        others = [o for o in names if o != n]
        by_size = []
        for k in range(len(others) + 1):
            inc = [R[tuple(sorted(sub + (n,), key=names.index))] - R[sub] for sub in itertools.combinations(others, k)]
            by_size.append(np.mean(inc))
        gd[n] = float(np.mean(by_size))
    full = R[tuple(names)]
    return {"R2": float(full), "single_R2": {n: float(R[(n,)]) for n in names},
            "general": gd, "pct": {n: 100 * gd[n] / full for n in names}}


def mediation(c, n_boot=N_BOOT, seed=0):
    L, K, S, D = (c[v].to_numpy(float) for v in ("L", "K", "S", "D"))
    contrasts = {"L": (np.log10(LR0), np.log10(LR1)), "K": (2.0, 5.0)}
    est = fit_effects(L, K, S, D, contrasts)
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(g) for g in (c.groupby(["rf_level", "lr"]).ngroup().to_numpy()[:, None]
                                          == np.arange(c.groupby(["rf_level", "lr"]).ngroups)).T]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
        boots.append(fit_effects(L[idx], K[idx], S[idx], D[idx], contrasts))

    def summ(path):
        g = lambda r: r[path[0]][path[1]][path[2]] if len(path) == 3 else r[path[0]][path[1]]  # noqa: E731
        v = np.array([g(b) for b in boots])
        return {"est": float(g(est)), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}

    res = {"n": len(c), "n_collapsed": int((c["pruned_acc"] <= CHANCE).sum()), "mean_D": float(D.mean()),
           "mediator": {k: summ(("mediator", k)) for k in ("aL", "aK")}}
    for kind in ("additive", "interaction"):
        res[kind] = {}
        for e in ("L", "K"):
            res[kind][e] = {eff: summ((kind, e, eff)) for eff in ("NDE", "NIE", "TE")}
            # NIE / TE from the bootstrap draws
            v = np.array([b[kind][e]["NIE"] / b[kind][e]["TE"] for b in boots])
            res[kind][e]["NIE/TE"] = {"est": est[kind][e]["NIE"] / est[kind][e]["TE"],
                                      "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
        res[kind]["coef"] = est[kind]["coef"]
    res["dominance"] = dominance({"lr": L, "kernel": K, "saturation": S}, D)
    # mediator model R^2 and its dominance (how much of S is lr vs kernel size)
    res["mediator_dominance"] = dominance({"lr": L, "kernel": K}, S)
    return res


def effects_plot(res, model, pr, fname):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, (e, lab) in zip(axes, [("L", f"learning rate {LR0} → {LR1}"), ("K", "kernel size 2 → 5 (RF 1 → 4)")]):
        for j, kind in enumerate(("additive", "interaction")):
            for i, eff in enumerate(("NDE", "NIE", "TE")):
                r = res[kind][e][eff]
                x = i + (j - 0.5) * 0.28
                ax.errorbar(x, r["est"], yerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]], fmt="o" if j == 0 else "s",
                            color=["#5B6C8F", "#D9693A", "#17324D"][i], capsize=4, ms=7, mfc="white" if j else None,
                            label=kind if i == 2 else None)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["NDE", "NIE", "TE"], fontsize=11)
        ax.set_title(lab, fontsize=12)
        ax.grid(axis="y", alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("effect on scaled Δ", fontsize=11)
    axes[1].legend(fontsize=9, frameon=False, title="outcome model", title_fontsize=9)
    fig.suptitle(f"{LABEL[model]}, pruning rate {pr}: effects with 95% bootstrap intervals", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/images/{fname}.png", dpi=160)
    plt.close(fig)


def lr_effect_accuracy_vs_saturation(d):
    """Effect of log10(lr) on dense accuracy vs on dense saturation, per model x RF (one row per run): R², standardized
    slope, fitted change over the lr range (% of the cell mean) and that change relative to the RF 1 -> RF 4 gap of the
    model's means. Written to fixed_accuracy_lr_effect_accuracy_vs_saturation.json."""
    u = runs(d)
    span = np.log10(LR1 / LR0)
    rows = []
    for m in MODELS:
        g = u[u["model"] == m]
        means = {y: g.groupby("rf_level")[y].mean() for y in ("dense_acc", "S")}
        gap = {y: abs(means[y].iloc[0] - means[y].iloc[-1]) for y in means}
        for rf in range(1, 5):
            c = g[g["rf_level"] == rf]
            r = {"model": m, "rf_level": rf}
            for y, n in (("dense_acc", "acc"), ("S", "sat")):
                f = smf.ols(f"{y} ~ L", c).fit(cov_type="HC3")
                b = float(f.params["L"])
                r.update({f"{n}_slope": b, f"{n}_p": float(f.pvalues["L"]), f"{n}_R2": float(f.rsquared),
                          f"{n}_beta": b * c["L"].std() / c[y].std(), f"{n}_pct_mean": 100 * b * span / c[y].mean(),
                          f"{n}_vs_rf_gap": 100 * abs(b * span) / gap[y], f"{n}_sd": float(c[y].std())})
            rows.append(r)
    t = pd.DataFrame(rows)
    summary = t.groupby("model").mean(numeric_only=True).drop(columns="rf_level")
    out = {"per_cell": t.to_dict("records"), "model_mean": summary.to_dict("index"),
           "lr_range": [LR0, LR1]}
    with open(f"{OUT}/fixed_accuracy_lr_effect_accuracy_vs_saturation.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return t


def main(n_boot=N_BOOT):
    os.makedirs(f"{OUT}/images", exist_ok=True)
    lr_effect_accuracy_vs_saturation(load("reached"))
    out = {"contrasts": {"lr": [LR0, LR1], "kernel": [2, 5]}, "variants": {}}
    for variant in ("reached", "reached_no_collapse"):
        d = load(variant)
        t = part1(d)
        t.to_csv(f"{OUT}/fixed_accuracy_ols_questions_{variant}.csv", index=False)
        u = runs(d)
        if variant == "reached":
            scatter_grid(u, "lr", "S", "q1_saturation_vs_lr", "learning rate (log)", "dense saturation", logx=True)
            scatter_grid(u, "dense_acc", "S", "q2_saturation_vs_dense_acc", "dense accuracy (%)", "dense saturation")
        for pr in sorted(d["pruning_rate"].unique()):
            dp = d[d["pruning_rate"] == pr]
            scatter_grid(dp, "S", "D", f"q3_delta_vs_saturation_pr_{pr}_{variant}", "dense saturation", "scaled Δ")
            scatter_grid(dp, "lr", "D", f"q4_delta_vs_lr_pr_{pr}_{variant}", "learning rate (log)", "scaled Δ", logx=True)
        med = {}
        for m in MODELS:
            for pr in sorted(d.loc[d["model"] == m, "pruning_rate"].unique()):
                c = d[(d["model"] == m) & (d["pruning_rate"] == pr)]
                r = mediation(c, n_boot)
                med.setdefault(m, {})[str(pr)] = r
                effects_plot(r, m, pr, f"mediation_{m}_pr_{pr}_{variant}")
                a = r["additive"]
                print(f"{variant:20s} {m:10s} pr={pr} n={r['n']:3d} coll={r['n_collapsed']:3d} "
                      f"lr: TE={a['L']['TE']['est']:+.3f} NIE={a['L']['NIE']['est']:+.3f} | "
                      f"K: TE={a['K']['TE']['est']:+.3f} NIE={a['K']['NIE']['est']:+.3f} | "
                      f"dom lr/K/S={r['dominance']['pct']['lr']:.0f}/{r['dominance']['pct']['kernel']:.0f}/"
                      f"{r['dominance']['pct']['saturation']:.0f}  R2={r['dominance']['R2']:.2f}", flush=True)
        out["variants"][variant] = {"ols": t.replace({np.nan: None}).to_dict("records"), "mediation": med}
    with open(f"{OUT}/fixed_accuracy_mediation_results.json", "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_BOOT)
