"""Figures and the Markdown report of an evaluation."""

from __future__ import annotations

from datetime import timedelta

import numpy as np

LABEL = {"unet": "U-Net", "lightgbm": "LightGBM", "cmv": "cloud motion", "persistence": "persistence"}
COLOR = {"unet": "#d1495b", "lightgbm": "#2b6cb0", "cmv": "#2f855a", "persistence": "#8a8f98"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
    return plt


def figures(res, d) -> list[str]:
    plt = _plt()
    L = res["leads"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for ax, sub, title in ((axs[0], "all", "all pixels"), (axs[1], "exposed", "pixels with a cloud nearby at T")):
        for m in res["models"]:
            ax.plot(L, res["scores"][sub][m]["rmse"], "o-", color=COLOR[m], label=LABEL[m], ms=4)
        ax.set(xlabel="minutes ahead", ylabel="RMSE (W/m²)", title=title, ylim=(0, None), xticks=L)
    axs[0].legend(frameon=False)
    for m in res["models"]:
        axs[2].plot(L, 100 * np.array(res["scores"]["exposed"][m]["coverage"]), "o-", color=COLOR[m], ms=4)
    axs[2].axhline(80, color="k", ls=":", lw=1)
    axs[2].set(xlabel="minutes ahead", ylabel="%", title="truth inside the P10-P90 band (target 80 %)", ylim=(0, 100), xticks=L)
    fig.savefig(d / "scores.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 3.6), constrained_layout=True)
    for m in res["models"]:
        x = res["daily"][m]
        ax.plot(range(len(x)), list(x.values()), "o-", color=COLOR[m], label=LABEL[m], ms=4)
    ax.set_xticks(range(len(x)), [k[5:] for k in x], rotation=45)
    ax.set(ylabel="RMSE (W/m²)", title="error at the main lead time, day by day (all pixels)", ylim=(0, None))
    ax.legend(frameon=False, ncols=4)
    fig.savefig(d / "daily.png", dpi=110)
    plt.close(fig)
    return ["scores.png", "daily.png"]


def example_maps(sc, preds, calib, slots, d) -> list[str]:
    plt = _plt()
    files = []
    k = sc.cfg.target.leads.index(sc.cfg.eval.ramp_lead)
    names = [m for m in ("cmv", "lightgbm", "unet") if m in preds]
    for i in slots:
        T = sc.issue(i)
        t = T + timedelta(minutes=sc.cfg.target.leads[k])
        cs = sc.clear(t)
        y = sc.target(i, k)
        maps = [("radiation now (from the image)", sc.kc_now(i) * sc.clear(T))]
        maps += [(f"{LABEL[m]} for {t:%H:%M}", calib(m, preds[m](sc, i))["mean"][k] * cs) for m in names] + [(f"truth at {t:%H:%M}", y * cs)]
        fig, axs = plt.subplots(1, len(maps), figsize=(3.6 * len(maps), 3.6 * sc.h / sc.w + 0.9), constrained_layout=True)
        for ax, (title, a) in zip(axs, maps):
            im = ax.imshow(a, cmap="inferno", vmin=0, vmax=max(300, float(np.nanmax(cs))))
            ax.set_facecolor("#d9d9d9")
            ax.set(title=title, xticks=[], yticks=[])
            ax.grid(False)
        fig.colorbar(im, ax=axs, shrink=0.8, label="W/m²")
        fig.suptitle(f"forecast issued {T:%Y-%m-%d %H:%M} UTC, +{sc.cfg.target.leads[k]} min")
        f = f"case_{T:%Y%m%d_%H%M}.png"
        fig.savefig(d / f, dpi=95)
        plt.close(fig)
        files.append(f)
    return files


def write_report(res, figs, path, cfg):
    L = res["leads"]
    o = [f"# fcisun: scores on the {res['split']} period", "",
         f"{res['scenes']} full scenes on {res['days']} days. Truth: LSA SAF {cfg.truth.product.upper()} solar flux, about 5 km resolution. "
         "Bands and thresholds come from the validation period.", ""]
    for sub, text in (("exposed", "Pixels with a cloud nearby at forecast time (the numbers that matter)"), ("all", "All pixels")):
        o += [f"## {text}", "", "RMSE in W/m² (smaller is better)", "", "| model | " + " | ".join(f"+{x} min" for x in L) + " |", "|---" * (len(L) + 1) + "|"]
        o += [f"| {LABEL[m]} | " + " | ".join(f"{v:.0f}" for v in res["scores"][sub][m]["rmse"]) + " |" for m in res["models"]]
        o.append("")
        for m in ("unet", "lightgbm"):
            if m in res["models"]:
                for ref in ("cmv", "persistence") + (("lightgbm",) if m == "unet" else ()):
                    g = res["gain"][sub][m][ref]
                    o.append(f"- {LABEL[m]} against {LABEL[ref]}: " + ", ".join(f"+{x} min {v:+.0f} % [{c[0]:+.0f}, {c[1]:+.0f}]" for x, v, c in zip(L, g["rmse_pct"], g["ci"])))
        o.append("")
    o += ["Percent = smaller RMSE; brackets = 95 % intervals from resampling whole days. An interval that contains 0 means: not proven.", "",
          "## Uncertainty (all pixels)", "", "| model | " + " | ".join(f"+{x} min" for x in L) + " |", "|---" * (len(L) + 1) + "|"]
    o += [f"| {LABEL[m]}: truth inside P10-P90 (target 80 %) | " + " | ".join(f"{100 * v:.0f} %" for v in res["scores"]["all"][m]["coverage"]) + " |" for m in res["models"]]
    o += [f"| {LABEL[m]}: mean width-and-hit score (pinball, W/m²) | " + " | ".join(f"{v:.1f}" for v in res["scores"]["all"][m]["pinball"]) + " |" for m in res["models"]]
    o += [f"| {LABEL[m]}: bias (W/m²) | " + " | ".join(f"{v:+.1f}" for v in res["scores"]["all"][m]["bias"]) + " |" for m in res["models"]]
    if res["ramp"]:
        o += ["", f"## Ramps: radiation falls by {cfg.eval.ramp_drop:.0%} of clear sky or more within {cfg.eval.ramp_lead} min", "",
              "| model | caught (POD) | false alarms (FAR) | CSI | 95 % interval of CSI |", "|---|---|---|---|---|"]
        o += [f"| {LABEL[m]} | {r['pod']:.2f} | {r['far']:.2f} | {r['csi']:.3f} | [{r['csi_ci'][0]:.3f}, {r['csi_ci'][1]:.3f}] |" for m, r in res["ramp"].items()]
        o += ["", "Persistence never predicts a change, so it catches no ramp."]
    o += ["", "## Figures", ""] + [f"![{f}]({f})\n" for f in figs]
    path.write_text("\n".join(o))
