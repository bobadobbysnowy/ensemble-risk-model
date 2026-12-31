"""A self-contained HTML dashboard: model comparison, ROC curves, a cutoff slider, risk grades and drivers."""

import html
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .decision import MARGIN
from .evaluate import LGD

COLORS = ["#1d2433", "#2f6db5", "#e08a3c", "#3a9a5b", "#b5452f", "#7a55b5"]

CSS = """body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1080px;margin:24px auto;padding:0 16px;color:#1d2433}
h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:1.8rem;border-bottom:1px solid #dde2ea;padding-bottom:4px}
table{border-collapse:collapse;font-size:.9rem;width:100%}th,td{padding:5px 8px;border-bottom:1px solid #eef0f4;text-align:right}
th:first-child,td:first-child{text-align:left}.grid{display:grid;grid-template-columns:minmax(280px,380px) 1fr;gap:20px;align-items:start}
.note{color:#5b6577;font-size:.88rem}select,input{font-size:1rem}@media(max-width:720px){.grid{grid-template-columns:1fr}}"""


def _table(df: pd.DataFrame, fmt: dict) -> str:
    cols = list(df.columns)
    head = "<tr><th>%s</th>%s</tr>" % (html.escape(str(df.index.name or "")), "".join("<th>%s</th>" % html.escape(str(c).replace("_", " ")) for c in cols))
    body = []
    for idx, row in df.iterrows():
        cells = "".join("<td>%s</td>" % (fmt.get(c, str)(row[c]) if pd.notna(row[c]) else "-") for c in cols)
        body.append("<tr><td>%s</td>%s</tr>" % (html.escape(str(idx)), cells))
    return "<table>%s%s</table>" % (head, "".join(body))


def _bars(s: pd.Series, top: int = 10) -> str:
    s = s.head(top)
    W, row = 640, 24
    mx = max(float(s.max()), 1e-9)
    out = ['<svg viewBox="0 0 %d %d" xmlns="http://www.w3.org/2000/svg" font-size="12">' % (W, row * len(s) + 8)]
    for i, (k, v) in enumerate(s.items()):
        w = max(0.0, float(v)) / mx * (W - 260)
        out.append('<text x="170" y="%d" text-anchor="end">%s</text>' % (i * row + 17, html.escape(k.replace("_", " "))))
        out.append('<rect x="180" y="%d" width="%.1f" height="16" fill="#2f6db5"/>' % (i * row + 5, w))
        out.append('<text x="%.1f" y="%d">%.4f</text>' % (186 + w, i * row + 17, v))
    out.append("</svg>")
    return "".join(out)


def _ticks(lo: float, hi: float, n: int = 9) -> np.ndarray:
    """Round tick values covering [lo, hi]."""
    raw = (hi - lo) / max(n - 1, 1) or 1.0
    mag = 10 ** np.floor(np.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=10 * mag)
    return np.round(np.arange(np.ceil(lo / step - 1e-9) * step, hi + step * 1e-6, step), 10) + 0.0


def _lines(series: dict, xlabel: str, ylabel: str, diagonal=False, xfmt="%.2f", yfmt="%.2f", vline=None,
           width=640, height=300, dashed=("True process", "True PD", "perfect calibration")) -> str:
    """A small SVG line chart. `series` maps a label to (x values, y values)."""
    P_L, P_R, P_T, P_B = 64, 16, 12, 40
    xs = np.concatenate([np.asarray(x, dtype=float) for x, _ in series.values()])
    ys = np.concatenate([np.asarray(y, dtype=float) for _, y in series.values()])
    x0, x1 = float(np.nanmin(xs)), float(np.nanmax(xs))
    y0, y1 = min(0.0, float(np.nanmin(ys))), float(np.nanmax(ys)) * 1.05
    if diagonal:
        x0 = y0 = 0.0
        x1 = y1 = max(x1, float(np.nanmax(ys))) * 1.03
    X = lambda v: P_L + (v - x0) / (x1 - x0 or 1) * (width - P_L - P_R)
    Y = lambda v: height - P_B - (v - y0) / (y1 - y0 or 1) * (height - P_T - P_B)
    out = ['<svg viewBox="0 0 %d %d" xmlns="http://www.w3.org/2000/svg" font-size="11">' % (width, height)]
    for yv in _ticks(y0, y1):
        out.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="#eef0f4"/>' % (P_L, width - P_R, Y(yv), Y(yv)))
        out.append('<text x="%d" y="%.1f" text-anchor="end">%s</text>' % (P_L - 6, Y(yv) + 4, yfmt % yv))
    for xv in _ticks(x0, x1):
        out.append('<text x="%.1f" y="%d" text-anchor="middle">%s</text>' % (X(xv), height - P_B + 16, xfmt % xv))
    out.append('<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#ccd"/>' % (P_L, P_T, width - P_L - P_R, height - P_T - P_B))
    if diagonal:
        out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#bbb" stroke-dasharray="4 4"/>' % (X(x0), Y(y0), X(x1), Y(y1)))
    if vline is not None:
        out.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="#b5452f" stroke-dasharray="2 3"/>' % (X(vline), X(vline), P_T, height - P_B))
    legend = []
    for i, (label, (x, y)) in enumerate(series.items()):
        c = COLORS[i % len(COLORS)]
        dash = ' stroke-dasharray="5 3"' if label in dashed else ""
        pts = " ".join("%.1f,%.1f" % (X(a), Y(b)) for a, b in zip(x, y) if np.isfinite(b))
        out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2"%s/>' % (pts, c, dash))
        legend.append('<span style="white-space:nowrap"><span style="display:inline-block;width:14px;height:3px;'
                      'background:%s;margin:0 4px 3px 10px"></span>%s</span>' % (c, html.escape(label)))
    out.append('<text x="%.1f" y="%d" text-anchor="middle">%s</text>' % ((P_L + width - P_R) / 2, height - 6, html.escape(xlabel)))
    out.append('<text x="14" y="%.1f" transform="rotate(-90 14 %.1f)" text-anchor="middle">%s</text>'
               % ((P_T + height - P_B) / 2, (P_T + height - P_B) / 2, html.escape(ylabel)))
    out.append("</svg>")
    return "<div style='max-width:700px'>%s<p class='note'>%s</p></div>" % ("".join(out), " ".join(legend))


def extension_sections(ext: dict) -> list:
    """Dashboard sections added in the December 2026 extension."""
    f3, f4, pc = (lambda v: "%.3f" % v), (lambda v: "%.4f" % v), (lambda v: "%.1f%%" % (100 * v))
    money = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"
    rel = ext["reliability"]
    top = max(float(rel[k][c].max()) for k in ("raw", "platt", "isotonic") for c in ("predicted", "actual"))
    cal = ext["calibration"].copy()
    cal.index = ["%s, %s" % ix for ix in cal.index]
    cal.index.name = "model, method"
    dec = ext["decision"]
    cap = ext["capital"]
    cap = pd.concat([cap.drop(index="All loans"), cap.loc[["All loans"]]])
    sim = ext["loss_simulation"]
    st = ext["stress"]["el_rate"].unstack("source")
    st = st[[c for c in ["True process"] + [c for c in st.columns if c != "True process"]]]
    st = st.loc[[s for s in ("Baseline", "Adverse", "Severe") if s in st.index]]
    curves = ext["profit_curves"]
    dti = ext["dti_effect"]
    mon = ext["monitoring"]
    return [
        "<h2>Calibration repair: Platt scaling and isotonic regression</h2>",
        "<p class='note'>Each model is refit on 80%% of the training loans; the calibrators are fitted on the other 20%% "
        "and everything is scored on the test set (%s loans).</p>" % f"{int(ext['reliability']['raw']['loans'].sum()):,}",
        _lines({"perfect calibration": ([0, top], [0, top]),
                "Gradient boosting, raw": (rel["raw"]["predicted"], rel["raw"]["actual"]),
                "Platt scaling": (rel["platt"]["predicted"], rel["platt"]["actual"]),
                "Isotonic regression": (rel["isotonic"]["predicted"], rel["isotonic"]["actual"])},
               "mean predicted PD (test-set deciles)", "actual default rate", diagonal=True, xfmt="%.2f", yfmt="%.2f"),
        _table(cal, {"mean_predicted": pc, "default_rate": pc, "brier": f4, "reliability": f4, "resolution": f4,
                     "ece": f4, "slope": f3, "intercept": f3}),
        "<p class='note'>Brier = reliability - resolution + uncertainty. ECE: loan-weighted gap between predicted and actual "
        "default rates over deciles. A calibrated model has slope 1 and intercept 0. True probabilities: Brier %.4f, ECE %.4f.</p>"
        % (ext["calibration_truth"]["brier"], ext["calibration_truth"]["ece"]),
        "<h2>Profit and the approval cut-off</h2>",
        _lines({k: (c.index.to_numpy(), c["profit"].to_numpy() / 1e6) for k, c in curves.items()},
               "approval cut-off (approve when predicted PD is below it)", "profit on test loans ($ millions)",
               vline=dec.attrs["break_even_pd"], yfmt="%.1f"),
        _table(dec, {"profit_at_break_even": money, "approved_at_break_even": pc, "best_cutoff": pc,
                     "profit_at_best_cutoff": money}),
        "<p class='note'>A repaid loan earns a %d%% net margin; a default loses %d%% of the loan. Approving is worth it when PD is "
        "below %.1f%% (red line). Approving every loan would give %s.</p>"
        % (round(100 * MARGIN), round(100 * LGD), 100 * dec.attrs["break_even_pd"], money(dec.attrs["approve_all"])),
        "<h2>Expected loss and Basel IRB capital (Platt-calibrated gradient boosting)</h2>",
        _table(cap.rename_axis("grade"), {"loans": lambda v: f"{int(v):,}", "exposure": money, "mean_pd": pc,
                                         "expected_loss": money, "rwa": money, "el_rate": pc, "risk_weight": pc,
                                         "capital": money}),
        "<p class='note'>EL = PD x LGD x EAD. Risk weights from the Basel IRB formula for other retail exposures; capital is "
        "8%% of risk-weighted assets. Check with the one-factor model: the simulated 99.9%% annual loss is %s; IRB expected "
        "loss plus capital is %s.</p>" % (money(sim["simulated_99_9_quantile"]), money(sim["irb_el_plus_capital"])),
        "<h2>Monitoring: a model built before 2020, followed by quarter</h2>",
        _table(mon, {"loans": lambda v: f"{int(v):,}", "default_rate": pc, "mean_predicted_pd": pc, "logistic_mean_pd": pc,
                     "auc": f3, "psi_score": f3, "psi_unemployment_rate": f3, "psi_debt_to_income": f3, "psi_income": f3}),
        "<p class='note'>Gradient boosting trained on loans made in 2015 to 2019; logistic mean PD shows the logistic model "
        "trained on the same loans. PSI below 0.10 is stable, 0.10 to 0.25 a moderate shift, above 0.25 a major shift.</p>",
        "<h2>Macro stress test: expected loss rate of the test book</h2>",
        _table(st.rename_axis("scenario"), {c: pc for c in st.columns}),
        "<p class='note'>Adverse: unemployment +3 points, volatility index +10. Severe: +6 points and +25. The true process "
        "is known because the data is synthetic.</p>",
        "<h2>Debt-to-income: what each model learned</h2>",
        _lines({k: (dti.index.to_numpy(), dti[k].to_numpy()) for k in dti.columns}, "debt-to-income ratio",
               "average predicted PD", vline=0.43, yfmt="%.2f"),
        "<p class='note'>Partial dependence: every test loan is given the same debt-to-income ratio and the predictions are "
        "averaged. The planted default process has a cliff at 0.43 (red line).</p>",
    ]


def build(table, oot_table, probs: dict, y_test, amount, bands, calib, imp, best: str, n_loans: int, ext=None) -> str:
    roc = {}
    for m, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        keep = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
        roc[m] = {"fpr": np.round(fpr[keep], 4).tolist(), "tpr": np.round(tpr[keep], 4).tolist()}
    data = {"models": list(probs), "best": best, "y": [int(v) for v in y_test], "amount": [float(a) for a in amount],
            "scores": {m: np.round(p, 4).tolist() for m, p in probs.items()}, "roc": roc, "lgd": LGD, "margin": MARGIN}
    f3, pc = (lambda v: "%.3f" % v), (lambda v: "%.1f%%" % (100 * v))
    js_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.js")
    with open(js_path, encoding="utf-8") as f:
        js = f.read()
    return "".join([
        "<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>Credit risk model dashboard</title><style>%s</style></head><body>" % CSS,
        "<h1>Credit risk model dashboard</h1>",
        "<p class='note'>Synthetic data: %s loans with a known default process. Test set: %s loans.</p>" % (f"{n_loans:,}", f"{len(y_test):,}"),
        "<h2>Model comparison (random test set)</h2>",
        _table(table, {"auc": f3, "pr_auc": f3, "ks": f3, "brier": lambda v: "%.4f" % v, "log_loss": lambda v: "%.4f" % v, "seconds": lambda v: "%.1f" % v}),
        "<p class='note'>AUC and KS measure ranking; Brier score and log loss also reward well-calibrated probabilities (lower is better).</p>",
        "<h2>Stress test: trained before the recession, tested on loans made during it</h2>",
        _table(oot_table, {"auc": f3, "pr_auc": f3, "ks": f3, "brier": lambda v: "%.4f" % v, "log_loss": lambda v: "%.4f" % v, "seconds": lambda v: "%.1f" % v}),
        "<h2>Approve or decline</h2><div class='grid'><div><div id='roc'></div></div><div>",
        "<p><label>Model <select id='model'></select></label></p>",
        "<p><label>Approve when predicted default probability is below <b id='cutoffValue'></b><br>",
        "<input id='cutoff' type='range' min='1' max='60' value='15' style='width:100%'></label></p>",
        "<table id='decision'></table><p class='note'>Loss assumes %d%% of the loan is lost on default; profit assumes a %d%% margin on repaid loans.</p></div></div>" % (round(LGD * 100), round(MARGIN * 100)),
        "<h2>Risk grades (%s)</h2>" % html.escape(best),
        _table(bands, {"loans": lambda v: f"{int(v):,}", "predicted_pd": pc, "actual_default_rate": pc, "expected_loss_per_100": lambda v: "$%.2f" % v}),
        "<h2>Calibration (%s)</h2>" % html.escape(best),
        _table(calib.rename_axis("score group"), {"loans": lambda v: f"{int(v):,}", "predicted": pc, "actual": pc}),
        "<h2>What drives the predictions (%s)</h2>" % html.escape(best), "<div style='max-width:700px'>%s</div>" % _bars(imp),
        "<p class='note'>Permutation importance: the drop in test AUC when one feature is shuffled.</p>",
        *(extension_sections(ext) if ext else []),
        "<script>window.DATA=%s;</script><script>%s</script></body></html>" % (json.dumps(data, separators=(",", ":")), js),
    ])
