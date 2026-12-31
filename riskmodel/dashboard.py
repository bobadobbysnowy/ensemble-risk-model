"""A self-contained HTML dashboard: model comparison, ROC curves, a cutoff slider, risk grades and drivers."""

import html
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .evaluate import LGD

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


def build(table, oot_table, probs: dict, y_test, amount, bands, calib, imp, best: str, n_loans: int) -> str:
    roc = {}
    for m, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        keep = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
        roc[m] = {"fpr": np.round(fpr[keep], 4).tolist(), "tpr": np.round(tpr[keep], 4).tolist()}
    data = {"models": list(probs), "best": best, "y": [int(v) for v in y_test], "amount": [float(a) for a in amount],
            "scores": {m: np.round(p, 4).tolist() for m, p in probs.items()}, "roc": roc, "lgd": LGD}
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
        "<table id='decision'></table><p class='note'>Loss assumes %d%% of the loan is lost on default.</p></div></div>" % round(LGD * 100),
        "<h2>Risk grades (%s)</h2>" % html.escape(best),
        _table(bands, {"loans": lambda v: f"{int(v):,}", "predicted_pd": pc, "actual_default_rate": pc, "expected_loss_per_100": lambda v: "$%.2f" % v}),
        "<h2>Calibration (%s)</h2>" % html.escape(best),
        _table(calib.rename_axis("score group"), {"loans": lambda v: f"{int(v):,}", "predicted": pc, "actual": pc}),
        "<h2>What drives the predictions (%s)</h2>" % html.escape(best), "<div style='max-width:700px'>%s</div>" % _bars(imp),
        "<p class='note'>Permutation importance: the drop in test AUC when one feature is shuffled.</p>",
        "<script>window.DATA=%s;</script><script>%s</script></body></html>" % (json.dumps(data, separators=(",", ":")), js),
    ])
