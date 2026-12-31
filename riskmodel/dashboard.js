// Interactive part of the dashboard. DATA is written into the page by dashboard.py.
(function () {
  "use strict";
  const D = window.DATA;
  const pct = x => (100 * x).toFixed(1) + "%";
  const money = x => (x < 0 ? "-$" : "$") + Math.abs(Math.round(x)).toLocaleString("en-US");
  const sel = document.getElementById("model");
  const slider = document.getElementById("cutoff");

  D.models.forEach(m => { const o = document.createElement("option"); o.textContent = m; sel.appendChild(o); });
  sel.value = D.best;

  function roc() {
    const W = 360, H = 360, P = 36;
    const x = v => P + v * (W - 2 * P), y = v => H - P - v * (H - 2 * P);
    let s = '<svg viewBox="0 0 ' + W + " " + H + '" xmlns="http://www.w3.org/2000/svg" font-size="11">';
    s += '<rect x="' + P + '" y="' + P + '" width="' + (W - 2 * P) + '" height="' + (H - 2 * P) + '" fill="none" stroke="#ccd"/>';
    s += '<line x1="' + x(0) + '" y1="' + y(0) + '" x2="' + x(1) + '" y2="' + y(1) + '" stroke="#bbb" stroke-dasharray="4 4"/>';
    const colors = ["#2f6db5", "#e08a3c", "#3a9a5b", "#b5452f", "#7a55b5", "#5b6577", "#c2a32b"];
    D.models.forEach((m, i) => {
      const c = D.roc[m];
      const pts = c.fpr.map((f, k) => x(f) + "," + y(c.tpr[k])).join(" ");
      const w = m === sel.value ? 3 : 1.2;
      s += '<polyline points="' + pts + '" fill="none" stroke="' + colors[i % colors.length] + '" stroke-width="' + w + '"><title>' + m + "</title></polyline>";
    });
    s += '<text x="' + (W / 2) + '" y="' + (H - 8) + '" text-anchor="middle">false positive rate</text>';
    s += '<text x="12" y="' + (H / 2) + '" transform="rotate(-90 12 ' + (H / 2) + ')" text-anchor="middle">true positive rate</text></svg>';
    s += '<p class="note">' + D.models.map((m, i) => '<span style="display:inline-block;width:10px;height:10px;background:' +
      colors[i % colors.length] + ';margin:0 4px 0 8px"></span>' + m).join(" ") + "</p>";
    document.getElementById("roc").innerHTML = s;
  }

  // Approve loans with predicted default probability below the cutoff.
  function decide() {
    const cut = slider.value / 100;
    document.getElementById("cutoffValue").textContent = pct(cut);
    const p = D.scores[sel.value], y = D.y, amt = D.amount;
    let n = 0, bad = 0, loss = 0, lent = 0, earned = 0, tp = 0, fp = 0, fn = 0, tn = 0;
    for (let i = 0; i < p.length; i++) {
      const approve = p[i] < cut;
      if (approve) { n++; lent += amt[i]; if (y[i]) { bad++; loss += amt[i] * D.lgd; } else { earned += amt[i] * D.margin; } }
      if (!approve && y[i]) tp++; else if (!approve) fp++; else if (y[i]) fn++; else tn++;
    }
    document.getElementById("decision").innerHTML =
      "<tr><td>Approved</td><td>" + n.toLocaleString() + " of " + p.length.toLocaleString() + " (" + pct(n / p.length) + ")</td></tr>" +
      "<tr><td>Default rate among approved</td><td>" + (n ? pct(bad / n) : "-") + "</td></tr>" +
      "<tr><td>Loss on approved loans</td><td>" + money(loss) + " (" + (lent ? pct(loss / lent) : "-") + " of amount lent)</td></tr>" +
      "<tr><td>Profit (margin minus losses)</td><td>" + money(earned - loss) + "</td></tr>" +
      "<tr><td>Defaults caught (declined)</td><td>" + tp + " of " + (tp + fn) + "</td></tr>" +
      "<tr><td>Good borrowers declined</td><td>" + fp + "</td></tr>";
    roc();
  }

  sel.addEventListener("change", decide);
  slider.addEventListener("input", decide);
  decide();
})();
