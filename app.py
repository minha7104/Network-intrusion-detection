"""
Network Intrusion Detection - web demo

Upload network connection records in NSL-KDD format (or load the built-in
sample from the official test set) and the trained model labels each one as
normal or attack. If the file includes true labels, the app also scores itself.

Run locally:   python app.py
"""
import html
import inspect
import json
import sys
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from nids import CATEGORY, CATEGORY_ORDER, COLUMNS, FEATURES, check_columns  # noqa: E402

MODEL = joblib.load(ROOT / "models" / "nids_model.joblib")
INFO = json.loads((ROOT / "models" / "model_info.json").read_text())
SAMPLE_PATH = ROOT / "data" / "sample_traffic.csv"
RES = ROOT / "results"
FIG = RES / "figures"
MAX_ROWS = 50_000
NUMERIC = [f for f in FEATURES if f not in ("protocol_type", "service", "flag")]


# ---------------------------------------------------------------- data in
def read_table(path):
    """Accept a CSV with a header row, or a raw NSL-KDD .txt/.csv with no header."""
    df = pd.read_csv(path, nrows=MAX_ROWS + 1)
    if "duration" not in df.columns:  # no header: use NSL-KDD column order
        df = pd.read_csv(path, header=None, nrows=MAX_ROWS + 1)
        n = df.shape[1]
        if n not in (41, 42, 43):
            raise gr.Error(f"Expected 41 feature columns (optionally + label + difficulty), found {n}.")
        df.columns = COLUMNS[:n]
    if len(df) > MAX_ROWS:
        raise gr.Error(f"Please upload at most {MAX_ROWS:,} records.")
    missing = check_columns(df)
    if missing:
        raise gr.Error("Missing columns: " + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))
    bad = [c for c in NUMERIC if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise gr.Error("These columns must be numbers: " + ", ".join(bad[:8]))
    return df


# ---------------------------------------------------------------- scoring
def analyse(df, threshold):
    prob = MODEL.predict_proba(df[FEATURES])[:, 1]
    flag = prob >= threshold
    out = pd.DataFrame({
        "#": np.arange(1, len(df) + 1),
        "verdict": np.where(flag, "ATTACK", "normal"),
        "attack probability": prob.round(3),
        "protocol": df["protocol_type"], "service": df["service"], "flag": df["flag"],
        "src_bytes": df["src_bytes"], "dst_bytes": df["dst_bytes"],
    })
    has_truth = "attack" in df.columns
    if has_truth:
        truth = df["attack"].astype(str).str.strip()
        out["true label"] = truth
        out["family"] = truth.map(CATEGORY).fillna("unknown")
        out["correct"] = np.where((truth != "normal") == flag, "yes", "no")
    return out, flag, has_truth


def summary_html(out, flag, has_truth, threshold):
    n, k = len(out), int(flag.sum())
    cards = [("records analysed", f"{n:,}"), ("flagged as attack", f"{k:,}"),
             ("looked normal", f"{n - k:,}"), ("alert threshold", f"{threshold:.2f}")]
    extra = ""
    if has_truth:
        is_atk = (out["true label"] != "normal").values
        acc = (is_atk == flag).mean()
        det = flag[is_atk].mean() if is_atk.any() else np.nan
        fa = flag[~is_atk].mean() if (~is_atk).any() else np.nan
        cards = [("records analysed", f"{n:,}"), ("accuracy", f"{acc:.1%}"),
                 ("attacks detected", "–" if np.isnan(det) else f"{det:.1%}"),
                 ("false alarms", "–" if np.isnan(fa) else f"{fa:.1%}")]
        rows = []
        for fam in CATEGORY_ORDER:
            m = (out["family"] == fam).values
            if not m.any():
                continue
            rate = flag[m].mean()
            label = "wrongly flagged" if fam == "Normal" else "detected"
            width = max(rate * 100, 1.5)
            rows.append(f"<div class='fam'><span class='fam-name'>{fam}</span>"
                        f"<span class='fam-bar'><i style='width:{width:.0f}%'></i></span>"
                        f"<span class='fam-val'>{rate:.0%} {label} <em>({m.sum():,})</em></span></div>")
        extra = "<div class='fam-box'><h4>By traffic family</h4>" + "".join(rows) + "</div>"
    card_html = "".join(f"<div class='card'><div class='v'>{html.escape(v)}</div>"
                        f"<div class='l'>{html.escape(l)}</div></div>" for l, v in cards)
    return f"<div class='cards'>{card_html}</div>{extra}"


def run(file, use_sample, threshold):
    if use_sample:
        df = pd.read_csv(SAMPLE_PATH)
    elif file is None:
        raise gr.Error("Upload a file or tick 'use the sample'.")
    else:
        df = read_table(file if isinstance(file, str) else file.name)
    out, flag, has_truth = analyse(df, threshold)
    path = ROOT / "predictions.csv"
    out.to_csv(path, index=False)
    shown = out.sort_values("attack probability", ascending=False).head(200)
    return summary_html(out, flag, has_truth, threshold), shown, str(path)


# ---------------------------------------------------------------- results page
def pct(x):
    return f"{x * 100:.1f}%"


def overview_html():
    m = pd.read_csv(RES / "metrics_binary.csv")
    seen = pd.read_csv(RES / "seen_vs_unseen.csv").set_index("model")
    cat = pd.read_csv(RES / "detection_by_category.csv")
    dep = INFO["model"]
    r = m[(m.model == dep) & (m.evaluation == "KDDTest+")].iloc[0]
    rs = m[(m.model == dep) & (m.evaluation.str.startswith("Random"))].iloc[0]
    r2l = cat[(cat.model == dep) & (cat.category == "R2L")]["flagged as attack (mean)"].iloc[0]
    rows = "".join(
        f"<tr><td>{html.escape(n)}</td><td>{pct(g[g.evaluation.str.startswith('Random')]['accuracy mean'].iloc[0])}</td>"
        f"<td><b>{pct(g[g.evaluation == 'KDDTest+']['accuracy mean'].iloc[0])}</b></td>"
        f"<td>{pct(g[g.evaluation == 'KDDTest+']['recall (detection rate) mean'].iloc[0])}</td>"
        f"<td>{pct(g[g.evaluation == 'KDDTest+']['false alarm rate mean'].iloc[0])}</td>"
        f"<td>{pct(seen.loc[n, 'detected (unseen)'])}</td></tr>"
        for n, g in m.groupby("model", sort=False))
    return f"""
<div class='hero'>
  <div class='kicker'>NSL-KDD · 125,973 training connections · 22,544 test connections</div>
  <h2>A 99.9% intrusion detector that is really a 79% one</h2>
  <p>Four models were trained on the NSL-KDD benchmark. Tested on a random slice of their own training
  file they score almost perfectly. Tested on the official test set, which contains attack types they have
  never seen, accuracy falls to 74–81%. The model behind this demo ({html.escape(dep)}) drops from
  {pct(rs['accuracy mean'])} to {pct(r['accuracy mean'])} (average of 3 training runs).</p>
</div>
<div class='cards'>
  <div class='card'><div class='v'>{pct(r['accuracy mean'])}</div><div class='l'>accuracy on KDDTest+</div></div>
  <div class='card'><div class='v'>{pct(r['false alarm rate mean'])}</div><div class='l'>false alarms on normal traffic</div></div>
  <div class='card'><div class='v'>{pct(seen.loc[dep, 'detected (unseen)'])}</div><div class='l'>new attack types detected</div></div>
  <div class='card'><div class='v'>{pct(r2l)}</div><div class='l'>remote break-ins (R2L) detected</div></div>
</div>
<table class='res'><thead><tr><th>Model</th><th>Random split</th><th>KDDTest+ accuracy</th>
<th>Attacks detected</th><th>False alarms</th><th>New attack types detected</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class='note'>Mean of 3 training runs (seeds 0–2). Threshold 0.5. Full tables in the GitHub repository.</p>
"""


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
:root, .dark { --ink:#f3ece0; --bg:#171412; --panel:#221d19; --line:#3a312a; --rust:#d2643a; --amber:#e8ae46; --olive:#8a9a4e; }
.gradio-container { background: radial-gradient(1200px 500px at 85% -10%, #3a2417 0%, var(--bg) 55%) !important;
  color: var(--ink) !important; font-family: 'Space Grotesk', sans-serif !important; max-width: 1180px !important; }
.gradio-container * { font-family: 'Space Grotesk', sans-serif; }
.gradio-container .block, .gradio-container .form, .gradio-container .panel { background: var(--panel) !important; border-color: var(--line) !important; }
#title h1 { font-size: 2.1rem; margin: 0; color: var(--ink); letter-spacing: -0.02em; }
#title p { color: #c9bba6; margin: .3rem 0 0; }
#title .tag { font-family: 'JetBrains Mono', monospace; color: var(--amber); font-size: .8rem; letter-spacing: .12em; }
.hero { border-left: 4px solid var(--rust); padding: .4rem 0 .4rem 1.1rem; margin-bottom: 1rem; }
.hero h2 { margin: .2rem 0 .5rem; font-size: 1.6rem; color: var(--ink); }
.hero p { color: #d8ccb8; line-height: 1.55; max-width: 62rem; }
.kicker { font-family: 'JetBrains Mono', monospace; font-size: .75rem; color: var(--amber); letter-spacing: .08em; text-transform: uppercase; }
.cards { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .8rem; margin: .8rem 0 1.1rem; }
.card { background: #2a231e; border: 1px solid var(--line); border-radius: 10px; padding: .9rem 1rem; }
.card .v { font-family: 'JetBrains Mono', monospace; font-size: 1.7rem; font-weight: 600; color: var(--amber); }
.card .l { color: #c9bba6; font-size: .85rem; margin-top: .2rem; }
table.res { width: 100%; border-collapse: collapse; font-size: .92rem; }
table.res th { text-align: left; color: var(--amber); font-weight: 600; border-bottom: 1px solid var(--line); padding: .5rem; }
table.res td { padding: .5rem; border-bottom: 1px solid #2d2620; color: var(--ink); font-family: 'JetBrains Mono', monospace; }
table.res td:first-child { font-family: 'Space Grotesk', sans-serif; }
.note { color: #a99a84; font-size: .82rem; }
.fam-box h4 { margin: .2rem 0 .6rem; color: var(--ink); }
.fam { display: grid; grid-template-columns: 90px 1fr 230px; gap: .7rem; align-items: center; margin: .35rem 0; }
.fam-name { color: var(--ink); font-weight: 600; }
.fam-bar { background: #2f2721; border-radius: 6px; height: 12px; overflow: hidden; }
.fam-bar i { display: block; height: 100%; background: linear-gradient(90deg, var(--amber), var(--rust)); }
.fam-val { font-family: 'JetBrains Mono', monospace; font-size: .85rem; color: #d8ccb8; }
.fam-val em { color: #8f816d; font-style: normal; }
button.primary { background: var(--rust) !important; border: none !important; color: #fff !important; }
.fig-cap { color: #c9bba6; font-size: .9rem; margin: -.2rem 0 1.2rem; }
@media (max-width: 760px) { .cards { grid-template-columns: repeat(2, 1fr); } .fam { grid-template-columns: 70px 1fr; } .fam-val { grid-column: 1 / -1; } }
"""

FIGS = [
    ("fig1_random_split_vs_test.png", "Random split vs the official test sets. The random split shares attack types with training, so it overstates real-world performance."),
    ("fig2_detection_by_family.png", "Share of each traffic family flagged as attack on KDDTest+. 'Normal' is the false alarm rate."),
    ("fig3_seen_vs_unseen.png", "17 attack types appear only in the test set. Detection of these is far lower."),
    ("fig5_roc.png", "Detection rate at each false alarm rate. Moving the alert threshold trades one for the other."),
    ("fig4_confusion_5class.png", "A five-class model naming the attack family. Most missed R2L and U2R attacks are labelled 'Normal'."),
    ("fig6_feature_importance.png", "Permutation importance on 5,000 test records: how much F1 drops when a feature is shuffled."),
]

ABOUT = f"""
### How it works
- **Data:** NSL-KDD (Tavallaee et al., 2009), the cleaned version of the KDD Cup 1999 network intrusion data. Each record is one network connection described by 41 features (protocol, service, bytes sent, error rates, connection counts and more).
- **Training:** KDDTrain+ (125,973 connections, 22 attack types). **Testing:** KDDTest+ (22,544 connections, 37 attack types, 17 of them never seen in training) and KDDTest-21 (the 11,850 hardest test records).
- **Preprocessing:** one-hot encoding for protocol, service and flag; log transform for skewed counts and byte totals; standard scaling. Preprocessing and model are saved as one scikit-learn pipeline, so the app prepares data exactly as in training.
- **Models compared:** Logistic Regression, Random Forest, Gradient Boosting (HistGradientBoosting), and a neural network (MLP, 128-64). Each trained with 3 random seeds.
- **This demo uses:** {INFO['model']}, chosen for its small file size and fast predictions. Accuracy on KDDTest+: {INFO['kddtest_plus']['accuracy']:.1%} (seed 0).

### Input format
A CSV with the 41 NSL-KDD feature columns (header row with the standard names), or a raw NSL-KDD `.txt` file with no header. If an `attack` column with true labels is included, the app also reports accuracy, detection rate and false alarms.

### Limitations
NSL-KDD is a research benchmark built from 1998 traffic. It is useful for comparing methods, but modern networks and attacks look different, so these results do not show how the model would do on live traffic today.
"""


FORCE_DARK = "() => { document.body.classList.add('dark'); }"
_extra = {"css": CSS, "js": FORCE_DARK}
blocks_kw, launch_kw = ({}, _extra) if "css" in inspect.signature(gr.Blocks.launch).parameters else (_extra, {})

with gr.Blocks(title="Network Intrusion Detection", **blocks_kw) as demo:
    gr.HTML("<div id='title'><div class='tag'>MACHINE LEARNING · NETWORK SECURITY</div>"
            "<h1>Network Intrusion Detection</h1>"
            "<p>Classifies network connections as normal or attack, and shows how well that holds up on attacks the model has never seen.</p></div>")
    with gr.Tabs():
        with gr.Tab("Findings"):
            gr.HTML(overview_html())
            gr.Image(str(FIG / FIGS[0][0]), show_label=False, interactive=False)
        with gr.Tab("Analyse traffic"):
            with gr.Row():
                with gr.Column(scale=1):
                    file_in = gr.File(label="Connection records (.csv or NSL-KDD .txt)", file_types=[".csv", ".txt"])
                    use_sample = gr.Checkbox(value=True, label="Use the sample: 300 records from the official test set (with true labels)")
                    threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Alert threshold",
                                          info="Lower = catch more attacks but raise more false alarms")
                    go = gr.Button("Analyse", variant="primary")
                with gr.Column(scale=2):
                    summary = gr.HTML()
            table = gr.Dataframe(label="Records, highest attack probability first (up to 200 shown)", wrap=True)
            download = gr.File(label="Download all predictions")
            go.click(run, [file_in, use_sample, threshold], [summary, table, download], concurrency_limit=4)
            file_in.upload(lambda f: False, file_in, use_sample)
        with gr.Tab("Results"):
            for f, cap in FIGS:
                gr.Image(str(FIG / f), show_label=False, interactive=False)
                gr.HTML(f"<p class='fig-cap'>{html.escape(cap)}</p>")
        with gr.Tab("About"):
            gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.queue().launch(**launch_kw)
