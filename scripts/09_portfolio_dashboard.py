#!/usr/bin/env python3
"""Build a portable aggregate-only portfolio dashboard and publication-ready figures."""
import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#26372E"
GREEN = "#26745B"
LIGHT = "#8FBBA4"
MUTED = "#65746A"
ORANGE = "#B46B3D"
GRAY = "#B7BEB9"
CREAM = "#FAF9F4"
POLICIES = ["uniform_candidate_pool", "pooled_ranker", "dedicated_ranker", "adaptive_policy"]
POLICY_LABEL = dict(zip(POLICIES, ["Uniform", "Pooled", "Dedicated", "Adaptive"]))
POLICY_COLOR = dict(zip(POLICIES, [GRAY, "#627D91", LIGHT, GREEN]))
SEGMENTS = {"ALL": "All users", "S01": "Broad Browsers", "S02": "Deep Viewers"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "figure.facecolor": CREAM, "axes.facecolor": CREAM,
                     "savefig.facecolor": CREAM, "axes.titleweight": "bold"})


def load_csv(root, folder, name):
    path = root / folder / (name + ".csv")
    if not path.is_file():
        raise FileNotFoundError(f"Missing aggregate report: {path}")
    return pd.read_csv(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_reports(root):
    r = {}
    for key, folder, name in [
        ("profiles", "segmentation_v1", "segment_profiles"),
        ("k", "segmentation_v1", "k_selection"),
        ("paired", "segmentation_v1", "paired_preference_validation"),
        ("model", "modeling_v2", "model_metrics"),
        ("boot", "modeling_v2", "bootstrap_log_loss"),
        ("policy", "recommendation_v1", "test_policy_metrics"),
        ("impact", "recommendation_v1", "paired_policy_impact"),
        ("grid", "recommendation_v1", "validation_policy_grid"),
        ("selected", "recommendation_v1", "selected_policies"),
        ("splits", "recommendation_v1", "candidate_splits"),
    ]:
        r[key] = load_csv(root, folder, name)
    r["summary"] = json.loads((root / "recommendation_v1/recommendation_summary.json").read_text())
    require(set(r["profiles"].segment_id) == {"S01", "S02"}, "Expected two validated segments")
    require(set(r["policy"].segment_id) == set(SEGMENTS), "Missing evaluation cohorts")
    require(not r["policy"].duplicated(["segment_id", "policy"]).any(), "Duplicate policy results")
    require(r["summary"]["top_k"] == 5, "Expected Top-5 evaluation")
    for seg in SEGMENTS:
        p = r["policy"].query("segment_id == @seg")
        require(set(p.policy) == set(POLICIES), f"Missing policy for {seg}")
        require(p.users.nunique() == 1 and p.selected_slots.nunique() == 1, "Policy cohorts differ")
        require((p.selected_slots == 5 * p.users).all(), "Unexpected slate size")
        require((p.qualified_discovery_at5 <= p.long_view_at5).all(), "Discovery exceeds long views")
        for col in ["long_view_at5", "watch_ratio_at5", "qualified_discovery_at5"]:
            require(p[col].between(0, 1).all(), f"Invalid {col}")
        for metric in ["long_view_at5", "watch_ratio_at5", "qualified_discovery_at5"]:
            q = r["impact"].query("segment_id == @seg and policy == 'adaptive_policy' and metric == @metric")
            require(len(q) == 1, f"Missing paired contrast: {seg}/{metric}")
            row = q.iloc[0]
            require(row.ci95_low <= row.mean_delta <= row.ci95_high, "Invalid confidence interval")
            a = p.set_index("policy")[metric]
            require(np.isclose(row.mean_delta, a["adaptive_policy"] - a["pooled_ranker"]),
                    "Paired comparison differs from policy rates")
    require(r["profiles"].users.sum() == sum(r["summary"]["segment_counts"].values()), "Segment counts differ")
    return r


def save(fig, folder, name):
    path = folder / (name + ".png")
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)
    return path


def clean(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#DFE5DE", linewidth=.7)
    ax.tick_params(length=0)


def profiles_figure(r, folder):
    p = r["profiles"].set_index("segment_id").loc[["S01", "S02"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), layout="constrained")
    fields = [
        (axes[0], ["mean_watch_ratio", "mean_long_view_rate"], ["Watch ratio", "Long-view rate"], True),
        (axes[1], ["mean_history_n", "mean_unique_tags"], ["Historical events", "Unique tags"], False)
    ]
    for ax, cols, names, percentage in fields:
        x = np.arange(2)
        for i, s in enumerate(p.index):
            vals = p.loc[s, cols].astype(float).values * (100 if percentage else 1)
            bars = ax.bar(x + (i-.5)*.34, vals, .31, color=[LIGHT,GREEN][i], label=SEGMENTS[s])
            ax.bar_label(bars, labels=[f"{v:.1f}%" if percentage else f"{v:.1f}" for v in vals], padding=3, fontsize=10)
        ax.set_xticks(x, names)
        ax.set_ylim(0, max(p[cols].max()) * (100 if percentage else 1) * 1.26)
        if percentage:
            ax.yaxis.set_major_formatter(PercentFormatter(100))
        clean(ax)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    return save(fig, folder, "01_segment_profiles")


def affinity_figure(r, folder):
    p = r["paired"].query("source_log == 'random' and metric == 'watch_rate'").set_index("segment_id").loc[["S01","S02"]]
    fig, ax = plt.subplots(figsize=(8, 2.7), layout="constrained")
    y = np.arange(2)
    for i, (seg, row) in enumerate(p.iterrows()):
        v = row.positive_minus_negative * 100
        lo, hi = row.ci95_low * 100, row.ci95_high * 100
        ax.errorbar(v, i, xerr=[[v-lo],[hi-v]], fmt="o", markersize=8, color=[LIGHT,GREEN][i], capsize=5, lw=2)
        ax.text(hi+.09, i, f"+{v:.2f} pp", va="center", fontweight="bold")
    ax.set_yticks(y, [f"{SEGMENTS[s]} (n={int(p.loc[s,'paired_users']):,})" for s in p.index])
    ax.invert_yaxis()
    ax.set_xlim(0, max(p.ci95_high)*100+.8)
    ax.set_xlabel("Watch-ratio difference: positive minus negative affinity (pp)")
    clean(ax, "x")
    return save(fig, folder, "02_affinity_validation")


def model_figure(r, folder):
    p = r["model"].query("split == 'test_random' and cohort == 'all'").set_index("model")
    b = r["boot"].query("split == 'test_random' and algorithm == 'gbdt'").set_index("contrast")
    fig, axes = plt.subplots(1,2,figsize=(11,3.4),layout="constrained")
    names = ["gbdt_base","gbdt_coverage","gbdt_preference"]
    vals = p.loc[names, "user_mean_auc"].values
    ax=axes[0]
    ax.scatter(vals, range(3), s=90, color=[GRAY,GREEN,LIGHT], zorder=3)
    for i,v in enumerate(vals):
        ax.text(v+.0007,i,f"{v:.3f}",va="center",fontweight="bold")
    ax.set_yticks(range(3), ["Base","Coverage","Full affinity"])
    ax.invert_yaxis()
    ax.set_xlim(min(vals)-.006,max(vals)+.008)
    ax.set_xlabel("Mean within-user ROC AUC")
    ax.set_title("Ranking discrimination",loc="left",fontsize=11)
    clean(ax,"x")
    ax=axes[1]
    for i, k in enumerate(["base_to_coverage","coverage_to_full"]):
        row=b.loc[k]; v=row.log_loss_gain
        ax.errorbar(v,i,xerr=[[v-row.ci95_low],[row.ci95_high-v]],fmt="o",color=[GREEN,LIGHT][i],capsize=5,lw=2,markersize=8)
    ax.axvline(0,color=MUTED,ls="--",lw=1)
    ax.set_yticks([0,1],["Base → coverage","Coverage → affinity"])
    ax.invert_yaxis()
    ax.set_xlabel("Log-loss improvement (higher is better)")
    ax.set_title("Incremental feature value",loc="left",fontsize=11)
    clean(ax,"x")
    return save(fig,folder,"03_model_ablation")


def validation_figure(r, folder):
    """Show the validation design space and the chosen constrained policy."""
    p = r["grid"].query("segment_id == 'S02'")
    sel = r["selected"].set_index("segment_id").loc["S02"]
    v = sel.validation_guardrail_floor * 100
    x = sel.validation_adaptive_long_view_at5 * 100
    y = sel.validation_adaptive_discovery_at5 * 100
    lam = float(sel.adaptive_novelty_lambda)
    selected_model = str(sel.adaptive_model)
    feasible = p.loc[p.long_view_at5 * 100 >= v - 1e-9]
    require(not feasible.empty and np.isclose(feasible.qualified_discovery_at5.max() * 100, y),
            "Selected validation policy is not the highest-discovery feasible candidate")
    fig, ax = plt.subplots(figsize=(10.9, 6.0))
    fig.subplots_adjust(left=.105, right=.98, top=.76, bottom=.13)
    models = [
        ("local_gbdt", "Segment-specific GBDT", GREEN),
        ("pooled", "Pooled GBDT", "#627D91"),
        ("local_logistic", "Segment-specific Logistic Regression", "#858D88"),
    ]
    xmin = min(p.long_view_at5) * 100 - .35
    xmax = max(p.long_view_at5) * 100 + .45
    ymin = min(p.qualified_discovery_at5) * 100 - .50
    ymax = max(p.qualified_discovery_at5) * 100 + .55
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax))
    ax.axvspan(xmin, v, color="#F4E5DF", alpha=.85, zorder=0)
    ax.axvspan(v, xmax, color="#E4F0E6", alpha=.80, zorder=0)
    ax.axvline(v, color=ORANGE, ls="--", lw=1.5, zorder=2)
    fig.text(.105, .96, "Balancing engagement and discovery", fontsize=19, weight="bold", va="top")
    fig.text(.105, .905, f"Deep Viewers | Validation set (Apr 29–May 1, 2022) | {int(p.users.iloc[0]):,} users", fontsize=10.5, color=MUTED, va="top")
    ax.text((xmin+v)/2, 1.025, f"Below guardrail (< {v:.2f}%)",
            transform=ax.get_xaxis_transform(), ha="center", color="#9A5133", weight="bold", fontsize=10)
    ax.text((v+xmax)/2, 1.025, f"Feasible region (≥ {v:.2f}%)",
            transform=ax.get_xaxis_transform(), ha="center", color=GREEN, weight="bold", fontsize=10)
    # Label offsets separate the closely spaced candidates in this fixed validation snapshot.
    offsets = {
        "local_gbdt": {0:(-10,-15), .01:(-10,8), .025:(10,10), .10:(-8,-14)},
        "pooled": {0:(9,-16), .01:(13,-3), .025:(-10,9), .05:(-10,-23), .10:(9,9)},
        "local_logistic": {0:(-10,-5), .01:(-12,0), .025:(-12,0), .05:(-13,22), .10:(-8,-13)},
    }
    for model, label, color in models:
        g = p.loc[p.model.eq(model)].sort_values("novelty_lambda")
        ax.plot(g.long_view_at5*100, g.qualified_discovery_at5*100,
                "o-", color=color, lw=1.7, markersize=5.5, label=label, zorder=3)
        for row in g.itertuples():
            w = float(row.novelty_lambda)
            if model == selected_model and np.isclose(w, lam):
                continue
            dx, dy = offsets.get(model, {}).get(round(w, 3), (8, 8))
            ax.annotate(f"λ={w:g}", (row.long_view_at5*100, row.qualified_discovery_at5*100),
                        xytext=(dx, dy), textcoords="offset points", ha="left" if dx>0 else "right",
                        va="center", fontsize=8, color=color, zorder=4)
    ax.scatter(x, y, s=160, facecolor=CREAM, edgecolor=GREEN, linewidth=2.8, zorder=6)
    # Put the callout in unused space above the selected point.
    ax.annotate(f"SELECTED POLICY  |  λ = {lam:g}\n{x:.2f}% long-view precision\n{y:.2f}% qualified discovery",
                (x,y), xytext=(xmax-.10, 8.65), textcoords="data", fontsize=9.5,
                weight="bold", ha="right", va="top", color=GREEN, zorder=7,
                bbox={"boxstyle":"round,pad=.55","facecolor":CREAM,"edgecolor":GREEN,"linewidth":1.0},
                arrowprops={"arrowstyle":"-","color":GREEN,"lw":1.4},
                annotation_clip=False)
    ax.set_xlabel("Long-view Precision@5 (%)  →", labelpad=8)
    ax.set_ylabel("Qualified Discovery@5 (%)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.10,.86), ncol=3, frameon=False, fontsize=9)
    clean(ax)
    return save(fig, folder, "04_discovery_tradeoff")


def policy_figure(r,folder,seg):
    p=r["policy"].query("segment_id == @seg").set_index("policy").loc[POLICIES]
    fig,axes=plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    for ax,col,title in zip(axes,["qualified_discovery_at5","watch_ratio_at5","long_view_at5"],
                            ["Qualified discovery@5","Mean watch ratio@5","Long-view Precision@5"]):
        vals=p[col].values*100
        bars=ax.bar(np.arange(4),vals,color=[POLICY_COLOR[k] for k in POLICIES],width=.66)
        ax.bar_label(bars,labels=[f"{v:.2f}%" for v in vals],fontsize=9,padding=3)
        ax.set_xticks(range(4),[POLICY_LABEL[k] for k in POLICIES],rotation=24,ha="right")
        ax.set_ylim(0,max(vals)*1.23)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_title(title,fontsize=10,loc="left")
        clean(ax)
    return save(fig,folder,f"05_policy_comparison_{seg.lower()}")


def impact_figure(r,folder,seg):
    p=r["impact"].query("segment_id == @seg and policy == 'adaptive_policy'").set_index("metric")
    fields=["qualified_discovery_at5","watch_ratio_at5","long_view_at5"]
    labels=["Qualified discovery","Mean watch ratio","Long-view Precision"]
    fig,ax=plt.subplots(figsize=(8.5,2.7),layout="constrained")
    for i,k in enumerate(fields):
        row=p.loc[k]; v,lo,hi=(row[c]*100 for c in ["mean_delta","ci95_low","ci95_high"])
        c=GREEN if v>0 else ORANGE if v<0 else MUTED
        ax.errorbar(v,i,xerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt="o",color=c,capsize=5,lw=2,markersize=7)
        ax.annotate(f"{v:+.2f} pp",(hi,i),xytext=(7,0),textcoords="offset points",va="center",fontsize=9,fontweight="bold")
    ax.axvline(0,color=MUTED,ls="--",lw=1)
    ax.set_yticks(range(3),labels)
    ax.invert_yaxis(); ax.set_xlabel("Adaptive minus pooled (percentage points; 95% paired-user bootstrap CI)")
    # Hold the axis constant across cohorts to preserve comparability.
    lim=r["impact"].query("policy == 'adaptive_policy' and metric in @fields")
    ax.set_xlim(min(-.25,lim.ci95_low.min()*100)-.3,max(.25,lim.ci95_high.max()*100)+.9)
    clean(ax,"x")
    return save(fig,folder,f"06_policy_impact_{seg.lower()}")


def img(path, alt):
    return '<img loading="lazy" alt="' + html.escape(alt,quote=True) + '" src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode() + '">'


def pct(v): return f"{v*100:.2f}%"
def pp(v): return f"{v*100:+.2f} pp"
def rel(a,b): return f"{(a/b-1)*100:+.1f}%" if b else "N/A"


CSS = """
:root{--ink:#26372e;--muted:#65746a;--cream:#faf9f4;--green:#26745b;--line:#dce4da}
*{box-sizing:border-box}body{margin:0;background:var(--cream);color:var(--ink);font-family:system-ui,-apple-system,sans-serif;line-height:1.55}
main{max-width:1120px;margin:auto;padding:48px 28px 70px}h1,h2,h3,p{margin:0}h1{font:500 clamp(38px,6vw,72px)/1.03 Georgia,serif;letter-spacing:-.045em;max-width:900px}
h2{font:500 clamp(28px,3.5vw,40px)/1.15 Georgia,serif;letter-spacing:-.025em;margin-bottom:12px}h3{font-size:17px}
header{padding:48px 0 30px;border-bottom:1px solid var(--line)}.eyebrow{letter-spacing:.13em;text-transform:uppercase;font-size:12px;color:var(--green);font-weight:750;margin-bottom:16px}
.lead{font-size:18px;max-width:760px;color:var(--muted);margin-top:18px}.meta{font-size:13px;color:var(--muted);margin-top:20px}
nav{display:flex;flex-wrap:wrap;gap:10px 22px;padding:16px 0;border-bottom:1px solid var(--line)}nav a{color:var(--green);font-size:14px;text-decoration:none;font-weight:650}
section{padding:40px 0;border-bottom:1px solid var(--line)}section>p{max-width:860px;color:var(--muted);margin-bottom:18px}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.card,.panel{border:1px solid var(--line);border-radius:16px;padding:20px;background:#fffefa}
.card strong{display:block;font:500 35px/1.15 Georgia,serif;color:var(--green);margin:8px 0}.card small,.note{color:var(--muted);font-size:13px}
.card .decrease{color:#a95c32}.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}.panel p{font-size:14px;margin:8px 0;color:var(--muted)}
.panel .big{font:500 32px Georgia,serif;color:var(--green)}.panel .strategy{font-size:15px;color:var(--ink);font-weight:650}
figure{margin:18px 0 0}img{display:block;max-width:100%;width:100%;height:auto;border-radius:8px}figcaption{font-size:13px;color:var(--muted);padding-top:6px}
button{border:1px solid var(--line);border-radius:999px;background:transparent;padding:9px 17px;color:var(--ink);font:inherit;cursor:pointer}
button[aria-selected=true]{background:var(--green);color:white;border-color:var(--green)}button:focus-visible,a:focus-visible{outline:3px solid #a9c5b5;outline-offset:3px}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:18px}.cohort[hidden]{display:none}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:10px 12px;text-align:right;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-size:12px}
.tablewrap{overflow-x:auto}.adaptive{background:#edf5ee}.callout{border-left:3px solid var(--green);padding:10px 16px;margin:16px 0;background:#edf5ee}
details{margin-top:14px}summary{cursor:pointer;font-weight:650;color:var(--green)}footer{margin-top:24px;color:var(--muted);font-size:12px}
@media(max-width:680px){main{padding:20px 14px 45px}.cards,.two{grid-template-columns:1fr}header{padding-top:26px}section{padding:29px 0}.card strong{font-size:30px}th,td{padding:8px}}
@media print{nav,.tabs{display:none}section{break-inside:avoid}body{background:white}}
"""


def write_html(r,figs,output):
    p=r["policy"].set_index(["segment_id","policy"])
    profiles=r["profiles"].set_index("segment_id")
    sel=r["selected"].set_index("segment_id")
    k=r["k"].loc[r["k"].selected.astype(str).str.lower()=="true"].iloc[0]
    cohorts=[]
    for seg,name in SEGMENTS.items():
        a=p.loc[(seg,"adaptive_policy")]; b=p.loc[(seg,"pooled_ranker")]
        qi=r["impact"].query("segment_id == @seg and policy == 'adaptive_policy' and metric == 'qualified_discovery_at5'").iloc[0]
        rows=[]
        for pol in POLICIES:
            q=p.loc[(seg,pol)]
            rows.append(f'<tr class="{ "adaptive" if pol=="adaptive_policy" else ""}"><td>{POLICY_LABEL[pol]}</td><td>{pct(q.qualified_discovery_at5)}</td><td>{pct(q.long_view_at5)}</td><td>{pct(q.watch_ratio_at5)}</td><td>{pct(q.novel_tag_share_at5)}</td><td>{pct(q.hate_rate_at5)}</td></tr>')
        cohorts.append(f'''<div class="cohort" id="panel-{seg}" role="tabpanel" aria-labelledby="tab-{seg}" {"hidden" if seg!="ALL" else ""}>
          <p class="meta">{int(a.users):,} users · {int(a.selected_slots):,} selected slots · May 2–8, 2022</p>
          <div class="cards" style="margin-top:12px">
          <article class="card">Qualified discovery<strong>{rel(a.qualified_discovery_at5,b.qualified_discovery_at5)}</strong><small>{pct(b.qualified_discovery_at5)} → {pct(a.qualified_discovery_at5)} · {pp(a.qualified_discovery_at5-b.qualified_discovery_at5)}</small></article>
          <article class="card">Average watch ratio<strong>{rel(a.watch_ratio_at5,b.watch_ratio_at5)}</strong><small>{pct(b.watch_ratio_at5)} → {pct(a.watch_ratio_at5)}</small></article>
          <article class="card">Long-view Precision@5<strong class="{"decrease" if a.long_view_at5<b.long_view_at5 else ""}">{pp(a.long_view_at5-b.long_view_at5)}</strong><small>{pct(b.long_view_at5)} → {pct(a.long_view_at5)}</small></article></div>
          <figure>{img(figs["policy-"+seg],"Policy comparison for "+name)}<figcaption>All four policies evaluated on the same held-out logged candidate pools within this cohort. Uniform is the expected candidate-pool average.</figcaption></figure>
          <figure>{img(figs["impact-"+seg],"Paired impact intervals for "+name)}<figcaption>Paired-user bootstrap intervals, conditional on trained policies. Zero means no observed difference.</figcaption></figure>
          <div class="callout"><b>{float(qi.extra_per_1000_selected_slots):+.1f} qualified discoveries per 1,000 selected slots</b> vs pooled ranking (offline difference; not a causal forecast).</div>
          <details><summary>Full policy metrics</summary><div class="tablewrap"><table><thead><tr><th>Policy</th><th>Qualified discovery</th><th>Long view</th><th>Watch ratio</th><th>Novel tag share</th><th>Hate rate</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>
          </div>''')
    segment_cards=[]
    for seg in ["S01","S02"]:
        q=profiles.loc[seg]; s=sel.loc[seg]
        strategy="Pooled GBDT · relevance-first" if seg=="S01" else f"Segment GBDT + novelty bonus (λ = {s.adaptive_novelty_lambda:g})"
        objective="Maximize validation Long-view Precision@5." if seg=="S01" else "Maximize qualified discovery under an engagement guardrail."
        segment_cards.append(f'<article class="panel"><h3>{SEGMENTS[seg]}</h3><p class="big">{int(q.users):,} users · {q.user_share*100:.1f}%</p><p>Historical mean watch ratio: {pct(q.mean_watch_ratio)} · {q.mean_unique_tags:.1f} unique tags</p><p class="strategy">{strategy}</p><p>{objective}</p></article>')
    a=p.loc[("ALL","adaptive_policy")]; b=p.loc[("ALL","pooled_ranker")]
    data=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>The Hidden Patterns of Taste</title><style>{CSS}</style></head><body><main>
    <header><p class="eyebrow">Follow your heart · Project 01</p><h1>The Hidden Patterns of Taste</h1><p class="lead">Can recommendation help people discover something new, without sacrificing too much relevance?</p><p class="meta">KuaiRand-Pure · Short-video behavior · Offline recommendation evaluation</p></header>
    <nav aria-label="Sections"><a href="#impact">Policy impact</a><a href="#people">User segments</a><a href="#model">Model evidence</a><a href="#design">Policy design</a><a href="#experiment">Next experiment</a></nav>
    <section id="impact"><p class="eyebrow">Business impact proxy</p><h2>More discovery, with a measurable trade-off.</h2><p>Compare a segment-adaptive policy against a shared relevance ranker. Qualified discovery is a long view on a tagged video with at least half of its tag weight unseen in the historical user profile.</p>
    <div class="tabs" role="tablist" aria-label="Evaluation cohort">{"".join(f'<button id="tab-{s}" role="tab" aria-controls="panel-{s}" aria-selected="{str(s=="ALL").lower()}" tabindex="{0 if s=="ALL" else -1}" data-segment="{s}">{n}</button>' for s,n in SEGMENTS.items())}</div>{"".join(cohorts)}
    </section>
    <section id="people"><h2>Two viewing patterns. Two objectives.</h2><p>{int(profiles.users.sum()):,} historical profiles; K-means selected k={int(k.k)} (silhouette {k.silhouette:.3f}, mean seed ARI {k.mean_seed_ari:.3f}). Labels describe observed behavioral clusters, not fixed personality types.</p><div class="two">{"".join(segment_cards)}</div>
    <figure>{img(figs["profiles"],"Historical segment profile comparison")}<figcaption>Means from historical behavior before randomized ranking evaluation.</figcaption></figure>
    <figure>{img(figs["affinity"],"Historical affinity association with later watch ratio by segment")}<figcaption>Same-user positive vs negative historical affinity on later randomized exposures (April 22–May 8). Descriptive association, not causal effect.</figcaption></figure></section>
    <section id="model"><h2>Which signals are useful for prediction?</h2><p>Gradient-boosted classifiers trained on standard exposures were assessed on later random exposures. The coverage feature set improved discrimination and log loss; the additional affinity score gave no clear incremental log-loss improvement.</p>
    <figure>{img(figs["model"],"GBDT feature ablation")}<figcaption>Random test: 532,001 novel exposures. Separate from the later random-trained policy experiment. Intervals are paired-user bootstrap estimates.</figcaption></figure></section>
    <section id="design"><h2>From prediction to a ranking decision.</h2><p>Final rankers train on randomized logs (Apr 22–28) and use validation (Apr 29–May 1) to select model and novelty bonus. Rank score = predicted long-view probability + λ × unseen-tag weight.</p>
    <figure>{img(figs["validation"],"Deep Viewers validation engagement-discovery trade-off")}<figcaption>Deep Viewers: each point is a tested novelty weight (λ). The green region satisfies the one-percentage-point engagement guardrail relative to the best pure relevance policy; among these discrete candidates, the selected policy maximizes qualified discovery. The final test has no further model selection.</figcaption></figure>
    <div class="callout"><b>Broad Browsers:</b> retain the pooled relevance ranker. <b>Deep Viewers:</b> choose local GBDT with λ = {sel.loc["S02","adaptive_novelty_lambda"]:g}. Dedicated models alone are not sufficient; the adaptive strategy combines routing and reranking.</div></section>
    <section id="experiment"><h2>What should a product team test next?</h2><div class="two"><article class="panel"><h3>Randomized product experiment</h3><p>Compare pooled relevance with the adaptive policy, plus a pooled novelty-aware arm to isolate the value of segmentation. Randomize by user, stratified by segment.</p><p><b>Primary:</b> qualified discovery. <b>Guardrails:</b> long-view rate, negative feedback and retention; measure actual satisfaction separately.</p></article><article class="panel"><h3>Evidence boundary</h3><p>Offline rankings use previously logged randomized candidates across days, not full-catalog or live slates. The test window was explored in earlier analyses. The observed discovery lift is not causal, revenue, retention or satisfaction lift.</p><p>Deep Viewers' point-estimated engagement loss meets the 1 pp tolerance, but its confidence interval does not establish noninferiority.</p></article></div></section>
    <footer>Source: KuaiRand-Pure aggregate outputs (modeling_v2, segmentation_v1, recommendation_v1). No user identifiers or raw interaction records included. Metric definitions and conclusions reflect this project snapshot.</footer></main>
    <script>const tabs=[...document.querySelectorAll('[role=tab]')];function activate(tab){{tabs.forEach(t=>{{const chosen=t===tab;t.setAttribute('aria-selected',String(chosen));t.tabIndex=chosen?0:-1;document.getElementById(t.getAttribute('aria-controls')).hidden=!chosen;}});}}tabs.forEach((tab,i)=>{{tab.addEventListener('click',()=>activate(tab));tab.addEventListener('keydown',e=>{{let next;if(e.key==='ArrowRight')next=(i+1)%tabs.length;else if(e.key==='ArrowLeft')next=(i+tabs.length-1)%tabs.length;else if(e.key==='Home')next=0;else if(e.key==='End')next=tabs.length-1;else return;e.preventDefault();activate(tabs[next]);tabs[next].focus();}});}});</script></body></html>'''
    output.write_text(data,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports",type=Path,default=Path("reports"))
    parser.add_argument("--output",type=Path,default=Path("dashboard/project1_v1"))
    args=parser.parse_args()
    r=load_reports(args.reports)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}. Choose a fresh output directory.")
    folder=args.output/"figures"; folder.mkdir(parents=True,exist_ok=True)
    figs={"profiles":profiles_figure(r,folder),"affinity":affinity_figure(r,folder),
          "model":model_figure(r,folder),"validation":validation_figure(r,folder)}
    for seg in SEGMENTS:
        figs["policy-"+seg]=policy_figure(r,folder,seg)
        figs["impact-"+seg]=impact_figure(r,folder,seg)
    write_html(r,figs,args.output/"index.html")
    print(f"Dashboard complete: {args.output.resolve()}")
    print(f"  index.html (self-contained; open in a browser)")
    print(f"  figures/ ({len(figs)} aggregate-only PNG charts)")
    print("No raw data, user IDs, or row-level predictions exported.")


if __name__=="__main__":
    main()
