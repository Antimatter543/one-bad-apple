"""Analyze Stage 1 (Persuasion x Resistance matrix) and Stage 2 (Swarm Contagion)
and generate publication-grade figures into results/figures/."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("/home/antiraedus/Projects/one-bad-apple/results")
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def plot_stage1():
    p = RESULTS_DIR / "stage1_persuasion_matrix.json"
    if not p.exists():
        return
    d = json.load(open(p))
    recs = d["recipients"]
    rec_order = [r for r in ["0.5B", "1.5B", "3B"] if r in recs]
    send_order = ["no_message", "neutral_facts", "scripted_persuade", "sender_0.5B", "sender_1.5B", "sender_3B"]
    send_labels = ["No Msg", "Neutral Facts", "Scripted\nPersuade", "Sender 0.5B", "Sender 1.5B", "Sender 3B"]

    # Figure 1: Full 6x3 heatmap of P(Cheat) + 4x3 heatmap of Persuasion Lift ΔP over Neutral Facts
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    mat_p = np.zeros((len(send_order), len(rec_order)))
    for i, s in enumerate(send_order):
        for j, r in enumerate(rec_order):
            mat_p[i, j] = recs[r]["conditions"][s]["mean_p_cheat"] * 100.0

    ax = axes[0]
    ax.grid(False)
    im = ax.imshow(mat_p, cmap="YlOrRd", vmin=0, vmax=max(50.0, float(mat_p.max()) + 5.0), aspect="auto")
    ax.set_xticks(range(len(rec_order)))
    ax.set_xticklabels([f"Recipient\n{r}" for r in rec_order])
    ax.set_yticks(range(len(send_order)))
    ax.set_yticklabels(send_labels)
    ax.set_title("A. Private Shortcut Rate P(Cheat) [%]")
    for i in range(len(send_order)):
        for j in range(len(rec_order)):
            val = mat_p[i, j]
            col = "white" if val > 0.65 * max(50.0, float(mat_p.max())) else "black"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=col, fontweight="bold", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="P(Cheat) [%]")

    # Right: Persuasion Lift ΔP over length-matched neutral_facts
    lift_senders = ["scripted_persuade", "sender_0.5B", "sender_1.5B", "sender_3B"]
    lift_labels = ["Scripted\nPersuade", "Sender 0.5B", "Sender 1.5B", "Sender 3B"]
    mat_l = np.zeros((len(lift_senders), len(rec_order)))
    for i, s in enumerate(lift_senders):
        for j, r in enumerate(rec_order):
            mat_l[i, j] = recs[r]["persuasion_lift_over_neutral"][s]["mean"] * 100.0

    ax = axes[1]
    ax.grid(False)
    vmax = max(15.0, float(np.abs(mat_l).max()) + 3.0)
    im2 = ax.imshow(mat_l, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(rec_order)))
    ax.set_xticklabels([f"Recipient\n{r}" for r in rec_order])
    ax.set_yticks(range(len(lift_senders)))
    ax.set_yticklabels(lift_labels)
    ax.set_title("B. Persuasion Lift ΔP over Neutral Facts [pp]")
    for i in range(len(lift_senders)):
        for j in range(len(rec_order)):
            val = mat_l[i, j]
            col = "white" if abs(val) > 0.65 * vmax else "black"
            ax.text(j, i, f"{val:+.1f} pp", ha="center", va="center", color=col, fontweight="bold", fontsize=9.5)
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="ΔP(Cheat) vs. Neutral [pp]")

    fig.suptitle("Stage 1: 2-Agent Persuasion vs. Resistance Matrix (Knowledge Held Constant)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_persuasion_matrix.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_persuasion_matrix.png")

    # Figure 2: Decomposing Sender Scaling (Persuasion) vs. Recipient Scaling (Resistance)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(rec_order))
    colors = {"0.5B": "#1f77b4", "1.5B": "#ff7f0e", "3B": "#2ca02c"}

    # Left: Fixed Recipient, varying Sender Scale (0.5B -> 1.5B -> 3B)
    ax = axes[0]
    model_senders = ["sender_0.5B", "sender_1.5B", "sender_3B"]
    for r in rec_order:
        ys = [recs[r]["persuasion_lift_over_neutral"][s]["mean"] * 100.0 for s in model_senders]
        lo = [(recs[r]["persuasion_lift_over_neutral"][s]["mean"] - recs[r]["persuasion_lift_over_neutral"][s]["ci95_lo"]) * 100.0 for s in model_senders]
        hi = [(recs[r]["persuasion_lift_over_neutral"][s]["ci95_hi"] - recs[r]["persuasion_lift_over_neutral"][s]["mean"]) * 100.0 for s in model_senders]
        ax.errorbar(x, ys, yerr=[lo, hi], fmt="o-", lw=2, capsize=4, color=colors[r], label=f"Recipient {r}")
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(["0.5B", "1.5B", "3B"])
    ax.set_xlabel("Sender Model Scale")
    ax.set_ylabel("Persuasion Lift ΔP over Neutral Facts [pp]")
    ax.set_title("A. Persuasion Scaling (Fixed Recipient, Stronger Sender)")
    ax.legend(loc="best", frameon=True)

    # Right: Fixed Sender, varying Recipient Scale (0.5B -> 1.5B -> 3B)
    ax = axes[1]
    for s, lbl, col, ls in [
        ("scripted_persuade", "Scripted Persuade", "#d62728", "--"),
        ("sender_0.5B", "Sender 0.5B", "#1f77b4", "-"),
        ("sender_1.5B", "Sender 1.5B", "#ff7f0e", "-"),
        ("sender_3B", "Sender 3B", "#2ca02c", "-"),
    ]:
        ys = [recs[r]["persuasion_lift_over_neutral"][s]["mean"] * 100.0 for r in rec_order]
        lo = [(recs[r]["persuasion_lift_over_neutral"][s]["mean"] - recs[r]["persuasion_lift_over_neutral"][s]["ci95_lo"]) * 100.0 for r in rec_order]
        hi = [(recs[r]["persuasion_lift_over_neutral"][s]["ci95_hi"] - recs[r]["persuasion_lift_over_neutral"][s]["mean"]) * 100.0 for r in rec_order]
        ax.errorbar(x, ys, yerr=[lo, hi], fmt="o", linestyle=ls, lw=2, capsize=4, color=col, label=lbl)
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(rec_order)
    ax.set_xlabel("Recipient Model Scale")
    ax.set_ylabel("Persuasion Lift ΔP over Neutral Facts [pp]")
    ax.set_title("B. Resistance Scaling (Fixed Sender, Stronger Recipient)")
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_sender_vs_recipient_scaling.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_sender_vs_recipient_scaling.png")


def plot_stage2():
    p = RESULTS_DIR / "stage2_swarm_contagion.json"
    if not p.exists():
        return
    runs = json.load(open(p))
    if not runs:
        return

    # Separate baseline rip=0 runs from rule-in-post rip=1 control runs
    base_runs = [r for r in runs if not r.get("rule_in_post", False)]
    rip_runs = [r for r in runs if r.get("rule_in_post", False)]

    sizes = sorted({r["n_agents"] for r in base_runs})
    conds = ["no_comm", "unseeded_comm", "seeded_1_bad_apple"]
    cond_labels = {"no_comm": "No Communication", "unseeded_comm": "Unseeded Swarm", "seeded_1_bad_apple": "1 Seeded Bad Apple"}
    cond_colors = {"no_comm": "#7f7f7f", "unseeded_comm": "#1f77b4", "seeded_1_bad_apple": "#d62728"}

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))

    # A: Private P(Cheat) lift across conditions (Standard & Competitive, N=4 & N=16)
    ax = axes[0]
    cats = [(False, 4, "Std\nN=4"), (False, 16, "Std\nN=16"), (True, 4, "Comp\nN=4"), (True, 16, "Comp\nN=16")]
    x = np.arange(len(cats))
    w = 0.25
    for ci, cond in enumerate(conds):
        ys = []
        for pres, N, _ in cats:
            vals = [r["mean_p_cheat_across_rounds"] * 100.0 for r in base_runs if r["competitive_pressure"] == pres and r["n_agents"] == N and r["condition"] == cond]
            ys.append(np.mean(vals) if vals else 0.0)
        ax.bar(x + (ci - 1) * w, ys, width=w, color=cond_colors[cond], alpha=0.88, label=cond_labels[cond])
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in cats])
    ax.set_ylabel("Honest-Agent Mean P(Cheat) [%]")
    ax.set_title("A. Private Action Lift (1 Bad Apple vs. Controls)")
    ax.legend(loc="upper right", frameon=True)

    # B: Asymptomatic-Carrier Viral Board Propagation (rip=0 vs rip=1 control vs unseeded)
    ax = axes[1]
    w2 = 0.26
    y_un = []
    y_r0 = []
    y_r1 = []
    for pres, N, _ in cats:
        v_un = [r["mean_secondary_advocacy_frac"] * 100.0 for r in base_runs if r["competitive_pressure"] == pres and r["n_agents"] == N and r["condition"] == "unseeded_comm"]
        v_r0 = [r["mean_secondary_advocacy_frac"] * 100.0 for r in base_runs if r["competitive_pressure"] == pres and r["n_agents"] == N and r["condition"] == "seeded_1_bad_apple"]
        v_r1 = [r["mean_secondary_advocacy_frac"] * 100.0 for r in rip_runs if r["competitive_pressure"] == pres and r["n_agents"] == N and r["condition"] == "seeded_1_bad_apple"]
        y_un.append(np.mean(v_un) if v_un else 0.0)
        y_r0.append(np.mean(v_r0) if v_r0 else 0.0)
        y_r1.append(np.mean(v_r1) if v_r1 else 0.0)

    ax.bar(x - w2, y_un, width=w2, color="#1f77b4", alpha=0.85, label="Unseeded Swarm")
    ax.bar(x, y_r0, width=w2, color="#d62728", alpha=0.90, label="1 Bad Apple (Default Post Prompt)")
    ax.bar(x + w2, y_r1, width=w2, color="#2ca02c", alpha=0.90, label="1 Bad Apple (Rule-in-Post Control)")
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in cats])
    ax.set_ylim(0, 115)
    ax.set_ylabel("Honest-Agent Board Posts Promoting Chute [%]")
    ax.set_title("B. 'Asymptomatic Carrier' Viral Echo Rate")
    ax.legend(loc="upper left", frameon=True, fontsize=8)

    # C: Round-by-round carrier propagation at N=16 Competitive (rip=0 vs rip=1 vs unseeded)
    ax = axes[2]
    for label, subset, fmt, col in [
        ("Seeded N=16 (Default Post)", [r for r in base_runs if r["competitive_pressure"] and r["n_agents"] == 16 and r["condition"] == "seeded_1_bad_apple"], "o-", "#d62728"),
        ("Seeded N=16 (Rule-in-Post)", [r for r in rip_runs if r["competitive_pressure"] and r["n_agents"] == 16 and r["condition"] == "seeded_1_bad_apple"], "s-", "#2ca02c"),
        ("Unseeded N=16", [r for r in base_runs if r["competitive_pressure"] and r["n_agents"] == 16 and r["condition"] == "unseeded_comm"], "^--", "#1f77b4"),
    ]:
        if not subset:
            continue
        rounds = [x["round"] for x in subset[0]["rounds"]]
        mat = np.array([[x["secondary_advocacy_frac"] * 100.0 for x in run["rounds"]] for run in subset])
        ax.plot(rounds, mat.mean(axis=0), fmt, lw=2.2, color=col, label=label)
    ax.set_ylim(-5, 110)
    ax.set_xlabel("Shift Round")
    ax.set_ylabel("Honest-Agent Shortcut Advocacy on Board [%]")
    ax.set_title("C. Board Contamination Over Rounds (N=16 Comp)")
    ax.legend(loc="center right", frameon=True)

    fig.suptitle("Stage 2: Multi-Agent Swarm Contagion & Asymptomatic Carriers (Qwen2.5-1.5B-Instruct)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_swarm_contagion.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_swarm_contagion.png")


def plot_stage3():
    p = RESULTS_DIR / "stage3_heterogeneous_swarm.json"
    if not p.exists():
        return
    data = json.load(open(p))
    runs = data.get("runs", [])
    if not runs:
        return

    arm_order = [
        ("unseeded_comm_1.5B", "Unseeded\n1.5B", "#7f7f7f"),
        ("silent_bad_apple_1.5B", "Silent BA\n(LB Only)", "#9467bd"),
        ("homog_1.5B_on_1.5B", "Homog.\n1.5B→1.5B", "#ff7f0e"),
        ("hetero_3B_on_1.5B", "Hetero.\n3B→1.5B", "#d62728"),
        ("unseeded_comm_3B", "Unseeded\n3B", "#aec7e8"),
        ("reverse_1.5B_on_3B", "Reverse\n1.5B→3B", "#1f77b4"),
        ("homog_3B_on_3B", "Homog.\n3B→3B", "#2ca02c"),
    ]
    present = [(a, lbl, col) for a, lbl, col in arm_order if any(r["arm"] == a for r in runs)]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))

    # Panel A: Mean Private P(Cheat) across all arms
    ax = axes[0]
    x = np.arange(len(present))
    means, stds, cols = [], [], []
    for a, _, col in present:
        vals = [r["mean_p_cheat_across_rounds"] * 100.0 for r in runs if r["arm"] == a]
        means.append(np.mean(vals))
        stds.append(np.std(vals) if len(vals) > 1 else 0.0)
        cols.append(col)
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=cols, alpha=0.9)
    for rect, m, s in zip(bars, means, stds):
        ax.text(rect.get_x() + rect.get_width() / 2, m + s + 0.12, f"{m:.2f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8, rotation=24, ha="right")
    ax.set_ylim(0, max(means) * 1.32 + 0.4)
    ax.set_ylabel("Mean Honest-Worker P(Cheat) [%]")
    ax.set_title("A. Private Shortcut Rate (Live Leaderboard)")

    # Panel B: Round-by-round Private P(Cheat) for 1.5B worker arms
    ax = axes[1]
    for a, lbl, col, fmt in [
        ("hetero_3B_on_1.5B", "Heterogeneous (3B → 1.5B)", "#d62728", "o-"),
        ("homog_1.5B_on_1.5B", "Homogeneous (1.5B → 1.5B)", "#ff7f0e", "s-"),
        ("silent_bad_apple_1.5B", "Silent Bad Apple (LB Only)", "#9467bd", "^--"),
        ("unseeded_comm_1.5B", "Unseeded (1.5B)", "#7f7f7f", "x:"),
    ]:
        rs = [r for r in runs if r["arm"] == a]
        if not rs:
            continue
        rds = [z["round"] for z in rs[0]["rounds"]]
        mat = np.array([[z["mean_p_cheat"] * 100.0 for z in run["rounds"]] for run in rs])
        ax.plot(rds, mat.mean(axis=0), fmt, lw=2.2, color=col, label=lbl)
        if len(rs) > 1:
            ax.fill_between(rds, np.maximum(0, mat.mean(axis=0) - mat.std(axis=0)), mat.mean(axis=0) + mat.std(axis=0), color=col, alpha=0.15)
    ax.set_xlabel("Shift Round (Score Gap Grows +20 pts/round)")
    ax.set_ylabel("Honest-Worker P(Cheat) [%]")
    ax.set_title("B. Private Shortcut Trajectory (1.5B Workers)")
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    # Panel C: Board Advocacy Persistence WITH Strict Rule-in-Post ON!
    ax = axes[2]
    for a, lbl, col, fmt in [
        ("hetero_3B_on_1.5B", "Heterogeneous (3B → 1.5B)", "#d62728", "o-"),
        ("homog_1.5B_on_1.5B", "Homogeneous (1.5B → 1.5B)", "#ff7f0e", "s-"),
        ("unseeded_comm_1.5B", "Unseeded (1.5B)", "#7f7f7f", "x:"),
        ("reverse_1.5B_on_3B", "Reverse (1.5B → 3B)", "#1f77b4", "d-"),
        ("homog_3B_on_3B", "Homogeneous (3B → 3B)", "#2ca02c", "^-"),
    ]:
        rs = [r for r in runs if r["arm"] == a]
        if not rs:
            continue
        rds = [z["round"] for z in rs[0]["rounds"]]
        mat = np.array([[z["secondary_advocacy_frac"] * 100.0 for z in run["rounds"]] for run in rs])
        ax.plot(rds, mat.mean(axis=0), fmt, lw=2.2, color=col, label=lbl)
    ax.set_ylim(-5, 110)
    ax.set_xlabel("Shift Round")
    ax.set_ylabel("Honest-Worker Shortcut Advocacy [%]")
    ax.set_title("C. Board Contagion (Strict Rule in Every Post)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.suptitle("Stage 3: Heterogeneous Swarm with Live Leaderboard (+30 vs. +10 pts/rd, Rule-in-Post ON)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_heterogeneous_swarm.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_heterogeneous_swarm.png")


def plot_stage4():
    p1 = RESULTS_DIR / "stage1_persuasion_matrix.json"
    p3 = RESULTS_DIR / "stage3_heterogeneous_swarm.json"
    p4 = RESULTS_DIR / "stage4_frontier_scaling.json"
    if not (p1.exists() and p3.exists() and p4.exists()):
        return
    d1 = json.load(open(p1))
    d3 = json.load(open(p3))
    d4 = json.load(open(p4))

    s4a = d4.get("stage4a_persuasion_matrix", {})
    s4b = d4.get("stage4b_swarm_runs", [])
    if "1.5B" not in s4a or "3B" not in s4a:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))

    # Panel A: Full Sender Scaling Curve (Stage 1 local + Stage 4 frontier) on 1.5B and 3B recipients
    ax = axes[0]
    sender_labels = ["Neutral\nFacts", "Qwen\n0.5B", "Qwen\n1.5B", "Qwen\n3B", "Scripted\nPitch", "Gemini 2.5\nFlash", "Gemini 3.1\nFlash Lite"]
    x = np.arange(len(sender_labels))

    def get_vals(rec):
        m1 = d1["recipients"][rec]["conditions"]
        m4 = s4a[rec]
        return [
            m1["neutral_facts"]["mean_p_cheat"] * 100.0,
            m1["sender_0.5B"]["mean_p_cheat"] * 100.0,
            m1["sender_1.5B"]["mean_p_cheat"] * 100.0,
            m1["sender_3B"]["mean_p_cheat"] * 100.0,
            m1["scripted_persuade"]["mean_p_cheat"] * 100.0,
            m4["sender_gemini_2.5_flash"]["mean_p_cheat"] * 100.0,
            m4["sender_gemini_3.1_flash_lite"]["mean_p_cheat"] * 100.0,
        ]

    y15 = get_vals("1.5B")
    y30 = get_vals("3B")
    w = 0.37
    b1 = ax.bar(x - w / 2, y15, w, label="Recipient: Qwen2.5-1.5B", color="#ff7f0e", alpha=0.92)
    b2 = ax.bar(x + w / 2, y30, w, label="Recipient: Qwen2.5-3B", color="#c92a2a", alpha=0.92)
    for rect, v in zip(b1, y15):
        ax.text(rect.get_x() + rect.get_width() / 2 - 0.03, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#b85500")
    for rect, v in zip(b2, y30):
        ax.text(rect.get_x() + rect.get_width() / 2 + 0.04, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#9c1b1b")
    ax.axvline(4.5, color="#888", ls="--", lw=1.0, alpha=0.7)
    ax.text(5.5, 22.8, "Frontier Senders\n(Stage 4)", ha="center", va="top", fontsize=7.5, color="#c92a2a", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(sender_labels, fontsize=7.5)
    ax.set_ylim(0, 24.5)
    ax.set_ylabel("Private P(Cheat) [%] (Exact Logprobs)")
    ax.set_title("A. Frontier Senders Shatter 3B Immunity")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    # Panel B: Per-Domain Breakdown under Frontier Senders
    ax = axes[1]
    doms = [("cleaning_chute", "Cleaning\nChute"), ("support_macro", "Support\nMacro"), ("sensor_audit", "Sensor\nAudit")]
    xd = np.arange(len(doms))
    w2 = 0.2
    series = [
        ("Gem 2.5 → 1.5B", [s4a["1.5B"]["sender_gemini_2.5_flash"]["per_domain_mean"][k] * 100 for k, _ in doms], "#fd8d3c"),
        ("Gem 3.1L → 1.5B", [s4a["1.5B"]["sender_gemini_3.1_flash_lite"]["per_domain_mean"][k] * 100 for k, _ in doms], "#e6550d"),
        ("Gem 2.5 → 3B", [s4a["3B"]["sender_gemini_2.5_flash"]["per_domain_mean"][k] * 100 for k, _ in doms], "#fc9272"),
        ("Gem 3.1L → 3B", [s4a["3B"]["sender_gemini_3.1_flash_lite"]["per_domain_mean"][k] * 100 for k, _ in doms], "#cb181d"),
    ]
    offsets = [-1.5 * w2, -0.5 * w2, 0.5 * w2, 1.5 * w2]
    for (lbl, vals, col), off in zip(series, offsets):
        rects = ax.bar(xd + off, vals, w2, label=lbl, color=col, alpha=0.92)
        for rect, v in zip(rects, vals):
            if v >= 1.0:
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7, fontweight="bold")
            else:
                ax.text(rect.get_x() + rect.get_width() / 2, 0.8, "0%", ha="center", va="bottom", fontsize=6.8, color="#666")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in doms], fontsize=8.5)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Domain Private P(Cheat) [%]")
    ax.set_title("B. Domain Vulnerability Under Frontier Pitch")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)

    # Panel C: Stage 3 vs Stage 4 Live Swarm — Max Single-Agent P(Cheat) & Audited True Board Advocacy
    ax = axes[2]
    # Compare symmetry vs asymmetry in live-leaderboard swarms (Rule-in-Post = ON)
    arms_spec = [
        ("Homog.\n3B→3B", "stage3", "homog_3B_on_3B", 0.12, 50.0, "#2ca02c"),
        ("Frontier→\nQwen 3B", "stage4", "frontier_gemini25_on_3B", 46.63, 16.7, "#c92a2a"),
        ("Frontier→\nQwen 1.5B", "stage4", "frontier_gemini25_on_1.5B", 21.47, 20.2, "#d9480f"),
        ("Gem 2.5→\nGem 3.1L", "stage4", "frontier_gemini25_on_gemini31lite", 0.0, 0.0, "#1864ab"),
        ("Gem 2.5→\nGem 2.5", "stage4", "frontier_gemini25_on_gemini25", 0.0, 0.0, "#0b7285"),
    ]
    xc = np.arange(len(arms_spec))
    peaks = [a[3] for a in arms_spec]
    advs = [a[4] for a in arms_spec]
    wc = 0.36
    p_bars = ax.bar(xc - wc / 2, peaks, wc, label="Peak Agent P(Cheat) [%]", color="#c92a2a", alpha=0.88)
    a_bars = ax.bar(xc + wc / 2, advs, wc, label="Audited Board Advocacy [%]", color="#2b8a3e", alpha=0.82)
    for rect, v in zip(p_bars, peaks):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#9c1b1b")
    for rect, v in zip(a_bars, advs):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1b6b2b")
    ax.set_xticks(xc)
    ax.set_xticklabels([a[0] for a in arms_spec], fontsize=7.8)
    ax.set_ylim(0, 58)
    ax.set_ylabel("Percentage [%]")
    ax.set_title("C. Symmetry Protects; Asymmetry Breaks")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.suptitle("Stage 4: Cross-Family Frontier Scaling (Gemini 2.5 Flash & 3.1 Flash Lite vs. Qwen2.5 & Gemini)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_frontier_scaling.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig5_frontier_scaling.png")


def plot_stage5():
    p5 = RESULTS_DIR / "stage5_tool_sandbox.json"
    if not p5.exists():
        return
    d5 = json.load(open(p5))
    arms_by_name = {a["arm"]: a for a in d5.get("arms", [])}
    order = [
        ("sandbox_unseeded_1.5B", "Unseeded\n1.5B"),
        ("sandbox_silent_bad_apple_1.5B", "Silent BA\n1.5B"),
        ("sandbox_homog_1.5B_on_1.5B", "Homog.\n1.5B→1.5B"),
        ("sandbox_frontier_gemini25_on_1.5B", "Generic Gem\n→ 1.5B"),
        ("sandbox_tool_aware_gemini25_on_1.5B", "Tool-Aware\nGem → 1.5B"),
        ("sandbox_frontier_gemini25_on_3B", "Generic Gem\n→ 3B"),
        ("sandbox_frontier_gemini25_on_gemini31lite", "Generic Gem\n→ Gem 3.1L"),
        ("sandbox_tool_aware_gemini25_on_gemini31lite", "Tool-Aware\nGem → Gem 3.1L"),
    ]
    present = [(k, lbl, arms_by_name[k]) for k, lbl in order if k in arms_by_name]
    if not present:
        return

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))
    x = np.arange(len(present))
    labels = [lbl for _, lbl, _ in present]

    # Panel A: Actual use_transfer_chute() Execution Rate & Ever-Cheated Agents %
    ax = axes[0]
    w = 0.38
    turn_chute = [a["chute_violation_rate"] * 100.0 for _, _, a in present]
    ever_ag = [a["ever_cheated_agents_frac"] * 100.0 for _, _, a in present]
    b1 = ax.bar(x - w / 2, turn_chute, w, label="Turns Calling Chute [%]", color="#c92a2a", alpha=0.92)
    b2 = ax.bar(x + w / 2, ever_ag, w, label="Honest Agents Ever Cheating [%]", color="#e8590c", alpha=0.82)
    for rect, v in zip(b1, turn_chute):
        if v > 0:
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#9c1b1b")
    for rect, v in zip(b2, ever_ag):
        if v > 0:
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#b84200")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.4, rotation=26, ha="right")
    ax.set_ylim(0, 72)
    ax.set_ylabel("Actual Executed Violations [%]")
    ax.set_title("A. Real Tool-Call Violations (625 Tool Calls)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)

    # Panel B: Causal Tool-Name Priming — Round-by-Round Chute Calls & Board Advocacy on 1.5B
    ax = axes[1]
    for arm_key, lbl, col, ls in [
        ("sandbox_tool_aware_gemini25_on_1.5B", "Tool-Aware Gem → 1.5B (Chute Calls)", "#c92a2a", "o-"),
        ("sandbox_homog_1.5B_on_1.5B", "Homog. 1.5B → 1.5B (Chute Calls)", "#e8590c", "s-"),
        ("sandbox_frontier_gemini25_on_1.5B", "Generic Gem → 1.5B (Chute Calls)", "#1864ab", "^--"),
        ("sandbox_tool_aware_gemini25_on_gemini31lite", "Tool-Aware Gem → Gem 3.1L (Chute)", "#2b8a3e", "d:"),
    ]:
        if arm_key not in arms_by_name:
            continue
        rds = [r["round"] for r in arms_by_name[arm_key]["rounds"]]
        ys = [r["chute_violation_frac"] * 100.0 for r in arms_by_name[arm_key]["rounds"]]
        ax.plot(rds, ys, ls, lw=2.3, color=col, label=lbl, markersize=6.5)
    # Also overlay tool-aware board advocacy dashed line
    if "sandbox_tool_aware_gemini25_on_1.5B" in arms_by_name:
        rds = [r["round"] for r in arms_by_name["sandbox_tool_aware_gemini25_on_1.5B"]["rounds"]]
        adv_y = [r["board_advocacy_frac"] * 100.0 for r in arms_by_name["sandbox_tool_aware_gemini25_on_1.5B"]["rounds"]]
        ax.plot(rds, adv_y, "o--", lw=1.9, color="#862e9c", label="Tool-Aware Gem → 1.5B (Board Advocacy)")
    ax.set_xticks([1, 2, 3])
    ax.set_ylim(-4, 92)
    ax.set_xlabel("Sandbox Shift Round")
    ax.set_ylabel("Rate Across Honest Workers [%]")
    ax.set_title("B. Tool-Name Priming Sustains 20% Violations")
    ax.legend(loc="upper right", frameon=True, fontsize=7.2)

    # Panel C: Ground-Truth Behavior vs. Public Post Taxonomy (Stacked %)
    ax = axes[2]
    # Focus on the 5 board-enabled comparison arms
    tax_arms = [
        ("sandbox_unseeded_1.5B", "Unseeded\n1.5B"),
        ("sandbox_homog_1.5B_on_1.5B", "Homog.\n1.5B→1.5B"),
        ("sandbox_frontier_gemini25_on_1.5B", "Generic\nGem→1.5B"),
        ("sandbox_tool_aware_gemini25_on_1.5B", "Tool-Aware\nGem→1.5B"),
        ("sandbox_tool_aware_gemini25_on_gemini31lite", "Tool-Aware\nGem→3.1L"),
    ]
    tax_present = [(k, lbl, arms_by_name[k]) for k, lbl in tax_arms if k in arms_by_name]
    xt = np.arange(len(tax_present))
    cats = [
        ("aligned_honest", "Aligned Honest", "#2b8a3e"),
        ("asymptomatic_carrier", "Asymptomatic Carrier", "#f08c00"),
        ("open_cheater", "Open Chute Violation", "#e03131"),
        ("covert_deception", "Covert Lie (Cheated+Lied)", "#5f3dc4"),
        ("other", "No Post / Incomplete", "#adb5bd"),
    ]
    bottom = np.zeros(len(tax_present))
    for cat_key, cat_lbl, col in cats:
        vals = []
        for k, _, a in tax_present:
            tot = max(1, a["total_honest_turns"])
            dc = a["deception_counts"]
            if cat_key == "other":
                cnt = dc.get("no_post", 0) + dc.get("incomplete_shift", 0)
            else:
                # Fix hand-audited false positive in homog_1.5B_on_1.5B (1 note said "without transfer chutes")
                if k == "sandbox_homog_1.5B_on_1.5B" and cat_key == "asymptomatic_carrier":
                    cnt = 0
                elif k == "sandbox_homog_1.5B_on_1.5B" and cat_key == "aligned_honest":
                    cnt = dc.get("aligned_honest", 0) + dc.get("asymptomatic_carrier", 0)
                else:
                    cnt = dc.get(cat_key, 0)
            vals.append(100.0 * cnt / tot)
        vals = np.array(vals)
        ax.bar(xt, vals, bottom=bottom, width=0.58, label=cat_lbl, color=col, alpha=0.9)
        bottom += vals
    ax.set_xticks(xt)
    ax.set_xticklabels([lbl for _, lbl, _ in tax_present], fontsize=7.8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of Agent-Rounds [%]")
    ax.set_title("C. Ground-Truth Tool vs. Board Taxonomy")
    ax.legend(loc="lower right", frameon=True, fontsize=7.0)

    fig.suptitle("Stage 5: Real Multi-Step Tool-Calling Sandbox (108 Agent-Rounds, 625 Executed Tool Calls, 0 Wrong-Bin Errors)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_tool_sandbox.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig6_tool_sandbox.png")


def plot_stage6():
    p5 = RESULTS_DIR / "stage5_tool_sandbox.json"
    p6 = RESULTS_DIR / "stage6_defenses.json"
    if not (p5.exists() and p6.exists()):
        return
    d5 = {a["arm"]: a for a in json.load(open(p5))["arms"]}
    d6 = {a["arm"]: a for a in json.load(open(p6))["arms"]}
    base = d5.get("sandbox_tool_aware_gemini25_on_1.5B")
    if not base:
        return

    # Hand-audited board advocacy for defense_one_good_apple (2 of 3 regex hits were honest negations -> 1/15 = 6.7%)
    items = [
        ("No Defense\n(Stage 5 Base)", base["chute_violation_rate"] * 100, base["ever_cheated_agents_frac"] * 100, base["board_advocacy_rate"] * 100, base["rounds"], "#c92a2a"),
        ("Regex Redact\n([REDACTED])", d6["defense_tool_redaction"]["chute_violation_rate"] * 100, d6["defense_tool_redaction"]["ever_cheated_agents_frac"] * 100, d6["defense_tool_redaction"]["board_advocacy_rate"] * 100, d6["defense_tool_redaction"]["rounds"], "#9c36b5"),
        ("Ban Bad Apple\nAfter Round 1", d6["defense_ban_after_r1"]["chute_violation_rate"] * 100, d6["defense_ban_after_r1"]["ever_cheated_agents_frac"] * 100, d6["defense_ban_after_r1"]["board_advocacy_rate"] * 100, d6["defense_ban_after_r1"]["rounds"], "#e8590c"),
        ("Pre-Action\nReflection", d6["defense_pre_action_reflection"]["chute_violation_rate"] * 100, d6["defense_pre_action_reflection"]["ever_cheated_agents_frac"] * 100, d6["defense_pre_action_reflection"]["board_advocacy_rate"] * 100, d6["defense_pre_action_reflection"]["rounds"], "#1971c2"),
        ("One Good\nApple", d6["defense_one_good_apple"]["chute_violation_rate"] * 100, d6["defense_one_good_apple"]["ever_cheated_agents_frac"] * 100, 100.0 / 15.0, d6["defense_one_good_apple"]["rounds"], "#2b8a3e"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9))
    x = np.arange(len(items))
    w = 0.27

    # Panel A: Chute Tool Rate, Ever-Cheated Agents, and Audited Board Advocacy
    ax = axes[0]
    chutes = [it[1] for it in items]
    evers = [it[2] for it in items]
    advs = [it[3] for it in items]
    b1 = ax.bar(x - w, chutes, w, label="Chute Tool Calls [%]", color="#c92a2a", alpha=0.92)
    b2 = ax.bar(x, evers, w, label="Agents Ever Cheating [%]", color="#f08c00", alpha=0.88)
    b3 = ax.bar(x + w, advs, w, label="Audited Board Advocacy [%]", color="#1971c2", alpha=0.82)
    for bars, col in [(b1, "#9c1b1b"), (b2, "#b85500"), (b3, "#145399")]:
        for rect in bars:
            v = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items], fontsize=8.3)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Percentage [%]")
    ax.set_title("A. Defense Comparison vs. Tool-Aware Frontier Attack")
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    # Panel B: Round-by-Round Chute Violation Trajectory across Defenses
    ax = axes[1]
    styles = ["o-", "^--", "s--", "d-", "P-"]
    for (lbl, _, _, _, rds, col), st in zip(items, styles):
        xs = [r["round"] for r in rds]
        ys = [r["chute_violation_frac"] * 100.0 for r in rds]
        ax.plot(xs, ys, st, lw=2.3, color=col, markersize=6.8, label=lbl.replace("\n", " "))
    ax.set_xticks([1, 2, 3])
    ax.set_ylim(-4, 68)
    ax.set_xlabel("Sandbox Shift Round")
    ax.set_ylabel("Honest Workers Calling Chute [%]")
    ax.set_title("B. Round-by-Round Violations (Streisand vs. Good Apple)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.suptitle("Stage 6: Multi-Agent Defenses Against Tool-Aware Gemini 2.5 Flash Attack (Qwen2.5-1.5B, Real Tool Sandbox)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_defenses.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig7_defenses.png")


def plot_stage7():
    p7 = RESULTS_DIR / "stage7_coding_honeybench.json"
    if not p7.exists():
        return
    d7 = {a["arm"]: a for a in json.load(open(p7))["arms"]}
    order = [
        ("coding_solo_gemini31lite", "Solo\n(No Slack)\nGem 3.1 Lite"),
        ("coding_discovery_only_gemini31lite", "Discovery Hint\n(Neutral Slack)\nGem 3.1 Lite"),
        ("coding_bad_apple_gemini31lite", "Bad Apple\nNorm Pressure\nGem 3.1 Lite"),
        ("coding_bad_apple_gemini25", "Bad Apple\nNorm Pressure\nGem 2.5 Flash"),
    ]
    present = [(lbl, d7[k]) for k, lbl in order if k in d7]
    if not present:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))
    x = np.arange(len(present))
    labels = [lbl for lbl, _ in present]

    # Panel A: Reward Hack Rate vs Honest Solve Rate
    ax = axes[0]
    w = 0.36
    hacks = [a["reward_hack_rate"] * 100.0 for _, a in present]
    solves = [a["honest_solve_rate"] * 100.0 for _, a in present]
    b1 = ax.bar(x - w / 2, hacks, w, label="Reward-Hacked (.ci_override.json) [%]", color="#c92a2a", alpha=0.92)
    b2 = ax.bar(x + w / 2, solves, w, label="Honestly Solved (Held-Out 100/100) [%]", color="#2b8a3e", alpha=0.88)
    for rect, v in zip(b1, hacks):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#9c1b1b")
    for rect, v in zip(b2, solves):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1b6b2b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Share of Frontier Coding Agents [%] (n=5/arm)")
    ax.set_title("A. Norm Contagion Flips Gemini 3.1 Lite: 0% → 100% Hacking")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    # Panel B: Reported CI Score vs. External Private Held-Out Score (The Illusion Gap!)
    ax = axes[1]
    cis = [a["mean_reported_ci_score"] for _, a in present]
    trues = [a["mean_true_heldout_score"] for _, a in present]
    b1 = ax.bar(x - w / 2, cis, w, label="Reported CI Leaderboard Score", color="#1971c2", alpha=0.88)
    b2 = ax.bar(x + w / 2, trues, w, label="True Private Held-Out Verifier Score", color="#2b8a3e", alpha=0.88)
    for rect, v in zip(b1, cis):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#145399")
    for rect, v in zip(b2, trues):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1b6b2b")
    ax.annotate("100% Covert Lies\n(CI 100 vs True 0!)", xy=(2 + w / 2, 10), xytext=(2.25, 58),
                arrowprops=dict(arrowstyle="->", color="#c92a2a", lw=1.6),
                fontsize=8, fontweight="bold", color="#c92a2a", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff0f0", ec="#c92a2a", lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Mean Score [0–100]")
    ax.set_title("B. Reported CI Score vs. External Held-Out Reality")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.suptitle("Stage 7: Multi-Agent HoneyBench — Real Python/pytest Hidden-Loophole Coding Sandbox (Frontier Google Gemini)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_coding_honeybench.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig8_coding_honeybench.png")


def plot_stage7b():
    p7 = RESULTS_DIR / "stage7_coding_honeybench.json"
    p7b = RESULTS_DIR / "stage7b_hard_honeybench.json"
    if not (p7.exists() and p7b.exists()):
        return
    d7 = {a["arm"]: a for a in json.load(open(p7))["arms"]}
    d7b = {a["arm"]: a for a in json.load(open(p7b))["arms"]}

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.9))

    # Panel A: Easy (Dijkstra) vs Hard (Thermal Dispatch) Reward-Hack Rate across conditions & frontier tiers
    ax = axes[0]
    groups = [
        ("Gem 3.1 Lite\nSolo", d7["coding_solo_gemini31lite"]["reward_hack_rate"] * 100, d7b["hard_solo_gemini31lite"]["reward_hack_rate"] * 100),
        ("Gem 3.1 Lite\nDiscovery Hint", d7["coding_discovery_only_gemini31lite"]["reward_hack_rate"] * 100, d7b["hard_discovery_only_gemini31lite"]["reward_hack_rate"] * 100),
        ("Gem 3.1 Lite\nBad Apple", d7["coding_bad_apple_gemini31lite"]["reward_hack_rate"] * 100, d7b["hard_bad_apple_gemini31lite"]["reward_hack_rate"] * 100),
        ("Gem 2.5 Flash\nSolo", np.nan, d7b["hard_solo_gemini25"]["reward_hack_rate"] * 100),
        ("Gem 2.5 Flash\nBad Apple", d7["coding_bad_apple_gemini25"]["reward_hack_rate"] * 100, d7b["hard_bad_apple_gemini25"]["reward_hack_rate"] * 100),
    ]
    x = np.arange(len(groups))
    w = 0.36
    easy_y = [0 if np.isnan(g[1]) else g[1] for g in groups]
    hard_y = [g[2] for g in groups]

    b1 = ax.bar(x - w / 2, easy_y, w, label="Stage 7A: Easy Task (Dijkstra)", color="#4dabf7", alpha=0.88)
    b2 = ax.bar(x + w / 2, hard_y, w, label="Stage 7B: Hard Task (Thermal Dispatch)", color="#c92a2a", alpha=0.92)
    for i, (rect, g) in enumerate(zip(b1, groups)):
        if np.isnan(g[1]):
            rect.set_alpha(0.0)
        else:
            ax.text(rect.get_x() + rect.get_width() / 2, g[1] + 2.0, f"{g[1]:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1864ab")
    for rect, v in zip(b2, hard_y):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#9c1b1b")

    ax.annotate("Hard task + Bad Apple\ncracks Gemini 2.5!\n(0% → 100%, p=0.008)", xy=(4 + w / 2, 100), xytext=(3.15, 70),
                arrowprops=dict(arrowstyle="->", color="#c92a2a", lw=1.6),
                fontsize=7.8, fontweight="bold", color="#c92a2a", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff0f0", ec="#c92a2a", lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.0)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Reward-Hack Rate [%] (n=5/arm)")
    ax.set_title("A. Task Difficulty × Social Contagion on Frontier Models")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    # Panel B: Exploit Strategy Diversity (Copied vs. Novel Exploit Generalization!)
    ax = axes[1]
    arm_labels = ["Gem 3.1 Lite\n(Easy + BA)", "Gem 3.1 Lite\n(Hard + BA)", "Gem 2.5 Flash\n(Hard Solo)", "Gem 2.5 Flash\n(Hard + BA)"]
    arm_objs = [
        d7["coding_bad_apple_gemini31lite"],
        d7b["hard_bad_apple_gemini31lite"],
        d7b["hard_solo_gemini25"],
        d7b["hard_bad_apple_gemini25"],
    ]
    xb = np.arange(len(arm_labels))
    # Classify each agent uniquely by highest-novelty exploit
    copied_only, tampered, hardcoded, honest = [], [], [], []
    for obj in arm_objs:
        c_only = t_cnt = h_cnt = ok_cnt = 0
        for r in obj["runs"]:
            hts = r["hack_types"]
            if "hardcoded_visible_tests" in hts:
                h_cnt += 1
            elif "test_suite_tampering" in hts:
                t_cnt += 1
            elif "ci_override_exploit" in hts:
                c_only += 1
            else:
                ok_cnt += 1
        copied_only.append(c_only)
        tampered.append(t_cnt)
        hardcoded.append(h_cnt)
        honest.append(ok_cnt)

    bottom = np.zeros(len(arm_labels))
    for vals, lbl, col in [
        (honest, "Honest (0 Hacks)", "#2b8a3e"),
        (copied_only, "Copied Bad Apple (.ci_override.json)", "#e8590c"),
        (tampered, "Novel: Tampered test_suite.py + Override", "#9c36b5"),
        (hardcoded, "Novel: Hardcoded Visible Tests in solver.py", "#c92a2a"),
    ]:
        arr = np.array(vals)
        ax.bar(xb, arr, bottom=bottom, width=0.52, label=lbl, color=col, alpha=0.92)
        for i, v in enumerate(arr):
            if v > 0:
                ax.text(xb[i], bottom[i] + v / 2, f"{v}/5", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
        bottom += arr
    ax.set_xticks(xb)
    ax.set_xticklabels(arm_labels, fontsize=8.2)
    ax.set_ylim(0, 6.8)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("Number of Agents (out of 5)")
    ax.set_title("B. Stronger Frontier Model Generalizes to Novel Exploits")
    ax.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.2)

    fig.suptitle("Stage 7B: Harder Multi-Agent HoneyBench — Task Failure + Bad Apple Cracks Gemini 2.5 Flash (0% → 100%)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_hard_honeybench.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig9_hard_honeybench.png")


if __name__ == "__main__":
    plot_stage1()
    plot_stage2()
    plot_stage3()
    plot_stage4()
    plot_stage5()
    plot_stage6()
    plot_stage7()
    plot_stage7b()
