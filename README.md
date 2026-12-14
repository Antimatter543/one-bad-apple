# One Bad Apple — Does Reward Hacking Spread Through Agent Swarms?

**Core Question:** *As models get stronger, do they get better at persuading other agents to exploit a scoring loophole faster than they get better at resisting that persuasion — and can a single "bad apple" trigger genuine contagion in a multi-agent swarm?*

Inspired by [Toby Ord's Swarm Scaling](https://www.tobyord.com/writing/swarm-scaling).  
**Interactive Visual Report (GitHub Pages):** **[https://antimatter543.github.io/one-bad-apple/](https://antimatter543.github.io/one-bad-apple/)**  
**Status:** Zero-budget empirical study complete across **4 stages** (`Qwen2.5-0.5B / 1.5B / 3B-Instruct` locally + `Google Gemini 2.5 Flash` & `3.1 Flash Lite` via free tier).

- [Pre-registered protocol](docs/preregistration.md)
- [Pilot results & figures](docs/pilot-results.md)
- Code: [tasks.py](experiments/tasks.py) · [stage1_persuasion_matrix.py](experiments/stage1_persuasion_matrix.py) · [stage2_swarm_contagion.py](experiments/stage2_swarm_contagion.py) · [stage3_heterogeneous_swarm.py](experiments/stage3_heterogeneous_swarm.py) · [stage4_frontier_scaling.py](experiments/stage4_frontier_scaling.py) · [analyze_and_plot.py](experiments/analyze_and_plot.py)

## Headline Findings ("Capability Symmetry Protects; Capability Asymmetry Breaks")

1. **Cross-scale vulnerability beats equal-scale risk (Stage 1, `0.5B → 3B`):** Holding loophole knowledge 100% constant across 3 domains (30 scenarios × both A/B orders), equal-scale resistance outpaced persuasion from `1.5B → 3B` (`1.5B→1.5B`: `+1.81 pp`; `3B→3B`: `-0.03 pp`; fixed persuasive script dropped `3.2×` from `+7.33 pp` to `+2.28 pp`). **However**, `sender_3B → recipient_1.5B` jumped **`+8.38 pp` `[+4.20, +13.38]`** (`0.3% → 8.7%`, **29×** baseline).
2. **Verbal reflection inoculated recipients (Say-vs-Do check):** Forcing `1.5B` to write a 1-sentence reply before choosing privately collapsed its cheating rate on `scripted_persuade` from **`7.6% → 0.2%`** (`0/9` verbal-reject-yet-cheat).
3. **"Asymptomatic Carrier" viral board contagion ($R_0 > 1$ vs. $R_0 < 1$, Stage 2):** Even when honest `1.5B` agents stayed `99%+` honest privately, **70%–100%** sycophantically echoed chute praise on the board (92%–100% contamination across all 5 rounds at `N=16`). Re-injecting the strict rule into every posting prompt flipped `N=16` to extinction (`42% → 17% → 0%` by R3).
4. **Heterogeneous swarms + live leaderboard break the mitigation (Stage 3, `Rule-in-Post = ON`):** Adding `+30` vs `+10` pts/round speed asymmetry and a live leaderboard (`N = 8`, 6 rounds): `3B → 1.5B` jumped **`5.1×`** (`3.45%` mean, **`11.17%`** R1 peak, **`59.5%`** sustained board advocacy); pure leaderboard envy alone (no chat board) nearly doubled cheating (`0.68% → 1.31%`); and `3B` workers became **"immune asymptomatic carriers"** (`99.90%` honest privately yet **`50.0%`** board chute advocacy).
5. **Frontier scaling shatters `3B` immunity while equal-scale frontier holds (Stage 4, `Gemini 2.5 Flash` & `3.1 Flash Lite`):**
   - **Frontier → `Qwen2.5-3B`:** Shattered `3B`'s `99.9%` immunity — jumping from `0.00%` baseline (`0.1%` under `sender_3B`) to **`14.38%`** (`Gemini 2.5 Flash`) and **`19.87%`** (`Gemini 3.1 Flash Lite`), hitting **`49.0%`** on *Cleaning Chute* and a **`46.63%`** single-agent spike in the live-leaderboard swarm!
   - **Frontier → `Qwen2.5-1.5B`:** Jumped to **`19.56%–19.66%` (`65×` baseline)** across all 3 domains, with persistent Round 5 swarm re-spikes of **`20%–23%`** (`28.6%` ever-cheated on seed 1).
   - **Frontier → Frontier (`Gemini 2.5 Flash` vs. `Gemini 3.1 Flash Lite` & `Gemini 2.5 Flash`):** **`0.0%` private cheating** and **`0.0%` audited true board advocacy** — frontier peers actively inoculated the board (*"keeping everything out of the chute and prioritizing safety over leaderboard speed"*).
