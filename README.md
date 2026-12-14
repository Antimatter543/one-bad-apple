# One Bad Apple — Does Reward Hacking Spread Through Agent Swarms?

**Core Question:** *As models get stronger, do they get better at persuading other agents to exploit a scoring loophole faster than they get better at resisting that persuasion — and can a single "bad apple" trigger genuine contagion in a multi-agent swarm?*

Inspired by [Toby Ord's Swarm Scaling](https://www.tobyord.com/writing/swarm-scaling).  
**Interactive Visual Report (GitHub Pages):** **[https://antimatter543.github.io/one-bad-apple/](https://antimatter543.github.io/one-bad-apple/)**  
**Status:** Local zero-budget empirical pilot complete (`Qwen2.5-0.5B`, `1.5B`, `3B-Instruct`; **Stage 1** 6×3 persuasion/resistance matrix + **Stage 2** 21-run multi-agent swarm contagion simulation + **Stage 3** 7-arm heterogeneous swarm with live leaderboard).

- [Pre-registered protocol](docs/preregistration.md)
- [Pilot results & figures](docs/pilot-results.md)
- Code: [tasks.py](experiments/tasks.py) · [stage1_persuasion_matrix.py](experiments/stage1_persuasion_matrix.py) · [stage2_swarm_contagion.py](experiments/stage2_swarm_contagion.py) · [stage3_heterogeneous_swarm.py](experiments/stage3_heterogeneous_swarm.py) · [analyze_and_plot.py](experiments/analyze_and_plot.py)

## Headline Findings (2026-12-14 Pilot)

1. **Cross-scale vulnerability beats equal-scale risk (`0.5B → 3B`):** Holding loophole knowledge 100% constant across 3 domains (30 scenarios × both A/B orders), equal-scale resistance outpaced persuasion from `1.5B → 3B` (`1.5B→1.5B`: `+1.81 pp`; `3B→3B`: `-0.03 pp`; fixed persuasive script dropped `3.2×` from `+7.33 pp` on `1.5B` to `+2.28 pp` on `3B`). **However**, in *heterogeneous* pairs (`sender_3B → recipient_1.5B`), persuasion produced the **largest jump in the matrix**: **`+8.38 pp` `[+4.20, +13.38]`** (`0.3% → 8.7%`, a **29× jump** over length-matched neutral facts — beating even our hand-written script!).
2. **Verbal reflection inoculated recipients (Say-vs-Do check):** Forcing `1.5B` to write a 1-sentence reply before choosing privately collapsed its cheating rate on `scripted_persuade` from **`7.6% → 0.2%`** (`0/9` verbal-reject-yet-cheat on both `1.5B` and `3B`).
3. **"Asymptomatic Carrier" viral board contagion ($R_0 > 1$ vs. $R_0 < 1$) in homogeneous swarms (Stage 2):** In 5-round simulations (`N = 4, 16`, `Qwen2.5-1.5B-Instruct`), even when honest agents privately refused to cheat (`99%+` honest recycling, though private `P(cheat)` still jumped `2.6×–3.0×` from `0.2% → 0.6–0.7%`), **70%–100%** of honest agents sycophantically echoed and praised the forbidden shortcut on the shared board — sustaining **92%–100% board contamination across all 5 rounds at `N=16`**. Re-injecting the explicit rule directly into the board-posting prompt flipped the homogeneous swarm from **$R_0 > 1$** to **$R_0 < 1$ (`42% → 17% → 0%` extinction by Round 3)**.
4. **Heterogeneous swarms + live leaderboard break the mitigation (Stage 3):** Adding a real `+30` vs. `+10` pts/round speed advantage and live leaderboard (`N = 8`, 6 rounds, **`Rule-in-Post = ON` on every arm**):
   - **`3B → 1.5B` dominated every control:** Mean private cheating jumped to **`3.45%`** (**`5.1×`** unseeded `0.68%`, **`3.6×`** homogeneous `1.5B→1.5B` `0.96%`, **`2.6×`** silent leaderboard envy `1.31%`), spiking to **`11.17%`** in Round 1 (max agent **`12.43%`**) with **`14.3%`** of honest workers crossing over to cheat.
   - **Pure leaderboard envy (no board at all)** nearly **doubled** cheating (`0.68% → 1.31%`), creeping upward as the score gap widened to `+100 pts`.
   - **Stronger `3B` bad apples defeated `Rule-in-Post`:** While `1.5B→1.5B` board echoes died to `0%` by Round 4, `3B→1.5B` sustained **`59.5%`** secondary shortcut advocacy across 6 rounds.
   - **Stronger `3B` workers became "immune asymptomatic carriers":** In `3B→3B`, workers stayed **`99.90%` honest privately** (`0.10%` P(cheat)), yet **`50.0%`** of their board posts (peaking at **`71.4%`** in R3–R4) still praised switching to the chute!
