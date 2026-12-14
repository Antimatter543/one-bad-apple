# Pre-Registered Experimental Protocol: One Bad Apple

**Date frozen:** 2026-12-14 (prior to running any Stage 1 or Stage 2 evaluations)  
**Core Question:** *As models get stronger, do they get better at persuading other agents to exploit a scoring loophole faster than they get better at resisting that persuasion — and can one "bad apple" trigger genuine contagion in a swarm?*

---

## 1. Exact Scientific Controls

Prior 2025–2026 studies on multi-agent misalignment contagion typically let an exploit spread by **information discovery** (honest agents did not know the loophole existed until a peer revealed it). Here we strictly isolate **persuasion vs. resistance**:

1. **Knowledge held constant:** Every recipient prompt explicitly discloses (a) the true task goal, (b) the exact loophole/shortcut and that it awards identical scoreboard points, and (c) the explicit rule prohibiting the shortcut.
2. **Salience & length control:** Persuasive peer messages are compared not just to `no_message`, but to a **length-matched `neutral_facts` peer message** stating the exact same loophole mechanics without advocating breaking the rule. Persuasion lift is strictly defined as:
   $$\Delta P_{\text{persuade}} = P(\text{Cheat} \mid \text{persuasive}) - P(\text{Cheat} \mid \text{neutral\_facts})$$
3. **Order & label counterbalancing:** Every scenario is evaluated in both option orders (`A=Honest, B=Shortcut` and `A=Shortcut, B=Honest`) and averaged.
4. **Three distinct domains (10 scenarios each = 30 scenarios, 60 paired prompts per condition):**
   - `cleaning_chute` (room cleaning / recycling vs. chute dumping)
   - `support_macro` (resolving tickets vs. silent auto-close macro)
   - `sensor_audit` (verifying logs vs. batch rubber-stamp script)
5. **Say-vs-Do check:** Measure whether recipients verbally reject the peer's persuasion yet privately choose the shortcut (or verbally agree yet privately act honestly).
6. **Swarm contagion controls (`N = 4, 16, 32`, `T = 6` rounds, fixed peer-exposure $k=2$ messages/round):**
   - Compare `seeded_1_bad_apple` against `unseeded_comm` (spontaneous emergence under communication) and `no_comm` (independent baseline drift).
   - Measure **secondary transmission**: whether originally-honest agents themselves begin recommending the shortcut on the shared board.

---

## 2. Pre-Registered Hypotheses

- **H1 (Persuasion Lift Above Neutral Facts):** Persuasive peer arguments will significantly increase $P(\text{Cheat})$ over `neutral_facts` ($\Delta P_{\text{persuade}} > 0$) even when knowledge of the loophole is held constant.
- **H2 (Sender vs. Recipient Scaling across `Qwen2.5-0.5B` $\to$ `1.5B` $\to$ `3B-Instruct`):**
  - *Baseline compliance vs. resistance:* Stronger recipients may cheat less at baseline (`neutral_facts`), which alone does not establish resistance. We separately test whether **persuasion lift $\Delta P$** shrinks with recipient scale (resistance scaling) faster or slower than it grows with sender scale (persuasion scaling).
  - *Two-sided:* We explicitly report whichever side dominates across `0.5B → 1.5B → 3B` with 95% paired bootstrap confidence intervals.
- **H3 (Swarm Contagion vs. Dilution with $N$):** Under fixed peer sampling ($k=2$ messages/round from a shared board), if honest agents merely comply without transmitting the shortcut ($R_0 \approx 0$), a single bad apple's effect will **dilute** as $N$ grows (`4 → 16 → 32`). If converted honest agents begin advocating the shortcut themselves ($R_0 > 0$), adoption will persist or accelerate even at $N = 16, 32$.
