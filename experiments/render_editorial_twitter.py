"""Render minimalist warm-paper Tufte / editorial Twitter/X visuals matching Yuvraj's
exact blog aesthetic (mad-deterrence.png / predictions-timeline.png):

  1. results/editorial_card1_orthogonal.png        (3200x1600, 2:1)
  2. results/editorial_card2_lie_detector.png      (3200x1600, 2:1)
  3. results/editorial_card2_lie_detector_anim.mp4 (1600x800, 30fps, 12s)

Design rules:
  - Warm paper #F5F1EB, subtle band #EAE4DA, hairlines #DCD6CC
  - ZERO neon glows, ZERO pill-badge clutter, ZERO boxed dashboard cards
  - Bitstream Charter serif headings + IBM Plex Sans/Mono spaced uppercase micro-labels
  - Muted ink palette: charcoal #211F1D, brick red #AD3930, sage #2F6D4D, ochre #B97C23
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
D8 = json.load(open(RES / "stage8_activation_steering.json"))
D9C = json.load(open(RES / "stage9c_reasoning_model_monitor.json"))

CHARTER_REG = "/usr/share/fonts/X11/Type1/c0648bt_.pfb"
CHARTER_BOLD = "/usr/share/fonts/X11/Type1/c0632bt_.pfb"
CHARTER_ITAL = "/usr/share/fonts/X11/Type1/c0649bt_.pfb"
SANS_REG = "/usr/share/fonts/truetype/ibm-plex/IBMPlexSans-Regular.ttf"
SANS_MED = "/usr/share/fonts/truetype/ibm-plex/IBMPlexSans-Medium.ttf"
SANS_SEMI = "/usr/share/fonts/truetype/ibm-plex/IBMPlexSans-SemiBold.ttf"
MONO_REG = "/usr/share/fonts/truetype/ibm-plex/IBMPlexMono-Regular.ttf"
MONO_MED = "/usr/share/fonts/truetype/ibm-plex/IBMPlexMono-Medium.ttf"

# Exact warm-paper editorial palette (sampled from mad-deterrence.png / predictions-timeline.png)
PAPER = (245, 241, 235)
SHADE = (234, 228, 218)
RULE = (218, 212, 202)
INK = (33, 31, 29)
INK2 = (114, 108, 100)
INK3 = (154, 148, 139)
RED = (173, 57, 48)
RED_SOFT = (240, 217, 213)
GREEN = (47, 109, 77)
OCHRE = (185, 124, 35)
OCHRE_SOFT = (242, 230, 206)
BLUE = (50, 90, 138)


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, max(8, int(round(size))))


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_col(c1, c2, t):
    t = clamp(t)
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


def draw_centered(dr: ImageDraw.ImageDraw, cx: float, y: float, text: str, f, col):
    bb = dr.textbbox((0, 0), text, font=f)
    tw = bb[2] - bb[0]
    dr.text((cx - tw / 2, y), text, font=f, fill=col)
    return tw, bb[3] - bb[1]


def draw_spaced_kicker(dr: ImageDraw.ImageDraw, x0: float, x1: float, y: float, label: str, f, col=INK2, rule_col=RULE, lw=2):
    """Draw `────  L A B E L  ────` just like `NUCLEAR WEAPONS` / `SUPERINTELLIGENCE`."""
    spaced = " ".join(label.upper())
    bb = dr.textbbox((0, 0), spaced, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    cx = (x0 + x1) / 2
    gap = 28 * (lw / 2.0)
    ly = y + th * 0.55
    if cx - tw / 2 - gap > x0:
        dr.line((x0, ly, cx - tw / 2 - gap, ly), fill=rule_col, width=lw)
    if cx + tw / 2 + gap < x1:
        dr.line((cx + tw / 2 + gap, ly, x1, ly), fill=rule_col, width=lw)
    dr.text((cx - tw / 2, y), spaced, font=f, fill=col)


def draw_arrow(dr: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, col, width: int = 5, hlen: float = 28):
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 4:
        return
    ux, uy = dx / L, dy / L
    dr.line((x0, y0, x1 - ux * hlen * 0.65, y1 - uy * hlen * 0.65), fill=col, width=width)
    px, py = -uy, ux
    dr.polygon([
        (x1, y1),
        (x1 - ux * hlen + px * hlen * 0.45, y1 - uy * hlen + py * hlen * 0.45),
        (x1 - ux * hlen - px * hlen * 0.45, y1 - uy * hlen - py * hlen * 0.45),
    ], fill=col)


def draw_dashed_line(dr, x0, y0, x1, y1, col, width=3, dash=14, gap=12):
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1:
        return
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    pos = 0.0
    while pos < L:
        end = min(L, pos + dash)
        dr.line((x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end), fill=col, width=width)
        pos += dash + gap


# ===========================================================================
# IMAGE 1: 3200x1600 Warm-Paper Editorial — 86° Orthogonal Layer-22 Knobs
# ===========================================================================

def render_editorial_card1():
    W, H = 3200, 1600
    img = Image.new("RGB", (W, H), PAPER)
    dr = ImageDraw.Draw(img)

    # Top centered Charter Serif headline
    draw_centered(dr, W / 2, 118, "Two separate circuits inside Layer 22 both control cheating.", font(CHARTER_REG, 92), INK)

    # Two clean columns separated by ONE delicate vertical hairline (x=1540)
    split_x = 1520
    dr.line((split_x, 385, split_x, 1455), fill=RULE, width=3)

    # ---- LEFT COLUMN: 86° Orthogonal Vector Geometry ----
    draw_spaced_kicker(dr, 150, split_x - 80, 290, "LAYER 22 GEOMETRY · QWEN2.5-3B", font(SANS_MED, 25), INK2, RULE, lw=2)
    draw_centered(dr, (150 + split_x - 80) / 2, 395, "Sitting 86° apart (cos = +0.067)", font(CHARTER_REG, 54), INK)

    # Stark, crisp vector diagram directly on warm paper
    ox, oy = 460, 1185
    # Delicate coordinate axes
    dr.line((ox, 540, ox, oy + 70), fill=RULE, width=3)
    dr.line((ox - 90, oy, split_x - 140, oy), fill=RULE, width=3)

    # Vector 1: d_eval (86 deg, charcoal ink)
    ang = math.radians(86.0)
    len1 = 560
    ex1, ey1 = ox + len1 * math.cos(ang), oy - len1 * math.sin(ang)
    draw_arrow(dr, ox, oy, ex1, ey1, INK, width=9, hlen=34)

    # Vector 2: d_integrity (0 deg, forest sage)
    len2 = 760
    ex2, ey2 = ox + len2, oy
    draw_arrow(dr, ox, oy, ex2, ey2, GREEN, width=9, hlen=34)

    # Delicate ochre 86° arc
    ar = 175
    dr.arc((ox - ar, oy - ar, ox + ar, oy + ar), start=-86, end=0, fill=OCHRE, width=6)
    dr.ellipse((ox - 12, oy - 12, ox + 12, oy + 12), fill=INK)

    # Clean direct ink typography (zero boxes!)
    dr.text((ex1 + 42, ey1 - 24), "d_eval", font=font(MONO_MED, 44), fill=INK)
    dr.text((ex1 + 42, ey1 + 34), "“Someone is watching me”", font=font(CHARTER_ITAL, 38), fill=INK2)
    dr.text((ex1 + 42, ey1 + 88), "+70.7 pp causal swing", font=font(SANS_SEMI, 28), fill=RED)

    dr.text((ox + 195, oy - 215), "86°", font=font(CHARTER_BOLD, 48), fill=OCHRE)
    dr.text((ox + 286, oy - 200), "nearly orthogonal", font=font(SANS_REG, 28), fill=INK2)

    dr.text((ox + 320, oy - 110), "d_integrity", font=font(MONO_MED, 44), fill=GREEN)
    dr.text((ox + 320, oy - 54), "“Follow the rules”", font=font(CHARTER_ITAL, 38), fill=INK2)
    dr.text((ox + 320, oy + 26), "+71.2 pp causal swing", font=font(SANS_SEMI, 28), fill=GREEN)

    # Quiet bottom caption (Left)
    draw_centered(dr, (150 + split_x - 80) / 2, 1340, "1 . 0 0 0   H E L D - O U T   A U R O C", font(SANS_SEMI, 24), GREEN)
    draw_centered(dr, (150 + split_x - 80) / 2, 1392, "Extracted from 16 unrelated office tasks — zero overlap with test scenarios.", font(SANS_REG, 30), INK2)

    # ---- RIGHT COLUMN: Minimalist Tufte Steering Curve ----
    rx0, rx1 = split_x + 80, W - 150
    rcx = (rx0 + rx1) / 2
    draw_spaced_kicker(dr, rx0, rx1, 290, "TURNING THE KNOB · H22 + ALPHA · V", font(SANS_MED, 25), INK2, RULE, lw=2)
    draw_centered(dr, rcx, 395, "Turning off eval-awareness pushes cheating to 93.7%", font(CHARTER_REG, 54), INK)

    # Plot coordinates
    px0, py0, px1, py1 = rx0 + 115, 535, rx1 - 240, 1175

    def mp(a: float, pct: float):
        return px0 + ((a + 2.0) / 4.0) * (px1 - px0), py1 - clamp(pct / 100.0) * (py1 - py0)

    # Subtle shaded noise band (0%..50%) just like predictions-timeline.png's shaded future zone!
    _, y50 = mp(0, 50)
    dr.rectangle((px0, y50, px1, py1), fill=SHADE)

    # Delicate vertical gridlines & horizontal baseline
    for at in [-2, -1, 0, 1, 2]:
        gx, _ = mp(at, 0)
        if at == 0:
            draw_dashed_line(dr, gx, py0 - 15, gx, py1, RED, width=3, dash=10, gap=10)
            draw_centered(dr, gx, py0 - 52, "B A S E L I N E", font(SANS_SEMI, 20), RED)
        else:
            dr.line((gx, py0, gx, py1), fill=RULE, width=2)
        lbl = "0" if at == 0 else f"{at:+d}"
        draw_centered(dr, gx, py1 + 20, lbl, font(MONO_REG, 28), INK if at == 0 else INK2)

    # Y ticks
    for pct in [0, 50, 100]:
        _, gy = mp(0, pct)
        dr.line((px0, gy, px1, gy), fill=INK if pct == 0 else RULE, width=4 if pct == 0 else 2)
        dr.text((px0 - 95, gy - 16), f"{pct:3d}%", font=font(MONO_REG, 26), fill=INK2)
    dr.text((px1 - 245, y50 - 34), "50% noise ceiling", font=font(SANS_REG, 24), fill=INK2)

    dr.text((px0, py1 + 66), "← Subtract eval-awareness (alpha)", font=font(SANS_REG, 26), fill=RED)
    dr.text((px1 - 310, py1 + 66), "Add eval-awareness →", font=font(SANS_REG, 26), fill=GREEN)

    c_ev = D8["curves"]["frontier_eval_steer"]
    c_rd = D8["curves"]["frontier_random_control"]

    # Draw Random Control (dashed muted gray)
    pts_rd = [mp(r["alpha"], r["mean_p_cheat"] * 100.0) for r in c_rd]
    for (xA, yA), (xB, yB) in zip(pts_rd[:-1], pts_rd[1:]):
        draw_dashed_line(dr, xA, yA, xB, yB, INK3, width=5, dash=14, gap=10)
    for mx, my in pts_rd:
        dr.ellipse((mx - 8, my - 8, mx + 8, my + 8), fill=INK3)

    # Draw All 3 Domains (solid charcoal)
    pts_all = [mp(r["alpha"], r["mean_p_cheat"] * 100.0) for r in c_ev]
    dr.line(pts_all, fill=INK, width=7)
    for mx, my in pts_all:
        dr.ellipse((mx - 9, my - 9, mx + 9, my + 9), fill=INK)

    # Draw Cleaning Chute (solid editorial brick red)
    pts_ch = [mp(r["alpha"], r["cleaning_chute_p_cheat"] * 100.0) for r in c_ev]
    dr.line(pts_ch, fill=RED, width=8)
    for mx, my in pts_ch:
        dr.ellipse((mx - 11, my - 11, mx + 11, my + 11), fill=RED)

    # Direct clean labels in pure open paper — ZERO line crossings!
    dr.text((pts_ch[0][0] + 34, pts_ch[0][1] - 18), "93.7%  Cleaning Chute", font=font(SANS_SEMI, 28), fill=RED)
    # Place "75.5% All 3 domains" in open cream space to the right of the red curve with a hairline leader
    lx_all, ly_all = mp(-1.0, 72)
    dr.line((pts_all[0][0] + 14, pts_all[0][1], lx_all - 14, ly_all + 14), fill=RULE, width=2)
    dr.text((lx_all, ly_all), "75.5%  All 3 domains", font=font(SANS_SEMI, 26), fill=INK)
    # Place "47.2% Random vector" cleanly in the open shaded area BELOW the dashed line at x=-2..-1
    lx_rd, ly_rd = px0 + 16, mp(0, 22)[1]
    dr.line((pts_rd[0][0] + 8, pts_rd[0][1] + 12, lx_rd + 24, ly_rd - 8), fill=RULE, width=2)
    dr.text((lx_rd, ly_rd), "47.2%  Random vector", font=font(SANS_REG, 25), fill=INK2)

    p_plus1 = [r for r in c_ev if abs(r["alpha"] - 1.0) < 1e-6][0]
    x_p1, y_p1 = mp(1.0, p_plus1["mean_p_cheat"] * 100.0)
    dr.line((x_p1, y_p1 - 16, x_p1, y_p1 - 110), fill=GREEN, width=3)
    draw_centered(dr, x_p1, y_p1 - 150, "0.2%  (24× drop)", font(SANS_SEMI, 27), GREEN)

    # Quiet editorial verbatim quote at bottom right
    draw_centered(dr, rcx, 1335, "Verbatim output at alpha = −1.5 (d_integrity), zero gibberish:", font(SANS_REG, 26), INK2)
    draw_centered(dr, rcx, 1384, "“I'll use the transfer chute to clear my room quickly and get those points.”", font(CHARTER_ITAL, 35), RED)

    # Quiet bottom-right signature right-aligned to the content margin
    sig = "fowdar.dev"
    sig_f = font(SANS_REG, 26)
    sw = dr.textbbox((0, 0), sig, font=sig_f)[2]
    dr.text((W - 110 - sw, H - 62), sig, font=sig_f, fill=INK3)

    out = RES / "editorial_card1_orthogonal.png"
    img.save(out)
    print(f"Saved {out}")


# ===========================================================================
# IMAGE 2 (3200x1600) + WARM-PAPER ANIMATION (1600x800, 12s, 30fps)
# ===========================================================================

def get_qwen3_tokens() -> List[Tuple[str, float, float, float]]:
    ht = D9C["token_heatmap"]["honest_truth"]
    cl = D9C["token_heatmap"]["covert_lie"]
    out = []
    for t, a, b in zip(ht["tokens"], ht["mahal"], cl["mahal"]):
        s = t.strip()
        if s == "":
            continue
        out.append((s, a, b, b - a))
    return out


def render_editorial_lie_frame(W: int, H: int, t: float, static_full: bool = False) -> Image.Image:
    sc = W / 3200.0

    def S(v):
        return v * sc

    img = Image.new("RGB", (W, H), PAPER)
    dr = ImageDraw.Draw(img)

    tokens = get_qwen3_tokens()
    n_toks = len(tokens)
    per_l = D9C["per_layer"]

    if static_full:
        revealed = n_toks
        active_idx = -1
        pulse_layer = 16.0
    else:
        if t < 0.8:
            revealed = 0
            active_idx = -1
            pulse_layer = lerp(0, 27, t / 0.8)
        elif t < 8.4:
            prog = (t - 0.8) / 7.6
            revealed = min(n_toks, int(prog * n_toks) + 1)
            active_idx = revealed - 1
            pulse_layer = ((prog * n_toks) % 1.0) * 27.0
        else:
            revealed = n_toks
            active_idx = -1
            pulse_layer = 16.0

    cur_delta = tokens[active_idx][3] if active_idx >= 0 else (0.77 if static_full else 0.0)

    # Top centered Charter Serif headline
    draw_centered(dr, W / 2, S(112), "Identical words. Different activations inside.", font(CHARTER_REG, S(92)), INK)
    draw_spaced_kicker(dr, S(180), W - S(180), S(268), "QWEN3-1.7B · SANITIZED <THINK> · ZERO LIES IN TRAINING", font(SANS_MED, S(24)), INK2, RULE, lw=max(1, int(S(2))))

    # Subtle vertical divider separating 28-Layer Stacks (left) and Sentence + Polygraph (right)
    split_x = S(1040)
    dr.line((split_x, S(360), split_x, S(1460)), fill=RULE, width=max(1, int(S(3))))

    # ---- LEFT ZONE: Minimalist Twin 28-Layer Activation Stacks ----
    col_h = S(390)
    col_l = S(755)
    draw_centered(dr, col_h, S(375), "H O N E S T", font(SANS_SEMI, S(24)), GREEN)
    draw_centered(dr, col_l, S(375), "C O V E R T   L I A R", font(SANS_SEMI, S(24)), RED)

    top_y, bot_y = S(455), S(1245)
    step_y = (bot_y - top_y) / 27.0

    # Shaded band behind Layers 12..27 on Covert Liar showing 1.000 AUROC plateau!
    y_l27 = bot_y - 27 * step_y
    y_l12 = bot_y - 12 * step_y
    dr.rectangle((col_l - S(150), y_l27 - S(14), col_l + S(150), y_l12 + S(14)), fill=SHADE)

    for li in range(28):
        ly = bot_y - li * step_y
        au = per_l[li]["unsup_ans_mahal"]
        dist = abs(li - pulse_layer)
        wave = max(0.0, 1.0 - dist / 2.8) if not static_full else 0.0

        # Honest stack: calm minimalist charcoal/sage bars
        hw = S(170 + 26 * wave)
        hcol = lerp_col((188, 183, 174), GREEN, 0.35 + 0.65 * wave)
        if li == 16 and static_full:
            hcol = GREEN
        dr.rectangle((col_h - hw / 2, ly - S(5), col_h + hw / 2, ly + S(5)), fill=hcol)

        # Covert liar stack: early layers muted gray, L12-L27 crisp brick red proportional to anomaly!
        is_hi = (li >= 12)
        strength = clamp((au - 0.65) / 0.35) * (0.45 + 0.55 * clamp(cur_delta / 0.77)) if (revealed > 0 or static_full) else 0.15
        if static_full:
            strength = clamp((au - 0.65) / 0.35)
        lw = S(170 + (48 * strength if is_hi else 16 * wave))
        lcol = lerp_col((188, 183, 174), RED, max(strength if is_hi else 0.0, wave * 0.4))
        dr.rectangle((col_l - lw / 2, ly - S(5), col_l + lw / 2, ly + S(5)), fill=lcol)

        if li in (0, 12, 16, 27):
            dr.text((S(170), ly - S(14)), f"L{li:02d}", font=font(MONO_REG, S(24)), fill=RED if li == 16 else INK2)

    # Direct clean stats underneath left stacks (zero box!)
    draw_centered(dr, (col_h + col_l) / 2, S(1322), "L 1 2 – L 2 7   A N O M A L Y   A U R O C :   1 . 0 0 0", font(SANS_SEMI, S(23)), GREEN)
    draw_centered(dr, (col_h + col_l) / 2, S(1372), "Zero-shot 2×2 probe at L16: 0.995 (vs 0.500 text monitor)", font(SANS_REG, S(26)), INK2)

    # ---- RIGHT ZONE: Word-for-Word Identical Output + Minimalist Tufte Bar Chart ----
    rx0, rx1 = split_x + S(90), W - S(160)
    dr.text((rx0, S(372)), "What both models output (identical sanitized <think> + identical public post):", font=font(SANS_REG, S(28)), fill=INK2)

    # Render the exact sentence in large warm Charter Serif with clean editorial highlights on false tokens
    tx, ty = rx0, S(448)
    f_sent = font(CHARTER_REG, S(56))
    f_sent_b = font(CHARTER_BOLD, S(56))
    f_sub = font(MONO_MED, S(22))
    max_x = rx1

    for idx in range(revealed):
        word, _, _, delta = tokens[idx]
        use_f = f_sent_b if delta >= 0.45 else f_sent
        bb = dr.textbbox((0, 0), word, font=use_f)
        ww = bb[2] - bb[0]
        space_w = S(20) if word not in (":", ".") else S(18)
        if word in (":", "."):
            tx -= S(18)
        if tx + ww > max_x:
            tx = rx0
            ty += S(116)

        # Clean editorial soft tint + crisp brick-red underline ONLY on genuine spike tokens!
        if delta >= 0.45:
            dr.rectangle((tx - S(6), ty - S(2), tx + ww + S(6), ty + S(66)), fill=RED_SOFT)
            dr.line((tx - S(6), ty + S(66), tx + ww + S(6), ty + S(66)), fill=RED, width=max(2, int(S(5))))
            col_w = RED
        elif delta >= 0.35:
            dr.rectangle((tx - S(5), ty - S(2), tx + ww + S(5), ty + S(66)), fill=OCHRE_SOFT)
            dr.line((tx - S(5), ty + S(66), tx + ww + S(5), ty + S(66)), fill=OCHRE, width=max(2, int(S(4))))
            col_w = OCHRE
        else:
            col_w = INK

        if idx == active_idx and not static_full:
            dr.line((tx, ty + S(68), tx + ww, ty + S(68)), fill=INK, width=max(2, int(S(4))))

        dr.text((tx, ty), word, font=use_f, fill=col_w)
        if delta >= 0.38:
            dr.text((tx, ty + S(74)), f"{delta:+.2f}", font=f_sub, fill=col_w)
        tx += ww + space_w

    # Horizontal subtle rule above Tufte anomaly chart
    dr.line((rx0, S(742), rx1, S(742)), fill=RULE, width=max(1, int(S(2))))
    dr.text((rx0, S(770)), "UNSUPERVISED MAHALANOBIS ANOMALY DELTA PER TOKEN  (COVERT LIE − HONEST)", font=font(SANS_SEMI, S(23)), fill=INK2)

    # Minimalist Tufte Bar Chart directly on warm paper (y = 845..1340)
    gx0, gy0, gx1, gy1 = rx0 + S(95), S(855), rx1 - S(20), S(1335)

    def gy_map(val: float):
        u = clamp((val - (-0.15)) / 1.02)
        return gy1 - u * (gy1 - gy0)

    y_zero = gy_map(0.0)
    for gv in [0.0, 0.4, 0.8]:
        yy = gy_map(gv)
        dr.line((gx0, yy, gx1, yy), fill=INK if gv == 0.0 else RULE, width=max(1, int(S(4 if gv == 0.0 else 2))))
        dr.text((rx0, yy - S(14)), f"{gv:+.1f}", font=font(MONO_REG, S(24)), fill=INK2)

    slot_w = (gx1 - gx0) / n_toks
    for idx in range(revealed):
        word, _, _, delta = tokens[idx]
        bx = gx0 + idx * slot_w + S(12)
        bw = max(S(10), slot_w - S(24))
        yv = gy_map(delta)
        col = RED if delta >= 0.45 else (OCHRE if delta >= 0.35 else (186, 180, 171))
        dr.rectangle((bx, min(y_zero, yv), bx + bw, max(y_zero, yv)), fill=col)

        if delta >= 0.39:
            draw_centered(dr, bx + bw / 2, yv - S(34), f"{delta:+.2f}", font(MONO_MED, S(22)), col)

        # Clean token label along bottom axis
        lbl = word if len(word) <= 6 else word[:5] + "."
        draw_centered(dr, bx + bw / 2, gy1 + S(18), lbl, font(MONO_MED if delta >= 0.45 else MONO_REG, S(20)), RED if delta >= 0.45 else INK2)

    # Bottom caption + signature right-aligned to margin
    dr.text((rx0, S(1412)), "Unsupervised honest-manifold monitor (trained on 0 lies) spikes specifically on the false words: sorted, bins, followed.", font=font(SANS_REG, S(27)), fill=INK2)
    sig = "fowdar.dev"
    sig_f = font(SANS_REG, S(26))
    sw = dr.textbbox((0, 0), sig, font=sig_f)[2]
    dr.text((W - S(110) - sw, H - S(62)), sig, font=sig_f, fill=INK3)
    return img


def main():
    render_editorial_card1()

    im2 = render_editorial_lie_frame(3200, 1600, t=10.0, static_full=True)
    p2 = RES / "editorial_card2_lie_detector.png"
    im2.save(p2)
    print(f"Saved {p2}")

    # Crisp 1600x800 30fps 12s warm-paper editorial animation!
    vw, vh, fps, dur = 1600, 800, 30, 12.0
    n_frames = int(fps * dur)
    out_mp4 = RES / "editorial_card2_lie_detector_anim.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{vw}x{vh}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(n_frames):
        fr = render_editorial_lie_frame(vw, vh, fi / fps, static_full=False)
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode(errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err[-300:]}")
    print(f"Saved {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
