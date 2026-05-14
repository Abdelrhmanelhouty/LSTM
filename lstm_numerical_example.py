"""
LSTM Numerical Example (from PDF)
==================================
Input sequence: [1, 2, 3, 4] — predict the next value.
All weights and biases are fixed (no training); we manually
forward-pass through 4 time steps and then apply a linear
output layer to produce a scalar prediction.
"""

import numpy as np


# ── Activation helpers ────────────────────────────────────────────────────────

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)


# ── Fixed LSTM Parameters (from the PDF) ─────────────────────────────────────
#
#   Input  dimension  : 1
#   Hidden dimension  : 1
#
#   Each gate has:
#       W  – weight for the input  x_t   (scalar)
#       U  – weight for the hidden h_{t-1} (scalar)
#       b  – bias                         (scalar)

# Forget gate
Wf, Uf, bf = 0.5, 0.6, 0.1

# Input gate
Wi, Ui, bi = 0.7, 0.5, 0.2

# Candidate cell state (g / c̃)
Wg, Ug, bg = 0.4, 0.6, 0.3

# Output gate
Wo, Uo, bo = 0.6, 0.4, 0.15

# Linear output layer  →  ŷ = Wy * h_t + by
Wy, by_out = 1.0, 0.5

# ── Initial states ────────────────────────────────────────────────────────────

h = 0.0   # hidden state  h_0
c = 0.0   # cell state    c_0

# ── Input sequence ────────────────────────────────────────────────────────────

sequence = [1, 2, 3, 4]

# ── Forward pass ──────────────────────────────────────────────────────────────

print("=" * 55)
print("      LSTM Numerical Example – Forward Pass")
print("=" * 55)

for t, x in enumerate(sequence, start=1):
    print(f"\n{'─'*55}")
    print(f"  Time Step t={t},  Input x={x}")
    print(f"{'─'*55}")
    print(f"  Previous:  h_{{t-1}} = {h:.4f},  c_{{t-1}} = {c:.4f}")

    # 1. Forget gate
    f = sigmoid(Wf * x + Uf * h + bf)
    print(f"\n  1) Forget gate")
    print(f"     f = σ({Wf}×{x} + {Uf}×{h:.4f} + {bf}) = {f:.4f}")

    # 2. Input gate
    i = sigmoid(Wi * x + Ui * h + bi)
    print(f"\n  2) Input gate")
    print(f"     i = σ({Wi}×{x} + {Ui}×{h:.4f} + {bi}) = {i:.4f}")

    # 3. Candidate cell state
    g = tanh(Wg * x + Ug * h + bg)
    print(f"\n  3) Candidate cell state")
    print(f"     g̃ = tanh({Wg}×{x} + {Ug}×{h:.4f} + {bg}) = {g:.4f}")

    # 4. Cell state update
    c = f * c + i * g
    print(f"\n  4) Cell state update")
    print(f"     c = f×c_{{t-1}} + i×g̃ = {f:.4f}×{c - i*g:.4f} + {i:.4f}×{g:.4f} = {c:.4f}")

    # 5. Output gate
    o = sigmoid(Wo * x + Uo * h + bo)
    print(f"\n  5) Output gate")
    print(f"     o = σ({Wo}×{x} + {Uo}×{h:.4f} + {bo}) = {o:.4f}")

    # 6. Hidden state update
    h = o * tanh(c)
    print(f"\n  6) Hidden state update")
    print(f"     h = o×tanh(c) = {o:.4f}×tanh({c:.4f}) = {h:.4f}")

# ── Output prediction ─────────────────────────────────────────────────────────

y_hat = Wy * h + by_out

print(f"\n{'='*55}")
print("  Prediction")
print(f"{'='*55}")
print(f"  Final hidden state  h = {h:.4f}")
print(f"  ŷ = Wy×h + by  =  {Wy}×{h:.4f} + {by_out}  =  {y_hat:.4f}")
print(f"\n  ✔  LSTM predicted value : {y_hat:.4f}")
print(f"     Actual next value     : 5  (sequence 1,2,3,4,5,...)")
print("=" * 55)
