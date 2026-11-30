"""
ONE MADDPG update, worked out by hand with tiny numbers (for the Part 1 walk-through).

To keep the arithmetic readable we shrink everything:
    N = 2 agents, each observation o_i is 1 number, each action a_i is 1 number,
    batch = 1 transition, "networks" are single linear layers with hand-set weights.

    Actor   mu_i(o_i)          = sigmoid(w_i * o_i + b_i)               (LOCAL input: o_i)
    Critic  Q_1(o1,o2,a1,a2)   = v1*o1 + v2*o2 + v3*a1 + v4*a2 + c     (JOINT input)

We update agent 1 (agent_0) only. Agent 2's update is identical with its own Q_2, mu_2.
Every number is computed by hand (the chain rule written out) AND checked with
PyTorch autograd, so you can trust each printed value.

    python numeric_example.py
"""
import math

import torch

torch.set_printoptions(precision=4)
sig = lambda z: 1.0 / (1.0 + math.exp(-z))
line = lambda title: print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)

# ---------------- hyperparameters ----------------
gamma, tau, lr = 0.95, 0.01, 0.1

# ---------------- hand-set parameters ----------------
# Actors (current = target at the start, as right after initialisation)
w = [0.5, -1.0]; b = [0.0, 0.2]           # agent 1: w=0.5,b=0 ; agent 2: w=-1.0,b=0.2
# Critic of agent 1 (current = target at the start)
v = [0.4, -0.2, 1.0, 0.5]; c = -1.0       # weights on [o1, o2, a1, a2], bias

# ---------------- ONE sampled joint transition from the replay buffer ----------------
o1, o2 = 0.5, -0.5          # observations at time t
a1, a2 = 0.8, 0.3           # actions actually taken (deterministic action + exploration noise)
r1 = -1.2                   # agent 1's reward
o1n, o2n = 0.4, -0.3        # next observations o'_1, o'_2
done = 0.0                  # time-limit truncation is NOT termination -> keep bootstrapping

line("SAMPLED from the replay buffer (one joint transition)")
print(f"x  = (o1, o2)   = ({o1}, {o2})")
print(f"a  = (a1, a2)   = ({a1}, {a2})")
print(f"r1 = {r1},  x' = (o1', o2') = ({o1n}, {o2n}),  done = {done}")

Q = lambda o1, o2, a1, a2, v=v, c=c: v[0]*o1 + v[1]*o2 + v[2]*a1 + v[3]*a2 + c

# =====================================================================
line("EQ 1: critic target  y_1 = r_1 + gamma * (1-done) * Q_1'(x', mu_1'(o1'), mu_2'(o2'))")
# =====================================================================
a1n = sig(w[0]*o1n + b[0])           # target actor 1 sees ONLY o1'
a2n = sig(w[1]*o2n + b[1])           # target actor 2 sees ONLY o2'
print(f"a1' = mu_1'(o1') = sigmoid({w[0]}*{o1n} + {b[0]}) = sigmoid({w[0]*o1n+b[0]:.3f}) = {a1n:.4f}")
print(f"a2' = mu_2'(o2') = sigmoid({w[1]}*{o2n} + {b[1]}) = sigmoid({w[1]*o2n+b[1]:.3f}) = {a2n:.4f}")
q_next = Q(o1n, o2n, a1n, a2n)
print(f"Q_1'(x', a1', a2') = {v[0]}*{o1n} + {v[1]}*{o2n} + {v[2]}*{a1n:.4f} + {v[3]}*{a2n:.4f} + ({c})"
      f" = {q_next:.4f}")
y = r1 + gamma * (1 - done) * q_next
print(f"y_1 = {r1} + {gamma} * (1-{done}) * {q_next:.4f} = {y:.4f}      <- ESTIMATED target (held fixed)")

# =====================================================================
line("EQ 2: critic loss  L_1 = (Q_1(x, a1, a2) - y_1)^2")
# =====================================================================
q = Q(o1, o2, a1, a2)
print(f"Q_1(x, a1, a2) = {v[0]}*{o1} + {v[1]}*{o2} + {v[2]}*{a1} + {v[3]}*{a2} + ({c}) = {q:.4f}")
td = q - y
L = td ** 2
print(f"TD error  Q - y = {q:.4f} - ({y:.4f}) = {td:.4f}")
print(f"L_1 = ({td:.4f})^2 = {L:.4f}")
inputs = [o1, o2, a1, a2]
grad_v = [2 * td * xi for xi in inputs]           # dL/dv_k = 2 (Q - y) * input_k
grad_c = 2 * td
print("dL/dv = 2(Q-y) * [o1, o2, a1, a2] =", [round(g, 4) for g in grad_v], f", dL/dc = {grad_c:.4f}")
v_new = [vk - lr * g for vk, g in zip(v, grad_v)]
c_new = c - lr * grad_c
print(f"Gradient step (lr={lr}):  v <- v - lr * dL/dv  ->  {[round(x, 4) for x in v_new]},  c -> {c_new:.4f}")
print(f"Check: new Q_1(x,a) = {Q(o1, o2, a1, a2, v_new, c_new):.4f}  (moved from {q:.4f} toward y = {y:.4f})")

# =====================================================================
line("EQ 3: actor gradient  (only agent 1's action is replaced by mu_1(o1); a2 stays from buffer)")
# =====================================================================
z = w[0] * o1 + b[0]
a1_new = sig(z)
print(f"mu_1(o1) = sigmoid({w[0]}*{o1} + {b[0]}) = sigmoid({z:.3f}) = {a1_new:.4f}   (actor uses LOCAL o1 only)")
q_pi = Q(o1, o2, a1_new, a2, v_new, c_new)        # uses the critic just updated
print(f"Q_1(x, mu_1(o1), a2={a2}) = {q_pi:.4f};   actor loss = -Q = {-q_pi:.4f}")
dQ_da1 = v_new[2]                                  # linear critic: dQ/da1 = weight on a1
da1_dw = a1_new * (1 - a1_new) * o1                # sigmoid'(z) * o1
da1_db = a1_new * (1 - a1_new)
print(f"dQ/da1        = v3 = {dQ_da1:.4f}        (critic says: 'increase a1 -> Q goes up' if > 0)")
print(f"da1/dw1       = sigmoid'(z)*o1 = {a1_new:.4f}*(1-{a1_new:.4f})*{o1} = {da1_dw:.4f}")
print(f"dJ/dw1 = dQ/da1 * da1/dw1 = {dQ_da1 * da1_dw:.4f}      <- deterministic policy gradient (chain rule)")
w1_new = w[0] + lr * dQ_da1 * da1_dw             # gradient ASCENT on Q == descent on -Q
b1_new = b[0] + lr * dQ_da1 * da1_db
a1_after = sig(w1_new * o1 + b1_new)
print(f"Ascent step: w1 -> {w1_new:.4f}, b1 -> {b1_new:.4f};  mu_1(o1) goes {a1_new:.4f} -> {a1_after:.4f}")
print(f"Q_1 at the new action: {Q(o1, o2, a1_after, a2, v_new, c_new):.4f}  (was {q_pi:.4f}) -> higher, as intended")

# =====================================================================
line("EQ 4: soft target update  theta' <- tau*theta + (1-tau)*theta'")
# =====================================================================
v_targ = [tau * vn + (1 - tau) * vo for vn, vo in zip(v_new, v)]
w_targ = tau * w1_new + (1 - tau) * w[0]
print(f"target critic v' : {v} -> {[round(x, 5) for x in v_targ]}   (moves only {tau*100:.0f}% of the way)")
print(f"target actor  w1': {w[0]} -> {w_targ:.5f}")

# =====================================================================
line("AUTOGRAD CHECK (PyTorch must agree with the hand calculation)")
# =====================================================================
tv = torch.tensor(v, requires_grad=True); tc = torch.tensor(c, requires_grad=True)
X = torch.tensor(inputs)
tq = (tv * X).sum() + tc
tL = (tq - torch.tensor(y)) ** 2
tL.backward()
print("critic dL/dv  autograd:", tv.grad, " hand:", [round(g, 4) for g in grad_v])

tw = torch.tensor(w[0], requires_grad=True); tb = torch.tensor(b[0], requires_grad=True)
ta1 = torch.sigmoid(tw * o1 + tb)
tvn = torch.tensor(v_new)
actor_loss = -(tvn[0]*o1 + tvn[1]*o2 + tvn[2]*ta1 + tvn[3]*a2 + c_new)
actor_loss.backward()
print(f"actor d(-Q)/dw1 autograd: {tw.grad.item():.4f}  hand: {-dQ_da1 * da1_dw:.4f}")
