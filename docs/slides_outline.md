# Slide outline: MADDPG on Simple Spread

Speak from understanding (see `study_guide.md`). Slides carry pictures, equations and numbers, not paragraphs. About 12 slides, 10–12 minutes.

1. **Title:** MADDPG: Multi-Agent DDPG (Lowe et al., 2017). Your name, course.
2. **The task:** a Simple Spread frame (first frame of `rollout_random.gif`). 2 agents, 2 landmarks: cover both, don't collide. Obs (12), action (5, in [0,1]), reward (−distances, −collisions), 25 steps.
3. **Recap DDPG in one slide:** critic `Q(s,a)`, actor `μ(s)`, replay, targets, noise.
4. **Why not one DDPG per agent?** Non-stationarity: the other learner looks like a changing environment.
5. **CTDE diagram:** two actors (each with its own `o_i`), two critics (each fed `x` + both actions). Mark "training only" on the critics.
6. **EQ 1, critic target:** equation, symbols, sampled/estimated, the `(1−done)` vs truncation note.
7. **EQ 2, critic loss:** equation, "prediction step", why joint inputs make it stationary.
8. **EQ 3, actor gradient:** equation, "replace only my action", "control step".
9. **EQ 4 + replay + noise:** soft update τ=0.01; joint buffer; Gaussian noise 0.3→0.05.
10. **One numerical update:** numbers from `numeric_example.py` (y, Q, loss, ∂Q/∂a, step).
11. **Code map:** the `=== EQ n ===` markers in `maddpg/agent.py` with line numbers.
12. **Results:** `returns.png` (summed return + random baseline), side-by-side random vs trained GIF, mean eval return.
13. **Takeaways + limitations:** CTDE, off-policy, multi-agent; critic input grows with N.
14. **Comparison table** (shared with the class: `comparison_table.md`).
