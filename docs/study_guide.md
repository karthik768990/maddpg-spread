# MADDPG study guide: understand it well enough to explain it without a script

This is not a script. It is a sequence of ideas, each built on the previous one. If you can explain each **"Say it in one breath"** line in your own words and answer the **check yourself** questions, you can present this algorithm without notes.

---

## 1. Start from what you already know: DDPG

DDPG is for one agent with continuous actions. It has two networks:

- a **critic** `Q(s, a)` that learns "how good is action a in state s", trained toward the TD target `y = r + γ Q'(s', μ'(s'))`;
- an **actor** `μ(s)` that outputs one action, trained by asking the critic which way to nudge the action: `maximise Q(s, μ(s))`.

Plus replay buffer, target networks (soft-updated), and exploration noise.

> **Say it in one breath:** DDPG is DQN-style Q-learning for continuous actions, where a second network (the actor) does the "argmax" by following the critic's gradient.

## 2. The problem: what breaks with several learners

Suppose you just run one independent DDPG per agent (each critic sees `Q_i(o_i, a_i)`). Agent 1 does the same thing in the same situation and gets a different result, because agent 2's policy has changed in the meantime. From agent 1's point of view the environment **keeps changing**. This is called **non-stationarity**.

Consequences:
- the Markov assumption behind the Bellman equation breaks (the transition depends on hidden, changing policies);
- old replay data describes a world that no longer exists, so experience replay becomes misleading;
- in Simple Spread specifically, the reward depends on **where both agents are**. Agent 1 cannot tell whether a bad reward was its fault or agent 2's.

> **Say it in one breath:** to one learner, other learners look like a moving environment, so value targets drift and replay data goes stale.

## 3. The idea: centralized training, decentralized execution (CTDE)

During **training**, in a simulator, we are allowed to look at everything. So:

- give each **critic** `Q_i` the **joint** observation `x = (o_1, o_2)` and the **joint** action `(a_1, a_2)`;
- keep each **actor** `μ_i` on its **local** observation `o_i` only.

Why this works: if you know every agent's action, the next state and the reward no longer depend on anyone's policy. `P(x', r | x, a_1, a_2)` is fixed, so the critic's problem is **stationary** again even while policies change.

At **execution** we throw the critics away. Each agent runs its actor on its own observation: no communication and no central controller.

> **Say it in one breath:** the critic is a training-time coach that sees the whole field; the actor is the player who only sees what's in front of it, and only the player goes to the match.

**Check yourself:** Why can't the actor also take joint inputs? Because at execution time an agent doesn't have the other agent's observation. The actor must work from local information alone.

## 4. The three equations, as a story

Per agent i, per update:

1. **Target (EQ 1).** "What should `Q_i` have said?" Take the real reward `r_i` and add the discounted value of the next joint situation, assuming **everyone** acts with their target policies: `y_i = r_i + γ Q_i'(x', μ_1'(o_1'), μ_2'(o_2'))`.
2. **Critic loss (EQ 2).** Make `Q_i(x, a_1, a_2)` closer to `y_i`: squared error, gradient descent. This is the *prediction* step.
3. **Actor (EQ 3).** Put agent i's *current* action `μ_i(o_i)` into the critic and keep the other agent's action from the buffer. Then ask the critic "which way should I move my action to raise Q?" and push the actor weights that way. This is the *control* step.
4. **Soft update (EQ 4).** Move the target copies 1% toward the trained networks.

> **Say it in one breath:** each agent does DDPG, except its critic gets to see what everybody saw and did.

## 5. The details people will ask about (and the answers)

**Q: Why are the other agents' actions in EQ 3 taken from the buffer and not from their current actors?**
That is what the paper's algorithm does. The critic was trained on (x, joint action) pairs from the buffer, so keeping the others' buffered actions asks a question the critic has data for. We only want the gradient with respect to *our own* action.

**Q: Then in EQ 1, why do the next actions come from target actors and not the buffer?**
The target estimates the value of the next state *under the current policies*. The buffer only stores the action taken at time t, not at t+1. This is the same as in DDPG.

**Q: Does each agent have its own critic? Isn't it the same reward here?**
Yes, the paper gives each agent its own `Q_i`, so it also works when rewards differ (competitive games). In Simple Spread with N=2 both rewards are identical, so the two critics learn the same function separately. That is a fair observation to make in class.

**Q: Is MADDPG on-policy or off-policy?**
Off-policy. It learns from replay data produced by older, noisy policies. The deterministic policy gradient doesn't need importance sampling because there is no expectation over the policy's own action distribution.

**Q: What does `(1 − done)` do in your code?**
It stops bootstrapping when the episode truly ends. Simple Spread episodes end only at the 25-step time limit, which is a **truncation**, so `done` is always 0 and we always bootstrap. Treating the time limit as termination would be a subtle bug.

**Q: Why a sigmoid on the actor?**
The verified action space is `Box(0, 1, (5,))`. The sigmoid keeps actions in range, and after adding noise we clip back to [0, 1].

**Q: The action has 5 numbers. What do they mean?**
`[no_op, left, right, down, up]`. The env computes the force as `5·(right − left, up − down)`. `no_op` has no effect in continuous mode.

**Q: Why are the returns negative?**
The reward is minus the distance from each landmark to its closest agent, minus collision penalties. 0 would be perfect coverage with no collisions from the very first step, which is impossible because agents start far away. Higher (less negative) is better.

**Q: What does the paper's §4 contain beyond this?**
§4.2: each agent learns approximate models of the others' policies, so it doesn't need to know their actions. §4.3: policy ensembles for robustness in competitive games. I implemented the core algorithm from §4.1.

**Q: What are the limitations?**
The critic input grows with the number of agents, so it doesn't scale to many agents. It relies on a simulator to see everything during training. And the deterministic policy plus noise exploration can get stuck.

## 6. Walk through one transition in the code

Being able to trace this path from memory is good evidence that you understand it:

1. `train.py`: each agent gets `obs[agent_i]` → `maddpg.act()` → actor + noise + clip → `env.step({...})`.
2. The joint transition goes into `JointReplayBuffer.add()` as one row.
3. Every 100 steps: `buffer.sample(1024)` → `maddpg.update(batch)`.
4. In `update`: flatten into `x`, `x'`, joint action → target actors give `a'` → for each agent: EQ 1 → EQ 2 → critic step → EQ 3 → actor step → then EQ 4 for all.

## 7. Reading your results

- **Plot (`results/returns.png`):** the faint line is noisy because every episode starts from a random layout and includes exploration noise. Read the moving average. Expect it to rise from about the random-policy level and flatten out (plateau). Compare it to the random baseline line.
- **GIFs:** random agents drift aimlessly. Trained agents should head to *different* landmarks, one each, without bumping. This "spreading" (dividing up the landmarks without talking) is the emergent coordination the critic made possible.
- **Losses:** the critic loss doesn't need to go to 0. The targets move as policies improve. It just has to stay finite and not explode.

## 8. Ready check

You are ready when you can explain, without notes:
- [ ] what non-stationarity is and why independent DDPG suffers from it
- [ ] what each critic sees (joint) vs each actor (local), and why
- [ ] EQ 1, EQ 2, EQ 3 and EQ 4: every symbol, and what is sampled, estimated, or optimized
- [ ] which equations are prediction and which are control
- [ ] the numbers in `numeric_example.py`'s output, step by step
- [ ] why off-policy, why replay, why target networks, why noise
- [ ] what the plot and the GIF show
