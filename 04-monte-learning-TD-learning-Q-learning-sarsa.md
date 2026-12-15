# Reinforcement Learning: Lessons 7 & 8
## Monte Carlo, Temporal Difference Learning, Q-Learning and SARSA

These notes are written in simple language for later revision. They cover the main ideas, formulas, symbol meanings, examples, and differences.

---

# Lesson 7: Monte Carlo and Temporal Difference Learning

## 1. Why do we need these methods?

Earlier, we studied Dynamic Programming (DP), including Value Iteration and Policy Iteration. Traditional DP assumes that we know the environment's model, such as:
- Which next states are possible after an action.
- The probability of reaching each next state.
- The reward received for a transition.

In many real problems, we do not know these details. The agent must learn by interacting with the environment. This is called **model-free learning**.

| Model-based | Model-free |
|---|---|
| Uses a known model of the environment | Does not need a known environment model |
| Needs transition and reward information | Learns from experience |
| Example: traditional DP | Examples: Monte Carlo and TD learning |

## 2. Episode and trajectory

An **episode** is one complete run of interaction, usually from a starting state until a terminal state is reached.

Example: `Start → A → B → Goal`

A **trajectory** is the sequence of states, actions, and rewards experienced during interaction. It can describe a complete episode or part of one.

A **terminal state** is where the episode ends. There are no more actions or future rewards after it.

## 3. Monte Carlo (MC) learning

Monte Carlo learning estimates how good a state is by observing the **actual return** collected after visiting that state.

Main idea: visit a state, finish the episode, calculate the return from that state, and use it to improve the value estimate.

Standard episodic Monte Carlo normally needs the episode to finish before it can calculate the return.

### Return

Return is the total reward from a particular time onward, with future rewards discounted:

\[
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots
\]

- \(G_t\): return from time step \(t\)
- \(R_{t+1}\): next reward received
- \(\gamma\): discount factor, between 0 and 1
- Later rewards are multiplied by higher powers of \(\gamma\)

### Numerical example

Suppose the agent follows:

`A --(+2)--> B --(+10)--> Terminal`

Let \(\gamma=0.9\).

Return from A:

\[
G(A)=2+0.9(10)=11
\]

Return from B:

\[
G(B)=10
\]

### Estimating a value from several episodes

Suppose the agent visits A in three episodes and observes returns 11, 8, and 14.

\[
V(A)=\frac{11+8+14}{3}=11
\]

The average of observed returns estimates the value of A.

### First-Visit and Every-Visit MC

A state can appear more than once in an episode.

- **First-Visit MC:** Uses only the first visit to that state in each episode.
- **Every-Visit MC:** Uses every visit to that state in each episode.

### Incremental MC update

Instead of storing every return and calculating the average again, we can update gradually:

\[
V(s)\leftarrow V(s)+\alpha[G_t-V(s)]
\]

- \(V(s)\): current value estimate
- \(\alpha\): learning rate
- \(G_t\): actual return observed
- \(G_t-V(s)\): difference between the observed return and current estimate

### Important points

- MC is model-free.
- It learns from actual experience.
- Standard episodic MC waits until the episode finishes.
- It uses the actual return, not an estimate of the next state's value.
- MC can estimate state values or action values.

## 4. Temporal Difference (TD) learning

TD learning is also model-free. Like MC, it learns from experience, but it does **not** need to wait until the entire episode finishes.

Main idea: after one step, use the reward received and the current estimate of the next state's value to update the current state's value.

This is called **bootstrapping**: using an existing estimate to improve another estimate.

### TD(0) formula

\[
V(s)\leftarrow V(s)+\alpha[r+\gamma V(s')-V(s)]
\]

| Symbol | Meaning |
|---|---|
| \(V(s)\) | Current value estimate |
| \(V(s')\) | Current value estimate of the next state |
| \(r\) | Reward received |
| \(\gamma\) | Discount factor |
| \(\alpha\) | Learning rate |

The expression:

\[
r+\gamma V(s')
\]

is the **TD target**. It combines the immediate reward with the discounted estimate of the next state's value.

The expression:

\[
\delta=r+\gamma V(s')-V(s)
\]

is the **TD error**. It measures the difference between the new target and the current estimate.

The update can therefore be written as:

\[
V(s)\leftarrow V(s)+\alpha\delta
\]

### Numerical example

Suppose:
- \(V(A)=5\)
- Reward \(r=2\)
- \(V(B)=10\)
- \(\gamma=0.9\)
- \(\alpha=0.1\)

Step 1: TD target:

\[
2+0.9(10)=11
\]

Step 2: TD error:

\[
\delta=11-5=6
\]

Step 3: Update:

\[
V(A)=5+0.1(6)=5.6
\]

So the updated value is:

\[
\boxed{V(A)=5.6}
\]

The agent can perform this update after one transition. It does not need to wait for the episode to finish.

### Terminal state

When the next state is terminal, there is no future reward, so its value is treated as zero:

\[
V(\text{terminal})=0
\]

For the final transition, the TD target is simply the immediate reward.

## 5. Monte Carlo vs TD

| Feature | Monte Carlo | TD learning |
|---|---|---|
| Model-free? | Yes | Yes |
| Needs complete episode? | Standard episodic MC does | No |
| Learns from | Actual return | Reward + estimated next-state value |
| Bootstrapping? | No | Yes |
| Can update after one step? | Normally no | Yes |

### Bias and variance: basic intuition

- MC uses the actual return. Its estimates can have high variance because episode outcomes can differ significantly.
- TD uses an estimated next-state value. This can introduce bias if that estimate is inaccurate, but it often reduces variance.

This is a general tendency, not a guarantee for every problem.

### What does TD(0) mean?

TD(0) is a one-step TD method. It uses the immediate reward and the estimated value of the next state, one step ahead. Other methods, such as TD(\(\lambda\)), combine information from multiple future steps.

---

# Lesson 8: Q-Learning and SARSA

## 1. Why do we need Q-Learning and SARSA?

Recall two value functions:

**State-value function:**

\[
V(s)
\]

It tells us how good it is to be in a state.

**Action-value function:**

\[
Q(s,a)
\]

It tells us how good it is to take action \(a\) in state \(s\).

For example, a robot may be able to move left, right, up, or down. It needs to learn which action is best in each state. Q-Learning and SARSA learn these action values from experience.

Both algorithms are:
- **Model-free:** They do not need a known environment model.
- **TD-based:** They update estimates using rewards and estimated future values.
- **Control methods:** They learn action values that help improve the agent's policy.

## 2. Q-Learning

Q-Learning learns the value of taking an action in a state.

### Update formula

\[
Q(s,a)\leftarrow Q(s,a)+
\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]
\]

| Symbol | Meaning |
|---|---|
| \(Q(s,a)\) | Current estimate for action \(a\) in state \(s\) |
| \(\alpha\) | Learning rate |
| \(r\) | Immediate reward |
| \(\gamma\) | Discount factor |
| \(s'\) | Next state |
| \(a'\) | A possible action in the next state |
| \(\max_{a'}Q(s',a')\) | Highest Q-value among possible next actions |

The new target is:

\[
\text{Target}=r+\gamma\max_{a'}Q(s',a')
\]

In simple language: Q-Learning updates the current action's value using the reward received and the highest estimated action value in the next state.

### Numerical example

The agent is at A and takes action Right.

\[
Q(A,\text{Right})=5
\]

It receives reward \(r=2\) and reaches B. At B:

| Action | Q-value |
|---|---:|
| Left | 8 |
| Right | 10 |

Assume \(\alpha=0.1\) and \(\gamma=0.9\).

**Step 1: Highest next-state Q-value**

\[
\max(8,10)=10
\]

**Step 2: Target**

\[
2+0.9(10)=11
\]

**Step 3: TD error**

\[
11-5=6
\]

**Step 4: Update**

\[
Q_{\text{new}}=5+0.1(6)=5.6
\]

Therefore:

\[
\boxed{Q(A,\text{Right})=5.6}
\]

### Why does Q-Learning use the maximum?

Q-Learning uses the highest next-state Q-value even if the agent actually chooses a different action next.

For example, if the agent chooses Left at B, Q-Learning still uses 10 because Right has the highest Q-value. This is the key feature that makes Q-Learning off-policy.

## 3. SARSA

SARSA is another model-free, TD-based algorithm.

Its name comes from the sequence:

- **S:** State
- **A:** Action
- **R:** Reward
- **S:** Next State
- **A:** Next Action

The sequence is:

\[
S_t\rightarrow A_t\rightarrow R_{t+1}\rightarrow S_{t+1}\rightarrow A_{t+1}
\]

SARSA uses the actual next action selected by the agent when updating its Q-value.

### Update formula

\[
Q(s,a)\leftarrow Q(s,a)+
\alpha[r+\gamma Q(s',a')-Q(s,a)]
\]

The key difference:
- Q-Learning uses the maximum next-state Q-value.
- SARSA uses the Q-value of the actual next action selected.

### Numerical example

Use the same situation:

\[
Q(A,\text{Right})=5,\quad r=2
\]

At B:

| Action | Q-value |
|---|---:|
| Left | 8 |
| Right | 10 |

Suppose the agent actually chooses **Left**. Let \(\alpha=0.1\) and \(\gamma=0.9\).

**Step 1: Q-value of the actual next action**

\[
Q(B,\text{Left})=8
\]

**Step 2: Target**

\[
2+0.9(8)=9.2
\]

**Step 3: TD error**

\[
9.2-5=4.2
\]

**Step 4: Update**

\[
Q_{\text{new}}=5+0.1(4.2)=5.42
\]

Therefore:

\[
\boxed{Q(A,\text{Right})=5.42}
\]

## 4. Why did Q-Learning and SARSA give different answers?

We used the same starting Q-value, reward, learning rate, and discount factor.

- Q-Learning used the maximum next-state Q-value, 10.
- SARSA used the actual chosen action's Q-value, 8.

| Algorithm | Target | Updated Q-value |
|---|---:|---:|
| Q-Learning | \(2+0.9(10)=11\) | 5.6 |
| SARSA | \(2+0.9(8)=9.2\) | 5.42 |

The difference comes from how each algorithm treats the next action.

## 5. Exploration and exploitation

An agent needs to balance two things:

- **Exploitation:** Choose the action that currently looks best.
- **Exploration:** Try other actions to discover whether they might be better.

Suppose the agent has these Q-values:

| Action | Q-value |
|---|---:|
| Left | 4 |
| Right | 10 |
| Up | 6 |

Choosing Right is exploitation because it currently has the highest Q-value. Trying Left or Up can be exploration.

### Epsilon-greedy strategy

Epsilon-greedy is a common way to balance exploration and exploitation.

Suppose:

\[
\epsilon=0.1
\]

Then:
- With probability \(0.9\), choose the action with the highest current Q-value.
- With probability \(0.1\), choose a random action.

The random action may be any available action, depending on the implementation.

Exploration matters because the agent's current estimates may be wrong. Trying other actions can reveal better choices.

## 6. On-policy vs off-policy

First, understand two terms:

- **Behaviour policy:** The policy the agent actually uses to choose actions.
- **Target policy:** The policy whose values the algorithm is trying to learn.

### SARSA: On-policy

On-policy means the algorithm learns about the same policy that it is actually following.

SARSA is on-policy because it uses the actual next action selected by the behaviour policy.

Example:
1. The agent reaches state B.
2. Its behaviour policy chooses Left.
3. SARSA uses \(Q(B,\text{Left})\) in its update.

Its learning reflects the actions the agent actually takes, including exploratory actions.

### Q-Learning: Off-policy

Off-policy means the algorithm can follow one policy while learning about another policy.

Q-Learning is off-policy because it uses the maximum next-state Q-value, regardless of the action actually selected.

Example:
1. The agent reaches state B.
2. Its behaviour policy chooses Left.
3. Q-Learning uses the highest Q-value at B, which belongs to Right.

It can explore using one policy while learning the values of the greedy, optimal policy.

| Feature | SARSA | Q-Learning |
|---|---|---|
| Policy type | On-policy | Off-policy |
| Next-state value | Actual next action's Q-value | Maximum next-state Q-value |
| Uses actual next action in update? | Yes | No |
| Main idea | Learns about the policy it follows | Learns toward a greedy optimal policy |

Remember:
- **SARSA:** Learn from what you actually do.
- **Q-Learning:** Learn using the best possible next action.

## 7. Cliff-walking example

Imagine a robot needs to reach a goal. There are two routes:
- A short route close to a cliff.
- A longer route that stays away from the cliff.

Falling off the cliff gives a large negative reward.

The agent uses epsilon-greedy exploration, so it sometimes takes random actions.

**SARSA:** Because it uses the actual next action, its updates reflect the risk of exploratory actions. It may learn to prefer the safer route.

**Q-Learning:** Because it uses the best possible next action in its update, it may learn the shorter, optimal route even though exploratory actions can sometimes cause it to fall.

This is a classic illustration, not a guarantee. The result depends on the environment, rewards, and learning setup.

## 8. What happens at a terminal state?

When an episode ends, there is no next action and no future reward. The future Q-value is treated as zero.

For Q-Learning:

\[
\max_{a'}Q(s',a')=0
\]

For SARSA, the future Q-value is also zero.

Therefore, the final transition's target is simply:

\[
\text{Target}=r
\]

---

# Final comparison: all four methods

| Algorithm | What it learns | Learning target |
|---|---|---|
| Monte Carlo | State values \(V(s)\) | Complete observed return \(G_t\) |
| TD(0) | State values \(V(s)\) | \(r+\gamma V(s')\) |
| Q-Learning | Action values \(Q(s,a)\) | \(r+\gamma\max_{a'}Q(s',a')\) |
| SARSA | Action values \(Q(s,a)\) | \(r+\gamma Q(s',a')\) |

## Quick revision checklist

### Lesson 7
- [ ] Model-based vs model-free learning
- [ ] Episode and trajectory
- [ ] Return and discount factor
- [ ] Monte Carlo learning
- [ ] First-Visit vs Every-Visit MC
- [ ] Incremental MC update
- [ ] TD(0) update
- [ ] TD target and TD error
- [ ] Bootstrapping
- [ ] Monte Carlo vs TD

### Lesson 8
- [ ] Difference between \(V(s)\) and \(Q(s,a)\)
- [ ] Q-Learning update formula
- [ ] Why Q-Learning uses the maximum next-state Q-value
- [ ] SARSA update formula
- [ ] Meaning of the SARSA name
- [ ] Q-Learning vs SARSA numerical example
- [ ] Exploration vs exploitation
- [ ] Epsilon-greedy strategy
- [ ] Behaviour policy vs target policy
- [ ] On-policy vs off-policy
- [ ] Cliff-walking example
- [ ] Terminal-state updates

## The most important formulas

**Monte Carlo return:**

\[
G_t=R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots
\]

**Incremental Monte Carlo update:**

\[
V(s)\leftarrow V(s)+\alpha[G_t-V(s)]
\]

**TD(0):**

\[
V(s)\leftarrow V(s)+\alpha[r+\gamma V(s')-V(s)]
\]

**Q-Learning:**

\[
Q(s,a)\leftarrow Q(s,a)+
\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]
\]

**SARSA:**

\[
Q(s,a)\leftarrow Q(s,a)+
\alpha[r+\gamma Q(s',a')-Q(s,a)]
\]

### One-line memory trick

- **Monte Carlo:** Wait for the episode and use the actual return.
- **TD(0):** Update after one step using the next state's estimated value.
- **Q-Learning:** Use the best possible next action.
- **SARSA:** Use the actual next action chosen.
