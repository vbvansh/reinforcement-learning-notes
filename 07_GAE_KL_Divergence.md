# Reinforcement Learning Revision Notes: Lessons 1 and 2

These notes explain two RL concepts from basics:

1. Generalized Advantage Estimation (GAE)
2. KL Divergence

They include intuition, formulas, symbol explanations, numerical examples, Python snippets, and connections to PPO and LLM post-training.

---

# Lesson 1: Generalized Advantage Estimation (GAE)

## 1. Why do we need GAE?

In reinforcement learning, an agent takes actions and receives rewards. It must learn which actions are useful.

**Advantage** tells us whether an action was better or worse than what we expected from the current state.

\[
A(s_t,a_t)=Q(s_t,a_t)-V(s_t)
\]

- \(s_t\): state at time \(t\).
- \(a_t\): action taken at time \(t\).
- \(Q(s_t,a_t)\): expected future return after taking this action in this state.
- \(V(s_t)\): expected future return from this state under the current policy.
- \(A(s_t,a_t)\): advantage of the action.

If advantage is positive, the action was better than expected. If negative, it was worse than expected.

## 2. Monte Carlo and Temporal Difference (TD)

### Monte Carlo

Monte Carlo waits until an episode finishes and adds up the rewards actually received.

For example, if rewards are \(1,2,3\), and we ignore discounting:

\[
G_0=1+2+3=6
\]

It uses actual observed rewards, but returns can vary significantly between episodes. This is called **high variance**.

### Temporal Difference (TD)

TD uses the immediate reward and the estimated value of the next state. A one-step TD error is:

\[
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)
\]

- \(\delta_t\): TD error at time \(t\).
- \(r_t\): reward received at this step.
- \(\gamma\): discount factor, usually between 0 and 1.
- \(V(s_{t+1})\): estimated value of the next state.
- \(V(s_t)\): estimated value of the current state.

The TD error measures how different the new one-step estimate is from the value we previously expected.

TD can learn without waiting for the whole episode and often has lower variance. However, it relies on the value function's estimate. If that estimate is inaccurate, the TD target can be biased. This is called **bias from bootstrapping**.

| Method | Main benefit | Main limitation |
|---|---|---|
| Monte Carlo | Uses complete observed returns | Can have high variance |
| One-step TD | Learns using a short, one-step target | Can have bias from inaccurate value estimates |
| GAE | Combines multiple TD errors | Still depends on the value function |

GAE provides a flexible balance between these tendencies.

## 3. What is GAE?

**Generalized Advantage Estimation (GAE)** estimates advantage by combining TD errors from multiple future steps. Nearby errors receive more weight; errors further away receive less.

\[
\hat A_t^{GAE(\gamma,\lambda)}
=
\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}
\]

- \(\hat A_t\): estimated advantage at time \(t\). The hat indicates an estimate.
- \(\gamma\): discount factor.
- \(\lambda\): GAE parameter controlling how quickly later TD errors lose weight.
- \(l\): number of steps ahead from the current step.
- \(T\): end of the trajectory or rollout segment.
- \(\delta_{t+l}\): TD error at a future step.
- \((\gamma\lambda)^l\): weight applied to that future TD error.
- \(\sum\): add all weighted TD errors.

In plain language: start with the current TD error, then add future TD errors while gradually reducing their influence.

## 4. What does lambda do?

### If lambda = 0

\[
\hat A_t=\delta_t
\]

Only the current one-step TD error is used. This usually has lower variance, but can have more bias from the value estimate.

### If lambda = 1

\[
\hat A_t=\sum_{l=0}^{T-t-1}\gamma^l\delta_{t+l}
\]

For a complete trajectory with correct terminal handling, this becomes a Monte Carlo-style return minus the value estimate at the starting state. It reduces reliance on intermediate bootstrapping, but can have higher variance.

### If lambda is between 0 and 1

GAE combines short-term and longer-term information. PPO implementations often use a value around 0.95, although the best setting depends on the task.

- Smaller \(\lambda\): more emphasis on nearby TD errors.
- Larger \(\lambda\): more influence from later TD errors.

The combined weighting factor is \(\gamma\lambda\).

## 5. Numerical example

Suppose:

\[
\delta_0=1,\quad \delta_1=2,\quad \delta_2=3
\]

And:

\[
\gamma=0.9,\quad\lambda=0.8
\]

First:

\[
\gamma\lambda=0.9\times0.8=0.72
\]

At the last step:

\[
\hat A_2=\delta_2=3
\]

At the previous step:

\[
\hat A_1=\delta_1+(\gamma\lambda)\delta_2
=2+(0.72\times3)=4.16
\]

At the first step:

\[
\begin{aligned}
\hat A_0
&=\delta_0+(\gamma\lambda)\delta_1+(\gamma\lambda)^2\delta_2\\
&=1+(0.72\times2)+(0.72^2\times3)\\
&=1+1.44+1.5552\\
&=3.9952
\end{aligned}
\]

| Time step | GAE advantage |
|---|---:|
| 0 | 3.9952 |
| 1 | 4.16 |
| 2 | 3.0 |

The first step includes all three TD errors. The final step only includes its own TD error because there are no later errors in this example.

## 6. Recursive GAE formula

The same calculation can be written recursively:

\[
\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}
\]

In words:

**Current advantage = current TD error + discounted, lambda-weighted advantage from the next step.**

Calculate it efficiently by moving backwards through the trajectory:

1. Start at the final time step.
2. Calculate its TD error.
3. Move one step backwards.
4. Add the current TD error to the weighted advantage from the next step.
5. Repeat until reaching the first step.

## 7. Simple Python implementation

```python
import numpy as np

def compute_gae(rewards, values, gamma=0.9, lam=0.8):
    # rewards has length T; values has length T + 1.
    # The final value is the bootstrap value after the rollout.
    advantages = np.zeros(len(rewards))
    gae = 0.0

    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae

    return advantages


rewards = [1, 2, 3]
values = [5, 6, 7, 0]

advantages = compute_gae(rewards, values, gamma=0.9, lam=0.8)
print(advantages)
# [ 0.9824 -0.58   -4.    ]
```

- `rewards` stores the observed reward at each step.
- `values` stores a value estimate at each state, plus a final value.
- `reversed(range(...))` makes the loop move backwards.
- `delta` calculates the TD error.
- `gae` stores the running advantage estimate.

This example treats the final state as terminal because its final value is zero.

### Terminal states and truncated rollouts

Real implementations distinguish two cases:

- **True terminal state:** The episode has genuinely ended. There is no future value beyond it, so the bootstrap value is zero.
- **Truncated rollout:** Data collection stopped, but the environment episode has not actually ended. The value function may need to estimate the value beyond the final collected step.

Implementations use masks to prevent GAE from carrying information across episode boundaries. The short code above demonstrates one simple trajectory and does not implement all those masks.

## 8. How GAE is used in PPO

The basic PPO workflow is:

1. The policy interacts with the environment.
2. It collects states, actions, rewards, and value estimates.
3. TD errors are calculated.
4. GAE combines those errors to estimate advantages.
5. PPO uses the advantages in its policy objective.
6. The critic is trained using value targets.
7. The process repeats.

**GAE estimates the advantages that PPO uses when deciding which actions should become more or less likely.**

GAE is not itself a policy-update algorithm. It is an advantage-estimation method commonly used with PPO.

## 9. Why GAE matters for LLM post-training

A language model generates a response one token at a time. At the end, a reward model may give the complete response a score.

The training algorithm needs to estimate which token choices contributed positively or negatively.

A value model estimates how good the generation is expected to be at different points. GAE can combine token-level TD errors to estimate advantages for generated tokens. Those advantages can then help update the language model's policy.

This is useful background for understanding PPO-based RLHF.

## 10. Advantages and limitations

**Advantages**
- Balances the bias and variance tendencies of Monte Carlo and TD.
- Uses information from multiple future steps.
- Can make policy-gradient updates more stable.
- Efficiently computed using a backward recursion.
- Commonly used with PPO.

**Limitations**
- Depends on the quality of the value function.
- Requires careful handling of terminal states and rollout boundaries.
- The choice of \(\lambda\) affects learning.
- Does not eliminate all bias or variance.

## 11. Lesson 1: key takeaways

- Advantage measures how much better or worse an action was than expected.
- TD error measures the difference between a new one-step estimate and the current value estimate.
- Monte Carlo uses complete observed returns and can have high variance.
- One-step TD uses bootstrapping and can have bias from inaccurate value estimates.
- GAE combines multiple TD errors.
- \(\lambda\) controls how much later TD errors contribute.
- GAE is commonly used to estimate advantages in PPO.

**Memory shortcut:** GAE = a weighted combination of current and future TD errors.

---

# Lesson 2: KL Divergence

## 1. Why do we need KL Divergence?

In reinforcement learning, we update a policy to improve its performance. But changing a policy too much in one update can be harmful: the agent may suddenly behave very differently from what it learned before.

There is a similar concern in language-model post-training:

> We want the model to produce better responses, but we often do not want it to drift too far from a reference model.

To compare probability distributions, we use **Kullback-Leibler Divergence**, usually called **KL Divergence**.

## 2. First understand probability distributions

A probability distribution tells us how likely different outcomes are.

Imagine a language model choosing between two possible next tokens:

- Token A: probability 0.8
- Token B: probability 0.2

We write this as:

\[
P=[0.8,0.2]
\]

Another model might assign:

\[
Q=[0.6,0.4]
\]

Both are valid distributions because the probabilities in each add up to 1. However, they prefer the tokens to different degrees.

KL Divergence gives us a mathematical way to measure this difference.

## 3. What is KL Divergence?

For discrete probability distributions:

\[
D_{KL}(P\parallel Q)
=
\sum_x P(x)\log\left(\frac{P(x)}{Q(x)}\right)
\]

- \(D_{KL}\): KL Divergence.
- \(P\): the first probability distribution.
- \(Q\): the second probability distribution.
- \(x\): one possible outcome, such as a token.
- \(P(x)\): probability P assigns to outcome x.
- \(Q(x)\): probability Q assigns to outcome x.
- \(\log\): logarithm. Machine-learning implementations commonly use the natural logarithm.
- \(\sum_x\): calculate the expression for each possible outcome and add the results.

In plain language: compare the probabilities assigned by P and Q for each outcome, weight each comparison by P's probability, and add the results.

The order matters: \(D_{KL}(P\parallel Q)\) is generally different from \(D_{KL}(Q\parallel P)\).

## 4. Numerical example

Suppose:

\[
P=[0.8,0.2],\qquad Q=[0.6,0.4]
\]

Then:

\[
D_{KL}(P\parallel Q)
=
0.8\log\left(\frac{0.8}{0.6}\right)
+
0.2\log\left(\frac{0.2}{0.4}\right)
\]

First term:

\[
0.8\log(1.3333)\approx0.2301
\]

Second term:

\[
0.2\log(0.5)\approx-0.1386
\]

Add them:

\[
D_{KL}(P\parallel Q)\approx0.0915
\]

So:

\[
\boxed{D_{KL}(P\parallel Q)\approx0.0915\text{ nats}}
\]

Individual terms can be negative, but the complete KL Divergence is never negative for valid distributions under the usual conditions. The unit is called a **nat** because we used the natural logarithm.

## 5. Important properties

### Property 1: Non-negative

\[
D_{KL}(P\parallel Q)\geq0
\]

KL Divergence cannot be negative.

### Property 2: Zero for identical distributions

If \(P=Q\), then:

\[
D_{KL}(P\parallel Q)=0
\]

### Property 3: Asymmetric

In general:

\[
D_{KL}(P\parallel Q)\neq D_{KL}(Q\parallel P)
\]

For our example:

\[
D_{KL}(P\parallel Q)\approx0.0915
\]

The reverse direction is approximately:

\[
D_{KL}(Q\parallel P)\approx0.1046
\]

### Property 4: Not a true distance metric

A normal mathematical distance is symmetric: distance from A to B equals distance from B to A. KL Divergence is asymmetric, so it is not a true distance metric. Think of it as a measure of difference between distributions.

### Property 5: Zero probabilities need care

If P assigns positive probability to an outcome but Q assigns zero probability to that same outcome, the KL Divergence is infinite. Practical implementations therefore need to handle probabilities carefully.

## 6. Simple Python implementation

Using NumPy:

```python
import numpy as np

P = np.array([0.8, 0.2])
Q = np.array([0.6, 0.4])

kl = np.sum(P * np.log(P / Q))
print(kl)
# Approximately 0.0915
```

The code follows the formula:

1. `P / Q` calculates probability ratios.
2. `np.log(...)` takes their logarithms.
3. Multiplication by `P` weights each term.
4. `np.sum(...)` adds all terms.

A PyTorch example:

```python
import torch
import torch.nn.functional as F

# These are logits, not probabilities.
p_logits = torch.tensor([[1.0, 0.0]])
q_logits = torch.tensor([[0.5, 0.0]])

log_p = F.log_softmax(p_logits, dim=-1)
log_q = F.log_softmax(q_logits, dim=-1)
p = log_p.exp()

# F.kl_div expects log-probabilities as its first argument.
# This calculates KL(P || Q).
kl = F.kl_div(log_q, p, reduction="batchmean")
print(kl)
```

In PyTorch, `F.kl_div(input, target)` expects log probabilities as its first argument and probabilities as its target by default. Passing `log_q` first and `p` as the target calculates \(D_{KL}(P\parallel Q)\).

## 7. What does KL Divergence mean in RL?

A policy is a probability distribution over actions.

For example, in a particular state:

| Action | Original policy |
|---|---:|
| Move left | 0.7 |
| Move right | 0.2 |
| Stay still | 0.1 |

After an update:

| Action | Updated policy |
|---|---:|
| Move left | 0.4 |
| Move right | 0.5 |
| Stay still | 0.1 |

The policy has changed. KL Divergence can measure how different the updated action distribution is from the original one.

This is useful when we want to improve a policy without allowing it to change too drastically in one update.

## 8. KL Divergence in PPO

PPO is designed to make policy updates more controlled. Its clipped objective limits how much the probability ratio used in the update can change. Some PPO implementations also monitor KL Divergence or use a KL penalty.

A simplified KL-penalized objective is:

\[
J(\theta)
=
\mathbb{E}[R]
-
\beta D_{KL}(\pi_\theta\parallel\pi_{\text{old}})
\]

- \(\theta\): parameters of the updated policy.
- \(\mathbb{E}[R]\): expected reward.
- \(\pi_\theta\): updated policy.
- \(\pi_{\text{old}}\): policy before the update.
- \(D_{KL}\): difference between the two policy distributions.
- \(\beta\): coefficient controlling how strongly large changes are penalized.

This is a simplified illustration, not the exact objective used by every PPO implementation.

Important distinction:

- PPO's probability ratio compares the updated policy with the policy that generated the rollout.
- In RLHF, a KL penalty often compares the trainable policy with a separate, frozen reference model.

Those are not necessarily the same model.

## 9. KL Divergence in LLM RLHF

Imagine you have three components:

1. **Reference model:** A model whose behaviour is used as a baseline.
2. **Policy model:** The model you are currently training.
3. **Reward model:** A model that scores generated responses.

The goal is to improve the policy model's responses according to the reward model.

However, maximizing reward alone can cause undesirable behaviour. The policy might exploit weaknesses in the reward model or move too far from the reference model.

A common KL-regularized objective is:

\[
J(\theta)
=
\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}
[R(x,y)]
-
\beta D_{KL}
\left(
\pi_\theta(\cdot|x)
\parallel
\pi_{\text{ref}}(\cdot|x)
\right)
\]

- \(x\): input prompt.
- \(y\): generated response.
- \(\pi_\theta\): current trainable language model.
- \(\pi_{\text{ref}}\): frozen reference language model.
- \(R(x,y)\): reward assigned to the response.
- \(\beta\): strength of the KL penalty.

In simple language:

> Encourage the model to produce high-reward responses, but penalize it when its output distribution moves too far from the reference model.

### What happens when beta changes?

- **Small \(\beta\):** The KL penalty is weak. The model has more freedom to change, but may drift further from the reference.
- **Large \(\beta\):** The KL penalty is strong. The model is encouraged to stay closer to the reference, but this can restrict improvement according to the reward.
- **Balanced \(\beta\):** The model can improve while keeping its behaviour within a desired range.

The best value depends on the model, task, reward scale, and training setup.

## 10. Token-level KL in language models

A language model generates a response one token at a time. At each position, it produces a probability distribution over the vocabulary.

For example:

| Token | Policy probability | Reference probability |
|---|---:|---:|
| "good" | 0.7 | 0.5 |
| "great" | 0.2 | 0.3 |
| "bad" | 0.1 | 0.2 |

We can calculate KL Divergence between these two distributions.

For a complete response, implementations may calculate or estimate KL contributions at each generated token position and combine them. This penalizes the policy for changing its token probabilities relative to the reference model. The exact estimator and reduction method can vary.

## 11. How KL connects to DPO, IPO, KTO, ORPO, and TRPO

You will study these methods in later lessons. For now, remember the broad connections:

- **TRPO:** Uses a KL-based constraint to keep policy updates within a trust region.
- **DPO:** Uses preference comparisons and a reference policy in its objective.
- **IPO:** A preference-optimization method designed to address issues such as over-optimization in certain DPO settings.
- **KTO:** Uses a different preference-learning formulation and can learn from desirable and undesirable examples without requiring paired comparisons in the same way as DPO.
- **ORPO:** Combines supervised fine-tuning with an odds-ratio preference objective and does not require a separate reference model in its standard formulation.

We will study each method carefully in its own lesson.

## 12. Advantages and limitations

**Advantages**
- Measures differences between probability distributions.
- Helps control how far a policy changes.
- Useful in trust-region methods and RLHF.
- Has a clear mathematical definition.
- Can be calculated for token probability distributions.

**Limitations**
- It is asymmetric.
- It is not a true distance metric.
- Its value depends on the direction of comparison.
- A penalty that is too strong can restrict useful learning.
- A penalty that is too weak may not prevent excessive policy drift.
- It needs careful handling when probabilities are zero or extremely small.

## 13. Lesson 2: key takeaways

- KL Divergence measures the difference between two probability distributions.
- It is zero when the distributions are identical.
- It is always non-negative.
- It is asymmetric: \(D_{KL}(P\parallel Q)\) is generally different from \(D_{KL}(Q\parallel P)\).
- In RL, it can help control how much a policy changes.
- In RLHF, it commonly penalizes a trainable model for moving too far from a reference model.
- The coefficient \(\beta\) controls the strength of that penalty.

**Memory shortcut:** KL Divergence = a way to measure how different two probability distributions are.

---

# Lesson 1 vs Lesson 2: Quick comparison

| Question | GAE | KL Divergence |
|---|---|---|
| Main purpose | Estimate advantages | Compare probability distributions |
| Main input | TD errors and value estimates | Two probability distributions |
| Role in RL | Helps estimate how good actions were | Can limit how far a policy changes |
| Important parameter | \(\lambda\) | Often a penalty coefficient \(\beta\) |
| Common connection | PPO advantage estimation | PPO, TRPO, and RLHF |

## Quick self-check

Try answering these without looking back:

1. What does an advantage value tell us?
2. Why can Monte Carlo estimates have high variance?
3. What does the TD error measure?
4. What happens to GAE when \(\lambda=0\)?
5. What happens as \(\lambda\) moves closer to 1?
6. What does KL Divergence compare?
7. Why is KL Divergence asymmetric?
8. In RLHF, why penalize KL Divergence from a reference model?
9. What can happen if the KL penalty coefficient \(\beta\) is too large?
10. What is the difference between the role of GAE and the role of KL Divergence?

## Final memory aid

- **GAE:** Estimates how good an action was compared with what the value function expected. It combines current and future TD errors with decreasing weights.
- **KL Divergence:** Measures how different two probability distributions are. In RLHF, it can help prevent a trainable model from drifting too far from a reference model.
