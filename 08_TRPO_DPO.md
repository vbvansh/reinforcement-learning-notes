# RL and LLM Post-Training Revision Notes
## Lessons 3 and 4: TRPO and DPO

---

# Lesson 3: Trust Region Policy Optimization (TRPO)

## 1. What problem does TRPO solve?

A **policy** is the rule an agent uses to choose actions. During reinforcement learning, we update the policy to improve its decisions. But an update that is too large can change the policy dramatically and make performance worse.

**TRPO's main idea:** Improve the policy while limiting how much it changes in one update.

## 2. Trust region and KL Divergence

A **trust region** is an allowed range for a policy update. TRPO measures policy change using **KL Divergence**, which measures how different two probability distributions are.

A common TRPO constraint is:

\[
\mathbb{E}_{s\sim\pi_{\text{old}}}
\left[
D_{KL}\left(\pi_{\text{old}}(\cdot|s)\parallel
\pi_{\text{new}}(\cdot|s)\right)
\right]\leq\delta
\]

In words: averaged over states visited by the old policy, the new policy must not differ from the old policy by more than the chosen threshold \(\delta\).

## 3. TRPO's surrogate objective

TRPO uses an approximate objective to estimate whether a candidate policy will perform better, using experience collected by the old policy:

\[
L_{\theta_{\text{old}}}(\theta)=
\mathbb{E}_{s,a\sim\pi_{\theta_{\text{old}}}}
\left[
\frac{\pi_\theta(a|s)}
{\pi_{\theta_{\text{old}}}(a|s)}
A_{\theta_{\text{old}}}(s,a)
\right]
\]

| Symbol | Meaning |
|---|---|
| \(\theta_{\text{old}}\) | Old policy parameters |
| \(\theta\) | Candidate new policy parameters |
| \(s\), \(a\) | State and action |
| \(\pi_\theta(a|s)\) | New policy's probability of choosing the action |
| \(\pi_{\theta_{\text{old}}}(a|s)\) | Old policy's probability of choosing the action |
| \(A_{\theta_{\text{old}}}(s,a)\) | Advantage of the action under the old policy |
| \(\mathbb{E}\) | Average over collected examples |

The **probability ratio** is:

\[
r(\theta)=\frac{\pi_\theta(a|s)}
{\pi_{\theta_{\text{old}}}(a|s)}
\]

Example: if the old policy assigns an action probability of 0.20 and the new policy assigns 0.30:

\[
r(\theta)=\frac{0.30}{0.20}=1.5
\]

The new policy makes this action 1.5 times as likely.

- Positive advantage: the action was better than expected, so increasing its probability is generally desirable.
- Negative advantage: the action was worse than expected, so decreasing its probability is generally desirable.

The surrogate objective encourages useful changes; the KL constraint limits the overall change.

## 4. How TRPO works

1. **Collect experience:** Run the old policy and record states, actions, and rewards.
2. **Estimate advantages:** Estimate how much better or worse each action was than expected. GAE is often used.
3. **Build the surrogate objective:** Estimate the benefit of changing the policy.
4. **Find an update direction:** Use the objective gradient and information about KL curvature.
5. **Try a step size:** Construct a candidate policy.
6. **Check the candidate:** Accept it if the objective improves and the KL constraint is satisfied. Otherwise, try a smaller step.

The accepted policy becomes the old policy for the next iteration.

## 5. Fisher Information Matrix, conjugate gradient, and line search

The **Fisher Information Matrix (FIM)** describes how sensitive a policy's probability distribution is to changes in its parameters. Near the old policy, KL can be approximated as:

\[
D_{KL}\approx\frac{1}{2}\Delta\theta^T F\Delta\theta
\]

- \(\Delta\theta\): proposed change to policy parameters.
- \(F\): Fisher Information Matrix.
- \(T\): transpose.

TRPO uses this local approximation to understand the effect of parameter changes.

- **Conjugate gradient:** Approximately solves the mathematical system needed to find an update direction, without explicitly calculating the full inverse of a huge Fisher matrix.
- **Line search:** Tries different step sizes and accepts one that improves the objective while satisfying the KL constraint.

Remember:
- Fisher matrix: measures the effect of parameter changes on the policy distribution.
- Conjugate gradient: helps find an update direction.
- Line search: helps choose a safe step size.

## 6. Small numerical example

| Action | Old probability | New probability |
|---|---:|---:|
| A | 0.20 | 0.30 |
| B | 0.80 | 0.70 |

\[
r_A=\frac{0.30}{0.20}=1.5,\qquad
r_B=\frac{0.70}{0.80}=0.875
\]

Suppose A has positive advantage and B has negative advantage. The change is directionally sensible: the new policy is more likely to choose A and less likely to choose B.

But TRPO still checks whether the overall policy change is within the KL limit. A sensible direction does not automatically make an update acceptable.

## 7. TRPO vs PPO

PPO (Proximal Policy Optimization) was designed partly to make policy optimization easier while retaining the idea of avoiding excessively large policy changes.

| Aspect | TRPO | PPO |
|---|---|---|
| Main idea | Improve policy under an explicit trust-region constraint | Improve policy while discouraging large probability changes |
| Common mechanism | Average KL constraint | Clipped surrogate objective |
| Optimization | Often Fisher information, conjugate gradient, line search | Usually simpler gradient-based minibatch optimization |
| Implementation | More involved | Generally simpler |
| Practical use | Important foundational method | Widely used in practical RL and many RLHF implementations |

**Important:** PPO clipping alone does not mathematically guarantee that KL stays below a fixed threshold. Some implementations monitor KL or stop updates when it becomes too large.

## 8. Where GAE fits

GAE estimates the advantage of an action. TRPO uses these advantage estimates in its surrogate objective.

A common combination is: collect experience → estimate advantages using a value function and GAE → use advantages in the TRPO objective → find an update that respects the trust-region constraint.

**GAE estimates how good an action was; TRPO uses that estimate to update the policy carefully.**

## 9. TRPO and LLM post-training

TRPO is important for understanding policy optimization, but it is not usually the main algorithm used in modern LLM post-training. PPO has been more commonly used in classic RLHF pipelines.

Do not confuse two uses of KL:

- **TRPO trust-region KL:** Limits how much the new policy can differ from the old policy during an update.
- **Reference-model KL penalty in RLHF:** Often discourages the trained model from moving too far from a fixed reference model, such as the SFT model.

They use the same general measure but serve different purposes.

## 10. Advantages and limitations

**Advantages**
- Explicitly limits the size of policy changes.
- Can make policy updates more stable.
- Provides a principled way to reason about policy improvement.
- Influenced later methods such as PPO.

**Limitations**
- More complicated to implement than PPO.
- Fisher information and conjugate-gradient calculations add complexity.
- Line search requires testing candidate updates.
- Practical neural-network implementations use approximations, so theoretical guarantees do not automatically hold perfectly in practice.

## 11. TRPO key takeaways

1. TRPO means **Trust Region Policy Optimization**.
2. It improves the policy without changing it too much in one update.
3. It uses a surrogate objective to estimate whether a new policy is better.
4. It uses an average KL constraint to limit policy changes.
5. The Fisher Information Matrix approximates local KL curvature.
6. Conjugate gradient helps find an update direction; line search helps choose a step size.
7. GAE can provide advantage estimates.
8. PPO is generally simpler and more widely used in practice.
9. TRPO is a policy-optimization method, not a preference-optimization method like DPO, IPO, KTO, or ORPO.

---

# Lesson 4: Direct Preference Optimization (DPO)

## 1. What problem does DPO solve?

A language model can produce multiple answers to the same prompt. More than one may be correct, but people may prefer one because it is clearer, more helpful, safer, or follows instructions better.

Example prompt: “Explain reinforcement learning simply.”

- **Chosen response:** “RL is learning through trial and error. The model receives feedback and learns which actions produce better results.”
- **Rejected response:** “RL is a computational paradigm involving sequential decision-making under reward-mediated optimization.”

DPO learns from these preference comparisons.

## 2. Preference data

A preference dataset commonly contains:

- \(x\): Prompt.
- \(y_w\): Chosen or preferred response. \(w\) means winner.
- \(y_l\): Rejected or less-preferred response. \(l\) means loser.

| Prompt | Chosen response | Rejected response |
|---|---|---|
| Explain RL simply | Easy-to-understand explanation | Complicated explanation |
| Write a Python function | Correct working code | Incorrect code |
| Summarize an article | Accurate summary | Inaccurate summary |

These labels represent human preferences. They do not necessarily mean one answer is objectively correct and the other completely wrong. Preference labels can be collected before training; a human does not need to rate every response during every training update.

## 3. Traditional RLHF pipeline

A simplified traditional RLHF pipeline has four stages:

1. **Supervised Fine-Tuning (SFT):** Fine-tune a pretrained model on examples of desired responses.
2. **Collect preference data:** Generate or gather responses and ask humans to compare them.
3. **Train a reward model:** Train a separate model to give higher scores to preferred responses.
4. **Optimize using PPO:** Use the reward model to score generated responses, then update the LLM using PPO. A KL penalty is often used to limit drift from a reference model.

This works, but it introduces several moving parts: a reward model, generated rollouts, reward scoring, and an RL optimization loop.

## 4. What is DPO?

**DPO means Direct Preference Optimization.**

Its main idea is to directly adjust the language model to prefer chosen responses over rejected responses, without separately training a reward model and running the usual PPO loop.

- Traditional RLHF: Preference data → Reward model → PPO → Updated LLM.
- DPO: Preference data → DPO objective → Updated LLM.

DPO is a preference-optimization method. It is mathematically connected to reward optimization, but standard DPO does not require a separately trained reward model.

## 5. The two models used in DPO

**Policy model (\(\pi_\theta\))**
- This is the model being trained.
- Its parameters are updated.
- It learns to favor human-preferred responses.

**Reference model (\(\pi_{\text{ref}}\))**
- Usually a frozen copy of the starting SFT model.
- Its parameters normally remain fixed.
- It provides a baseline for comparing response probabilities and helps control policy drift.

Think of the reference model as the starting version and the policy model as the version being improved.

## 6. The DPO loss function

\[
\mathcal{L}_{DPO}(\pi_\theta;\pi_{ref})
=
-\mathbb{E}_{(x,y_w,y_l)\sim D}
\left[
\log \sigma
\left(
\beta\log\frac{\pi_\theta(y_w|x)}
{\pi_{ref}(y_w|x)}
-
\beta\log\frac{\pi_\theta(y_l|x)}
{\pi_{ref}(y_l|x)}
\right)
\right]
\]

| Symbol | Meaning |
|---|---|
| \(\mathcal{L}_{DPO}\) | DPO training loss |
| \(\pi_\theta\) | Trainable policy model |
| \(\pi_{ref}\) | Frozen reference model |
| \(x\) | Input prompt |
| \(y_w\) | Chosen response |
| \(y_l\) | Rejected response |
| \(D\) | Preference dataset |
| \(\mathbb{E}\) | Average over training examples |
| \(\sigma\) | Sigmoid function |
| \(\log\) | Natural logarithm |
| \(\beta\) | Controls the strength of the reference-related constraint |

### Part A: Chosen-response ratio

\[
\frac{\pi_\theta(y_w|x)}
{\pi_{ref}(y_w|x)}
\]

This compares how likely the policy is to generate the chosen response against how likely the reference model is to generate it.

Example: reference probability = 0.20, policy probability = 0.40.

\[
\frac{0.40}{0.20}=2
\]

The policy assigns twice as much probability to the chosen response as the reference model.

### Part B: Rejected-response ratio

Suppose reference probability = 0.40 and policy probability = 0.20.

\[
\frac{0.20}{0.40}=0.5
\]

The policy assigns half as much probability to the rejected response as the reference model.

DPO wants to increase the chosen response's relative likelihood and decrease the rejected response's relative likelihood.

### Part C: Logarithms

For the example:

\[
\log(2)\approx0.693,\qquad
\log(0.5)\approx-0.693
\]

Subtract the rejected term from the chosen term:

\[
0.693-(-0.693)=1.386
\]

This is a positive margin in favor of the chosen response.

### Part D: Sigmoid

The sigmoid function maps a number to a value between 0 and 1:

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

Examples:

| Input | Sigmoid output |
|---:|---:|
| -2 | 0.119 |
| -1 | 0.269 |
| 0 | 0.500 |
| 1 | 0.731 |
| 2 | 0.881 |

DPO applies sigmoid to the preference margin. The loss encourages this value to become large, meaning the policy increasingly favors the chosen response relative to the rejected response.

### Part E: Negative log

The loss contains:

\[
-\log\sigma(z)
\]

Training minimizes loss. A larger margin produces a larger sigmoid output and therefore a smaller negative log loss. This encourages the policy to favor the chosen response.

## 7. What does beta (\(\beta\)) do?

Beta is a hyperparameter controlling the strength of the reference-related constraint.

As a broad intuition:
- Larger \(\beta\): The objective is more sensitive to deviations relative to the reference model.
- Smaller \(\beta\): The objective generally allows more freedom to move away from the reference model.

Its practical effect depends on the model, dataset, and training setup.

## 8. Complete numerical example

Suppose:

| Model | Chosen response | Rejected response |
|---|---:|---:|
| Reference model | 0.20 | 0.40 |
| Policy model | 0.40 | 0.20 |

Chosen log ratio:

\[
\log\frac{0.40}{0.20}=\log(2)\approx0.693
\]

Rejected log ratio:

\[
\log\frac{0.20}{0.40}=\log(0.5)\approx-0.693
\]

Difference:

\[
0.693-(-0.693)=1.386
\]

Assume \(\beta=0.1\):

\[
z=0.1\times1.386=0.1386
\]

Apply sigmoid:

\[
\sigma(0.1386)\approx0.5346
\]

Calculate loss:

\[
L=-\log(0.5346)\approx0.626
\]

This is an illustrative calculation using simplified response probabilities. Real DPO training uses model-computed sequence log probabilities.

## 9. How does an LLM calculate response probability?

An LLM generates a response one token at a time. For a response with \(T\) tokens:

\[
P(y|x)=\prod_{t=1}^{T}P(y_t|x,y_{<t})
\]

Where:
- \(y\): Complete response.
- \(T\): Number of response tokens.
- \(y_t\): Token at position \(t\).
- \(y_{<t}\): Earlier response tokens.

We usually use log probabilities:

\[
\log P(y|x)=
\sum_{t=1}^{T}\log P(y_t|x,y_{<t})
\]

DPO compares sequence log probabilities for chosen and rejected responses. In practical implementations, the prompt provides context, while response-token log probabilities contribute to the response score.

## 10. Does DPO really avoid reward models?

Yes. Standard DPO does not require a separately trained reward model. However, it remains mathematically connected to reward optimization.

The original DPO formulation expresses an implicit reward as:

\[
r(x,y)=
\beta\log
\frac{\pi_\theta(y|x)}
{\pi_{ref}(y|x)}
+
\beta\log Z(x)
\]

Where:
- \(r(x,y)\): Implicit reward for a response.
- \(\pi_\theta\): Current policy.
- \(\pi_{ref}\): Reference policy.
- \(Z(x)\): Normalization term depending on the prompt.
- \(\beta\): Controls the relationship between reward and policy deviation.

The key point: DPO learns directly from preference comparisons without separately training a reward model. The policy/reference probability ratio acts as an implicit reward signal.

## 11. DPO vs PPO-based RLHF

| Aspect | PPO-based RLHF | DPO |
|---|---|---|
| Preference data | Yes | Yes |
| Separate reward model | Typically yes | Not in standard DPO |
| PPO training loop | Yes | No |
| Reference model | Commonly used | Used |
| Main training signal | Reward-model score | Chosen vs rejected comparison |
| Training setup | More moving parts | Generally simpler |
| Data use | Preference data plus generated rollouts during RL | Can train on a fixed preference dataset |

DPO is not automatically better than PPO. Results depend on preference-data quality, model, task, hyperparameters, and whether fresh online feedback or exploration is useful.

DPO is also not ordinary supervised fine-tuning: it learns from the contrast between preferred and rejected responses.

## 12. Advantages and limitations

**Advantages**
- No separately trained reward model is needed in standard DPO.
- No PPO loop is required.
- Can train directly from fixed preference datasets.
- Generally simpler than classic PPO-based RLHF.
- Highly relevant to LLM alignment and post-training.

**Limitations**
- Depends heavily on preference-label quality.
- Biased or inconsistent preferences can teach undesirable behavior.
- Can overfit to the preference dataset.
- Does not automatically solve every alignment or reasoning problem.
- Standard offline DPO does not continuously collect fresh feedback during optimization.

## 13. Where DPO fits in LLM post-training

A typical setup has an SFT model and a preference dataset containing prompts, chosen responses, and rejected responses. DPO fine-tunes the policy using these comparisons.

Potential applications:
- Clearer technical explanations.
- Better code generation.
- More reliable instruction following.
- More helpful research summaries.
- Fewer unsupported claims.

## 14. DPO key takeaways

1. DPO means **Direct Preference Optimization**.
2. It is a preference-optimization method for LLM post-training.
3. It learns from chosen and rejected responses.
4. It commonly starts from an SFT model.
5. It uses a trainable policy model and a frozen reference model.
6. It directly optimizes the policy using a preference-based loss.
7. Standard DPO does not require a separately trained reward model.
8. It does not use a PPO training loop.
9. It uses log probability ratios to compare policy and reference models.
10. It is mathematically connected to reward optimization through an implicit reward.

---

# TRPO vs DPO: Important distinction

| Aspect | TRPO | DPO |
|---|---|---|
| Category | Policy optimization in RL | Preference optimization |
| Main training signal | Rewards and advantage estimates from environment interaction | Chosen and rejected response pairs |
| Main goal | Improve policy while restricting update size | Make policy prefer human-chosen responses |
| KL/reference role | Constrains change from old policy to new policy | Compares trainable policy against a reference policy |
| Separate reward model | Not a defining requirement | Not required in standard DPO |
| PPO loop | No; TRPO has its own constrained optimization procedure | No |
| LLM relevance | Important background to policy optimization | Directly relevant to preference-based LLM post-training |

**Remember:** TRPO's trust-region KL compares the old policy with a candidate new policy to control an update. DPO's reference model is usually a fixed starting model, and the policy/reference comparison is part of the preference objective. These are related ideas, but they are not the same training mechanism.

---

# Final revision checklist

## TRPO
- [ ] Why can a large policy update be harmful?
- [ ] What is a trust region?
- [ ] What does KL Divergence measure?
- [ ] What does the probability ratio represent?
- [ ] Why does TRPO need advantage estimates?
- [ ] What roles do the Fisher matrix, conjugate gradient, and line search play?
- [ ] How is TRPO different from PPO?
- [ ] How is TRPO's KL constraint different from reference-model KL in RLHF?

## DPO
- [ ] What is a preference dataset?
- [ ] What are chosen and rejected responses?
- [ ] What are the stages of traditional RLHF?
- [ ] Why was DPO introduced?
- [ ] What are the policy and reference models?
- [ ] What does each part of the DPO loss mean?
- [ ] Why does DPO use log probabilities and sigmoid?
- [ ] What does beta control?
- [ ] Why does standard DPO not need a separate reward model?
- [ ] How is DPO different from PPO-based RLHF?

## What comes next?

5. **Identity Preference Optimization (IPO)**
6. **Kahneman-Tversky Optimization (KTO)**
7. **Odds Ratio Preference Optimization (ORPO)**
8. **Group Relative Policy Optimization (GRPO)**
9. **REINFORCE Leave-One-Out (RLOO)**

Use these notes as a revision guide. The next methods build on preference optimization and policy optimization, but each has its own assumptions, objective, and training workflow.
