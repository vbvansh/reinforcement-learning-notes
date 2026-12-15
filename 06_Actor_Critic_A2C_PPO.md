# Reinforcement Learning Revision Notes

## Lesson 3: Actor-Critic and A2C \| Lesson 4: PPO and PPO-Clip

These notes explain the ideas from the basics, using simple language and
examples.

------------------------------------------------------------------------

# 1. Actor-Critic: why do we need it?

In REINFORCE, the agent usually waits until an episode finishes before
calculating the total return and updating its policy. This can make
learning slow, and the returns can have high variance: random events
later in an episode can make an earlier useful action look bad.

Actor-Critic addresses this by learning a policy and a value estimate
together.

## The Actor

The Actor is the policy. It chooses actions:

\[ `\pi`{=tex}\_`\theta`{=tex}(a`\mid `{=tex}s) \]

-   (s): current state
-   (a): action
-   (`\theta`{=tex}): policy parameters
-   (`\pi`{=tex}\_`\theta`{=tex}(a`\mid `{=tex}s)): probability of
    choosing action (a) in state (s)

For example, the Actor might choose "move left" with probability 0.3 and
"move right" with probability 0.7.

## The Critic

The Critic evaluates how good a state is. A basic Actor-Critic method
learns the state-value function:

\[ V\^`\pi`{=tex}(s)=`\mathbb{E}`{=tex}\_`\pi[G_t\mid S_t=s]`{=tex}\]

In simple language, this is the expected discounted future reward from
state (s), when following policy (`\pi`{=tex}).

Two value functions are important:

\[ V\^`\pi`{=tex}(s) `\quad `{=tex}`\text{and}`{=tex}
`\quad `{=tex}Q\^`\pi`{=tex}(s,a) \]

-   (V\^`\pi`{=tex}(s)): How good is being in this state?
-   (Q\^`\pi`{=tex}(s,a)): How good is taking this action in this state?

The basic version we study usually has a Critic that estimates
(V\^`\pi`{=tex}(s)).

## How they work together

1.  The agent observes state (s_t).
2.  The Actor selects action (a_t).
3.  The environment returns reward (r\_{t+1}) and next state (s\_{t+1}).
4.  The Critic evaluates the state.
5.  The Critic produces a learning signal.
6.  The Actor uses that signal to improve its policy.
7.  Both Actor and Critic update their parameters.

Remember: **Actor learns what to do; Critic learns how good a state
is.**

------------------------------------------------------------------------

# 2. TD Error

The Critic compares its old prediction with a new one-step estimate.

\[ `\boxed{\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t)}`{=tex} \]

-   (`\delta`{=tex}\_t): TD error
-   (r\_{t+1}): immediate reward
-   (`\gamma`{=tex}): discount factor
-   (V(s\_{t+1})): predicted value of next state
-   (V(s_t)): predicted value of current state

The TD target is:

\[ y_t=r\_{t+1}+`\gamma `{=tex}V(s\_{t+1}) \]

So, in simple terms:

\[
`\text{TD error}`{=tex}=`\text{new one-step estimate}`{=tex}-`\text{old prediction}`{=tex}
\]

### Example

Suppose reward = 5, discount factor = 0.9, next-state value = 20 and
current-state value = 15.

\[ `\delta`{=tex}\_t=5+(0.9`\times20`{=tex})-15=8 \]

The error is positive: the one-step estimate (23) is higher than the old
prediction (15).

If reward = 2, next-state value = 10 and current-state value = 15:

\[ `\delta`{=tex}\_t=2+(0.9`\times10`{=tex})-15=-4 \]

The error is negative: the one-step estimate is lower than the old
prediction.

-   Positive TD error: better than the Critic expected.
-   Negative TD error: worse than the Critic expected.
-   Zero: the one-step target matches the prediction.

**Terminal state:** If the transition ends the episode, there is no
future value to add. The target is just the immediate reward.

------------------------------------------------------------------------

# 3. Advantage

Advantage measures whether an action was better or worse than the
expected performance from that state.

\[ `\boxed{A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)}`{=tex} \]

Example: if (V(s)=20) and (Q(s,a)=30):

\[ A(s,a)=30-20=10 \]

The action was better than expected.

If (Q(s,a)=12), then Advantage is (-8): the action was worse than
expected.

-   Positive Advantage: encourage the Actor to choose the action more
    often.
-   Negative Advantage: discourage the Actor from choosing it.
-   Advantage near zero: the action was around the expected performance.

### Is TD error the same as Advantage?

Not exactly. True Advantage is (Q^`\pi`{=tex}(s,a)-V^`\pi`{=tex}(s)). A
basic one-step Actor-Critic often uses TD error as an estimate:

\[ `\boxed{A_t\approx\delta_t}`{=tex} \]

The one-step target (r\_{t+1}+`\gamma `{=tex}V(s\_{t+1})) estimates the
action value. Subtracting (V(s_t)) gives the TD error. It is an
estimate, not necessarily the exact Advantage.

------------------------------------------------------------------------

# 4. Actor and Critic losses

## Actor loss

A common loss to minimize is:

\[ `\boxed{L_{\text{actor}}=-\log\pi_\theta(a_t\mid s_t)A_t}`{=tex} \]

The negative sign is used because standard optimizers minimize loss,
while policy learning aims to maximize expected reward.

-   Positive Advantage: encourage the selected action's probability to
    increase.
-   Negative Advantage: encourage its probability to decrease.

## Critic loss

The Critic learns to predict the TD target:

\[ `\boxed{L_{\text{critic}}=(y_t-V(s_t))^2}`{=tex} \]

This is a squared prediction error, similar to mean squared error in
supervised learning.

If target = 23 and prediction = 15:

\[ L\_{`\text{critic}`{=tex}}=(23-15)\^2=64 \]

The Critic updates to reduce this error.

In practical code, Advantage and target values are commonly detached
where appropriate, so gradients do not flow through them into the wrong
part of the calculation.

------------------------------------------------------------------------

# 5. A2C: Advantage Actor-Critic

A2C is a synchronous Advantage Actor-Critic approach that commonly uses
several parallel copies of an environment.

Example with four environments:

1.  Run four copies of CartPole using the shared policy.
2.  Each environment collects a few steps.
3.  Gather the experiences from all environments.
4.  Calculate returns, Advantages and losses.
5.  Update the shared model.
6.  Collect the next batch using the updated model.

**Synchronous** means workers collect the batch and the model update
happens after the batch is gathered.

## A2C versus A3C

  -----------------------------------------------------------------------
  A2C                                 A3C
  ----------------------------------- -----------------------------------
  Advantage Actor-Critic              Asynchronous Advantage Actor-Critic

  Experiences collected in parallel   Experiences collected in parallel

  Updates are synchronized            Workers can update asynchronously

  Uses a combined batch for an update Workers can update shared
                                      parameters independently
  -----------------------------------------------------------------------

## n-step returns

A2C can use more than one reward before bootstrapping from a value
estimate.

For a three-step return:

\[
G_t^{(3)}=r\_{t+1}+`\gamma `{=tex}r\_{t+2}+`\gamma`{=tex}^2r\_{t+3}+`\gamma`{=tex}\^3V(s\_{t+3})
\]

Then:

\[ A_t=G_t\^{(3)}-V(s_t) \]

This is n-step bootstrapping. One-step uses one reward before using an
estimated future value; three-step uses three rewards.

## REINFORCE vs Actor-Critic vs A2C

  -----------------------------------------------------------------------
  Feature           REINFORCE         Actor-Critic      A2C
  ----------------- ----------------- ----------------- -----------------
  Learns a policy   Yes               Yes               Yes

  Critic            No                Yes               Yes

  Advantage         Optional baseline Commonly          Yes

  Typical learning  Complete return   TD/value estimate Often n-step
  signal                                                return

  Parallel          Not required      Not required      Commonly used
  environments                                          
  -----------------------------------------------------------------------

Actor-Critic can provide feedback without waiting for a full episode,
but depends on the quality of the Critic's estimates.

------------------------------------------------------------------------

# 6. PPO: Proximal Policy Optimization

## Why PPO?

Policy-gradient updates can sometimes change the policy too much in one
step. For example, an action's probability might jump from 60% to 99%.
Such a large change can make learning unstable.

PPO aims to improve the policy while keeping each update controlled.

-   Policy: strategy for choosing actions.
-   Optimization: improving that strategy.
-   Proximal: staying relatively close to the previous policy.

PPO is a policy-gradient algorithm and commonly uses an Actor-Critic
architecture.

## Old policy and new policy

The old policy collected the experience:

\[ `\pi`{=tex}\_{`\text{old}`{=tex}}(a`\mid `{=tex}s) \]

The new policy is currently being optimized:

\[ `\pi`{=tex}\_`\theta`{=tex}(a`\mid `{=tex}s) \]

PPO compares the new policy with the policy that generated the data.

## Probability ratio

\[
`\boxed{r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{old}}(a_t\mid s_t)}}`{=tex}
\]

-   (r_t(`\theta`{=tex})): probability ratio
-   (`\pi`{=tex}\_`\theta`{=tex}): new policy
-   (`\pi`{=tex}\_{`\text{old}`{=tex}}): old policy
-   (a_t): action actually selected
-   (s_t): state where it was selected

Example 1: old probability = 0.60, new probability = 0.72.

\[ r_t=0.72/0.60=1.2 \]

The new policy gives the action 1.2 times its old probability (a 20%
relative increase).

Example 2: old probability = 0.60, new probability = 0.30.

\[ r_t=0.30/0.60=0.5 \]

The new policy gives the action half its old probability.

-   Ratio = 1: unchanged probability.
-   Ratio above 1: probability increased.
-   Ratio below 1: probability decreased.

A ratio of 1.2 does not mean a probability of 120%. It means 1.2 times
the old probability.

## Ratio and Advantage

The basic surrogate objective is:

\[ `\boxed{L^{PG}(\theta)=r_t(\theta)A_t}`{=tex} \]

Advantage says whether the action was good or bad. The ratio says how
the new policy changed its probability.

If Advantage is +5 and ratio is 1.2:

\[ 1.2`\times5`{=tex}=6 \]

Increasing the probability of a good action improves the objective.

If Advantage is -5 and ratio is 0.8:

\[ 0.8`\times`{=tex}(-5)=-4 \]

Decreasing the probability of a bad action improves the objective
compared with the old value of -5.

But PPO does not want to reward excessively large changes. That is why
it clips the objective.

------------------------------------------------------------------------

# 7. PPO clipped objective

## What is clipping?

PPO uses a clipping parameter (`\epsilon`{=tex}). For example, if:

\[ `\epsilon=0.2`{=tex} \]

then the clipping interval is:

\[
1-`\epsilon`{=tex}`\leq `{=tex}r_t(`\theta`{=tex})`\leq1`{=tex}+`\epsilon`{=tex}
\]

or:

\[ `\boxed{0.8\leq r_t(\theta)\leq1.2}`{=tex} \]

Clipping limits the ratio used in the second part of the objective to
this interval.

**Important:** Clipping does not hard-force every ratio to remain inside
the interval. Ratios can still go outside it. PPO clips the objective's
ratio term, limiting the incentive for certain further policy changes.

## Main PPO-Clip formula

\[ `\boxed{
L^{CLIP}(\theta)=
\mathbb{E}_t
\left[
\min
\left(
r_t(\theta)A_t,\;
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t
\right)
\right]
}`{=tex} \]

Breakdown:

-   (r_t(`\theta`{=tex})): probability ratio
-   (A_t): Advantage
-   (`\epsilon`{=tex}): clipping parameter
-   (`\operatorname{clip}`{=tex}): restricts the ratio in the second
    expression to the interval
-   (`\min`{=tex}): chooses the smaller objective value
-   (`\mathbb{E}`{=tex}\_t): average over collected samples

The two expressions are:

1.  Normal objective: (r_t(`\theta`{=tex})A_t)
2.  Clipped objective:
    (`\operatorname{clip}`{=tex}(r_t(`\theta`{=tex}),1-`\epsilon`{=tex},1+`\epsilon`{=tex})A_t)

PPO takes the smaller value because the objective is maximized. This
prevents it from claiming an overly large improvement when the policy
has changed too much in a beneficial direction.

## Four clipping examples

Assume (`\epsilon=0.2`{=tex}), so the interval is 0.8 to 1.2.

### Case 1: Positive Advantage, ratio increases too much

\[ A_t=+5,`\quad `{=tex}r_t=1.5 \]

Normal objective:

\[ 1.5`\times5`{=tex}=7.5 \]

Clipped objective:

\[ 1.2`\times5`{=tex}=6 \]

PPO takes:

\[ `\min`{=tex}(7.5,6)=6 \]

It gives no extra credit for increasing the ratio from 1.2 to 1.5.

### Case 2: Negative Advantage, ratio decreases too much

\[ A_t=-5,`\quad `{=tex}r_t=0.5 \]

Normal objective:

\[ 0.5`\times`{=tex}(-5)=-2.5 \]

Clipped objective:

\[ 0.8`\times`{=tex}(-5)=-4 \]

PPO takes:

\[ `\min`{=tex}(-2.5,-4)=-4 \]

It does not give extra credit for pushing the probability down even
further in this direction.

### Case 3: Positive Advantage, reasonable increase

\[ A_t=+5,`\quad `{=tex}r_t=1.1 \]

The ratio is inside the interval. Both objective terms are:

\[ 1.1`\times5`{=tex}=5.5 \]

No clipping effect occurs.

### Case 4: Negative Advantage, reasonable decrease

\[ A_t=-5,`\quad `{=tex}r_t=0.9 \]

The ratio is inside the interval. Both terms are:

\[ 0.9`\times`{=tex}(-5)=-4.5 \]

No clipping effect occurs.

### Summary

  -----------------------------------------------------------------------
  Advantage               Ratio movement          PPO behaviour
  ----------------------- ----------------------- -----------------------
  Positive                Increases beyond upper  Stops rewarding further
                          limit                   increase

  Negative                Decreases below lower   Stops rewarding further
                          limit                   decrease

  Positive                Decreases               Does not clip this
                                                  direction

  Negative                Increases               Does not clip this
                                                  direction
  -----------------------------------------------------------------------

Clipping is a conservative objective: it limits the benefit of
excessively large changes in directions that would otherwise improve the
objective.

------------------------------------------------------------------------

# 8. Critic loss, entropy and PPO training

## Critic loss

The Critic predicts state value (V\_`\phi`{=tex}(s_t)) and learns to
match a target:

\[ L\^{VALUE}(`\phi`{=tex})=
`\mathbb{E}`{=tex}\_t\[(V\_`\phi`{=tex}(s_t)-V_t^{target})^2\] \]

Targets may be calculated using n-step returns or Generalized Advantage
Estimation (GAE).

## Entropy

Entropy measures how spread out the action probabilities are:

\[
H(`\pi`{=tex})=-`\sum`{=tex}\_a`\pi`{=tex}(a`\mid `{=tex}s)`\log`{=tex}`\pi`{=tex}(a`\mid `{=tex}s)
\]

-   Higher entropy: probabilities are more spread out; more exploration.
-   Lower entropy: the policy is more confident in fewer actions.

PPO often includes an entropy bonus to encourage exploration and reduce
premature certainty.

## Combined objective

One common maximization-style expression is:

\[ L^{TOTAL}=L^{CLIP}-c_1L\^{VALUE}+c_2H(`\pi`{=tex}) \]

-   (L\^{CLIP}): policy objective
-   (L\^{VALUE}): Critic's value prediction loss
-   (H(`\pi`{=tex})): entropy bonus
-   (c_1,c_2): coefficients controlling the contributions

When using an optimizer that minimizes loss, the signs are adjusted.

## Why multiple epochs?

PPO commonly:

1.  Collects a batch using the old policy.
2.  Calculates Advantage and targets.
3.  Splits the batch into mini-batches.
4.  Trains for several epochs on those samples.
5.  Collects fresh experience using the updated policy.

This gets more learning from each collected batch. PPO stores old action
probabilities because the experience came from the old policy.

PPO is generally **on-policy**: it reuses a batch for a limited number
of updates, then collects fresh experience rather than relying on an
indefinitely old replay buffer.

## PPO training cycle

1.  Initialize Actor and Critic.
2.  Collect experience using the current policy.
3.  Store states, actions, rewards, old action log-probabilities and
    value estimates.
4.  Calculate Advantage estimates and targets.
5.  Calculate new-to-old probability ratios.
6.  Calculate the clipped policy objective.
7.  Calculate value loss and optionally entropy bonus.
8.  Optimize over multiple mini-batches/epochs.
9.  Collect fresh experience using the updated policy.
10. Repeat.

------------------------------------------------------------------------

# 9. PPO in LLM post-training

PPO has been widely used in RLHF (Reinforcement Learning from Human
Feedback).

A simplified process:

1.  A prompt is given to a language model.
2.  The policy model generates a response token by token.
3.  A reward model scores the response based on learned human
    preferences.
4.  A value model estimates expected future rewards and helps calculate
    Advantage.
5.  PPO updates the policy to improve responses while controlling policy
    changes.

Practical RLHF systems often include:

-   **Policy model:** The language model being trained.
-   **Reward model:** Produces a learned reward signal from human
    preferences.
-   **Value model:** Estimates expected returns.
-   **Reference model:** Provides a reference distribution, often used
    with a KL-divergence penalty to discourage the policy from drifting
    too far from the original model.

The reference model and PPO's old policy are not necessarily the same.
They serve different purposes.

------------------------------------------------------------------------

# 10. Important comparisons and formulas

## REINFORCE vs Actor-Critic vs A2C vs PPO

  --------------------------------------------------------------------------
  Feature        REINFORCE      Actor-Critic   A2C            PPO
  -------------- -------------- -------------- -------------- --------------
  Direct policy  Yes            Yes            Yes            Yes
  learning                                                    

  Critic         No             Yes            Yes            Commonly

  Advantage      Optional       Commonly       Yes            Yes
                 baseline                                     

  Typical        Complete       TD/value       Often n-step   Often GAE
  learning       return         estimate       return         
  signal                                                      

  Parallel       Not required   Not required   Commonly       Commonly
  environments                                                possible

  Clipped policy No             Not            Not            Yes, PPO-Clip
  objective                     necessarily    necessarily    

  Multiple       Not typical    Depends        Depends        Commonly
  epochs per                                                  
  batch                                                       
  --------------------------------------------------------------------------

## Key formulas

  ---------------------------------------------------------------------------------------------------------------------------------------------------------------
  Concept                             Formula
  ----------------------------------- ---------------------------------------------------------------------------------------------------------------------------
  State value                         (V\^`\pi`{=tex}(s))

  Action value                        (Q\^`\pi`{=tex}(s,a))

  Advantage                           (A^`\pi`{=tex}(s,a)=Q^`\pi`{=tex}(s,a)-V\^`\pi`{=tex}(s))

  TD Error                            (`\delta`{=tex}*t=r*{t+1}+`\gamma `{=tex}V(s\_{t+1})-V(s_t))

  TD Target                           (y_t=r\_{t+1}+`\gamma `{=tex}V(s\_{t+1}))

  Actor loss                          (-`\log`{=tex}`\pi`{=tex}\_`\theta`{=tex}(a_t`\mid `{=tex}s_t)A_t)

  Critic loss                         ((y_t-V(s_t))\^2)

  PPO ratio                           (r_t(`\theta`{=tex})=`\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{old}}(a_t\mid s_t)}`{=tex})

  PPO-Clip                            (`\mathbb{E}`{=tex}\_t\[`\min`{=tex}(r_tA_t,`\operatorname{clip}`{=tex}(r_t,1-`\epsilon`{=tex},1+`\epsilon`{=tex})A_t)\])
  ---------------------------------------------------------------------------------------------------------------------------------------------------------------

## Revision checklist

-   [ ] Why REINFORCE can have high variance.
-   [ ] What Actor and Critic do.
-   [ ] Difference between (V(s)) and (Q(s,a)).
-   [ ] What TD error measures.
-   [ ] What Advantage means.
-   [ ] Why TD error can estimate Advantage.
-   [ ] How Actor and Critic losses work.
-   [ ] What synchronous means in A2C.
-   [ ] Difference between A2C and A3C.
-   [ ] Why PPO keeps the old policy probabilities.
-   [ ] How to calculate the probability ratio.
-   [ ] What clipping does and does not guarantee.
-   [ ] Why PPO uses the minimum of two objective terms.
-   [ ] Why PPO reuses a batch for multiple epochs.
-   [ ] What entropy encourages.
-   [ ] How PPO is used in simplified RLHF.

------------------------------------------------------------------------

# 11. What important RL concepts are left?

This is a suggested roadmap for continuing beyond these lessons.

## A. Finish the PPO foundations

1.  **Generalized Advantage Estimation (GAE):** Estimates Advantage by
    combining multiple TD errors. Very important for PPO.
2.  **PPO implementation from scratch:** Implement the algorithm in
    PyTorch and train it on CartPole or another small environment.
3.  **Trust Region Policy Optimization (TRPO):** An earlier
    policy-optimization method that explicitly constrains policy
    changes. It helps explain the motivation behind PPO.
4.  **KL divergence:** Measures how different two probability
    distributions are. Important for PPO diagnostics and LLM
    post-training.
5.  **Exploration and entropy:** Understand exploration, exploitation,
    entropy bonuses and premature convergence in more depth.

## B. Value-based and off-policy algorithms

6.  **Deep Q-Network (DQN):** Combines Q-learning with neural networks.
7.  **Experience replay:** Stores old transitions and samples them for
    training.
8.  **Target networks:** Stabilize learning in DQN by using a slowly
    updated target network.
9.  **Double DQN and Dueling DQN:** Improvements to basic DQN.
10. **Off-policy vs on-policy learning:** Understand why an algorithm
    can learn from data generated by a different policy.
11. **Importance sampling:** Corrects for differences between the policy
    that generated data and the policy being evaluated or trained.

## C. Continuous-control algorithms

12. **DDPG:** An off-policy Actor-Critic algorithm for continuous
    actions.
13. **TD3:** Improves DDPG and reduces some sources of overestimation
    and instability.
14. **SAC (Soft Actor-Critic):** An off-policy algorithm that includes
    entropy in its objective to encourage exploration.

## D. Preference learning and LLM post-training

15. **Supervised Fine-Tuning (SFT):** A common starting stage for
    adapting a pretrained language model using demonstrations.
16. **Reward Models:** Learn to score outputs using preference
    comparisons.
17. **RLHF:** Uses human preferences, often through a reward model, to
    further train a language model.
18. **DPO (Direct Preference Optimization):** Learns directly from
    preferred and rejected response pairs without running the usual
    online PPO-style RL loop or training a separate reward model in the
    standard formulation.
19. **IPO (Identity Preference Optimization):** A related
    preference-optimization method with a different objective.
20. **KTO (Kahneman-Tversky Optimization):** Learns from
    desirable/undesirable feedback and can use feedback that is not
    necessarily organized into pairs.
21. **ORPO (Odds Ratio Preference Optimization):** Combines supervised
    fine-tuning and a preference-oriented objective.
22. **GRPO (Group Relative Policy Optimization):** Uses a group of
    sampled responses for a prompt and compares their rewards within
    that group to form relative learning signals. It is associated with
    recent reasoning-model training.
23. **RLOO (REINFORCE Leave-One-Out):** A policy-gradient approach that
    uses other samples in a group as a baseline.
24. **Reward hacking and reward-model overoptimization:** Understand how
    a model can exploit weaknesses in its reward signal.
25. **KL regularization and reference policies:** Understand why
    post-training methods often constrain changes relative to a
    reference model.

## E. Deeper RL foundations

26. **Model-based RL:** Learn or use a model of the environment to plan.
27. **Planning and model predictive control:** Use predicted future
    outcomes to choose actions.
28. **Hierarchical RL:** Learn higher-level skills or options that
    combine multiple actions.
29. **Offline RL:** Learn from a fixed dataset without continuously
    interacting with the environment.
30. **Exploration strategies:** Epsilon-greedy, entropy-based
    exploration, curiosity and intrinsic rewards.
31. **Multi-agent RL:** Learn when multiple agents interact and affect
    each other's outcomes.
32. **RL evaluation:** Understand seeds, multiple runs, reward curves,
    confidence intervals and reproducibility.

## Suggested order for your next learning steps

A practical order, especially if your goal includes LLM post-training:

1.  GAE
2.  PPO implementation from scratch
3.  KL divergence and TRPO
4.  DQN and the on-policy/off-policy distinction
5.  DDPG, TD3 and SAC (understand their main ideas)
6.  SFT and reward models
7.  RLHF with PPO
8.  DPO, IPO, KTO and ORPO
9.  GRPO and RLOO
10. Reward hacking, KL control and evaluation

### Important distinction: DPO vs GRPO

They are related to preference-based model training, but they are not
the same kind of method.

-   **DPO:** A preference-optimization method. It trains on preferred
    and rejected responses directly, without the usual online RL
    rollout-and-reward-model loop.
-   **GRPO:** An RL optimization approach. It samples multiple responses
    for a prompt, scores them, and uses relative rewards within the
    group to guide policy updates.

Both are important to understand in modern LLM post-training, but
learning PPO, Advantage, probability ratios and KL divergence first will
make them much easier to understand.
