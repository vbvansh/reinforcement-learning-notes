# Reinforcement Learning: Policy Gradients and REINFORCE

## Revision Notes --- Lessons 1 and 2

These notes explain the ideas from the beginning, using simple language.
They are designed for revision, so the important concepts, formulas,
examples, and code patterns are collected in one place.

------------------------------------------------------------------------

# Part A --- Lesson 1: Policy Gradients

## 1. Quick recap: How does Reinforcement Learning work?

In Reinforcement Learning (RL), an **agent** learns by interacting with
an **environment**.

The basic terms are:

-   **Agent:** The learner or decision-maker.
-   **Environment:** The world in which the agent operates.
-   **State:** The current situation of the agent.
-   **Action:** Something the agent can do.
-   **Reward:** Feedback from the environment after an action.
-   **Episode:** One complete run of a task, from its start until it
    finishes.
-   **Return:** The total future reward collected from a particular time
    step, often with discounting.

Example: A robot moves through a maze. Its state describes where it is,
its actions are movements, and rewards tell it whether its behaviour is
useful.

## 2. What is a policy?

A **policy** is the agent's decision-making strategy. It tells the agent
which action to take in a given state.

There are two common types.

### 2.1 Deterministic policy

A deterministic policy always chooses the same action for the same
state.

\[ a = `\pi`{=tex}(s) \]

For example, whenever the robot sees an obstacle on its right, it moves
left.

### 2.2 Stochastic policy

A stochastic policy gives probabilities to possible actions.

\[ `\pi`{=tex}(a`\mid `{=tex}s)=P(A=a`\mid `{=tex}S=s) \]

For example, in a particular state:

  Action         Probability
  ------------ -------------
  Move Up                60%
  Move Down              10%
  Move Left              20%
  Move Right             10%

The agent samples an action using these probabilities. It may choose Up
most often, but it can sometimes choose another action.

**Remember:** A deterministic policy selects an action directly. A
stochastic policy describes a probability distribution over actions.

## 3. Value-based learning vs policy-based learning

There are two broad approaches to learning in RL.

### 3.1 Value-based learning

The agent learns how valuable a state or action is. It then uses those
values to choose an action.

For example:

  Action     Q-value
  -------- ---------
  Up              10
  Down            -5
  Left             3
  Right            1

A simple value-based agent might choose Up because it has the highest
Q-value.

Examples: **Q-learning** and **DQN**.

### 3.2 Policy-based learning

The agent learns its action-selection strategy directly.

For example, its policy might change from:

  Action     Initial probability
  -------- ---------------------
  Up                         25%
  Down                       25%
  Left                       25%
  Right                      25%

to:

  Action     Improved probability
  -------- ----------------------
  Up                          80%
  Down                         5%
  Left                        10%
  Right                        5%

The agent has learned to select Up more often in that state.

**Main difference:**

-   Value-based: Learn how good actions are, then choose.
-   Policy-based: Learn directly how likely each action should be.

Actor-Critic methods combine a policy (Actor) with value estimation
(Critic).

## 4. Policy parameters ((`\theta`{=tex}))

In a simple example, we could manually set action probabilities. In real
applications, we want the agent to learn them.

A policy is often represented by a neural network. Its trainable weights
and biases are called its **parameters**.

We use the symbol:

\[ `\theta `{=tex}=
\[`\theta`{=tex}\_1,`\theta`{=tex}\_2,`\ldots`{=tex},`\theta`{=tex}\_n\]
\]

The parameters control the policy's output. Changing them changes the
action probabilities.

For example, a neural network can:

1.  Receive the current state as input.
2.  Process it through hidden layers.
3.  Produce a score for each possible action.
4.  Convert those scores into probabilities.

**Important:** (`\theta`{=tex}) represents the trainable parameters of
the policy. It is not the policy itself.

## 5. What is Softmax?

Softmax converts a group of scores into probabilities that add up to 1.

\[ P(a_i)=`\frac{e^{\theta_i}}{\sum_j e^{\theta_j}}`{=tex} \]

Suppose the scores are:

  Action     Score
  -------- -------
  Up             2
  Down           1
  Left           0
  Right          0

The approximate Softmax probabilities are:

  Action     Probability
  -------- -------------
  Up               61.0%
  Down             22.4%
  Left              8.3%
  Right             8.3%

A higher score generally gives an action a higher probability.

In a neural network, the scores before Softmax are often called
**logits**.

## 6. What is a gradient?

A gradient tells us how a function changes when its input parameters
change.

For a function with one input, the gradient is its derivative.

Example:

\[ f(x)=x\^2 \]

Its derivative is:

\[ `\frac{df}{dx}`{=tex}=2x \]

At (x=3), the derivative is 6. This positive value tells us that
increasing (x) slightly will increase the function near that point.

For several parameters, the gradient is a collection of derivatives, one
for each parameter.

In policy learning, we want to know how changing the policy parameters
affects the expected reward.

We write:

\[ `\nabla`{=tex}\_`\theta `{=tex}J(`\theta`{=tex}) \]

where:

-   (J(`\theta`{=tex})) is the expected return of the policy.
-   (`\theta`{=tex}) represents the policy parameters.
-   (`\nabla`{=tex}\_`\theta`{=tex}) means the gradient with respect to
    those parameters.

## 7. What is Gradient Ascent?

Gradient Ascent updates parameters in a direction that increases an
objective.

\[ `\boxed{\theta_{\text{new}}=
\theta_{\text{old}}+\alpha\nabla_\theta J(\theta)}`{=tex} \]

Here:

-   (`\theta`{=tex}\_{`\text{new}`{=tex}}): Updated parameters.
-   (`\theta`{=tex}\_{`\text{old}`{=tex}}): Previous parameters.
-   (`\alpha`{=tex}): Learning rate.
-   (`\nabla`{=tex}\_`\theta `{=tex}J(`\theta`{=tex})): Gradient of the
    objective.

### Numerical example

Suppose:

\[ `\theta`{=tex}*{`\text{old}`{=tex}}=2,`\quad`{=tex}
`\alpha=0.1`{=tex},`\quad`{=tex}
`\nabla`{=tex}*`\theta `{=tex}J(`\theta`{=tex})=4 \]

Then:

\[ `\theta`{=tex}\_{`\text{new}`{=tex}}=2+0.1(4)=2.4 \]

The parameter increases from 2 to 2.4.

The **learning rate** controls the size of each update:

-   Too small: Learning may be slow.
-   Too large: Updates may be too aggressive or unstable.
-   A suitable value: More controlled updates.

**Gradient Ascent** maximises an objective by adding the gradient.
**Gradient Descent** minimises an objective by subtracting the gradient.

In code, optimisers such as Adam usually perform gradient descent. We
can therefore minimise the negative of an objective that we want to
maximise.

## 8. Return and expected return

### 8.1 Return

Return is the total future reward from a particular time step.

The discounted return is:

\[ G_t=r\_{t+1}+`\gamma `{=tex}r\_{t+2}
+`\gamma`{=tex}\^2r\_{t+3}+`\cdots`{=tex} \]

It can also be calculated recursively:

\[ `\boxed{G_t=r_{t+1}+\gamma G_{t+1}}`{=tex} \]

where:

-   (G_t): Return from time step (t).
-   (r\_{t+1}): Next reward.
-   (`\gamma`{=tex}): Discount factor, usually between 0 and 1.

A discount factor gives less weight to rewards that arrive further in
the future.

### 8.2 Expected return

A stochastic policy can produce different results on different runs.
Expected return is the average return we expect when following that
policy.

\[ `\boxed{J(\theta)=\mathbb{E}_{\pi_\theta}[G]}`{=tex} \]

The main objective of policy optimisation is:

\[ `\boxed{\max_\theta J(\theta)}`{=tex} \]

In simple language: Find policy parameters that give the agent the
highest expected return.

## 9. What are Policy Gradients?

**Policy Gradient methods directly adjust the policy parameters to
increase the expected return.**

Instead of first learning action values and then selecting an action,
they optimise the policy itself.

The central idea is:

1.  The policy selects actions.
2.  The agent receives rewards.
3.  We estimate how the policy parameters affected the outcomes.
4.  We update the parameters to improve future performance.

Policy Gradient methods commonly use stochastic policies, although
deterministic policy-gradient methods also exist.

## 10. Policy Gradient Theorem

A commonly used form of the Policy Gradient Theorem is:

\[ `\boxed{
\nabla_\theta J(\theta)=
\mathbb{E}_{\pi_\theta}
\left[
\nabla_\theta\log\pi_\theta(a\mid s)
Q^{\pi_\theta}(s,a)
\right]
}`{=tex} \]

Understand each part:

  ------------------------------------------------------------------------------------------------
  Symbol                                                       Meaning
  ------------------------------------------------------------ -----------------------------------
  (J(`\theta`{=tex}))                                          Expected return

  (`\theta`{=tex})                                             Policy parameters

  (`\pi`{=tex}\_`\theta`{=tex}(a`\mid `{=tex}s))               Probability of choosing action (a)
                                                               in state (s)

  (`\log`{=tex}`\pi`{=tex}\_`\theta`{=tex}(a`\mid `{=tex}s))   Log probability of that action

  (Q\^`\pi`{=tex}(s,a))                                        Expected return after taking action
                                                               (a) in state (s), then following
                                                               policy (`\pi`{=tex})

  (`\mathbb{E}`{=tex})                                         Average over possible experiences
  ------------------------------------------------------------------------------------------------

The important intuition is:

-   If an action has a high expected return, the update generally
    encourages the policy to choose it more often.
-   If an action has a low expected return, its contribution can
    discourage the policy from choosing it.

The theorem gives the mathematical foundation for estimating how to
improve the policy.

### Why use log probability?

We use (`\log`{=tex}`\pi`{=tex}\_`\theta`{=tex}(a`\mid `{=tex}s))
because it makes the policy-gradient derivation and calculation
convenient.

In PyTorch, we often see:

``` python
log_prob = distribution.log_prob(action)
```

This stores the log probability of the selected action.

## 11. How Policy Gradients work: the full cycle

1.  Initialise a policy, often a neural network with parameters
    (`\theta`{=tex}).
2.  Observe the current state.
3.  Use the policy to select an action.
4.  Receive a reward and move to the next state.
5.  Collect experience.
6.  Estimate the learning signal, such as return or advantage.
7.  Calculate gradients.
8.  Update the policy parameters.
9.  Repeat.

## 12. Advantages and limitations of Policy Gradients

### Advantages

-   They optimise the policy directly.
-   They naturally support stochastic action selection.
-   They can handle continuous actions, depending on the policy
    distribution.
-   Neural networks can represent complex policies.

### Limitations

-   Gradient estimates can have high variance.
-   Some methods require many environment interactions.
-   Training can be sensitive to the learning rate and update size.
-   Gradient-based optimisation does not guarantee finding the globally
    best policy.

------------------------------------------------------------------------

# Part B --- Lesson 2: REINFORCE

## 13. What is REINFORCE?

**REINFORCE is a specific Policy Gradient algorithm.**

It learns a policy using rewards collected from sampled episodes.

The basic process is:

1.  Run an episode using the current policy.
2.  Collect states, actions and rewards.
3.  Calculate the return from every time step.
4.  Use the returns to estimate the policy gradient.
5.  Update the policy.
6.  Repeat.

REINFORCE is a **Monte Carlo policy-gradient algorithm**.

## 14. What does Monte Carlo mean in RL?

Monte Carlo methods learn from actual sampled outcomes.

In episodic RL, they use complete episodes to calculate returns.

Example:

  Episode     Total return
  --------- --------------
  1                     12
  2                     15
  3                     10
  4                     18
  5                     20

The average return is:

\[ `\frac{12+15+10+18+20}{5}`{=tex}=15 \]

This is an estimate based on five sampled episodes.

Standard episodic REINFORCE generally waits until an episode finishes so
that it can calculate the returns used in its update.

## 15. What is an episode?

An episode is one complete run of a task, from its initial state until
it reaches a terminal state.

Example: A robot starts in a maze, moves through it, and reaches the
goal. That complete run is one episode.

An episode contains a sequence of states, actions and rewards.

This sequence is called a **trajectory**:

\[ `\tau`{=tex}=(s_0,a_0,r_1,s_1,a_1,r_2,`\ldots`{=tex}) \]

A trajectory is simply the experience collected during a run.

## 16. Why was REINFORCE introduced?

The Policy Gradient Theorem contains an action-value term:

\[ Q\^`\pi`{=tex}(s,a) \]

This is the expected future return after taking action (a) in state (s)
and then following policy (`\pi`{=tex}).

In practice, we may not know this value.

REINFORCE estimates it using actual returns collected from episodes.

Instead of needing the exact expected action value, it uses a sampled
return (G_t) as an estimate.

This gives us a practical way to calculate policy-gradient updates from
experience.

## 17. How REINFORCE works step by step

### Step 1: Collect an episode

The agent follows its current policy and records:

-   States.
-   Actions.
-   Rewards.
-   Log probabilities of selected actions.

For example:

  Time step   Action         Reward
  ----------- ------------ --------
  0           Move Right         -1
  1           Move Up            +2
  2           Move Up           +10

### Step 2: Calculate returns

Assume:

\[ `\gamma=0.9`{=tex} \]

Calculate the return backwards, starting from the final reward.

At time step 2:

\[ G_2=10 \]

At time step 1:

\[ G_1=2+0.9(10)=11 \]

At time step 0:

\[ G_0=-1+0.9(2)+0.9\^2(10) \]

\[ G_0=-1+1.8+8.1=8.9 \]

Final table:

  Time step   Action         Immediate reward   Return
  ----------- ------------ ------------------ --------
  0           Move Right                   -1      8.9
  1           Move Up                      +2       11
  2           Move Up                     +10       10

Notice that the first action received an immediate reward of -1, but its
total future return was 8.9. This is because it was followed by actions
that led to positive rewards.

### Step 3: Calculate the policy gradient

The Policy Gradient Theorem uses the expected action value. REINFORCE
replaces that value with the sampled return.

Its gradient estimate is:

\[ `\boxed{
\nabla_\theta J(\theta)\approx
\sum_{t=0}^{T-1}
G_t\nabla_\theta
\log\pi_\theta(a_t\mid s_t)
}`{=tex} \]

Understand the terms:

  Term                                                 Meaning
  ---------------------------------------------------- --------------------------------------------
  (G_t)                                                Sampled return from time step (t)
  (a_t)                                                Action selected
  (s_t)                                                State in which the action was selected
  (`\pi`{=tex}\_`\theta`{=tex}(a_t`\mid `{=tex}s_t))   Probability of selecting that action
  (`\log`{=tex})                                       Natural logarithm
  (`\nabla`{=tex}\_`\theta`{=tex})                     Gradient with respect to policy parameters

The return tells us how good the outcome was. The log-probability
gradient tells us how the parameters affect the likelihood of the
selected action.

Together, they provide a learning signal for updating the policy.

### Step 4: Update the policy

Using Gradient Ascent:

\[ `\boxed{
\theta\leftarrow\theta+
\alpha\sum_{t=0}^{T-1}
G_t\nabla_\theta
\log\pi_\theta(a_t\mid s_t)
}`{=tex} \]

Actions associated with higher returns receive more encouragement in the
update. The exact direction and size of each parameter change depend on
the gradient.

## 18. Numerical example of a REINFORCE update

Suppose:

\[ G_t=10 \]

\[
`\nabla`{=tex}*`\theta`{=tex}`\log`{=tex}`\pi`{=tex}*`\theta`{=tex}(a_t`\mid `{=tex}s_t)=0.5
\]

\[ `\alpha=0.1`{=tex} \]

The update is:

\[ `\theta`{=tex}*{`\text{new}`{=tex}}=
`\theta`{=tex}*{`\text{old}`{=tex}}+`\alpha `{=tex}G_t
`\nabla`{=tex}*`\theta`{=tex}`\log`{=tex}`\pi`{=tex}*`\theta`{=tex}(a_t`\mid `{=tex}s_t)
\]

Substitute the values:

\[ `\theta`{=tex}*{`\text{new}`{=tex}}=
`\theta`{=tex}*{`\text{old}`{=tex}}+0.1(10)(0.5) \]

\[ `\boxed{\theta_{\text{new}}=\theta_{\text{old}}+0.5}`{=tex} \]

The parameter increases by 0.5 in this simplified example.

In a real neural network, there are many parameters, so the gradient is
a vector.

## 19. Why is REINFORCE an On-Policy algorithm?

An on-policy algorithm learns using experience collected by the policy
it is currently improving.

In REINFORCE:

1.  Policy version 1 collects an episode.
2.  The agent uses that episode to update the policy.
3.  Policy version 2 collects new experience.
4.  The agent updates the policy again.

The policy being trained is also the policy used to generate the
experience.

## 20. Limitations of REINFORCE

### 20.1 High variance

Different episodes can produce very different returns.

Example:

  Episode     Total return
  --------- --------------
  1                     10
  2                     50
  3                    -20
  4                     40
  5                    -10

These different outcomes can produce inconsistent gradient estimates.

This is called **high variance**.

In simple language, the learning signal can change a lot from one
episode to another, making training unstable.

### 20.2 Needs complete episodes

Standard episodic REINFORCE waits until the episode ends before
calculating returns and updating the policy.

If episodes are very long, this can delay learning updates.

### 20.3 Sample inefficiency

REINFORCE may require many interactions with the environment to learn a
good policy.

This can be expensive in real-world environments, such as physical
robots.

### 20.4 No learned value function in basic REINFORCE

Basic REINFORCE directly uses sampled returns. It does not need a
separate network to estimate state values.

This keeps the algorithm relatively simple, but it also means it lacks a
learned value baseline to help reduce variance.

This limitation motivates Actor-Critic methods.

## 21. What is a baseline?

A baseline is a reference value that we subtract from the return.

The policy-gradient estimate becomes:

\[ `\boxed{
\nabla_\theta J(\theta)=
\mathbb{E}
\left[
(G_t-b(s_t))
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right]
}`{=tex} \]

Here:

-   (G_t): Actual sampled return.
-   (b(s_t)): Baseline for the current state.
-   (G_t-b(s_t)): Return compared with the baseline.

A baseline helps answer:

**Did this action perform better or worse than expected?**

### Example

Suppose the expected return (baseline) is 10.

If the actual return is 15:

\[ 15-10=+5 \]

The outcome was better than expected.

If the actual return is 6:

\[ 6-10=-4 \]

The outcome was worse than expected.

## 22. What is Advantage?

The difference between the return and the baseline is called the
advantage.

\[ `\boxed{A_t=G_t-b(s_t)}`{=tex} \]

Advantage tells us how much better or worse an action performed compared
with the reference value.

-   Positive advantage: Better than expected.
-   Negative advantage: Worse than expected.
-   Zero advantage: About as good as expected.

A state-dependent baseline that does not depend on the selected action
can reduce gradient variance without changing the expected policy
gradient.

This idea is important for understanding Actor-Critic and A2C.

## 23. REINFORCE loss in PyTorch

The REINFORCE objective is to maximise:

\[ `\sum`{=tex}*t
G_t`\log`{=tex}`\pi`{=tex}*`\theta`{=tex}(a_t`\mid `{=tex}s_t) \]

However, standard PyTorch optimisers minimise a loss.

So we use the negative:

\[ `\boxed{
L(\theta)=-
\sum_t G_t\log\pi_\theta(a_t\mid s_t)
}`{=tex} \]

This is why REINFORCE code often contains a negative sign.

### Important code pattern

``` python
loss = -torch.stack([
    log_prob * G
    for log_prob, G in zip(log_probs, returns)
]).sum()

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

What each line does:

-   `log_prob`: Log probability of the action selected.
-   `G`: Return associated with that action.
-   `loss`: Negative REINFORCE objective.
-   `zero_grad()`: Clears old gradients.
-   `backward()`: Calculates gradients using backpropagation.
-   `step()`: Updates the neural network parameters.

## 24. REINFORCE with CartPole: Understanding the implementation

CartPole is a simple RL environment in which an agent must balance a
pole on a moving cart.

The agent has two possible actions:

-   Move Left.
-   Move Right.

The environment state contains four values:

1.  Cart position.
2.  Cart velocity.
3.  Pole angle.
4.  Pole angular velocity.

A policy neural network receives these four values and produces
probabilities for the two actions.

The main code structure is:

``` python
# Get action probabilities
probabilities = policy(state_tensor)

# Create a categorical distribution
distribution = torch.distributions.Categorical(
    probabilities
)

# Sample an action
action = distribution.sample()

# Store selected action's log probability
log_probs.append(
    distribution.log_prob(action)
)

# Collect reward from environment
next_state, reward, terminated, truncated, info = (
    env.step(action.item())
)
```

After the episode ends:

``` python
# Calculate returns
returns = calculate_returns(rewards)

# Calculate REINFORCE loss
loss = -torch.stack([
    log_prob * G
    for log_prob, G in zip(log_probs, returns)
]).sum()

# Update the policy
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

This is the basic REINFORCE training process.

### Note about return normalisation

A common educational implementation normalises returns within an
episode:

``` python
returns = (
    returns - returns.mean()
) / (returns.std(unbiased=False) + 1e-8)
```

This can help stabilise training, but it is an additional practical
technique. It is not required by the basic REINFORCE algorithm.

------------------------------------------------------------------------

# Part C --- Important Comparisons

## 25. Policy Gradients vs REINFORCE

  -----------------------------------------------------------------------
  Policy Gradients                    REINFORCE
  ----------------------------------- -----------------------------------
  A family of methods                 A specific algorithm

  Provides the mathematical framework Uses sampled returns to estimate
                                      gradients

  Can use different gradient          Uses complete sampled episodes in
  estimators                          its standard form

  Includes REINFORCE and PPO          One member of the Policy Gradient
                                      family
  -----------------------------------------------------------------------

## 26. Deterministic vs stochastic policies

  -------------------------------------------------------------------------------------------
  Deterministic policy                Stochastic policy
  ----------------------------------- -------------------------------------------------------
  Selects a specific action for a     Assigns probabilities to actions
  state                               

  Same state gives the same action    Same state can produce different sampled actions

  (a=`\pi`{=tex}(s))                  (`\pi`{=tex}(a`\mid `{=tex}s)=P(A=a`\mid `{=tex}S=s))
  -------------------------------------------------------------------------------------------

## 27. Gradient Ascent vs Gradient Descent

  -----------------------------------------------------------------------
  Gradient Ascent                     Gradient Descent
  ----------------------------------- -----------------------------------
  Maximises an objective              Minimises an objective

  Adds the gradient                   Subtracts the gradient

  Common mathematical description for Commonly used by deep-learning
  maximising reward                   optimisers
  -----------------------------------------------------------------------

## 28. Monte Carlo vs Temporal Difference (TD)

This comparison will become important when we study Actor-Critic.

  -----------------------------------------------------------------------
  Monte Carlo                         Temporal Difference
  ----------------------------------- -----------------------------------
  Uses actual sampled returns         Uses a reward plus an estimate of
                                      future value

  Standard episodic version waits for Can update before the episode
  the episode to finish               finishes

  Does not require a value estimate   Uses a value estimate to form its
  to calculate the sampled return     target

  Used by basic REINFORCE             Commonly used in Actor-Critic
                                      methods
  -----------------------------------------------------------------------

A simple TD target is:

\[ r\_{t+1}+`\gamma `{=tex}V(s\_{t+1}) \]

It combines the immediate reward with an estimate of the next state's
value.

We will study this in detail in the Actor-Critic lesson.

------------------------------------------------------------------------

# Part D --- Formula Cheat Sheet

These are the most important formulas from Lessons 1 and 2.

  ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Concept                             Formula
  ----------------------------------- ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Stochastic policy                   (`\pi`{=tex}(a`\mid `{=tex}s)=P(A=a`\mid `{=tex}S=s))

  Softmax                             (P(a_i)=`\frac{e^{z_i}}{\sum_j e^{z_j}}`{=tex})

  Expected return                     (J(`\theta`{=tex})=`\mathbb{E}`{=tex}*{`\pi`{=tex}*`\theta`{=tex}}\[G\])

  Discounted return                   (G_t=r\_{t+1}+`\gamma `{=tex}G\_{t+1})

  Gradient Ascent                     (`\theta`{=tex}`\leftarrow`{=tex}`\theta`{=tex}+`\alpha`{=tex}`\nabla`{=tex}\_`\theta `{=tex}J(`\theta`{=tex}))

  Policy Gradient Theorem             (`\nabla`{=tex}\_`\theta `{=tex}J=`\mathbb{E}`{=tex}\[`\nabla`{=tex}*`\theta`{=tex}`\log`{=tex}`\pi`{=tex}*`\theta`{=tex}(a`\mid `{=tex}s)Q\^`\pi`{=tex}(s,a)\])

  REINFORCE gradient                  (`\nabla`{=tex}*`\theta `{=tex}J`\approx`{=tex}`\sum`{=tex}*t G_t`\nabla`{=tex}*`\theta`{=tex}`\log`{=tex}`\pi`{=tex}*`\theta`{=tex}(a_t`\mid `{=tex}s_t))

  REINFORCE update                    (`\theta`{=tex}`\leftarrow`{=tex}`\theta`{=tex}+`\alpha`{=tex}`\sum`{=tex}*tG_t`\nabla`{=tex}*`\theta`{=tex}`\log`{=tex}`\pi`{=tex}\_`\theta`{=tex}(a_t`\mid `{=tex}s_t))

  REINFORCE loss                      (L=-`\sum`{=tex}*tG_t`\log`{=tex}`\pi`{=tex}*`\theta`{=tex}(a_t`\mid `{=tex}s_t))

  Advantage with a return baseline    (A_t=G_t-b(s_t))

  REINFORCE with baseline             (`\nabla`{=tex}\_`\theta `{=tex}J=`\mathbb{E}`{=tex}\[(G_t-b(s_t))`\nabla`{=tex}*`\theta`{=tex}`\log`{=tex}`\pi`{=tex}*`\theta`{=tex}(a_t`\mid `{=tex}s_t)\])
  ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

# Part E --- Key Takeaways

Make sure you can explain these points in your own words:

1.  **Policy:** The agent's strategy for selecting actions.
2.  **Policy Parameters:** Trainable neural-network parameters that
    control the policy.
3.  **Policy Gradients:** A family of methods that directly improve the
    policy using gradients.
4.  **Expected Return:** The average return expected from following a
    policy.
5.  **Gradient Ascent:** A way to update parameters to increase expected
    return.
6.  **REINFORCE:** A Monte Carlo Policy Gradient algorithm that learns
    using sampled episode returns.
7.  **Return:** The discounted sum of future rewards from a time step.
8.  **Baseline:** A reference value subtracted from the return to reduce
    gradient variance.
9.  **Advantage:** How much better or worse an outcome was compared with
    the baseline.
10. **High Variance:** Large differences in gradient estimates caused by
    varying sampled experiences.

## What comes next?

The next topic is **Actor-Critic and Advantage Actor-Critic (A2C)**.

The key idea is to use two components:

-   **Actor:** Learns the policy and selects actions.
-   **Critic:** Estimates how good a state or action is.

The Critic provides a learned baseline that can help reduce the high
variance found in basic REINFORCE.

After that, we will move towards PPO and its clipped objective.

------------------------------------------------------------------------

## Quick self-check

Before moving to the next lesson, make sure you can answer:

-   What is the difference between a policy and a value function?
-   What is the difference between deterministic and stochastic
    policies?
-   Why do we use Softmax?
-   What does the parameter (`\theta`{=tex}) represent?
-   What is the difference between Gradient Ascent and Gradient Descent?
-   What is expected return?
-   What does the Policy Gradient Theorem tell us?
-   What is REINFORCE, and why is it called Monte Carlo?
-   Why does REINFORCE wait until the episode ends?
-   How do we calculate discounted returns?
-   Why does REINFORCE have high variance?
-   What is a baseline?
-   What is advantage?
-   Why does the REINFORCE PyTorch loss contain a negative sign?

If you can explain these ideas without looking at the notes, you have a
good foundation for Actor-Critic.
