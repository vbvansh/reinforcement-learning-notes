# Reinforcement Learning: Revision Notes (Lessons 1--6)

A beginner-friendly revision guide covering:

1.  Value Functions
2.  Q-functions
3.  Bellman Equations
4.  Dynamic Programming
5.  Value Iteration
6.  Policy Iteration

The goal of these notes is to explain the important ideas in simple
language, with formulas, symbol explanations, examples, and comparisons.

------------------------------------------------------------------------

# 0. The basic idea of Reinforcement Learning

Reinforcement Learning (RL) is a way of teaching a computer or agent to
make decisions by interacting with an environment.

Think about teaching a robot to navigate a room:

-   The **agent** is the robot that makes decisions.
-   The **environment** is the room in which it moves.
-   A **state** describes the robot's current situation, such as its
    location.
-   An **action** is something the robot can do, such as move left or
    right.
-   A **reward** is feedback from the environment. It tells the robot
    whether an outcome was good or bad.

The agent takes an action, the environment responds, and the agent
receives a reward. By learning from these interactions, the agent tries
to make decisions that lead to high rewards over time.

## Important terms

  Term          Simple meaning                          Example
  ------------- --------------------------------------- ---------------------------
  Agent         The decision-maker                      A robot
  Environment   The world the agent interacts with      A room
  State         The current situation                   Robot is near the door
  Action        A decision the agent can take           Move right
  Reward        Feedback after an action                +10 for reaching the goal
  Episode       One complete run from start to finish   One game
  Policy        The agent's strategy                    At state A, move right

## The basic interaction

1.  The agent observes the current state.
2.  It chooses an action.
3.  The environment moves to a new state.
4.  The agent receives a reward.
5.  The process repeats.

A simple example:

-   You are at position A.
-   You move right.
-   You reach position B.
-   The environment gives you a reward of +5.

The agent wants to learn which actions lead to the best total reward,
not just the biggest immediate reward.

------------------------------------------------------------------------

# Lesson 1: Value Functions

## 1.1 What is a value function?

A value function tells us **how good it is to be in a particular
state**, considering the rewards we may receive in the future.

Imagine two places in a game:

-   State A gives you +2 now, but leads to a place where you can earn
    +100.
-   State B gives you +10 now, but the game ends immediately afterwards.

If we only look at the reward we receive right now, B looks better. But
A may be much better because it gives us the opportunity to earn more
later.

A value function helps us consider the future.

## 1.2 Reward vs return vs value

These three terms are related, but they are not the same.

### Reward

A reward is the feedback received after a particular action or
transition.

Example: You move to a new location and receive +5.

### Return

Return is the total of the rewards collected from now onwards.

If the rewards are:

-   First step: +5
-   Second step: +10
-   Third step: +20

Then the undiscounted return is:

\[ G_t = 5 + 10 + 20 = 35 \]

### Discounted return

Future rewards are often treated as slightly less valuable than rewards
received now. We use a **discount factor**, written as (`\gamma`{=tex})
(gamma), to do this.

\[ G_t = R\_{t+1} + `\gamma `{=tex}R\_{t+2} + `\gamma`{=tex}\^2
R\_{t+3} + `\cdots`{=tex} \]

Where:

-   (G_t): return from the current time onwards.
-   (R\_{t+1}): next reward.
-   (`\gamma`{=tex}): discount factor, usually between 0 and 1.
-   The exponent increases for rewards that arrive further in the
    future.

### Example

Suppose:

-   Immediate reward = +10
-   Reward after one more step = +20
-   Discount factor = 0.9

Then:

\[ G_t = 10 + 0.9(20) = 28 \]

The future reward of 20 contributes 18 to today's return.

## 1.3 What does the discount factor mean?

The discount factor controls how much importance we give to future
rewards.

  -----------------------------------------------------------------------
  Gamma ((`\gamma`{=tex}))            Meaning
  ----------------------------------- -----------------------------------
  0                                   Only immediate rewards matter

  Close to 0                          Future rewards matter much less

  Close to 1                          Future rewards matter almost as
                                      much as immediate rewards

  1                                   No discounting, in settings where
                                      this is appropriate
  -----------------------------------------------------------------------

For example, with a reward of +100 one step in the future:

-   If (`\gamma=0.5`{=tex}), its discounted value is 50.
-   If (`\gamma=0.9`{=tex}), its discounted value is 90.

## 1.4 The value function equation

The state-value function for a policy is:

\[ V\^`\pi`{=tex}(s) = `\mathbb{E}`{=tex}\_`\pi[G_t \mid S_t=s]`{=tex}\]

Read this as:

> The value of state (s), while following policy (`\pi`{=tex}), is the
> expected future return when we start in state (s).

Meaning of each symbol:

  -----------------------------------------------------------------------
  Symbol                              Meaning
  ----------------------------------- -----------------------------------
  (V\^`\pi`{=tex}(s))                 Value of state (s) under policy
                                      (`\pi`{=tex})

  \(s\)                               Current state

  (`\pi`{=tex})                       The policy or strategy being
                                      followed

  (G_t)                               Future return

  (`\mathbb{E}`{=tex})                Expected value or average,
                                      accounting for possible outcomes

  (S_t=s)                             We are currently in state (s)
  -----------------------------------------------------------------------

## 1.5 Why does the policy matter?

The same state can have different values under different policies.

Suppose you are at State A:

-   Policy 1 tells you to take a route that leads to a total expected
    reward of 20.
-   Policy 2 tells you to take a route that leads to a total expected
    reward of 8.

Then:

\[ V\^{`\pi`{=tex}\_1}(A)=20 \]

\[ V\^{`\pi`{=tex}\_2}(A)=8 \]

The state is the same, but the strategy is different. Therefore, its
value can be different.

## 1.6 Key takeaway

A value function answers:

**"If I start in this state and follow a particular policy, how much
future reward can I expect?"**

------------------------------------------------------------------------

# Lesson 2: Q-functions

## 2.1 What is a Q-function?

A value function tells us how good a state is.

A Q-function tells us **how good it is to take a particular action in a
particular state**.

For example, suppose you are at State A and have two choices:

-   Move left.
-   Move right.

The Q-function helps us compare these two choices by considering both
the immediate reward and what may happen afterwards.

## 2.2 The Q-function equation

\[ Q\^`\pi`{=tex}(s,a) =
`\mathbb{E}`{=tex}\_`\pi[G_t \mid S_t=s,A_t=a]`{=tex}\]

Read this as:

> The Q-value of taking action (a) in state (s), then following policy
> (`\pi`{=tex}), is the expected future return.

Meaning of each symbol:

  -----------------------------------------------------------------------
  Symbol                              Meaning
  ----------------------------------- -----------------------------------
  (Q\^`\pi`{=tex}(s,a))               Value of taking action (a) in state
                                      (s), under policy (`\pi`{=tex})

  \(s\)                               Current state

  \(a\)                               Action taken now

  (`\pi`{=tex})                       Policy followed after the current
                                      action

  (G_t)                               Future return
  -----------------------------------------------------------------------

The important difference is that Q evaluates a **state-action pair**,
not just a state.

## 2.3 Numerical example

Suppose you are at State A.

You have two actions:

  Action         Immediate reward Next state
  ------------ ------------------ ------------
  Move left                    +5 Terminal
  Move right                   +2 B

At State B, you can receive +10 before reaching the terminal state.

Let (`\gamma=0.9`{=tex}).

### Q-value of moving left

\[ Q(A,`\text{left}`{=tex})=5+0.9(0)=5 \]

### Q-value of moving right

\[ Q(A,`\text{right}`{=tex})=2+0.9(10)=11 \]

Therefore:

  Action     Q-value
  -------- ---------
  Left             5
  Right           11

Moving right is the better decision, even though its immediate reward is
smaller.

## 2.4 Difference between V and Q

  -----------------------------------------------------------------------
  Value function (V(s))               Q-function (Q(s,a))
  ----------------------------------- -----------------------------------
  Evaluates a state                   Evaluates a state-action pair

  Answers "How good is this state?"   Answers "How good is this action
                                      here?"

  Does not specify one particular     Includes a particular action
  action                              
  -----------------------------------------------------------------------

A useful way to remember:

-   **V = Value of a state.**
-   **Q = Quality of an action in a state.**

## 2.5 Relationship between V and Q

For a policy that can choose different actions with different
probabilities:

\[ V\^`\pi`{=tex}(s)=`\sum`{=tex}\_a
`\pi`{=tex}(a\|s)Q\^`\pi`{=tex}(s,a) \]

This means the value of a state is the probability-weighted average of
the Q-values of the available actions under that policy.

If the policy always chooses the action with the highest Q-value, then:

\[ V\^\*(s)=`\max`{=tex}\_a Q\^\*(s,a) \]

Here:

-   The star (\^\*) means optimal.
-   (V\^\*(s)) is the best possible value of the state.
-   (Q\^\*(s,a)) is the best possible Q-value for that state-action
    pair, assuming optimal decisions afterwards.

## 2.6 Exploration vs exploitation

When choosing actions, an agent faces two choices:

-   **Exploitation:** Choose the action that currently looks best.
-   **Exploration:** Try an action to learn whether it might be better.

Example:

You know that moving left gives +5. You have never tried moving right.

-   Choosing left is exploitation.
-   Trying right is exploration.

Exploration is important because the agent may not yet know which action
is best.

## 2.7 Key takeaway

A Q-function answers:

**"If I take this action in this state, and then continue following my
policy, how much future reward can I expect?"**

------------------------------------------------------------------------

# Lesson 3: Bellman Equations

## 3.1 Why do we need Bellman Equations?

We know that a value function measures future rewards.

But how do we calculate that value?

The Bellman Equation gives us a way to break a long-term reward
calculation into two parts:

1.  The reward we receive now.
2.  The value of the state we reach next.

The central idea is:

\[ `\text{Current value}`{=tex} = `\text{Immediate reward}`{=tex} +
`\text{Discounted future value}`{=tex} \]

This is the foundation of many RL algorithms.

## 3.2 A simple example

Suppose:

-   You are at State A.
-   Moving to B gives you +5.
-   From B, you receive +10 before the episode ends.
-   (`\gamma=0.9`{=tex}).

Then:

\[ V(A)=5+0.9(10)=14 \]

The value of A is 14.

We do not need to calculate the entire future from scratch. We can use
the value of the next state.

## 3.3 Bellman Expectation Equation for V

For a fixed policy:

\[ V\^`\pi`{=tex}(s)= `\sum`{=tex}*a `\pi`{=tex}(a\|s)
`\sum`{=tex}*{s',r}P(s',r\|s,a) \[r+`\gamma `{=tex}V\^`\pi`{=tex}(s')\]
\]

In simple language:

> Calculate the expected immediate reward plus the discounted value of
> the next state, while following the current policy.

Meaning of the important symbols:

  Symbol                 Meaning
  ---------------------- --------------------------------------------------
  (V\^`\pi`{=tex}(s))    Current state's value under policy (`\pi`{=tex})
  (`\pi`{=tex}(a         s))
  (P(s',r                s,a))
  \(r\)                  Immediate reward
  (`\gamma`{=tex})       Discount factor
  (V\^`\pi`{=tex}(s'))   Value of the next state

The equation uses probabilities because an action may have several
possible outcomes.

## 3.4 Deterministic example

Suppose an action always takes us from A to B and gives +5.

Then there is only one possible outcome, so the equation becomes:

\[ V(A)=5+`\gamma `{=tex}V(B) \]

If (V(B)=10) and (`\gamma=0.9`{=tex}):

\[ V(A)=5+0.9(10)=14 \]

## 3.5 Stochastic example

Now suppose an action from A has two possible outcomes:

-   70% chance of reaching B and receiving +10.
-   30% chance of reaching C and receiving 0.

Suppose:

-   (V(B)=20)
-   (V(C)=5)
-   (`\gamma=0.9`{=tex})

Then:

\[ V(A)=0.7\[10+0.9(20)\] +0.3\[0+0.9(5)\] \]

\[ =0.7(28)+0.3(4.5) \]

\[ =19.6+1.35=20.95 \]

We multiply each possible outcome by its probability and add the
results.

## 3.6 Bellman Equation for Q

The Bellman expectation equation for a Q-function is:

\[ Q\^`\pi`{=tex}(s,a)= `\sum`{=tex}\_{s',r}P(s',r\|s,a) `\left[
r+\gamma\sum_{a'}\pi(a'|s')Q^\pi(s',a')
\right]`{=tex}\]

In simple language:

> Take action (a) now, receive a reward, reach a new state, and then
> follow the policy from that new state onwards.

The inner sum calculates the expected Q-value of the next action under
the policy.

## 3.7 Bellman Optimality Equations

So far, we have discussed evaluating a fixed policy.

But what if we want to find the best possible policy?

Then we use the **Bellman Optimality Equations**.

For the state-value function:

\[ V\^\*(s)= `\max`{=tex}*a `\sum`{=tex}*{s',r}P(s',r\|s,a)
\[r+`\gamma `{=tex}V\^\*(s')\] \]

For the Q-function:

\[ Q\^\*(s,a)= `\sum`{=tex}\_{s',r}P(s',r\|s,a)
`\left[r+\gamma\max_{a'}Q^*(s',a')\right]`{=tex}\]

The important difference is the maximum operation.

-   Bellman expectation equations evaluate a given policy.
-   Bellman optimality equations consider the best available action.

## 3.8 What does max mean?

Suppose two actions are available:

-   Action 1 has an expected value of 5.
-   Action 2 has an expected value of 11.

Then:

\[ `\max`{=tex}(5,11)=11 \]

The optimal value is 11 because we choose the better action.

## 3.9 Key takeaway

The Bellman Equation answers:

**"Can I calculate the value of a state using its immediate reward and
the value of what comes next?"**

It is a building block for Dynamic Programming, Value Iteration, Policy
Iteration, and later learning algorithms.

------------------------------------------------------------------------

# Lesson 4: Dynamic Programming

## 4.1 What is Dynamic Programming?

Dynamic Programming (DP) is a way of solving a large problem by breaking
it into smaller problems and reusing the solutions.

Imagine calculating the shortest route through a large city.

Instead of calculating every possible complete journey repeatedly, you
can calculate useful information about smaller parts of the journey and
reuse it.

In Reinforcement Learning, Dynamic Programming uses Bellman equations to
repeatedly calculate and improve state values.

## 4.2 What does Dynamic Programming need?

Traditional Dynamic Programming in RL assumes that we know how the
environment works.

This is called having a **model of the environment**.

A model tells us:

1.  What next state might happen after an action.
2.  The probability of each possible next state.
3.  What reward we receive.

An MDP (Markov Decision Process) is commonly described using five parts:

  Part                               Meaning
  ---------------------------------- ----------------------------------
  States (S)                         All possible situations
  Actions (A)                        All possible decisions
  Transition probabilities (P)       Chances of moving between states
  Rewards (R)                        Feedback from the environment
  Discount factor (`\gamma`{=tex})   Importance of future rewards

### Transition probability

\[ P(s'\|s,a) \]

This means:

> The probability of reaching state (s'), given that we are currently in
> state (s) and take action (a).

Example:

There is a 70% chance of reaching B and a 30% chance of reaching C after
taking an action at A.

### Reward function

\[ R(s,a,s') \]

This describes the reward received when taking action (a) in state (s)
and reaching state (s').

## 4.3 Two important Dynamic Programming algorithms

Two major algorithms are:

1.  Policy Iteration
2.  Value Iteration

Before learning those algorithms in detail, we need to understand policy
evaluation.

## 4.4 Policy Evaluation

Policy Evaluation means calculating how good a particular policy is.

Suppose our policy says:

-   At A, move to B and receive +5.
-   At B, move to C and receive +10.
-   C is terminal.

Let (`\gamma=0.9`{=tex}).

We initialize:

\[ V(A)=0,`\quad `{=tex}V(B)=0,`\quad `{=tex}V(C)=0 \]

Then repeatedly apply the Bellman expectation update.

### First update

Using the previous values:

\[ V_1(A)=5+0.9(0)=5 \]

\[ V_1(B)=10+0.9(0)=10 \]

\[ V_1(C)=0 \]

Values after the first update:

  State     Value
  ------- -------
  A             5
  B            10
  C             0

### Second update

Now use the values from the previous update:

\[ V_2(A)=5+0.9(10)=14 \]

\[ V_2(B)=10+0.9(0)=10 \]

\[ V_2(C)=0 \]

### Third update

The values do not change:

  State     Second update   Third update
  ------- --------------- --------------
  A                    14             14
  B                    10             10
  C                     0              0

The values have converged.

The value of A is 14, and the value of B is 10.

## 4.5 Synchronous vs asynchronous updates

There are two common ways to update state values.

### Synchronous update

Calculate all new values using the old values. Replace the old values
only after the full update is complete.

### Asynchronous update

Update values one at a time and allow later calculations to use values
that have already been updated.

Both approaches can be useful. The example above uses synchronous
updates.

## 4.6 Why is Dynamic Programming useful?

-   It uses previously calculated values instead of repeatedly solving
    everything from scratch.
-   It provides a foundation for finding optimal policies.
-   It works well when the environment model is known.

## 4.7 Limitations

1.  **Requires a known model:** We need transition probabilities and
    rewards.
2.  **Large state spaces:** Calculating values for every state can be
    expensive.
3.  **Memory and computation:** Large environments may require
    significant resources.

This is one reason why later we study methods such as Monte Carlo
Learning and Q-Learning, which can learn from experience without needing
a complete environment model.

## 4.8 Key takeaway

Dynamic Programming answers:

**"If I know how the environment works, can I repeatedly use smaller
calculations to find good decisions?"**

------------------------------------------------------------------------

# Lesson 5: Value Iteration

## 5.1 What is Value Iteration?

Value Iteration is a Dynamic Programming algorithm that repeatedly
updates the value of every state until the values become stable.

It directly uses the Bellman Optimality Equation.

The basic process is:

1.  Initialize state values, usually to zero.
2.  Look at every available action in each state.
3.  Calculate the expected reward plus discounted future value for each
    action.
4.  Choose the action with the highest value.
5.  Update the state's value.
6.  Repeat until the values stop changing significantly.

In simple words:

> Keep improving your estimates of how good each state is, always
> considering the best available action.

## 5.2 Main Value Iteration equation

\[ V\_{k+1}(s)= `\max`{=tex}*a`\sum`{=tex}*{s',r}P(s',r\|s,a)
\[r+`\gamma `{=tex}V_k(s')\] \]

Meaning:

  Symbol              Meaning
  ------------------- ---------------------------------------------------
  (V\_{k+1}(s))       Updated value of the current state
  (V_k(s'))           Previous estimate of the next state's value
  \(s\)               Current state
  (s')                Possible next state
  \(a\)               Available action
  \(r\)               Immediate reward
  (P(s',r             s,a))
  (`\gamma`{=tex})    Discount factor
  (`\max`{=tex}\_a)   Choose the action with the highest expected value

The key idea is:

\[ `\text{New value}`{=tex} =
`\text{Best expected immediate reward}`{=tex} +
`\text{Discounted future value}`{=tex} \]

More precisely, the equation calculates the expected value of each
action and chooses the maximum.

## 5.3 Numerical example

Consider three states:

-   A
-   B
-   Terminal

From A, we have two choices:

  Action       Reward Next state
  ---------- -------- ------------
  Action 1         +5 Terminal
  Action 2         +2 B

From B, we receive +10 and reach Terminal.

Let:

\[ `\gamma=0.9`{=tex} \]

The terminal state's value is zero.

### Initial values

\[ V_0(A)=0,`\quad `{=tex}V_0(B)=0,`\quad `{=tex}V_0(T)=0 \]

### First iteration

For B:

\[ V_1(B)=10+0.9(0)=10 \]

For A, compare both actions using the previous values:

Action 1:

\[ 5+0.9(0)=5 \]

Action 2:

\[ 2+0.9(0)=2 \]

Choose the maximum:

\[ V_1(A)=`\max`{=tex}(5,2)=5 \]

Values:

  State        Value
  ---------- -------
  A                5
  B               10
  Terminal         0

### Second iteration

For A, use the previous value of B, which is now 10.

Action 1:

\[ 5+0.9(0)=5 \]

Action 2:

\[ 2+0.9(10)=11 \]

Therefore:

\[ V_2(A)=`\max`{=tex}(5,11)=11 \]

B remains 10.

### Third iteration

Nothing changes:

\[ V_3(A)=11,`\quad `{=tex}V_3(B)=10 \]

The values have converged.

### Final result

  State        Optimal value
  ---------- ---------------
  A                       11
  B                       10
  Terminal                 0

The best action at A is Action 2, because it leads to B and gives a
better total future return.

Notice that the algorithm initially preferred Action 1 because it only
had incomplete estimates of future values. After updating B's value, it
discovered that Action 2 was better.

## 5.4 When do we stop?

We stop when the maximum change in state values becomes smaller than a
chosen threshold.

\[ `\Delta`{=tex}=`\max`{=tex}*s
\|V*{`\text{new}`{=tex}}(s)-V\_{`\text{old}`{=tex}}(s)\| \]

For example, choose:

\[ `\theta=0.001`{=tex} \]

If:

\[ `\Delta `{=tex}\< 0.001 \]

we consider the values sufficiently stable.

## 5.5 How do we get the optimal policy?

Once the values have converged, choose the action with the highest
expected value:

\[ `\pi`{=tex}\^\*(s)= `\arg`{=tex}`\max`{=tex}*a
`\sum`{=tex}*{s',r}P(s',r\|s,a) \[r+`\gamma `{=tex}V\^\*(s')\] \]

Difference between max and argmax:

-   `max` returns the highest value.
-   `argmax` returns the action that produces the highest value.

Value Iteration first finds optimal state values. We then use those
values to extract the optimal policy.

## 5.6 Value Iteration pseudocode

``` text
Initialize V(s) = 0 for every state

Repeat:
    maximum_change = 0

    For every non-terminal state s:
        old_value = V(s)

        For every action a:
            Calculate expected reward
            plus discounted future value

        V(s) = maximum action value

        Update maximum_change

Until maximum_change < threshold

For every state:
    Choose the action with the highest expected value

Return the optimal policy
```

## 5.7 Limitations

-   Requires a known environment model.
-   Can be expensive for environments with many states and actions.
-   May require many iterations to converge.

## 5.8 Key takeaway

Value Iteration answers:

**"If I repeatedly update state values using the best available action,
can I discover the optimal values and policy?"**

------------------------------------------------------------------------

# Lesson 6: Policy Iteration

## 6.1 What is Policy Iteration?

Policy Iteration is another Dynamic Programming algorithm that finds an
optimal policy.

Unlike Value Iteration, it starts with a policy and repeatedly improves
it.

It has two main steps:

1.  **Policy Evaluation:** Calculate how good the current policy is.
2.  **Policy Improvement:** Use those values to find better actions.

Repeat these steps until the policy no longer changes.

## 6.2 What is a policy?

A policy is simply a strategy that tells the agent what action to take
in each state.

Example:

  State   Policy's decision
  ------- -------------------
  A       Move right
  B       Move up
  C       Move forward

This is one possible policy. It may or may not be the best policy.

## 6.3 Step 1: Policy Evaluation

Policy Evaluation calculates how good the current policy is.

It uses the Bellman Expectation Equation:

\[ V\^`\pi`{=tex}(s)= `\sum`{=tex}*a`\pi`{=tex}(a\|s)
`\sum`{=tex}*{s',r}P(s',r\|s,a) \[r+`\gamma `{=tex}V\^`\pi`{=tex}(s')\]
\]

In simple words:

> If I keep following my current strategy, how much future reward can I
> expect from each state?

For a deterministic policy that always selects one action in each state,
we simply evaluate the selected action.

### Example

Suppose:

-   At A, our current policy moves to B and gives +5.
-   At B, our policy moves to Terminal and gives +10.
-   (`\gamma=0.9`{=tex}).

For B:

\[ V\^`\pi`{=tex}(B)=10+0.9(0)=10 \]

For A:

\[ V\^`\pi`{=tex}(A)=5+0.9(10)=14 \]

Our current policy has:

  State        Value
  ---------- -------
  A               14
  B               10
  Terminal         0

Policy Evaluation only evaluates the current policy. It does not try to
improve it.

## 6.4 Step 2: Policy Improvement

After calculating the state values, check whether another action would
give a better result.

For each state, compare the expected value of available actions.

The policy improvement equation is:

\[ `\pi`{=tex}\_{`\text{new}`{=tex}}(s)= `\arg`{=tex}`\max`{=tex}*a
`\sum`{=tex}*{s',r}P(s',r\|s,a) \[r+`\gamma `{=tex}V\^`\pi`{=tex}(s')\]
\]

In simple words:

> Use the values we just calculated to choose the best available action
> in each state.

## 6.5 Complete numerical example

Consider this environment:

-   State A has two actions.
-   Action 1 gives +2 and moves to B.
-   Action 2 gives +8 and moves directly to Terminal.
-   State B gives +10 and moves to Terminal.
-   (`\gamma=0.9`{=tex}).

Our goal is to find the best action at A.

### Step 1: Initialize a policy

Start with an arbitrary policy:

  State   Initial policy
  ------- ------------------
  A       Action 2
  B       Move to Terminal

The initial policy does not have to be optimal.

### Step 2: Evaluate the policy

For B:

\[ V\^`\pi`{=tex}(B)=10 \]

For A, the policy chooses Action 2:

\[ V\^`\pi`{=tex}(A)=8+0.9(0)=8 \]

Values:

  State        Value
  ---------- -------
  A                8
  B               10
  Terminal         0

### Step 3: Improve the policy

At A, compare the two actions.

Action 1:

\[ Q(A,`\text{Action 1}`{=tex})=2+0.9(10)=11 \]

Action 2:

\[ Q(A,`\text{Action 2}`{=tex})=8+0.9(0)=8 \]

Action 1 is better, so update the policy:

  State   Old policy   Improved policy
  ------- ------------ -----------------
  A       Action 2     Action 1
  B       Finish       Finish

### Step 4: Evaluate the improved policy

For B:

\[ V\^`\pi`{=tex}(B)=10 \]

For A:

\[ V\^`\pi`{=tex}(A)=2+0.9(10)=11 \]

Updated values:

  State        Value
  ---------- -------
  A               11
  B               10
  Terminal         0

### Step 5: Improve again

Compare the actions at A again:

-   Action 1 gives 11.
-   Action 2 gives 8.

Action 1 remains better.

At B, there is only one action.

The policy does not change. We have found the optimal policy.

### Final result

  State      Optimal action       Value
  ---------- ------------------ -------
  A          Action 1 → B            11
  B          Move to Terminal        10
  Terminal   End                      0

The important lesson is that taking a smaller immediate reward (+2) can
be better than taking +8 immediately because it leads to a better future
reward.

## 6.6 When does Policy Iteration stop?

Policy Iteration stops when policy improvement no longer changes any
action.

Example:

  Iteration       Policy at A
  --------------- -------------
  Initial         Action 2
  Improvement 1   Action 1
  Improvement 2   Action 1

The policy remains the same after the second improvement. It is stable.

Under standard finite discounted MDP assumptions, Policy Iteration
converges to an optimal policy.

## 6.7 Policy Iteration pseudocode

``` text
Initialize an arbitrary policy

Repeat:

    POLICY EVALUATION:
        Calculate state values while following the current policy
        Repeat value updates until sufficiently accurate

    POLICY IMPROVEMENT:
        For every state:
            Find the action with the highest expected value
            Update the policy if a better action exists

    If the policy did not change:
        Stop

Return the optimal policy
```

## 6.8 Value Iteration vs Policy Iteration

This is one of the most important comparisons in these six lessons.

  -----------------------------------------------------------------------
  Feature                 Value Iteration         Policy Iteration
  ----------------------- ----------------------- -----------------------
  Starts with             State values            An initial policy

  Main process            Repeated optimality     Policy Evaluation +
                          updates                 Policy Improvement

  Evaluation              No separate full policy Explicitly evaluates
                          evaluation step         the current policy

  Improvement             Implicitly considers    Explicitly improves the
                          the best action during  policy
                          every update            

  Stops when              State values are        Policy no longer
                          sufficiently stable     changes

  Requires environment    Yes                     Yes
  model?                                          
  -----------------------------------------------------------------------

### Simple analogy

Imagine trying to find the best route to a destination.

**Policy Iteration:**

1.  Choose a route.
2.  Calculate how good that route is.
3.  Find a better route.
4.  Evaluate the new route.
5.  Repeat until the route cannot be improved.

**Value Iteration:**

1.  Estimate how good each location is.
2.  Update those estimates using the best available next action.
3.  Repeat until the estimates become stable.
4.  Extract the best route.

Neither algorithm is always faster. Their performance depends on the
environment and how the updates are carried out.

## 6.9 Key takeaway

Policy Iteration answers:

**"Can I start with a strategy, measure how good it is, improve it, and
repeat until no better strategy can be found?"**

------------------------------------------------------------------------

# Final Comparison: All Six Lessons

  -----------------------------------------------------------------------
  Lesson                  Concept                 Main question it
                                                  answers
  ----------------------- ----------------------- -----------------------
  1                       Value Functions         How good is this state?

  2                       Q-functions             How good is this action
                                                  in this state?

  3                       Bellman Equations       How can current value
                                                  be calculated using
                                                  reward and future
                                                  value?

  4                       Dynamic Programming     How can we solve an RL
                                                  problem using repeated
                                                  smaller calculations?

  5                       Value Iteration         How can we directly
                                                  update state values
                                                  toward their optimal
                                                  values?

  6                       Policy Iteration        How can we evaluate and
                                                  improve a policy until
                                                  it is optimal?
  -----------------------------------------------------------------------

# Important Equations: Quick Revision Sheet

## 1. Discounted Return

\[
G_t=R\_{t+1}+`\gamma `{=tex}R\_{t+2}+`\gamma`{=tex}\^2R\_{t+3}+`\cdots`{=tex}
\]

Total future reward, with later rewards discounted.

## 2. State-Value Function

\[ V\^`\pi`{=tex}(s)=`\mathbb{E}`{=tex}\_`\pi[G_t\mid S_t=s]`{=tex}\]

Expected future return from a state under a policy.

## 3. Q-function

\[
Q\^`\pi`{=tex}(s,a)=`\mathbb{E}`{=tex}\_`\pi[G_t\mid S_t=s,A_t=a]`{=tex}\]

Expected future return after taking a particular action in a state and
then following a policy.

## 4. Relationship between V and Q

\[ V\^`\pi`{=tex}(s)=`\sum`{=tex}\_a`\pi`{=tex}(a\|s)Q\^`\pi`{=tex}(s,a)
\]

The state value is the policy-weighted average of action values.

## 5. Bellman Expectation Equation for V

\[ V\^`\pi`{=tex}(s)= `\sum`{=tex}*a`\pi`{=tex}(a\|s)
`\sum`{=tex}*{s',r}P(s',r\|s,a) \[r+`\gamma `{=tex}V\^`\pi`{=tex}(s')\]
\]

Evaluates a fixed policy.

## 6. Bellman Optimality Equation for V

\[ V\^\*(s)= `\max`{=tex}*a`\sum`{=tex}*{s',r}P(s',r\|s,a)
\[r+`\gamma `{=tex}V\^\*(s')\] \]

Finds the best possible state value.

## 7. Bellman Optimality Equation for Q

\[ Q\^\*(s,a)= `\sum`{=tex}\_{s',r}P(s',r\|s,a)
\[r+`\gamma`{=tex}`\max`{=tex}\_{a'}Q\^\*(s',a')\] \]

Finds the best possible Q-value.

## 8. Value Iteration Update

\[ V\_{k+1}(s)= `\max`{=tex}*a`\sum`{=tex}*{s',r}P(s',r\|s,a)
\[r+`\gamma `{=tex}V_k(s')\] \]

Repeatedly updates state values using the best action.

## 9. Policy Improvement

\[ `\pi`{=tex}\_{`\text{new}`{=tex}}(s)=
`\arg`{=tex}`\max`{=tex}*a`\sum`{=tex}*{s',r}P(s',r\|s,a)
\[r+`\gamma `{=tex}V\^`\pi`{=tex}(s')\] \]

Improves a policy by selecting the action with the highest expected
value.

------------------------------------------------------------------------

# How These Six Lessons Fit Together

The ideas are connected:

1.  **Value Functions** tell us how good states are.
2.  **Q-functions** tell us how good actions are in states.
3.  **Bellman Equations** show how to calculate these values using
    immediate rewards and future values.
4.  **Dynamic Programming** uses these equations to repeatedly calculate
    and improve values.
5.  **Value Iteration** directly updates state values using the best
    possible action.
6.  **Policy Iteration** evaluates a policy and then improves it
    repeatedly.

A useful mental picture:

``` text
Reinforcement Learning
        |
        v
Understand rewards and returns
        |
        v
Value Functions and Q-functions
        |
        v
Bellman Equations
        |
        v
Dynamic Programming
        |
        +---------------------+
        |                     |
        v                     v
  Value Iteration       Policy Iteration
        |                     |
        +----------+----------+
                   |
                   v
             Optimal Policy
```

## What comes next?

The next lesson is **Monte Carlo Learning and Temporal Difference (TD)
Learning**.

So far, Value Iteration and Policy Iteration have assumed that we know
the environment's transition and reward model.

Monte Carlo and TD Learning introduce a different idea: an agent can
learn from experience, using rewards and transitions it actually
observes, without needing a complete model of the environment.

That is an important next step in understanding how practical
Reinforcement Learning systems learn.
