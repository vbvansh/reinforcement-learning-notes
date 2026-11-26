# Reinforcement Learning --- Chapters 1--3 Revision Notes

*A simple-language revision guide based on Steven Davenport's LearnRL
Chapters 1, 2 and 3.*

------------------------------------------------------------------------

## How the three chapters fit together

  -----------------------------------------------------------------------
  Chapter                 Main question           What you learn
  ----------------------- ----------------------- -----------------------
  1\. Why RL matters      Why should an AI learn  RL vs supervised
                          by acting and receiving learning, applications,
                          feedback?               exploration vs
                                                  exploitation,
                                                  multi-armed bandits

  2\. Historical          How can an agent reason Value functions,
  foundations             about rewards that      discounting, Bellman's
                          arrive later?           idea, Dynamic
                                                  Programming, Monte
                                                  Carlo, TD learning

  3\. The RL loop         How does an RL agent    Agent, environment,
                          learn in practice?      states, actions,
                                                  rewards, policies,
                                                  returns, V-functions,
                                                  Q-functions, Q-learning
  -----------------------------------------------------------------------

The central idea across all three chapters is:

> An agent learns to make better decisions by interacting with an
> environment, observing what happens, and using feedback to improve its
> future actions.

------------------------------------------------------------------------

# Chapter 1 --- Why Reinforcement Learning Matters

## 1. What is Reinforcement Learning?

Imagine learning to ride a bicycle. At first, you may wobble or fall.
You try again, adjust how you steer, and gradually improve. Nobody needs
to tell you the exact movement for every possible situation. You learn
from the results of your attempts.

Reinforcement Learning (RL) works in a similar way.

**Reinforcement Learning is a way of training an agent to make decisions
by letting it take actions, observe the results, and receive rewards or
penalties.**

The agent's goal is to learn a strategy that produces good results over
time.

### The basic ingredients

-   **Agent:** The decision-maker that is learning.
-   **Environment:** The world or system the agent interacts with.
-   **Action:** Something the agent chooses to do.
-   **Reward:** Feedback received after an action or transition.
-   **Experience:** What the agent observes as it interacts with the
    environment.

## 2. Reinforcement Learning vs Supervised Learning

Suppose you want an AI to recognise cats.

### Supervised Learning

You give the model many images, each labelled with the correct answer:
*cat*, *dog*, and so on. The model learns from these examples.

-   The correct answer is supplied during training.
-   The model learns to predict labels or targets.
-   The training examples are usually collected in a dataset before
    learning.

### Reinforcement Learning

Now suppose you want a robot to learn to walk.

You cannot easily provide the perfect movement for every possible
position and situation. Instead, the robot tries movements and receives
feedback:

1.  It tries to move.
2.  It may fall or lose balance.
3.  It receives a poor reward.
4.  It changes its behaviour and tries again.
5.  Over time, it learns movements that work better.

  -----------------------------------------------------------------------
  Supervised Learning                 Reinforcement Learning
  ----------------------------------- -----------------------------------
  Learns from labelled examples       Learns from interaction and
                                      feedback

  Correct targets are provided        Feedback evaluates outcomes

  Usually predicts an answer          Learns which actions to choose

  Actions do not normally change      Actions can change the next
  which training example comes next   situation and future experience
  -----------------------------------------------------------------------

**Important:** In RL, the agent's actions influence what happens next.
That means the agent can influence the experience it learns from.

## 3. Where is RL useful?

RL is useful when decisions affect what happens later.

Examples include:

-   **Robotics:** Learning to walk, grasp objects, balance, or move
    safely.
-   **Healthcare research:** Studying treatment strategies where
    decisions can affect long-term outcomes. Real clinical use requires
    strong safety controls and evidence.
-   **AI agents:** Learning when to search, use a tool, gather more
    information, or stop.
-   **LLM post-training:** Improving how language models follow
    instructions and respond to preferences.

### RL and LLMs

A pretrained language model is commonly trained to predict the next
token. That alone does not guarantee that it will be helpful, safe, or
follow instructions well.

Post-training methods try to improve those behaviours. One well-known
approach is **RLHF (Reinforcement Learning from Human Feedback)**:

1.  The model produces possible answers.
2.  Humans compare answers and indicate which they prefer.
3.  A reward model is trained to estimate those preferences.
4.  An RL method can use that reward signal to update the language
    model.

RLHF is one approach to post-training; not every post-training method
uses RL.

## 4. Exploration vs Exploitation

Imagine a casino with several slot machines. Each machine gives rewards,
but you do not know which one is best.

You have two choices:

-   **Exploration:** Try a machine to learn how good it might be.
-   **Exploitation:** Choose the machine that currently seems best to
    collect reward.

These goals can conflict.

-   If you only explore, you may waste time trying poor options.
-   If you only exploit, you may never discover a better option.

A good agent balances both.

### Multi-Armed Bandit

The slot-machine example is called a **multi-armed bandit** problem.
Each machine is an option (an arm), and the agent learns which option
tends to give the best reward.

A simple strategy is **epsilon-greedy**:

-   With probability `1 - ε`, choose the option with the highest
    estimated reward.
-   With probability `ε`, explore by choosing an option at random.

For example, if `ε = 0.1`, the agent explores about 10% of the time and
exploits about 90% of the time.

The value `ε` is called *epsilon*.

### Updating an estimated average

Suppose a machine's current estimated average reward is 5. A new attempt
gives reward 9, and this is the second attempt.

The updated average is:

`New average = 5 + (9 - 5) / 2 = 7`

The estimate moves towards the new observation.

### Regret

**Regret** measures how much reward the agent missed compared with a
strategy that always chose the genuinely best option.

It helps us judge whether an exploration strategy is learning
efficiently.

### Chapter 1 --- Remember

1.  RL learns through actions, outcomes, and feedback.
2.  Unlike supervised learning, RL does not need the correct action
    labelled for every situation.
3.  An agent's actions influence its future experience.
4.  Exploration discovers possibilities; exploitation uses what is
    already known.
5.  Epsilon-greedy is a simple way to balance exploration and
    exploitation.

------------------------------------------------------------------------

# Chapter 2 --- Historical Foundations

The key challenge in this chapter is that **the best action is not
always the one with the biggest immediate reward**. Sometimes an action
is valuable because it leads to a better situation later.

## 1. Immediate reward vs future reward

Imagine a simple path:

`A → B → Goal`

-   Moving from A to B gives reward 0.
-   Moving from B to the goal gives reward +1.

If you only look at immediate reward, state A seems to have no value.
But A is useful because it leads to B, which leads to the goal.

This is why RL considers future rewards, not just the reward received
right now.

## 2. Value Function: How good is a situation?

A **value function** estimates how much future reward an agent can
expect from a state, when it follows a particular policy.

In plain language:

> The value of a state tells us how promising that situation is in the
> long run.

For example, a position that gives no immediate reward can still have
high value if it leads to a valuable future state.

We commonly write the state-value function as:

`V(s)`

-   `V` means value.
-   `s` means the current state.

## 3. Discount factor (Gamma)

Future rewards are often discounted. A reward received later may count
less than the same reward received immediately.

The **discount factor**, written as `γ` (gamma), controls how much
future rewards matter.

-   `γ = 0`: Only immediate rewards matter.
-   A smaller gamma: Future rewards are discounted more strongly.
-   A gamma close to 1: Future rewards retain more of their importance.

Gamma is a design setting, not a measure of intelligence.

For example, if a reward of 10 arrives one step later and `γ = 0.9`, its
discounted value is:

`0.9 × 10 = 9`

## 4. Bellman's central idea

Richard Bellman's key insight was that a long-term decision problem can
be broken into smaller pieces.

In a simple deterministic example:

`Value of current state = Immediate reward + Discount factor × Value of next state`

A simplified equation is:

`V(s) = R + γ V(s')`

Where:

-   `V(s)`: Value of the current state.
-   `R`: Immediate reward.
-   `γ`: Discount factor.
-   `V(s')`: Value of the next state.

For the path `A → B → Goal`, suppose:

-   The move from A to B gives 0.
-   B leads to reward 1.
-   `γ = 0.9`.

Then:

`V(B) = 1`

`V(A) = 0 + 0.9 × 1 = 0.9`

A has value even though its immediate reward is zero, because it leads
to future reward.

**The general lesson:** Current value depends on what happens now and
what valuable opportunities follow.

The full Bellman equations can include expectations over possible next
states and rewards, but this simplified form captures the main idea.

## 5. Dynamic Programming (DP)

Dynamic Programming uses the Bellman idea to calculate or improve value
estimates.

In the classic RL setting, DP assumes that we know how the environment
works:

-   What next state each action can lead to.
-   What rewards can be received.
-   The probabilities of possible outcomes, if outcomes are uncertain.

The agent can then repeatedly update state values using the known rules.

For example:

1.  Start with rough or zero value estimates.
2.  Update the value of states close to the goal.
3.  Use those updated values to improve estimates of earlier states.
4.  Repeat until the estimates settle.

This is sometimes described as values spreading backwards from rewarding
outcomes.

**Key point:** Classical Dynamic Programming relies on a known model of
the environment. In many real-world RL problems, that model is not fully
known.

## 6. Monte Carlo Learning

Monte Carlo methods learn from experience without needing a complete
model of the environment.

The basic idea:

1.  Start an episode.
2.  Follow actions through the environment.
3.  Record the rewards received.
4.  Wait until the episode finishes.
5.  Calculate the total return from visited states.
6.  Use that observed return to improve value estimates.

An **episode** is one complete run or attempt, from its start until it
ends.

Think of completing an entire game and then looking back at the total
score to judge how good earlier decisions were.

**Key point:** In the basic Monte Carlo approach, learning from an
episode's complete return happens after the episode ends.

## 7. Temporal-Difference (TD) Learning

Temporal-Difference learning also learns from experience, but it can
update estimates after each step rather than waiting for the whole
episode to finish.

Suppose an agent moves from state A to state B.

It can update its estimate of A using:

-   The reward it just received.
-   Its current estimate of the value of B.

This is called **bootstrapping**.

### What is bootstrapping?

Bootstrapping means using an existing estimate to help update another
estimate.

For example, the agent may not know the true value of A or B. It uses
its current estimate of B to improve its estimate of A.

### Monte Carlo vs TD

  -----------------------------------------------------------------------
  Monte Carlo                         Temporal-Difference
  ----------------------------------- -----------------------------------
  Uses the return from a completed    Can update after each step
  episode                             

  Waits until the episode ends for    Does not need to wait for the
  the complete return                 episode to finish

  Does not bootstrap from a           Bootstraps using a next-state value
  next-state value estimate in the    estimate
  basic method                        
  -----------------------------------------------------------------------

### Chapter 2 --- Remember

1.  Immediate reward is not the whole story; future rewards matter.
2.  `V(s)` estimates the long-term value of a state.
3.  Gamma controls how strongly future rewards are discounted.
4.  Bellman's idea connects current value to immediate reward and future
    value.
5.  Dynamic Programming uses a known environment model to update values.
6.  Monte Carlo learns from complete episodes.
7.  TD learning can update step by step and uses bootstrapping.

------------------------------------------------------------------------

# Chapter 3 --- The Reinforcement Learning Loop

This chapter explains how an agent interacts with its environment and
how it can learn which actions are useful.

Imagine a robot vacuum cleaning a room. It needs to find dirt, move
towards it, clean it, avoid obstacles, and manage its battery.

## 1. The Agent--Environment Loop

The interaction follows a repeating cycle:

1.  The agent observes the current situation.
2.  It chooses an action.
3.  The environment responds.
4.  The agent receives a reward and observes the next situation.
5.  It chooses its next action.

This is called the **agent--environment interaction loop**.

For a robot vacuum:

-   **Agent:** The robot vacuum.
-   **Environment:** The room, dirt, obstacles, and other relevant
    conditions.
-   **Action:** Move north, move east, clean, and so on.
-   **Feedback:** A reward or penalty and the new situation.

The loop repeats until the task or episode ends.

## 2. Important RL vocabulary

  -----------------------------------------------------------------------
  Term                    Simple meaning          Robot vacuum example
  ----------------------- ----------------------- -----------------------
  Agent                   The decision-maker      Vacuum robot

  Environment             The world it interacts  Room
                          with                    

  State                   The current situation   Robot position, dirt
                                                  locations, battery

  Action                  A choice the agent can  Move east or clean
                          make                    

  Reward                  Immediate feedback      Positive reward for
                                                  cleaning

  Policy                  Strategy for choosing   Move towards nearby
                          actions                 dirt

  Episode                 One complete attempt    One cleaning run

  Trajectory              Sequence of states,     The robot's complete
                          actions and rewards     path and feedback
  -----------------------------------------------------------------------

### Policy

A **policy** tells the agent how to choose actions.

A simple hand-written policy might say:

-   If there is dirt under the robot, clean.
-   Otherwise, move towards the nearest dirt.
-   Stop when the room is clean.

In more advanced RL, a policy can be represented by a learned
mathematical function or neural network.

## 3. Reward vs Return

These terms are related but different.

-   **Reward:** Feedback from one step.
-   **Return:** The accumulated reward from a point in time onwards,
    often with future rewards discounted.

Suppose a robot receives:

  Step          Reward
  ----------- --------
  Move east       -0.1
  Clean           +1.9

Without discounting, the total return is:

`G₀ = -0.1 + 1.9 = 1.8`

If `γ = 0.9`, the discounted return from the first step is:

`G₀ = -0.1 + 0.9 × 1.9 = 1.61`

The general discounted-return idea is:

`Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + ...`

The further into the future a reward arrives, the more powers of gamma
are applied to it.

**Remember:** Reward is feedback for a step; return measures accumulated
future reward.

## 4. Terminated vs Truncated

An episode can stop for different reasons.

-   **Terminated:** The task's actual terminal condition has been
    reached. Example: The room is completely clean.
-   **Truncated:** The episode is stopped by an external limit. Example:
    The experiment stops after 20 steps, even though dirt remains.

This distinction matters because a task genuinely reaching its end is
different from an experiment being cut short. It can affect how an
algorithm handles future value estimates.

## 5. State Value vs Action Value

Two important functions help an agent evaluate its choices.

### State-value function: V(s)

`V(s)` estimates how much future return the agent can expect from being
in state `s`, while following a particular policy.

Ask:

> How good is this situation?

### Action-value function: Q(s, a)

`Q(s, a)` estimates the expected future return from taking action `a` in
state `s`, and then following the relevant policy.

Ask:

> How good is this particular action in this situation?

For example, suppose an agent is in one state and has these estimated
Q-values:

  Action     Estimated Q-value
  -------- -------------------
  North                      2
  South                      5
  East                       8
  West                       3
  Clean                      1

The agent currently estimates that moving east is the best choice
because it has the highest Q-value.

These values are estimates, not guaranteed outcomes.

  `V(s)`                          `Q(s,a)`
  ------------------------------- ---------------------------------
  Evaluates a state               Evaluates a state-action pair
  "How good is this situation?"   "How good is this action here?"

## 6. Q-Learning

**Q-Learning** is a model-free RL algorithm that learns action values
through experience. Model-free means it does not need a complete,
pre-programmed model of how the environment changes.

The agent repeatedly:

1.  Observes its current state.
2.  Chooses an action.
3.  Performs the action.
4.  Receives a reward.
5.  Observes the next state.
6.  Updates the Q-value.
7.  Continues.

At the beginning, the agent may have poor or uninformative Q-value
estimates. Through repeated experience, it improves them.

### The Q-Learning update

`Q(s,a) ← Q(s,a) + α [R + γ maxₐ′ Q(s′,a′) − Q(s,a)]`

This equation looks complicated, but its logic is simple:

> Adjust the old estimate towards a new learning target.

The parts are:

  Symbol           Meaning
  ---------------- -----------------------------------------------------
  `Q(s,a)`         Current estimate for taking action `a` in state `s`
  `α` (alpha)      Learning rate: how much to change the old estimate
  `R`              Reward received
  `γ` (gamma)      Discount factor
  `s′`             Next state
  `a′`             A possible action in the next state
  `max Q(s′,a′)`   Highest estimated action value in the next state

The target in this update is:

`Target = R + γ × maxₐ′ Q(s′,a′)`

The difference between the target and the old estimate is the
**Temporal-Difference (TD) error**:

`TD error = Target − Old estimate`

The update becomes:

`New estimate = Old estimate + α × TD error`

### Learning rate (alpha)

Alpha controls how strongly new information changes the old estimate.

-   `α = 0`: Do not update the estimate.
-   A small alpha: Make a small adjustment.
-   A larger alpha: Make a larger adjustment.
-   `α = 1`: Move all the way to the current target in this update.

Alpha is different from gamma:

-   **Alpha:** How much should I update my estimate?
-   **Gamma:** How much should I value future rewards?

### Why does Q-Learning use the maximum next-state Q-value?

The standard Q-Learning update is an *off-policy* update. Its target
assumes that, in the next state, the agent can choose the action with the
highest estimated Q-value. This is why the equation uses the maximum
over possible next actions.

In practice, the agent may still explore while learning, for example
with epsilon-greedy action selection.

## 7. Random, Oracle and Learned Policies

A small grid-world experiment can compare three strategies:

-   **Random policy:** Chooses actions without a useful strategy.
-   **Oracle policy:** Uses a good strategy supplied by the programmer.
-   **Learned policy:** Learns action values through experience, such as
    with Q-Learning.

The random policy may waste steps or fail. The oracle has useful
behaviour built in. A learned policy can discover behaviour that
performs as well as the oracle in a small environment.

The important lesson is not that learning always matches a hand-written
strategy. It is that an agent can discover useful decision-making
behaviour from reward feedback instead of being directly given every
correct action.

------------------------------------------------------------------------

# Connecting RL to AI Agents

Consider a research agent built with a framework such as LangGraph. It
needs to research a topic and write a report.

  RL concept    Research-agent example
  ------------- ----------------------------------------------------
  Agent         Research agent
  Environment   Search engine, papers, files and tools
  State         Current question, findings and research progress
  Action        Search, read a paper, run code, summarise or write
  Reward        A measure of task quality or successful completion
  Policy        Strategy for choosing the next action
  Episode       One complete research task
  Return        Accumulated reward across the task

The agent might learn that reading reliable sources before writing tends
to produce better reports.

However, **a normal LangGraph workflow is not automatically an RL
system**. It becomes an RL setup when a learning process actually
improves its action-selection policy using rewards or feedback.

------------------------------------------------------------------------

# Essential Concepts at a Glance

  -----------------------------------------------------------------------
  Concept                             One-line meaning
  ----------------------------------- -----------------------------------
  Reinforcement Learning              Learning to make decisions through
                                      interaction and feedback

  Agent                               The learner or decision-maker

  Environment                         The world the agent interacts with

  State                               The current situation

  Action                              A choice made by the agent

  Reward                              Immediate feedback

  Return                              Accumulated future reward

  Policy                              The agent's strategy for choosing
                                      actions

  Episode                             One complete attempt

  Exploration                         Trying actions to learn what works

  Exploitation                        Choosing what currently seems best

  Epsilon-greedy                      Explore randomly sometimes;
                                      otherwise choose the current best
                                      option

  Value function `V(s)`               How valuable a state is

  Action-value function `Q(s,a)`      How valuable an action is in a
                                      state

  Discount factor `γ`                 How much future rewards count

  Learning rate `α`                   How strongly new information
                                      changes an estimate

  Bellman equation                    Current value relates to immediate
                                      reward and future value

  Dynamic Programming                 Uses a known environment model to
                                      calculate or improve values

  Monte Carlo                         Learns from complete episodes

  TD Learning                         Learns step by step using estimates

  Bootstrapping                       Using an existing estimate to
                                      improve another estimate

  Q-Learning                          Learns action values using reward
                                      and the best estimated next-state
                                      action value

  TD error                            Difference between a learning
                                      target and the old estimate
  -----------------------------------------------------------------------

## The Four Most Useful Equations

### 1. Simplified Bellman relationship

`V(s) = R + γV(s′)`

Current value depends on immediate reward and the next state's value.
This is a simplified deterministic form.

### 2. Discounted return

`Gₜ = Rₜ₊₁ + γRₜ₊₂ + γ²Rₜ₊₃ + ...`

Return adds future rewards, discounting rewards that arrive later.

### 3. Q-Learning target

`Target = R + γ maxₐ′ Q(s′,a′)`

Immediate reward plus the discounted best estimated action value in the
next state.

### 4. Q-Learning update

`New Q = Old Q + α(Target − Old Q)`

Move the old estimate towards the new target. The difference is the TD
error.

------------------------------------------------------------------------

# Quick Self-Test

Try to answer these without looking at the notes:

1.  What is the main difference between supervised learning and RL?
2.  What is the difference between exploration and exploitation?
3.  What does gamma control?
4.  Why can a state with zero immediate reward still have high value?
5.  What is the central idea behind Bellman's equation?
6.  How does Monte Carlo learning differ from TD learning?
7.  What does bootstrapping mean?
8.  What is the difference between `V(s)` and `Q(s,a)`?
9.  What does the learning rate alpha control?
10. Why does Q-Learning use the maximum estimated Q-value in the next
    state?

## Suggested answers

1.  Supervised learning uses labelled examples; RL learns through
    actions and feedback.
2.  Exploration tries options to gain information; exploitation uses the
    option currently believed to be best.
3.  How strongly future rewards are discounted.
4.  Because it may lead to valuable future states.
5.  Current value can be broken into immediate reward plus future value.
6.  Monte Carlo learns from complete episodes; TD can update after each
    step using estimates.
7.  Using an existing estimate to improve another estimate.
8.  `V(s)` evaluates a state; `Q(s,a)` evaluates an action taken in a
    state.
9.  How strongly new information changes the old estimate.
10. Standard Q-Learning estimates the value of acting optimally from the
    next state.

------------------------------------------------------------------------

## What to learn next

After these foundations, a natural next step is **Markov Decision
Processes (MDPs)**. MDPs provide a formal way to describe states,
actions, rewards, transition probabilities and decision-making over
time.

Once MDPs are clear, it becomes easier to understand policy evaluation,
policy improvement, value iteration, Q-Learning in more depth, and later
methods such as PPO and RLHF.

**Revision advice:** Focus first on understanding the agent--environment
loop, exploration vs exploitation, value functions, Bellman's idea,
Monte Carlo vs TD, and the Q-Learning update. These are the core ideas
from the first three chapters.
