# Reinforcement Learning Foundations: MDPs, States, Actions, Policies and Returns

A simple revision guide

## 1. What is Reinforcement Learning?

Reinforcement Learning (RL) is a way of teaching an agent to make decisions by letting it interact with an environment.

The agent:
1. observes the current situation,
2. chooses an action,
3. receives a reward and a new situation,
4. uses experience to improve future decisions.

Example: a robot learns to reach a destination. Moving closer may earn a small reward, reaching the destination earns a large reward, and hitting an obstacle earns a penalty.

Unlike supervised learning, we do not necessarily give the agent the correct action for every situation. Instead, it learns from the consequences of its actions.

## 2. The RL interaction loop

At time step `t`:

- `S_t`: current state
- `A_t`: action chosen by the agent
- `R_(t+1)`: reward received after the action
- `S_(t+1)`: next state

The loop is:

`State -> Agent chooses action -> Environment responds with reward and next state -> repeat`

An episode is one complete run of this interaction, such as one attempt by the robot to reach the goal. An episode may end at a terminal state, such as reaching the goal or falling into a hazard.

## 3. What is an MDP?

A Markov Decision Process (MDP) is a mathematical way to describe a decision-making problem where actions affect what happens next and rewards tell us how good the outcomes are.

A common finite MDP is written as:

`(S, A, P, R, gamma)`

Its five parts are:

| Symbol | Name | Meaning |
|---|---|---|
| `S` | States | All situations the agent can be in |
| `A` | Actions | Choices available to the agent |
| `P` | Transition model | Probabilities of reaching possible next states after an action |
| `R` | Reward model | Immediate reward associated with an outcome |
| `gamma` | Discount factor | How much future rewards count compared with immediate rewards |

An MDP describes the problem. It does not, by itself, mean that the agent has already learned how to solve it.

### Example: robot in a maze

- States: each walkable square in the maze.
- Actions: move north, south, east or west.
- Transition model: when the robot tries to move east, it might move east with probability 0.8, slip north with probability 0.1, or slip south with probability 0.1.
- Rewards: +10 for reaching the goal, -20 for entering a hazard, and -0.1 for an ordinary move.
- Discount factor: perhaps 0.95.

This is an MDP because it specifies situations, choices, possible outcomes, rewards and the importance of future rewards.

## 4. States

A state is the information representing the agent's current situation, sufficient for making decisions in the problem.

For a maze robot, the state could simply be its grid position, such as `(row=2, column=3)`.

For a self-driving car, a state might include speed, lane position, nearby vehicles and traffic-light status.

A state should contain the information needed to predict what can happen next. If important information is missing, the process may not be Markov.

### Markov property

The Markov property says:

> Once we know the current state and action, the earlier history does not provide extra information needed to predict the next state.

In probability notation:

`P(S_(t+1) | S_t, A_t, past) = P(S_(t+1) | S_t, A_t)`

In plain language: the current state is a sufficient summary of the past for predicting the next step.

This does not mean the past never matters. It means its relevant information must already be represented in the current state.

## 5. Actions

An action is a choice the agent can make in a state.

For the robot:
- move north,
- move south,
- move east,
- move west.

The set of available actions is often written as `A`.

Some problems have the same actions in every state. Others have state-dependent legal actions. For example, a robot cannot move through a wall.

An action does not always produce the intended result. In a stochastic environment, the robot may slip or be pushed by an external force.

## 6. Transition model and transition probabilities

The transition model describes what may happen after the agent takes an action in a state.

It is commonly written:

`P(s' | s, a)`

Read this as: probability that the next state is `s'`, given that the current state is `s` and the action is `a`.

Example: from the current square, choosing east might produce:

- east square: probability 0.8
- north square: probability 0.1
- south square: probability 0.1

The probabilities of all possible next outcomes must add up to 1.

### Deterministic vs stochastic environments

- Deterministic: an action always produces the same next state.
- Stochastic: an action can produce different next states, each with some probability.

Real-world environments are often stochastic because of uncertainty, noise or imperfect control.

## 7. Rewards

A reward is a numerical signal from the environment telling the agent how good or bad an immediate outcome is.

Examples:
- reaching the goal: `+10`
- hitting a hazard: `-20`
- taking an ordinary step: `-0.1`

The reward is not necessarily the total quality of the whole journey. It is the immediate feedback at a particular step.

The agent's broad objective is to maximise the total expected return, not merely to maximise the next immediate reward.

Reward design matters. If rewards are poorly chosen, an agent may learn behaviour that technically earns high reward but does not achieve the intended real-world goal.

## 8. Policies

A policy is the agent's strategy: it tells the agent what action to choose in each state.

It is written as `pi` (π).

A deterministic policy chooses one action for a state:

`pi(s) = east`

A stochastic policy gives probabilities to possible actions:

- east: 0.7
- north: 0.2
- west: 0.1

A policy is therefore a mapping from states to actions, or to action probabilities.

The goal of RL is generally to find a good policy, often an optimal policy.

An optimal policy, written `pi*`, is a policy that achieves the highest expected return under the specified MDP and discount factor.

Important: optimality depends on the MDP definition. Change the transition probabilities, rewards or discount factor and the optimal policy may change.

## 9. Returns

A reward is immediate feedback. A return is the total accumulated reward from a time step onward.

For an episode with rewards `R1, R2, R3`, the undiscounted return is:

`G = R1 + R2 + R3`

For example, if the rewards are `-1, -1, +10`, the return is:

`G = -1 - 1 + 10 = 8`

The return helps evaluate the whole sequence of decisions, not just one action.

## 10. Discount factor

In many tasks, future rewards are discounted. The discount factor is written as `gamma` (γ), and usually:

`0 <= gamma <= 1`

The discounted return is:

`G_t = R_(t+1) + gamma*R_(t+2) + gamma^2*R_(t+3) + ...`

Example: rewards are `2, 3, 10` and `gamma = 0.9`.

`G = 2 + 0.9(3) + 0.9^2(10) = 12.8`

Why discount future rewards?
- A reward sooner may be preferred to the same reward much later.
- It helps keep the total mathematically manageable in continuing tasks.
- It controls how strongly the agent values long-term outcomes.

Interpretation:
- `gamma = 0`: only the immediate reward matters.
- `gamma` close to 1: future rewards matter almost as much as immediate rewards.
- A smaller gamma makes the agent more short-sighted; a larger gamma makes it more far-sighted.

Discounting is a modelling choice, not a universal statement that future rewards are objectively less important.

## 11. Value functions

A value function estimates how much future reward an agent can expect.

### State-value function: V(s)

`V_pi(s)` is the expected return when the agent starts in state `s` and follows policy `pi` afterwards.

In plain language: how good is it to be in this state if I keep following this strategy?

### Action-value function: Q(s, a)

`Q_pi(s, a)` is the expected return if the agent starts in state `s`, takes action `a` first, and then follows policy `pi`.

In plain language: how good is it to take this particular action here, assuming I follow the policy afterwards?

Difference:
- `V(s)`: value of a state under a policy.
- `Q(s,a)`: value of taking a particular action in a state under a policy.

The optimal state value is written `V*(s)`. It is the highest expected return achievable from state `s`.

## 12. Bellman idea: value now = reward now + value later

The Bellman equation expresses a simple idea:

> To judge a decision, consider the immediate reward and the value of what may happen next.

For a known transition model, the action value can be calculated as:

`Q(s,a) = sum over s' [ P(s'|s,a) * (R(s,a,s') + gamma * V(s')) ]`

If rewards are part of the transition outcome, the sum can be taken over both next states and rewards.

This is a probability-weighted average because one action may lead to several possible outcomes.

For optimal decisions:

`V*(s) = max over actions a of expected [ reward + gamma * V*(next state) ]`

The `max` means: compare the available actions and choose the one with the highest expected long-term value.

## 13. Planning and value iteration

Planning means calculating what to do using a known model of the environment.

If the agent knows the transition probabilities and rewards, it can reason about possible outcomes before acting.

Value iteration is a standard planning algorithm for known MDPs:

1. Start with an initial value estimate for every state, often zero.
2. For each state, examine every available action.
3. For each action, calculate the expected immediate reward plus discounted value of the next state.
4. Set the state's value to the largest action value.
5. Repeat these updates until values change very little.
6. Choose the action with the highest value in each state to obtain a policy.

This is how values are gradually improved and an optimal policy can be extracted.

## 14. Planning vs learning from experience

These are related but different:

- Planning: use a known model (`P` and `R`) to calculate good decisions.
- Learning: interact with the environment and use observed experience to improve decisions or estimates.

For example:
- Value iteration plans using a known MDP model.
- Q-learning learns action values from sampled experience and does not require the transition probabilities to be given in advance.

Both aim to find good actions, but they obtain information differently.

## 15. Terminal states and episodes

A terminal state ends an episode. Examples include:
- the robot reaches the goal,
- the robot enters a fatal hazard,
- a game ends.

Once a terminal state is reached, there are no further decisions in that episode. In standard episodic value calculations, the future value after termination is zero.

An episode is one complete sequence from its starting state until termination.

## 16. Complete example: robot navigating a risky maze

Suppose a robot starts at the bottom-left of a maze and must reach the goal at the bottom-right.

- State: robot's current square.
- Actions: north, south, east, west.
- Transition model: movement succeeds most of the time, but the robot sometimes slips.
- Reward: +10 for reaching the goal, -20 for entering a hazard, -0.1 per ordinary move.
- Discount factor: 0.95.
- Policy: the robot's rule for choosing a direction in every square.
- Return: the total discounted reward from the journey.
- Value: the expected return from a state or state-action pair.

The shortest route may pass close to hazards. A longer route may be safer.

The best policy is not automatically the shortest route. It is the route with the highest expected return, given the rewards, risks and discount factor.

If slipping becomes more likely, the optimal policy may change from the shortcut to the safer route. This illustrates why an MDP accounts for uncertainty.

## 17. Common confusions

| Do not confuse | Difference |
|---|---|
| State vs action | State is where/situation the agent is; action is what it chooses to do |
| Reward vs return | Reward is immediate; return accumulates future rewards |
| Reward vs value | Reward is feedback from one transition; value estimates expected future return |
| Policy vs value function | Policy says what to do; value says how good a state/action is |
| Model vs policy | Model predicts what happens; policy chooses what to do |
| Planning vs learning | Planning uses a known model; learning improves from experience |
| Shortest path vs best policy | The best policy maximises expected return, which may favour safety over speed |

## 18. The complete picture to remember

The MDP defines the decision problem:

`States + Actions + Transition model + Rewards + Discount factor`

The agent follows a policy:

`Policy: state -> action (or action probabilities)`

The environment responds:

`(state, action) -> reward + next state`

The agent's objective:

`Maximise expected return`

Value functions help estimate future return, and planning or learning methods help find a strong policy.

## 19. Quick self-test

1. What are the five components of an MDP?
2. What is the difference between a state and an action?
3. Why can one action lead to multiple next states?
4. What does the Markov property mean?
5. How is a reward different from a return?
6. What does gamma control?
7. What does a policy tell an agent?
8. What is the difference between `V(s)` and `Q(s,a)`?
9. Why might a longer route be better than a shorter one?
10. How does value iteration use a known model?

## 20. One-minute revision

- **MDP:** mathematical description of a sequential decision problem.
- **State:** current situation.
- **Action:** choice made by the agent.
- **Transition model:** probability of each possible next state.
- **Reward:** immediate numerical feedback.
- **Policy:** rule for choosing actions.
- **Return:** accumulated reward over time.
- **Discount factor:** controls the importance of future rewards.
- **Value function:** expected future return from a state or action.
- **Bellman equation:** immediate reward plus discounted future value.
- **Value iteration:** repeatedly improves state values using a known MDP model.
- **Optimal policy:** policy with the highest expected return.

## Sources and further reading

- Steven Davenport, *Learn Reinforcement Learning, Chapter 04: MDPs and Planning Under Uncertainty*: https://stevendavenport.github.io/LearnRL/chapter04/
- OpenLearn, *Reinforcement Learning, 4.1: Bandits, MDPs, and Planning*: https://openlearn.urmzd.com/ml/03-reinforcement-learning/01-bandits-mdps-and-planning/
