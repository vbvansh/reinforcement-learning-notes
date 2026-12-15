# Reinforcement Learning & LLM Post-Training

## Revision Notes: Lesson 5 --- IPO and Lesson 6 --- KTO

These notes cover the two preference-optimization methods studied after
DPO.

------------------------------------------------------------------------

# Lesson 5: Identity Preference Optimization (IPO)

## 1. What is IPO?

**Identity Preference Optimization (IPO)** is an offline
preference-optimization method for aligning a language model using human
preference comparisons.

A preference example typically contains:

-   `x`: a prompt
-   `y_w`: the chosen/preferred response
-   `y_l`: the rejected/less-preferred response

IPO was introduced in the paper **"A General Theoretical Paradigm to
Understand Learning from Human Preferences"** by Rafael Rafailov and
colleagues.

Paper: https://arxiv.org/abs/2310.12036

The central idea is to learn from chosen/rejected response pairs while
targeting a particular preference margin, rather than continually
encouraging the preference difference to grow.

## 2. Why was it introduced?

DPO directly optimizes a model to distinguish preferred responses from
rejected ones. Its logistic objective keeps rewarding a larger
preference margin.

A concern in preference optimization is **over-optimization**: pushing
too hard on a finite or imperfect preference dataset can make the model
excessively fit those preferences and potentially harm generalization or
response quality.

IPO uses a squared-error objective that aims for a target margin. It
penalizes the preference difference when it is either below or above
that target.

This does not guarantee that overfitting is eliminated; it changes the
optimization objective to address a particular concern.

## 3. Core intuition

Imagine teaching a student to distinguish a good answer from a poor one.

You want the student to prefer the good answer, but you do not need to
push that preference difference to infinity. You aim for a reasonable
target margin.

-   If the preference difference is too small, the loss encourages it to
    increase.
-   If it reaches the target, the loss is minimized.
-   If it becomes too large, the loss increases again.

**Memory hook:** DPO encourages a larger preference difference; IPO aims
for a target preference difference.

## 4. Important terminology

  -----------------------------------------------------------------------
  Term                                Meaning
  ----------------------------------- -----------------------------------
  Chosen response (`y_w`)             Response preferred by the annotator

  Rejected response (`y_l`)           Response preferred less by the
                                      annotator

  Policy (`πθ`)                       Current trainable language model

  Reference policy (`πref`)           Frozen baseline model, commonly the
                                      SFT model

  Log probability                     Log of the probability assigned to
                                      a response

  Implicit reward                     Reward-like score calculated from
                                      the policy/reference probability
                                      ratio

  Preference margin                   Difference between chosen and
                                      rejected relative scores

  `β`                                 Positive scaling /
                                      regularization-related
                                      hyperparameter
  -----------------------------------------------------------------------

## 5. Build the IPO objective

The reference-relative implicit reward for a response is:

\[
r\_`\theta`{=tex}(x,y)=`\beta`{=tex}`\log`{=tex}`\frac{\pi_\theta(y|x)}{\pi_{\mathrm{ref}}(y|x)}`{=tex}
\]

For the chosen and rejected responses, subtract their implicit rewards:

\[ r\_`\theta`{=tex}(x,y_w)-r\_`\theta`{=tex}(x,y_l) \]

The factor `β` is common to both terms. Define the unscaled preference
difference:

\[ h\_`\theta `{=tex}=
`\log`{=tex}`\frac{\pi_\theta(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)}`{=tex} -
`\log`{=tex}`\frac{\pi_\theta(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}`{=tex}
\]

The standard IPO loss is:

\[ `\boxed{
\mathcal{L}_{\mathrm{IPO}} =
\mathbb{E}_{(x,y_w,y_l)\sim D}
\left[
\left(h_\theta-\frac{1}{2\beta}\right)^2
\right]
}`{=tex} \]

### What each part means

-   `E`: average across preference examples.
-   `hθ`: how much more the current policy has shifted toward the chosen
    response than the rejected response, relative to the reference.
-   `1/(2β)`: target margin in the unscaled log-ratio space.
-   Squared difference: penalizes deviations both below and above the
    target.

The corresponding target difference in the scaled implicit-reward space
is `β × 1/(2β) = 1/2`.

## 6. Numerical example

Let `β = 0.5`.

Then the target margin is:

\[ `\frac{1}{2\beta}`{=tex}=`\frac{1}{2(0.5)}`{=tex}=1 \]

The loss for a single example is:

\[ L=(h\_`\theta-1`{=tex})\^2 \]

    Preference difference `hθ`    Calculation   IPO loss
  ---------------------------- -------------- ----------
                           0.2   `(0.2 − 1)²`       0.64
                           1.0   `(1.0 − 1)²`          0
                           2.0   `(2.0 − 1)²`       1.00

The loss is smallest at the target margin of 1. It rises when the margin
is too small or too large.

## 7. Training workflow

1.  Start with an instruction-tuned/SFT model.
2.  Keep a frozen copy as the reference policy.
3.  Prepare offline preference examples: prompt, chosen response,
    rejected response.
4.  Calculate chosen and rejected response log probabilities under both
    the current and reference policies.
5.  Calculate `hθ`.
6.  Calculate the squared-error IPO loss.
7.  Backpropagate through the current policy and update it.
8.  Repeat over training batches. The reference model remains frozen.

### What IPO needs

-   Preference pairs: **yes**
-   Frozen reference model: **yes**, in the standard formulation
-   Separate reward model: **no**
-   Fresh online rollouts during each training step: **no**
-   PPO: **no**

## 8. Minimal PyTorch loss

This example assumes the four inputs are already-computed response-level
log probabilities. In an actual LLM trainer, calculate them carefully
using response-token masks; do not include prompt or padding tokens.

``` python
import torch

def ipo_loss(
    policy_chosen_logps,
    policy_rejected_logps,
    ref_chosen_logps,
    ref_rejected_logps,
    beta=0.5,
):
    chosen_log_ratio = policy_chosen_logps - ref_chosen_logps
    rejected_log_ratio = policy_rejected_logps - ref_rejected_logps

    preference_difference = chosen_log_ratio - rejected_log_ratio
    target = 1.0 / (2.0 * beta)

    return ((preference_difference - target) ** 2).mean()
```

Example:

``` python
policy_chosen = torch.tensor([-2.0])
policy_rejected = torch.tensor([-3.0])
ref_chosen = torch.tensor([-2.5])
ref_rejected = torch.tensor([-3.0])

loss = ipo_loss(
    policy_chosen,
    policy_rejected,
    ref_chosen,
    ref_rejected,
    beta=0.5,
)

print(loss.item())  # 0.25
```

Calculation:

-   Chosen log ratio: `-2.0 − (-2.5) = 0.5`
-   Rejected log ratio: `-3.0 − (-3.0) = 0`
-   Preference difference: `0.5 − 0 = 0.5`
-   Target: `1`
-   Loss: `(0.5 − 1)² = 0.25`

## 9. Applications

IPO can be used for preference-based post-training of
instruction-following models. For example, a dataset may prefer
accurate, clear, helpful responses over incorrect, confusing, or
unhelpful ones.

IPO does not automatically improve reasoning. It learns the preferences
represented in its training data. If the labels reward bad reasoning,
the model can learn the wrong behavior.

## 10. Advantages and limitations

### Advantages

-   No separate reward model is needed.
-   Uses an offline preference dataset.
-   Has a simple squared-error objective.
-   Explicitly targets a finite preference margin.

### Limitations

-   Standard IPO needs chosen/rejected pairs.
-   Standard IPO needs a frozen reference model.
-   It remains sensitive to preference-data quality and hyperparameters.
-   It does not guarantee that overfitting or alignment failures
    disappear.
-   It does not generate new experience or discover preferences by
    itself.

## 11. IPO vs DPO

  -----------------------------------------------------------------------
  Feature                 DPO                     IPO
  ----------------------- ----------------------- -----------------------
  Data                    Chosen/rejected pairs   Chosen/rejected pairs

  Reference model         Yes                     Yes

  Separate reward model   No                      No

  Typical training        Offline                 Offline

  Core loss               Logistic                Squared error

  Main objective behavior Encourages preference   Targets a particular
                          separation              margin

  Requires online         No                      No
  rollouts                                        
  -----------------------------------------------------------------------

The standard DPO loss can be written using the same `hθ`:

\[
`\mathcal{L}`{=tex}*{`\mathrm{DPO}`{=tex}}=-`\log`{=tex}`\sigma`{=tex}(`\beta `{=tex}h*`\theta`{=tex})
\]

IPO instead uses:

\[ `\mathcal{L}`{=tex}*{`\mathrm{IPO}`{=tex}}=
`\left`{=tex}(h*`\theta`{=tex}-`\frac{1}{2\beta}`{=tex}`\right`{=tex})\^2
\]

Do not conclude that one method is universally better. Their behavior
depends on data, model, hyperparameters, and evaluation.

## 12. IPO key takeaways

1.  IPO means Identity Preference Optimization.
2.  It learns from chosen/rejected preference pairs.
3.  It uses the current and frozen reference policies to form relative
    scores.
4.  It does not need a separately trained reward model.
5.  Its squared-error loss targets a preference margin of `1/(2β)` in
    unscaled log-ratio space.
6.  It is an offline preference-optimization method, not a PPO-style
    rollout algorithm.

------------------------------------------------------------------------

# Lesson 6: Kahneman-Tversky Optimization (KTO)

## 1. What is KTO?

**Kahneman-Tversky Optimization (KTO)** is a preference-optimization
method that can learn from individual desirable/undesirable feedback
labels.

A training example can contain:

-   `x`: a prompt
-   `y`: one response
-   A binary label saying whether that response is desirable or
    undesirable

Unlike DPO and IPO, KTO does not require every example to contain a
chosen response paired with a rejected response.

KTO was introduced in **"KTO: Model Alignment as Prospect Theoretic
Optimization"** by Kawin Ethayarajh, Winnie Xu, Niklas Muennighoff, Dan
Jurafsky, and Tatsunori Hashimoto.

Paper: https://arxiv.org/abs/2402.01306

## 2. Why was it introduced?

Pairwise preference data can be costly to collect. In many real
applications, feedback naturally arrives one response at a time:

-   Thumbs-up / thumbs-down
-   Helpful / not helpful
-   Accepted / rejected
-   Satisfactory / unsatisfactory

KTO makes use of these individual labels instead of requiring explicit
response comparisons.

Its conceptual inspiration comes from **Prospect Theory**, developed by
Daniel Kahneman and Amos Tversky. Prospect Theory studies how people
evaluate gains and losses relative to a reference point, and how
reactions to gains and losses can be asymmetric.

KTO adapts this general idea to preference optimization. It does not
mean that a language model literally makes human economic decisions.

## 3. Core intuition

Imagine reviewing a student's essay:

-   You say "good work" about one essay.
-   You say "this is confusing" about another.

You do not need to compare the two essays directly. Each one receives
its own positive or negative label.

KTO learns to make desirable responses more favorable and undesirable
responses less favorable relative to a reference point.

**Memory hook:** DPO/IPO learn from comparisons; KTO can learn from
individual good/bad labels.

## 4. Important terminology

  -----------------------------------------------------------------------
  Term                                Meaning
  ----------------------------------- -----------------------------------
  Desirable response                  Response labelled good / preferred

  Undesirable response                Response labelled bad /
                                      dispreferred

  Binary feedback                     One of two labels, such as
                                      desirable or undesirable

  Policy (`πθ`)                       Current trainable model

  Reference policy (`πref`)           Frozen baseline model

  Implicit reward                     Relative score calculated from
                                      current/reference log probabilities

  KL divergence                       Measures the difference between
                                      probability distributions

  KL reference point                  Baseline used in KTO's desirability
                                      calculation

  `λD`, `λU`                          Weights for desirable and
                                      undesirable examples
  -----------------------------------------------------------------------

Binary feedback refers to the label for each response. It does not mean
that the model can produce only two responses.

## 5. Mathematical objective

### Step 1: Calculate the implicit reward

\[ r\_`\theta`{=tex}(x,y)= `\beta`{=tex}`\log`{=tex}
`\frac{\pi_\theta(y|x)}{\pi_{\mathrm{ref}}(y|x)}`{=tex} \]

-   `x`: prompt
-   `y`: individual response
-   `πθ`: current policy
-   `πref`: frozen reference policy
-   `β`: scaling parameter

If the current policy assigns a response a higher probability relative
to the reference policy, its implicit reward is positive. If it assigns
a lower relative probability, the implicit reward is negative.

Example:

-   Reference probability = `0.10`
-   Current probability = `0.20`
-   `β = 0.5`

\[ r\_`\theta=0.5`{=tex}`\log`{=tex}(0.20/0.10) =0.5`\log 2`{=tex}
`\approx0.3466`{=tex} \]

### Step 2: Calculate the KL-based reference point

The conceptual reference point is:

\[ z\_{`\mathrm{ref}`{=tex}}= `\beta `{=tex}D\_{`\mathrm{KL}`{=tex}}
(`\pi`{=tex}*`\theta`{=tex}`\parallel`{=tex}`\pi`{=tex}*{`\mathrm{ref}`{=tex}})
\]

The divergence is averaged over prompts and responses sampled from the
current policy in the paper's formulation. Practical implementations may
estimate or approximate this quantity.

The reference point gives KTO a baseline for evaluating whether a
response's implicit reward is favorable.

### Step 3: Calculate desirability

The sigmoid function is:

\[ `\sigma`{=tex}(t)=`\frac{1}{1+e^{-t}}`{=tex} \]

For a desirable response:

\[ v_D(x,y)=
`\sigma`{=tex}(r\_`\theta`{=tex}(x,y)-z\_{`\mathrm{ref}`{=tex}}) \]

For an undesirable response:

\[ v_U(x,y)=
`\sigma`{=tex}(z\_{`\mathrm{ref}`{=tex}}-r\_`\theta`{=tex}(x,y)) \]

Notice the reversed subtraction:

-   Desirable: reward minus reference point.
-   Undesirable: reference point minus reward.

### Step 4: Complete KTO loss

\[ `\boxed{
\mathcal{L}_{\mathrm{KTO}}=
\mathbb{E}_{(x,y)\sim D}
\left[\lambda_y(1-v(x,y))\right]
}`{=tex} \]

where:

\[ v(x,y)=
```{=tex}
\begin{cases}
\sigma(r_\theta-z_{\mathrm{ref}}), & y\text{ desirable}\\
\sigma(z_{\mathrm{ref}}-r_\theta), & y\text{ undesirable}
\end{cases}
```
\]

And:

-   `λy = λD` for desirable examples.
-   `λy = λU` for undesirable examples.
-   `1 − v` is minimized, so the objective tries to make the appropriate
    desirability value large.

The weights let the practitioner control the relative importance of the
two feedback categories. They are not probabilities.

## 6. Numerical example

Assume:

\[
`\beta=0.5`{=tex},`\quad `{=tex}z\_{`\mathrm{ref}`{=tex}}=0.1,`\quad`{=tex}
`\lambda`{=tex}\_D=`\lambda`{=tex}\_U=1 \]

Suppose:

-   Desirable response A has implicit reward `rA = 0.5`.
-   Undesirable response B has implicit reward `rB = −0.3`.

### Desirable response A

\[ v_D=`\sigma`{=tex}(0.5-0.1)=`\sigma`{=tex}(0.4) \]

\[ v_D`\approx0.5987`{=tex} \]

\[ L_D=1(1-0.5987)=0.4013 \]

### Undesirable response B

\[ v_U=`\sigma`{=tex}(0.1-(-0.3))=`\sigma`{=tex}(0.4) \]

\[ v_U`\approx0.5987`{=tex} \]

\[ L_U=1(1-0.5987)=0.4013 \]

For these two equally weighted examples:

\[ L=`\frac{0.4013+0.4013}{2}`{=tex}=0.4013 \]

Both examples have the same distance from the reference point, in the
desired direction for their respective labels, so they have the same
loss in this example.

### What if the labels are not being satisfied?

If the desirable response's reward falls from `0.5` to `0`:

\[ v_D=`\sigma`{=tex}(0-0.1)=`\sigma`{=tex}(-0.1)`\approx0.4750`{=tex}
\]

\[ L_D=1-0.4750=0.5250 \]

Its loss increases.

If the undesirable response's reward rises from `−0.3` to `0.2`:

\[ v_U=`\sigma`{=tex}(0.1-0.2)=`\sigma`{=tex}(-0.1)`\approx0.4750`{=tex}
\]

\[ L_U=1-0.4750=0.5250 \]

Its loss also increases.

This demonstrates the direction of the objective.

## 7. Training workflow

1.  Start with an SFT model.
2.  Keep a frozen copy as the reference policy.
3.  Collect individual examples: prompt, response, desirable/undesirable
    label.
4.  Calculate response log probabilities under the current and reference
    policies.
5.  Calculate implicit rewards.
6.  Estimate the KL-based reference point.
7.  Calculate the appropriate desirable or undesirable KTO loss.
8.  Backpropagate through the trainable policy and update it.
9.  Repeat over batches.

### What KTO needs

-   Individual binary feedback: **yes**
-   Chosen/rejected pairs for every example: **no**
-   Frozen reference model: **yes**, in the standard formulation
-   Separate reward model: **no**
-   Fresh online rollouts during every training step: **no**
-   PPO: **no**

The original formulation estimates the KL reference point using
responses sampled from the current policy. Practical trainers may use
approximations, so the details of KL estimation matter.

## 8. Minimal PyTorch loss

This educational example assumes response-level log probabilities and an
already-estimated KL reference point. `True` means desirable and `False`
means undesirable.

``` python
import torch

def kto_loss(
    policy_logps,
    ref_logps,
    desirable_labels,
    kl_reference,
    beta=0.5,
    lambda_desirable=1.0,
    lambda_undesirable=1.0,
):
    rewards = beta * (policy_logps - ref_logps)

    desirable_values = torch.sigmoid(
        rewards - kl_reference
    )
    undesirable_values = torch.sigmoid(
        kl_reference - rewards
    )

    values = torch.where(
        desirable_labels,
        desirable_values,
        undesirable_values,
    )

    weights = torch.where(
        desirable_labels,
        lambda_desirable,
        lambda_undesirable,
    )

    return (weights * (1.0 - values)).mean()
```

This is the core loss, not a complete production trainer. A real LLM
implementation must correctly compute response-only token log
probabilities, mask prompt and padding tokens, handle the frozen
reference model, and estimate the KL reference point appropriately.

## 9. Applications

KTO can be useful when an application naturally collects feedback one
response at a time.

Examples:

-   Customer-support assistants receiving thumbs-up/down feedback.
-   Instruction-following models trained from helpful/not-helpful
    labels.
-   Safety tuning using desirable/undesirable labels.
-   Products that collect user satisfaction signals over many
    interactions.

KTO does not guarantee that feedback is correct. If users reward
confident but inaccurate answers, the model can learn that undesirable
pattern.

## 10. Advantages and limitations

### Advantages

-   Does not require a chosen/rejected pair for every example.
-   Can use naturally collected binary feedback.
-   Does not require a separate reward model.
-   Allows different weights for desirable and undesirable examples.
-   Can train offline from an existing feedback dataset.

### Limitations

-   Standard KTO requires a frozen reference model.
-   Feedback can be noisy or biased.
-   KL reference-point estimation matters.
-   Hyperparameters such as `β`, `λD`, and `λU` affect training.
-   An individual label does not directly tell the model which of two
    responses is better.
-   It does not automatically discover factual correctness or safety;
    these properties must be reflected in the feedback.

## 11. KTO vs DPO vs IPO

  --------------------------------------------------------------------------------
  Feature           DPO               IPO               KTO
  ----------------- ----------------- ----------------- --------------------------
  Data              Chosen/rejected   Chosen/rejected   Individual good/bad labels
                    pairs             pairs             

  Pair required per Yes               Yes               No
  example                                               

  Separate reward   No                No                No
  model                                                 

  Reference model   Yes               Yes               Yes

  Typical training  Offline           Offline           Offline

  Core objective    Logistic loss     Squared-error     Prospect-theory-inspired
                                      loss              sigmoid loss

  Explicit          No                No                Yes
  KTO-style KL                                          
  reference point                                       

  Fresh rollouts    No                No                No
  required each                                         
  update                                                
  --------------------------------------------------------------------------------

### Which data naturally fits each method?

  Available data                                                Methods to consider
  ------------------------------------------------------------- ---------------------
  Human comparison of two responses                             DPO or IPO
  Individual thumbs-up/thumbs-down labels                       KTO
  Preference pairs where a target-margin objective is desired   IPO

This is a starting point, not a universal recommendation. Evaluate
methods on the actual task and dataset.

## 12. KTO key takeaways

1.  KTO means Kahneman-Tversky Optimization.
2.  It is inspired by Prospect Theory.
3.  It can learn from individual desirable/undesirable labels instead of
    requiring response pairs.
4.  It calculates implicit rewards using current and reference policy
    probabilities.
5.  It uses a KL-based reference point.
6.  It uses different sigmoid expressions for desirable and undesirable
    responses.
7.  It does not require a separate reward model.
8.  Standard KTO uses a frozen reference policy and is an offline
    optimization method.

------------------------------------------------------------------------

# 13. Big-picture comparison: DPO, IPO, and KTO

  --------------------------------------------------------------------------------
  Question          DPO               IPO               KTO
  ----------------- ----------------- ----------------- --------------------------
  What feedback     Pairwise          Pairwise          Individual binary labels
  does it use?      preferences       preferences       

  Does each example Yes               Yes               No
  need two                                              
  responses?                                            

  Separate reward   No                No                No
  model?                                                

  Frozen reference  Yes               Yes               Yes
  model?                                                

  Offline training  Yes               Yes               Yes
  possible?                                             

  Main mathematical Logistic          Target-margin     Prospect-theory-inspired
  idea              preference        squared error     desirability objective
                    objective                           
  --------------------------------------------------------------------------------

## Do not confuse these categories

-   **Preference optimization methods:** DPO, IPO, and KTO directly
    optimize a policy using preference or desirability feedback.
-   **RL-based policy optimization methods:** GRPO and RLOO use
    generated rollouts and reward signals to update a policy. We will
    cover these in the next curriculum.

A method not requiring a separate reward model does not mean it requires
no reward signal or feedback. DPO and IPO use preference pairs; KTO uses
binary desirability labels.

------------------------------------------------------------------------

# 14. Quick revision questions

Try answering these without looking at the notes.

### IPO

1.  Why was IPO introduced as an alternative to DPO?
2.  What does the target margin `1/(2β)` represent?
3.  Why does IPO loss increase when the preference difference exceeds
    its target?
4.  Does standard IPO require a reference model?
5.  Does IPO need a separately trained reward model?

### KTO

1.  What problem does KTO solve that DPO and IPO do not directly
    address?
2.  What is the connection between KTO and Prospect Theory?
3.  What does the KL-based reference point represent?
4.  Why are the desirable and undesirable sigmoid expressions reversed?
5.  Can KTO train from individual thumbs-up/thumbs-down feedback?
6.  Does KTO require a separate reward model?

### Compare the methods

1.  Which method requires preference pairs?
2.  Which method accepts individual binary feedback?
3.  Which methods use a frozen reference model?
4.  Which of these methods require fresh rollouts for every update?

------------------------------------------------------------------------

# 15. Final memory sheet

  -----------------------------------------------------------------------
  Method                              Remember it as
  ----------------------------------- -----------------------------------
  DPO                                 Learn which of two responses is
                                      preferred using a logistic
                                      objective

  IPO                                 Learn which response is preferred
                                      while targeting a particular margin

  KTO                                 Learn from individual
                                      desirable/undesirable feedback
                                      using a KL-based reference point
  -----------------------------------------------------------------------

**The most important distinction:**

-   DPO and IPO need pairwise comparisons.
-   KTO can learn from individual feedback.
-   All three avoid a separately trained reward model in their standard
    formulations.
-   All three use a reference policy in their standard formulations.
-   These are offline preference-optimization approaches, unlike the
    rollout-based methods GRPO and RLOO that come later.

## Further reading

-   IPO paper: https://arxiv.org/abs/2310.12036
-   KTO paper: https://arxiv.org/abs/2402.01306
-   Hugging Face TRL IPO documentation:
    https://huggingface.co/docs/trl/main/en/ipo_trainer
-   Hugging Face TRL KTO documentation:
    https://huggingface.co/docs/trl/main/en/kto_trainer
