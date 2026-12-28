# 6.4 Preference alignment through reinforcement learning

One of the ideas behind reinforcement learning (RL) comes from early research on how animals learn. Edward Thorndike proposed the *law of effect*. When an action has a satisfying outcome, the animal becomes more likely to repeat that action in a similar situation. B. F. Skinner developed the theory of *operant conditioning*, studying how reinforcement and punishment shape behavior.

Computer scientists began to explore how machines could also learn from the consequences of their actions. By the 1980s, advances in computing and mathematical theory helped bring these ideas together in what we now call reinforcement learning.

## 6.4.1 The basic elements of reinforcement learning

The learner in an RL system is called the **agent**. Six concepts help describe how the agent makes decisions.

- **State.** The state describes a system at a given moment. In a board game, it might specify the positions of all the pieces. For a self-driving car, it might include speed, location, and the positions of nearby obstacles.
- **Action.** An action is something the agent can do in a given state. A cyclist can move forward, stop, or turn. More complex systems can offer a very large set of actions.
- **Reward.** A reward is a numerical signal from the environment. It may be positive or negative, and an action can have consequences that affect rewards many steps later.
- **Policy.** The policy determines how the agent selects an action in each state. It can specify a particular action or give a probability for each possible action.
- **Value function.** The value of a state estimates the return the agent can expect if it starts there and follows a particular policy. This lets the agent weigh an immediate reward against future consequences.
- **Model.** Some RL systems learn or use a model of the environment to predict the consequences of possible actions. These predictions can help the agent plan ahead.

![An agent takes actions and receives rewards and new states from the environment](../images/6-images/7.1-1.png)

The agent learns through repeated interactions with its environment.

1. Observe the current state.
2. Use the policy to select an action in that state.
3. Carry out the action.
4. Receive a reward and observe the new state.
5. Use the experience to improve the policy for future decisions.

An agent can update its policy after each step or collect several interactions before updating. Either way, it learns from trying actions and observing the results.

## 6.4.2 The objective of reinforcement learning

**The goal is to learn a policy that maximizes the expected cumulative reward.** Imagine a player walking, jumping, and fighting opponents in a game. A sequence of moves might earn a high score or complete a level. The reward signal tells the agent how much progress those moves made toward the goal.

Let the policy $\pi$ choose an action in each state $s$. The sequence of states and actions that results from these decisions is a *trajectory*. We want to maximize the expected return $R(\tau)$ over possible trajectories.

$$
E(R(\tau))_{\tau \sim P_{\theta}(\tau)} = \sum_{\tau} R(\tau) P_{\theta}(\tau)
$$

- $E(R(\tau))_{\tau \sim P_{\theta}(\tau)}$ is the expected return under the trajectory distribution induced by the policy and environment.
- $R(\tau)$ is the return for a particular trajectory, here the sum of all rewards from the initial state to the terminal state.
- $\tau$ denotes one trajectory.
- $P_{\theta}(\tau)$ is the probability of that trajectory under the policy with parameters $\theta$.
- $\theta$ denotes the parameters that govern the policy's behavior.

One way to learn this policy is gradient ascent. We repeatedly adjust $\theta$ in a direction that increases our estimate of $E(R(\tau))_{\tau \sim P_{\theta}(\tau)}$.

The feedback comes from interacting with the environment, so the agent can learn without a person labeling the correct action at every step. Researchers have applied this approach to robot control, autonomous driving, financial trading, and games. AlphaGo and AlphaZero showed how much a policy could improve through repeated play in games such as Go and chess.

For a language model, the actions can be the tokens in a reply. To guide the model toward responses that people prefer, we need a way to turn human judgments into rewards.

## 6.4.3 Reward models

Pretrained models such as Llama and Qwen can interpret and generate text, but their responses may fall short of what users need. **Instruction tuning** gives the model examples of prompts and desired responses for tasks such as conversation, question answering, and text generation.

Even after instruction tuning, several answers to a prompt might be factually correct. People may still prefer one answer because it is clearer, more useful, or safer. In **reinforcement learning from human feedback (RLHF)**, annotators compare or rank candidate responses. Their judgments then guide the model toward the kinds of responses they prefer.

Asking a person to evaluate every new response during training would be slow and expensive. A **reward model** learns to score responses from human preference data. Once trained, it can supply a reward for a new prompt and response without waiting for a fresh human judgment.

## 6.4.4 Building a preference dataset

A reward model needs examples of how people evaluate different answers to the same question. Each prompt in a preference dataset comes with candidate answers, also called *completions*, and judgments about which ones are better.

1. **Generate candidates.** Choose a set of prompts and use a model that has already had some instruction tuning to generate several responses to each one.
2. **Collect human judgments.** Ask expert or crowdsourced annotators to evaluate the answers using shared criteria. These might include accuracy, completeness, relevance to the conversation, fluency, and adherence to ethical and safety guidelines. A ranking lets us identify which answers the annotators preferred.
3. **Structure the data.** Store the prompts, candidate answers, and judgments in a format such as JSON or CSV. For a pairwise comparison, put the preferred answer in `chosen` and the less preferred answer in `rejected`. The pair provides a training signal that teaches the reward model to give the preferred answer a higher score.

Here are two questions with pairs of answers and the annotators’ preferences.

<!-- code:1 -->

In the example about Python lists, the preferred answer explains that a list is ordered and mutable and that you can access its elements by index. The other answer says only that a list stores data. The extra detail makes the first response more informative and useful to a learner.

## 7.2.2 Training the reward model

We can train the reward model with the Transformer Reinforcement Learning (TRL) library. In a typical RLHF workflow, the reward model is a separate component. It scores the language model's responses, and the RL training algorithm uses those scores to update the policy.
