# Chapter 8. Reinforcement learning for large language models

Chapter 4 introduced reinforcement learning from human feedback (RLHF), reward models, proximal policy optimization (PPO), and the basic steps in aligning a model to follow instructions. Chapter 6 covered the engineering behind LLM training. In Chapter 7, we gave our agents the ability to plan, remember, and call tools.

Once an agent can search the web or execute code, the range of possible interactions becomes too broad for supervised fine-tuning alone to cover. The model needs to try actions, use the outcome to judge how well a sequence worked, and update its policy to reinforce successful behavior. This expands the role of reinforcement learning for LLMs from aligning answers with human preferences to teaching models how to act in an environment.

We begin with Group Relative Policy Optimization (GRPO), a widely used algorithm that connects rollouts, rewards, advantages, and policy updates. Next, we study On-Policy Distillation (OPD), where a teacher gives token-level guidance on states the student visits under its own policy. We then extend the training loop to a search engine and a code interpreter in two hands-on examples of agentic RL, Search-R1 and ReTool.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-1-chapter-roadmap.png" alt="Overview of the four topics in Chapter 8" width="90%">
    <p>Figure 8.1. Chapter 8 roadmap</p>
</div>

All four examples use PyTRIO 0.2.6. PyTRIO connects local data processing, environment interactions, and training control to remote sampling, forward and backward passes, and weight management. Each example follows the same five steps.

1. Generate one or more trajectories with the current policy.
2. Compute the training signal from the outcome or the teacher's feedback.
3. Align the prompt, response, old policy log probabilities, and advantages in a `Datum`.
4. Call `forward_backward()` and `optim_step()` to update the policy.
5. Refresh the sampling client so that the next rollout uses the new weights.

The example code is in `docs/chapter8`. Run the following command from the repository root to install the shared dependencies.

<!-- code:1 -->

The list of models supported by the PyTRIO service changes over time. Check which models are available before starting an experiment.

<!-- code:2 -->

> **Further reading.** For more algorithms and runnable examples of agentic RL, see the author's open-source project [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab). It also includes explanations, training code, and experiment records for algorithms and environments such as OPSD, DAPO, GSPO, and ALFWorld.

> **A note on cost.** The author chose PyTRIO over verl to simplify the setup and keep experiments affordable. The goal was to keep the combined cost of the four examples under CNY 200 using the minimal trial settings in this chapter, so readers can run the entire loop from rollout and reward through advantage calculation and policy update. Actual costs depend on the model, generation length, number of training steps, and evaluation size.

## 8.1 GRPO

> **Source code.** This section follows `01-demo-sync.py` and `02-demo-async.py` in the author's [agentic-rl-lab/01-grpo](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/01-grpo) repository. We walk through the synchronous script, `01-demo-sync.py`, and provide the complete asynchronous implementation alongside it.

The DeepSeekMath paper introduced GRPO. It retains PPO's on-policy approach to updates and estimates relative advantages by comparing several responses to the same question. This eliminates the need to train a separate value model. GRPO can use outcome rewards directly when answers are verifiable, making it a common choice for math, programming, and logic tasks.

### 8.1.1 From language model to RL policy

An autoregressive language model takes a prompt $x$ and generates a sequence of tokens $y=(y_1,y_2,\ldots,y_T)$ one at a time. The probability of the entire response factors into a product of conditional probabilities.

$$\pi_\theta(y\mid x) = \prod_{t=1}^{T} \pi_\theta(y_t\mid x,y_{\lt t}),$$

Here, $\pi_\theta$ is the language model policy with parameters $\theta$. Table 8.1 shows how RL concepts map to language modeling.

| RL concept | Meaning for an LLM |
| --- | --- |
| State $s_t$ | The prompt and all tokens generated so far |
| Action $a_t$ | The next token |
| Policy $\pi_\theta(a_t\mid s_t)$ | The model's probability distribution over the next token |
| Trajectory $\tau$ | A complete response or a multi-turn interaction that includes tool calls |
| Environment | A dataset grader, search engine, code interpreter, or similar system |
| Reward $R(\tau)$ | Feedback on answer correctness, formatting, tool execution, and so on |

A run of the model that generates a trajectory is called a **rollout**. Training aims to make actions in high-reward trajectories more likely and those in low-reward trajectories less likely. A simple form of the policy gradient is

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta} \left[ A(\tau) \nabla_\theta \log \pi_\theta(\tau) \right],$$

where $A(\tau)$ is the advantage function. A positive advantage encourages the behavior in a trajectory. A negative advantage discourages it.

The action space of an LLM spans its entire vocabulary, and a single response can run to hundreds or thousands of tokens. We also need to limit how far the new policy moves from the old one in each update to preserve existing capabilities. Two practical questions follow. How do we estimate advantages reliably? How do we use them to update the policy without destabilizing training?

### 8.1.2 From PPO to GRPO

PPO typically trains a value model to estimate the state value $V_\phi(s_t)$ and combines this estimate with the return to compute the advantage. For LLMs, the value model is often close in size to the policy model. It adds GPU memory, training, and synchronization costs. Errors in the value estimates can also affect policy updates.

GRPO compares responses within a group. Given a question $x$, we use the old policy $\pi_{\theta_{\mathrm{old}}}$ to sample $G$ responses.

$$\{y_1,y_2,\ldots,y_G\} \sim \pi_{\theta_{\mathrm{old}}}(\cdot\mid x).$$

A grader assigns rewards $r_1,r_2,\ldots,r_G$ to the responses. Standard GRPO normalizes each reward using the group mean and standard deviation.

$$A_i = \frac{r_i-\mathrm{mean}(r_1,\ldots,r_G)}{\mathrm{std}(r_1,\ldots,r_G)+\varepsilon}.$$

Responses scoring above the group mean get a positive advantage, and those below it get a negative advantage. A baseline specific to each question helps account for its difficulty. The policy can then learn which responses work better under the same conditions.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-2-grpo.png" alt="Sampling groups of responses and updating the policy with GRPO" width="90%">
    <p>Figure 8.2. Group sampling and policy updates in GRPO</p>
</div>

Suppose we sample four responses to one math problem. A rule-based grader gives rewards $[1,0,0,1]$, with a group mean of $0.5$. Subtracting only the mean gives the following advantages.

$$[0.5,-0.5,-0.5,0.5].$$

This encourages the two correct responses and discourages the two incorrect ones. To show how the group baseline works, the examples in this chapter default to

$$A_i=r_i-\bar r.$$

For a full experiment, you can also divide by the standard deviation. Both methods compare responses within the group, but they produce gradients on different scales. Keep the advantage calculation fixed when comparing runs.

One case is easy to miss. If every response in a group is correct or every response is wrong, every $A_i$ is zero. This **degenerate group** contributes no policy gradient. If the logs show a persistently high fraction of degenerate groups, consider changing the problem difficulty, sampling temperature, base model, or group size.

### 8.1.3 Rewards and reinforcement learning with verifiable rewards

GRPO converts rewards within a group into relative advantages. Reward quality still determines what the model learns. Math and programming tasks often allow deterministic, rule-based grading. Training with such feedback is known as **reinforcement learning with verifiable rewards (RLVR)**.

In our GSM8K example, the model must put the final number inside `\boxed{}`. Here is a minimal grader.

<!-- code:3 -->

Rule-based rewards are simple, inexpensive, and reproducible. A model can also learn to exploit gaps in the rules to score highly. Check at least these five aspects of a reward function.

- **Answer extraction.** Can the grader handle equivalent answers written as integers, decimals, fractions, or numbers with thousands separators?
- **Formatting versus correctness.** Use formatting as a secondary constraint. A well-formatted wrong answer should receive little credit.
- **Reference quality.** Incorrect labels push training in the wrong direction.
- **Information leakage.** Check that the prompt and tool outputs do not expose the reference answer directly.
- **Reward variation.** Too many groups with all-zero or all-one rewards deprive GRPO of comparisons to learn from.

Before a full training run, save some base model rollouts and manually inspect a sample of responses alongside their extracted answers and rewards. This often reveals problems sooner than tuning the learning rate.

### 8.1.4 Policy ratios and the update loss

The old policy generated the rollouts, and the update applies to the current policy. For response $i$ at token position $t$, the probability ratio of the current policy to the old policy is

$$\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t}\mid x,y_{i,\lt t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,y_{i,\lt t})} = \exp\left(\log\pi_\theta-\log\pi_{\theta_{\mathrm{old}}}\right).$$

The simplest importance sampling objective is

$$J_{\mathrm{IS}}(\theta) = \mathbb{E}_{i,t} \left[\rho_{i,t}(\theta)A_i\right].$$

If the ratio moves too far from 1, a few tokens can dominate the gradient. PPO uses a clipped objective to limit the incentive for large updates.

$$J_{\mathrm{PPO}}(\theta) = \mathbb{E}_{i,t} \left[\min\left(\rho_{i,t}A_i, \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right)\right].$$

The original GRPO objective in DeepSeekMath uses PPO-style clipping and a KL penalty relative to a reference policy. Our synchronous script, `01-demo-sync.py`, defaults to PyTRIO's built-in `importance_sampling` loss so you can see how `old_logprobs` and `advantages` interact with the current policy. Pass `--loss-fn ppo` to use the built-in PPO loss.

It helps to distinguish two decisions in this implementation.

- GRPO determines how to sample groups of responses to each question and compute advantages from their rewards.
- Importance sampling or PPO determines how those advantages contribute to the policy gradient.

### 8.1.5 Implementing synchronous GRPO from scratch

We will walk through one complete GRPO update in the order the synchronous script executes it. The example directory contains two standalone scripts.

| File | Execution | Purpose |
| --- | --- | --- |
| `01-demo-sync.py` | Synchronous | Main example for the walkthrough |
| `02-demo-async.py` | Asynchronous | Run rollouts concurrently for different prompts in a batch |

Both use the same data, rewards, advantages, Datum construction, and loss. The synchronous version lets us follow the control flow one step at a time.

**(1) Define the training configuration and rollout data**

The script supports two built-in PyTRIO losses for policy updates, `importance_sampling` and `ppo`.

<!-- code:4 -->

`GRPOConfig` collects the model, sampling, optimizer, and SwanLab settings. `RolloutSample` holds everything we need later to train on a single completion.

<!-- code:5 -->

The `logprobs` must come from the student at rollout time. Recomputing them after a policy update gives the new policy's log probabilities, which cannot stand in for the old ones. `parse_args()` converts command-line arguments into a `GRPOConfig` and uses `choices=LOSS_FNS` to restrict the loss to the two supported options.

**(2) Load GSM8K and build the prompt**

In GSM8K, the reference answer follows `####`. The model must put its final number in `\boxed{}`. We apply the same basic normalization to both answers.

<!-- code:6 -->

`build_prompt()` applies the model's own chat template to a worked example and the current question, then encodes the result as tokens.

<!-- code:7 -->

We load the training split with `load_dataset("openai/gsm8k", "main", split="train")`. For short trial runs, `pick_batch()` can wrap around to the start of the dataset. With `--all-data`, the script uses each training example at most once.

**(3) Sample a group of responses to one question**

`run_rollout_group()` handles GRPO sampling. One call to `sample()` takes a single prompt and returns a group of completions for that question through `num_samples=group_size`.

<!-- code:8 -->

The function performs four operations in sequence.

1. Save the completion tokens.
2. Save the old policy's log probability for each completion token at sampling time.
3. Use the rule-based grader to assign a reward of 0 or 1.
4. Compute `advantage = reward - mean_reward`.

If all responses in a group are correct or all are wrong, every advantage is zero. The main loop records the group as degenerate and skips it to avoid submitting Datum objects that carry no training signal.

**(4) Align PyTRIO Datum inputs and targets with a one-token shift**

An autoregressive model uses the token at each position to predict the next token. For a prompt of length $m$ and a completion of length $T$, all four arrays constructed by the script have length $m+T-1$.

<!-- code:9 -->

The prompt provides context only. We fill the corresponding positions of `target_tokens`, `logprobs`, and `advantages` with zeros. For the completion, we use the actual target tokens, their old policy log probabilities, and the same group-relative advantage for the entire response.

Consider a prompt of three tokens followed by a two-token completion.

<!-- code:10 -->

At the position of the last prompt token, `x3`, the model predicts `y1`, so the prompt mask has length `len(prompt_tokens) - 1`.

**(5) Choose importance sampling or PPO**

Both `importance_sampling` and `ppo` work with the same batch of GRPO Datum objects. PyTRIO implements both losses, so we only need to switch `loss_fn`.

<!-- code:11 -->

With `importance_sampling`, the objective directly multiplies the policy probability ratio by the advantage. With `ppo`, PyTRIO applies PPO clipping to the same data. The GRPO rollouts, rewards, and group-relative advantages stay the same.

**(6) Put together a synchronous training step**

`main()` first creates the training client, sampling parameters, and optimizer.

<!-- code:12 -->

Each step starts by creating a fresh sampler from the current training weights. The script then runs rollouts one question at a time.

<!-- code:13 -->

Refreshing the sampler here keeps training on-policy. Once step $k$ updates the weights, step $k+1$ generates fresh trajectories using those weights. The synchronous script explicitly waits for each result after submitting the forward and backward passes and the optimizer step.

<!-- code:14 -->

Finally, the script records the batch mean reward, fraction of degenerate groups, mean generation length, number of tokens contributing to training, and `loss_mean`. It also saves the LoRA weights for sampling.

<!-- code:15 -->

### 8.1.6 Running the synchronous and asynchronous scripts

Log in to TRIO, then run a one-step synchronous trial from the repository root.

<!-- code:16 -->

The asynchronous version takes the same training arguments.

<!-- code:17 -->

The asynchronous script uses the same algorithm and data. The differences lie in how it schedules the work.

| Stage | Synchronous | Asynchronous |
| --- | --- | --- |
| Rollout for one question | `sample(...).result()` | `await sample_async(...)` |
| Multiple questions in a batch | Process sequentially | Run concurrently with `asyncio.gather()` |
| Refresh the sampler | Return synchronously | `await save_weights_and_get_sampling_client_async()` |
| Forward and backward passes | Call `forward_backward()`, then `.result()` | Await `forward_backward_async()`, then `await` the returned future |
| Optimizer step | Call `optim_step()`, then `.result()` | Await `optim_step_async()`, then `await` the returned future |
| Entry point | `main(config)` | `asyncio.run(main(config))` |

The synchronous version makes the algorithm easy to follow. For larger experiments with several independent prompts in each batch, the asynchronous version can reduce waiting time by issuing remote requests concurrently.

Start by monitoring the metrics the script actually logs.

| Metric | Meaning | What to check |
| --- | --- | --- |
| `reward` | Mean of the per-prompt accuracies in the batch | If it stays flat, check the reward function, problem difficulty, and learning rate |
| `frac_degenerate` | Fraction of groups with all correct or all incorrect responses | A high value means few groups provide useful relative advantages |
| `rollout/avg_gen_len` | Mean number of tokens per completion | Check for truncation if this approaches `max_tokens` |
| `train_tokens` | Completion tokens with nonzero advantage | Zero means the step has no training signal |
| `loss_mean` | Main loss for the current policy update | If it fluctuates sharply, check the learning rate and probability ratios |

We now have a complete training loop. The current policy samples groups, a rule-based environment rewards outcomes, comparisons within each group yield advantages, and PyTRIO updates the policy. OPD keeps this on-policy data flow and uses feedback from a teacher on each token as the training signal.

## 8.2 On-Policy Distillation

> **Source code.** This section follows `01-demo-sync.py` and `02-demo-async.py` in the author's [agentic-rl-lab/02-opd/general-opd](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/02-opd/general-opd) repository. We walk through the synchronous script, `01-demo-sync.py`, and provide the complete asynchronous implementation alongside it.

Distilling capabilities from one LLM into another typically involves a stronger **teacher** and a smaller **student**. In conventional knowledge distillation, the student learns to match the teacher's probability distribution on a fixed set of examples collected in advance. As the student changes during training, a gap can open up between the states in the dataset and those the student actually visits.

In On-Policy Distillation (OPD), the student generates a response using its current policy. The teacher then scores the student's trajectory one token at a time. Each round of supervision therefore takes place on the student's current state distribution. The teacher gives dense probability feedback on the student's actions without generating a separate response or participating in backpropagation.

OPD has become an important approach to transferring reasoning skills, recovering capabilities, and continual learning. It also fits naturally into an RL training loop. The student generates on-policy trajectories, the teacher's log probabilities supply a token-level training signal, and the updated student generates the next batch.

### 8.2.1 From offline to on-policy distillation

Let $\pi_T$ denote the teacher and $\pi_\theta$ the student. Offline distillation fixes a dataset $\mathcal D$ and minimizes the difference between the two distributions over states drawn from it.

$$\mathcal L_{\mathrm{offline}} = \mathbb E_{s\sim\mathcal D} \left[D\bigl(\pi_T(\cdot\mid s),\pi_\theta(\cdot\mid s)\bigr)\right].$$

This is simple to implement, but its effectiveness depends on how well the dataset covers states the student encounters at inference time. Suppose most examples are high-quality teacher trajectories. If the student makes a mistake early in generation, the next state may never have appeared in the distillation data. The student then lacks teacher guidance for the rest of that out-of-distribution trajectory.

In OPD, the current student samples the trajectory,

$$y\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x),$$

and the teacher computes the conditional log probability of each token in that same student completion.

$$\log\pi_T(y_t\mid x,y_{\lt t}).$$

Each training iteration has three steps.

1. **Student rollout.** The student generates a response using its current weights.
2. **Teacher feedback.** The teacher computes log probabilities for exactly the same prompt and completion.
3. **Student update.** We turn the difference between the two models' log probabilities into a token-level signal and update the student.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-3-opd.png" alt="The teacher scores tokens in the student's own trajectories during OPD" width="90%">
    <p>Figure 8.3. Teacher feedback on the student's own trajectories in OPD</p>
</div>

In Figure 8.3, the teacher performs only a forward pass. Gradients also stop at the student's sampling operation. Backpropagation runs from the constructed training objective to the current student parameters. These gradient boundaries let OPD reuse existing rollout and policy optimization infrastructure.

### 8.2.2 Reverse KL and token-level training signals

OPD can use various measures of divergence between distributions. This chapter uses reverse KL divergence.

$$D_{\mathrm{KL}}\left(\pi_\theta\,\|\,\pi_T\right) = \mathbb E_{y\sim\pi_\theta} \left[\log\pi_\theta(y\mid x)-\log\pi_T(y\mid x)\right].$$

For token $t$ sampled by the student, we obtain the following Monte Carlo estimate of its contribution.

$$d_t = \log\pi_{\theta_{\mathrm{old}}}(y_t\mid x,y_{\lt t})-\log\pi_T(y_t\mid x,y_{\lt t}).$$

When $d_t>0$, the student assigns the token a higher probability than the teacher does. When $d_t<0$, the teacher assigns it a higher probability. To minimize reverse KL, we define the training advantage as

$$A_t=-\beta d_t,$$

where $\beta$ controls the strength of distillation. Each completion token receives its own signal. This feedback is much denser than a single binary reward at the end of a response.

Reverse KL tends to be **mode-seeking**. The student concentrates probability on regions where the teacher already assigns high probability. This makes reverse KL useful for transferring the teacher's high-confidence behavior to a smaller model. Results also depend on the capability gap between teacher and student, their reasoning styles, and tokenizer compatibility. Size alone is an incomplete criterion for choosing a teacher. It must provide useful new signals the student can learn from on its current trajectories.

Table 8.2 compares the data sources for the GRPO and OPD examples in this chapter.

| Aspect | GRPO | OPD |
| --- | --- | --- |
| Trajectories | Current policy | Current student |
| Feedback | Environment or rule-based grader | Teacher's probability distribution |
| Signal granularity | Typically one reward per trajectory | One signal per completion token |
| Need for reference answers | Usually requires a verifiable outcome | Prompts alone suffice |
| Additional models | Can dispense with a value model | Requires a teacher forward pass |
| Main risks | Reward hacking and degenerate groups | Incompatible teacher or unsuitable capability gap |

### 8.2.3 Why the teacher must score the student's exact trajectory

The teacher and student must score the same target token under the same prefix. If the teacher generates its own response and the student learns from it, we are back to conventional distillation on synthetic data.

In PyTRIO, concatenate the prompt and student completion, then call the teacher's `compute_logprobs()`.

<!-- code:18 -->

Log probability indices can differ by one position across SDKs. Array length alone cannot tell us where to slice. Start with a short, known sequence and determine whether each returned entry gives the log probability of the current token or of the next token. Then test the boundary between prompt and completion. The code in this chapter follows the PyTRIO 0.2.6 convention.

The teacher and student also need compatible tokenizers. If the same sequence of token IDs represents different strings in the two models, subtracting the log probabilities is meaningless even when the arrays have equal length. Run these checks before a full training run.

<!-- code:19 -->

For models in the same family with different chat templates, render the entire prompt once with the student tokenizer. Have the teacher score that token sequence directly. Applying each model's own template would give them different contexts.

### 8.2.4 Implementing synchronous OPD from scratch

The OPD directory also includes two standalone scripts.

| File | Execution | Purpose |
| --- | --- | --- |
| `01-demo-sync.py` | Synchronous | Main example for the walkthrough |
| `02-demo-async.py` | Asynchronous | Run student rollouts and teacher log probability requests concurrently |

Following `01-demo-sync.py` in execution order, we will implement a complete OPD iteration from a DeepMath prompt to a student update.

**(1) Set the parameters and prepare the DeepMath data**

By default, the script downloads the data to `datasets/DeepMath-103K` under the script directory.

<!-- code:20 -->

The arguments to `parse_args()` fall into four groups.

- **Data** includes `dataset_repo`, `dataset_dir`, `num_shards`, and `sample_size`.
- **Model** settings specify the student base model, LoRA rank, and teacher base model or path to teacher weights.
- **Training** settings cover steps, batch and group sizes, generation length, KL coefficient, and optimizer parameters.
- **Logging** settings specify the SwanLab project, experiment name, and logging mode.

DeepMath-103K on ModelScope consists of 10 Parquet shards. `shard_name()` builds each remote filename and `modelscope_file_url()` constructs its download URL. `download_if_needed()` writes to a temporary file and then atomically replaces the destination so an interrupted download cannot leave a partial shard in place.

The loader passes the local Parquet files to Hugging Face Datasets and retains only the `question` field needed for training.

<!-- code:21 -->

Use `--num-shards 1` for an initial integration test or `--num-shards 10` for the full dataset. After loading, `--sample-size` determines how many examples enter the prompt pool.

**(2) Render the question as a student prompt**

OPD only needs prompts. We skip the reference reasoning traces in DeepMath. `build_prompt()` passes the question and output requirements to the student tokenizer.

<!-- code:22 -->

We render the prompt once. The teacher later scores the same tokens so that both models see exactly the same context.

**(3) Create the student and teacher**

The student uses a LoRA training client. The teacher uses a sampling client for forward passes only.

<!-- code:23 -->

`teacher_model_path` can point to previously saved sampler weights. The teacher never calls `forward_backward()` or `optim_step()`, so its parameters stay fixed throughout OPD.

**(4) Have the teacher score the student's trajectory**

A student rollout returns completion tokens and old policy log probabilities. Pass `prompt_ids + completion_ids` to the teacher, then slice out the completion positions from the result.

<!-- code:24 -->

Checks on array lengths and `None` entries help protect token alignment. At position $t$, the student's completion token, its old log probability, and the teacher's log probability must all refer to the same prediction.

**(5) Build a token-level OPD Datum**

OPD uses the same `importance_sampling` schema as GRPO. The difference is in the advantages. GRPO copies a single group-relative advantage across the entire completion. OPD computes a separate reverse-KL advantage for each completion token.

<!-- code:25 -->

The one-token shift follows the same rule as in GRPO. The three loss inputs still use zeros for prompt positions. Each completion position contains the student token, its old log probability, and its OPD advantage.

**(6) Generate student trajectories and compute reverse KL**

At the start of each step, the code checks whether to refresh the student sampler according to `sampler_refresh_steps`. The default is 1, so every step uses the latest student weights.

<!-- code:26 -->

The synchronous script processes questions in the batch sequentially. For each prompt, the student first generates `group_size` trajectories. The teacher then scores each nonempty completion.

<!-- code:27 -->

Here, `group_size` lets us explore more of the states the student visits for a given prompt. Each trajectory gets its own teacher feedback. We skip the within-group centering used in GRPO.

**(7) Update the student, log metrics, and save weights**

Once the full batch is ready, the script runs a forward pass, a backward pass, and one optimizer update.

<!-- code:28 -->

The `tokens/s` metric divides the total number of completion tokens by the duration of the entire OPD step. This includes student sampling, teacher log probability computation, the student's forward and backward passes, the optimizer step, and any sampler refresh.

<!-- code:29 -->

After training, save the student's sampler weights.

<!-- code:30 -->

### 8.2.5 Running the synchronous and asynchronous scripts

The one-step synchronous trial automatically downloads one DeepMath shard and samples up to 20 prompts from it.

<!-- code:31 -->

The asynchronous script uses the same algorithm and arguments.

<!-- code:32 -->

Asynchronous OPD takes advantage of two levels of concurrency.

| Stage | Synchronous | Asynchronous |
| --- | --- | --- |
| Create student and teacher | Synchronous client APIs | `create_lora_training_client_async()` and `create_sampling_client_async()` |
| Student rollout | Call `sample().result()` for each prompt in turn | Run `sample_async()` concurrently across the batch |
| Teacher scoring | Call `compute_logprobs().result()` for each completion in turn | Run `compute_logprobs_async()` concurrently for completions of the same prompt |
| Assemble the batch | Append Datum objects in sequence | Collect results after two levels of `asyncio.gather()` |
| Update the student | Synchronous future with `.result()` | Submit through the async API, then `await` the returned future |
| Entry point | `main(args)` | `asyncio.run(main(args))` |

We walked through the synchronous script to make the order of operations clear. Student sampling leads to teacher scoring, reverse KL computation, and finally a student update. The asynchronous script preserves the same token alignment, advantages, and optimization objective.

The example defaults to `Qwen/Qwen3.5-4B` as the student and `Qwen/Qwen3.6-27B` as the teacher. Check the list returned by your PyTRIO service for available models. Track the following metrics and evaluations together.

- `opd/reverse_kl_mean` measures the mean log probability gap between student and teacher on tokens the student sampled.
- `opd/reverse_kl_std` measures how much the distillation signal varies across tokens.
- `data/completion_tokens_total` counts the tokens the teacher scored in this step.
- `data/completion_tokens_per_second` measures effective completion throughput across the entire OPD step.
- `trainer/*` contains the training metrics returned by PyTRIO.
- Independent task evaluations and general capability tests show how the student's skills changed after distillation.

A decline in reverse KL suggests the student's sampling distribution is approaching the teacher's. To assess task accuracy, use a fixed held-out evaluation set. If the loss fluctuates or performance drops, check token alignment, teacher quality, the KL coefficient, learning rate, sampler refresh frequency, and completion truncation rate, in that order.

Both examples so far have a single turn. The model generates a response and an external component supplies a training signal. Search-R1 changes the shape of the trajectory. Before completing an answer, the model can pause, call a search engine, read an observation, and decide what to do next.

## 8.3 Search-R1

> **Source code.** This section follows the complete implementation in the author's [agentic-rl-lab/03-search-r1](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/03-search-r1) repository. We trace the calls through `prepare_data.py`, `protocol.py`, `search.py`, `rollout.py`, `reward.py`, `train.py`, `eval.py`, and `analyse.py`.

An LLM stores a great deal of knowledge in its parameters, but that knowledge is limited by the time span of its training data, model capacity, and coverage of rare facts. In a typical retrieval-augmented generation (RAG) system, an external process retrieves documents and passes them to the model before it answers. Search-R1 gives the model control over retrieval. It decides when to search, what to search for, whether new evidence warrants another search, and when to stop and answer.

A single answer now unfolds over a multi-turn trajectory,

$$\tau=(x,a_1,o_1,a_2,o_2,\ldots,a_T),$$

where $a_t$ is a search call or final answer generated by the model and $o_t$ is an observation returned by the search environment. The model receives an outcome reward only after completing the trajectory. GRPO then distinguishes successful search paths from unsuccessful ones.

Nine files work together to implement this process. The following outline is a useful starting point for reading the code.

<!-- code:33 -->

Only the assistant tokens generated by the language model contribute directly to training. The search service in `search.py` belongs to the environment. The code in `protocol.py` combines model actions and environment observations into a continuous trajectory. The module `rollout.py` coordinates the two. Finally, `train.py` converts the trajectory into a PyTRIO `Datum` for the update. We will follow these calls in order.

### 8.3.1 From fixed retrieval to autonomous search

A Search-R1 training example contains a question and reference answers. It includes neither hand-written queries nor a reference search trajectory. `prepare_data.py` converts the original NQ and HotpotQA fields into a common JSONL format.

<!-- code:34 -->

The cleaning step keeps only the fields needed to compute the outcome reward.

<!-- code:35 -->

The loader in `data.py` then converts each line into a `SearchExample`.

<!-- code:36 -->

This choice of training data matters. The current policy must explore queries, decide how often to search, and learn how to use evidence during rollouts. Providing a fixed retrieval trajectory in the dataset would turn the task into a form of trajectory imitation.

Table 8.3 compares a fixed RAG pipeline with a search agent.

| Decision or component | Fixed RAG | Search-R1 |
| --- | --- | --- |
| Whether to retrieve | An external process decides | The model decides based on its current state |
| Query | Predefined or generated once | Can be revised repeatedly in light of observations |
| Number of retrieval rounds | Usually fixed | Chosen by the policy up to a set limit |
| What is trained | Answer generator or retriever | A single policy for search actions and final answers |
| Reward or objective | Often a supervised answer loss | Outcome reward for the complete trajectory |

Consider the question “In which country was the author of *The Little Prince* born?” The model can first identify the author, then look up the author's birthplace. Here is one possible trajectory.

<!-- code:37 -->

The second query depends on the first observation, so we cannot specify both queries at the start of the rollout. The training code must maintain the environment state and parse the model's action after each assistant turn.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-4-search-r1.png" alt="Multi-turn search and observation masking in Search-R1" width="90%">
    <p>Figure 8.4. Multi-turn search and observation masking in Search-R1</p>
</div>

The Search-R1 paper represents actions and observations with text tags such as `<search>... </search>` and `<information>... </information>`. Here we use the native function-calling template of Qwen3.5-4B.

<!-- code:38 -->

Both protocols have the same meaning for RL. The assistant generates actions we can train on, and the search backend returns observations from the environment. Using the native template keeps the tool format close to what the model already knows and preserves structured tool messages.

Once the tool is defined, we need to classify the model's output as a valid search, a final answer, or invalid output. The parser in `protocol.py` accepts exactly one complete `search` call in a tool-use turn and rejects any final answer appended to that call.

<!-- code:39 -->

There is no separate stop action. A turn without a tool call ends the trajectory as a final answer. The grader in `reward.py` then checks whether it follows `Answer: <short answer>`. The parser marks an incomplete `<tool_call>` as `invalid` and ends the trajectory. The grader applies a format penalty if the final text fails the answer check.

### 8.3.2 Turning search results into environment observations

The module `search.py` supports three backends, DeepSeek Search, Wikipedia, and Zhihu. The rollout code only needs a common `SearchResult` object, regardless of the HTTP response format.

<!-- code:40 -->

The training entry point selects a backend based on command-line arguments. The state machine then uses the same `search(query)` interface throughout.

<!-- code:41 -->

Consider the Wikipedia backend, which requires no API key. The method `_request()` performs a full-text search and fetches the titles, text excerpts, and URLs of the first three pages in a single API request.

<!-- code:42 -->

The outer `search()` method also handles rate limiting, timeouts, and a limited number of retries for HTTP 429 and 5xx responses. It tracks success rates and latency. If all retries fail, it returns `SearchResult(ok=False, error=...)` so the rollout can continue. The code in `rollout.py` passes the error text to the model as an observation, giving the model a chance to answer or revise its query.

Every backend's results are formatted as readable evidence.

<!-- code:43 -->

Titles and links alone rarely suffice. The model needs `content` to support its next reasoning step. Before adding the observation to the trajectory, we limit the evidence length again using `max_tool_response_tokens` and `max_trajectory_tokens`.

### 8.3.3 A state machine for multi-turn rollouts

Single-turn GRPO requires one call to `sample()`. In Search-R1, each trajectory may involve a different number of searches. The trainer must repeatedly generate an assistant turn, parse the action, call the environment, and append an observation.

We store each trajectory as a `Trajectory`.

<!-- code:44 -->

Each `AssistantTurn` records the full prompt immediately before sampling, the generated tokens, and their old policy log probabilities. Search results appear in `messages` and in the next turn's prompt. They have no rollout log probabilities because the environment supplied those tokens.

The function `sample_requests_async()` sends requests to PyTRIO. Within a round, it can sample different questions or branches of a trajectory concurrently.

<!-- code:45 -->

When sampling finishes, `consume_assistant()` saves the original tokens and old log probabilities, then invokes the protocol parser. A valid search becomes a `PendingSearch`. A final answer, invalid format, or exhausted budget ends the trajectory.

<!-- code:46 -->

The function `resolve_searches()` uses a thread pool to query the search backend concurrently for different trajectories, then pairs each result with its pending trajectory in the original order.

<!-- code:47 -->

Next, `finish_search()` writes each result back to the corresponding trajectory.

<!-- code:48 -->

The function `fit_tool_content()` adds search results one at a time. It stops when another result would exceed the budget for a single observation or for the whole trajectory. If even the first result cannot fit, the trajectory ends. This keeps the amount of text the model sees separate from the amount the search service returns.

All trajectories in a GRPO group start with exactly the same prompt. One request generates `group_size` branches.

<!-- code:49 -->

For each sequence in the sampling response, the code makes a deep copy of the root trajectory to create an independent branch, then parses that branch's search action.

<!-- code:50 -->

Once the branches run their searches, each has its own action history and observations. Subsequent rounds set `num_samples=1` separately for each unfinished trajectory.

<!-- code:51 -->

Starting from a shared root lets GRPO compare trajectories for the same question. Branching lets each trajectory act on its own search results. Both PyTRIO sampling requests and searches can run concurrently to reduce the time spent waiting for multi-turn interactions.

The state machine also needs explicit limits.

- `max_search_calls` caps the number of searches per trajectory.
- `max_assistant_turns` caps the number of assistant messages.
- `max_assistant_tokens` limits the tokens in one assistant action.
- `max_tool_response_tokens` limits the tokens in one observation.
- `max_trajectory_tokens` limits the total tokens in the full context.
- Search timeouts and concurrency limits control how long to wait and how much load to put on the external service.

These limits control training costs and define how much of the environment the agent can access. Keep them fixed during evaluation. A larger search budget alone can improve answer accuracy.

### 8.3.4 Tool protocols and token continuity

A common problem in multi-turn training is that rendering the chat template again can produce tokens that differ from the ones actually sampled. A tokenizer may clean up spaces, normalize tool call text, or automatically add end-of-turn markers. Re-encoding the model's text during training can break the one-to-one correspondence between old log probabilities and target tokens.

We follow two rules.

1. Always retain the sampler's original tokens for assistant actions.
2. Use the chat template to compute only the newly added end-of-turn markers and tool observation tokens.

The function `build_next_prompt()` extracts just the incremental tokens for the assistant's end-of-turn marker and the new observation from the chat template. It appends them to the actual completion returned by the sampler.

<!-- code:52 -->

The variable `overlap` prevents duplicate tokens when the sampler has already returned part of the assistant's end-of-turn marker. Use `messages` to record and debug the protocol. The actual model input for the next sampling request is `next_prompt_tokens`. Keep the two representations distinct.

We check continuity again when constructing training data for the next turn.

<!-- code:53 -->

These two checks catch template rewrites, duplicated end markers, and errors in appending observations early. In agentic RL, token continuity is part of algorithmic correctness. A trajectory can look plausible as text while misaligned token boundaries produce incorrect gradients.

### 8.3.5 Rewards, group-relative advantages, and observation masking

We use short-answer tasks from NQ and HotpotQA. The model must end with exactly one line in the following format.

<!-- code:54 -->

The rule-based reward has three possible values.

$$R(\tau)=\begin{cases}1, & \text{valid format and exact answer match},\\ 0, & \text{valid format but incorrect answer},\\ -0.1, & \text{invalid final format}.\end{cases}$$

The grader in `reward.py` extracts the single final answer line, then normalizes case, punctuation, English articles, and whitespace.

<!-- code:55 -->

> **Implementation note.** The excerpt above uses an earlier version of `extract_answer`. For training and evaluation, use the version in `search-r1/reward.py`. It requires the answer to appear on the same line as `Answer:`, checks that this is the last nonempty line, and rejects duplicate answer lines.

The grader rewards only the final task outcome. It gives no extra credit for the number of searches or for a promising-looking query. For $G$ complete trajectories for the same question, we again use the GRPO group baseline.

$$A_i=R(\tau_i)-\frac{1}{G}\sum_{j=1}^{G}R(\tau_j).$$

The Search-R1 paper discusses both PPO and GRPO, among other optimization methods. We use GRPO's grouping by question so that we can compute advantages as in Section 8.1.

The function `rollout_batch()` must wait for every trajectory in the group to finish before calling the following function.

<!-- code:56 -->

If all rewards in a group are equal, every advantage is zero and the group contributes no gradient. The training code skips these trajectories and logs the fraction of degenerate groups. Compute the mean before splitting the group into micro-batches. Computing it separately for each micro-batch would change the baseline.

We assign this advantage to the tokens the assistant generated in every turn of the trajectory. The search observation forms part of the state for the next decision. Since the environment supplied these tokens, we set both their log probabilities and their advantages to zero.

<!-- code:57 -->

This observation mask serves two purposes. It excludes the search engine's text from the model's prediction loss while keeping the evidence in context so later assistant tokens can condition on it.

Search calls and the final answer share one trajectory-level advantage. When a correct answer earns a positive advantage, training reinforces the query planning, search terms, and answer tokens that led to it. A negative advantage on an incorrect answer discourages the entire chain of actions. This is how an outcome reward can teach a policy to use tools.

### 8.3.6 Building a multi-turn PyTRIO Datum

In `train.py`, the function `build_datum()` brings token continuity and observation masking together. Here is the core implementation in full.

<!-- code:58 -->

On the first turn, `delta_observation` consists of the system prompt, tool definition, and user question. On subsequent turns, `delta_observation` contains the previous end-of-turn marker, search results, and the new assistant prefix. We retain their actual target tokens and set old log probabilities and advantages to zero. Only assistant tokens actually generated by the sampler carry rollout log probabilities and the trajectory advantage.

Computing the correct group mean requires rewards for every trajectory in the group. Updating the policy as soon as one trajectory ends would leave the rewards of the other branches unknown.

Multi-turn trajectories vary widely in length. Padding every trajectory to the same length in one batch wastes substantial computation. The example code groups `Datum` objects into micro-batches by length and weights each micro-batch loss by its share of the total trajectory count in the rollout. This limits padding while preserving the gradient averaged over all samples.

### 8.3.7 From rollout to a parameter update

The outer loop in `train.py` combines the modules into a complete training step. The order matters.

<!-- code:59 -->

First, `save_weights_and_get_sampling_client()` exports the current LoRA weights at the start of each step. The old log probabilities thus come from the policy immediately before this update. Second, `rollout_batch()` computes rewards and advantages for each full group, and `build_training_datums()` skips trajectories whose advantages are all zero. Third, the micro-batches accumulate gradients. The script calls `optim_step()` just once at the end of the logical batch.

PyTRIO averages samples within each call to `forward_backward()`. If micro-batch $k$ contains $n_k$ trajectories and the complete rollout batch has $N$, the code first scales the advantages in that micro-batch by $n_k/N$.

$$\sum_k\frac{n_k}{N}\operatorname{mean}(\mathcal L_k)=\operatorname{mean}(\mathcal L_{\mathrm{global}}).$$

The implementation only repackages the `Datum`, leaving target tokens and old log probabilities unchanged.

<!-- code:60 -->

Dynamic batching therefore changes padding and GPU memory use while preserving the sample-averaged gradient of the logical batch.

### 8.3.8 Running Search-R1, evaluating it, and controlling for external factors

The Search-R1 implementation separates data preparation, the tool protocol, the environment, rollouts, and training across the following files.

| File | Purpose |
| --- | --- |
| `prepare_data.py` | Prepare NQ and HotpotQA data |
| `data.py` | Load examples in the shared JSONL format |
| `protocol.py` | Define the search tool and multi-turn message protocol |
| `search.py` | Wrap search backends and standardize their results |
| `rollout.py` | Run the multi-turn search state machine |
| `reward.py` | Extract short answers and compute rule-based rewards |
| `train.py` | Build observation masks and micro-batches and update the policy |
| `eval.py` | Evaluate the base model or a checkpoint in the same environment |
| `analyse.py` | Summarize evaluation outputs |

Evaluation reuses the same `rollout_batch()` function and search logic. The main difference is that we keep just one trajectory per question because evaluation requires no within-group comparison.

<!-- code:61 -->

When `model_path` is empty, `eval.py` creates a sampler for the base model. Pass the path returned by `save_weights_for_sampler()` to evaluate a trained checkpoint. Both models use the same protocol, search backend, budget, question set, and answer grader.

First, prepare the data.

<!-- code:62 -->

The Wikipedia backend requires no API key, making it convenient for testing the whole pipeline.

<!-- code:63 -->

Evaluate the base model in the same Wikipedia environment.

<!-- code:64 -->

To evaluate trained sampler weights, add the checkpoint path and leave all other arguments unchanged.

<!-- code:65 -->

Once the pipeline works, gradually increase the number of questions, group size, search limit, and trajectory budget. At a minimum, record the following metrics.

- Exact match for final answers.
- Fraction of answers in the required format.
- Mean number of search calls and fraction of trajectories with no searches.
- Search failure rate, timeout rate, and observation truncation rate.
- Mean trajectory length and number of tokens contributing to training per step.
- Fraction of degenerate groups.
- Time spent on rollouts, search, and training.

Search results depend on external services. Online pages change, and a search service may rank results differently over time. When comparing a base model with a trained checkpoint, keep the question set, backend, search budget, sampling parameters, and evaluation time window fixed. For research requiring strict reproducibility, freeze the retrieval corpus and index in a read-only snapshot.

We update only the language model policy and keep the search backend fixed. Training the retriever as well would require defining its action space, tracking index versions, and assigning credit across components. Those topics fall outside this example.

Search-R1 extends GRPO's group-relative advantages to multi-turn search trajectories with external observations. ReTool keeps the same multi-turn rollouts and observation masking, switches the environment to a code interpreter, and updates the policy using PyTRIO's built-in PPO loss.

## 8.4 ReTool

> **Source code.** This section follows the complete implementation in the author's [agentic-rl-lab/05-retool](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/05-retool) repository. We trace the calls through `prepare_data.py`, `protocol.py`, `sandbox.py`, `rollout.py`, `reward.py`, `train.py`, `eval.py`, and `analysis.py`.

A search tool gives the model access to external knowledge. A code interpreter lets it perform precise calculations, manipulate symbols, and verify results by enumeration. Prompting or supervised examples can teach a model how to call a Python tool. Deciding when to call it is a separate skill. Some problems are quicker to solve mentally. Others lend themselves to a short program. When execution fails, the model may need to use the error message to correct its code.

ReTool uses reinforcement learning to teach this strategic use of tools. The model decides whether to call the interpreter, what code to write, how to interpret the result, and when to give a final answer. The environment assigns an outcome reward based solely on the final mathematical answer. Successful trajectories reinforce the tool decisions that helped produce them.

> **Safety warning.** The supplied `sandbox.py` runs a local subprocess with resource limits. It provides no reliable security isolation. Model-generated code can still read files available to the current account, inherit environment variables, and access the network. For training, run the code in a disposable container, a low-privilege virtual machine, or a dedicated sandbox service. Remove PyTRIO, SwanLab, SSH, and cloud service credentials from the execution environment.

ReTool follows a similar structure to Search-R1, with a Python process taking the place of the search service.

<!-- code:66 -->

We will follow the actual function calls to see how the system handles each interaction beyond parsing the tool call itself.

### 8.4.1 From tool call syntax to a tool-use policy

Here is a typical ReTool trajectory.

<!-- code:67 -->

If the code fails, the model can use the traceback to correct its mistake.

<!-- code:68 -->

In RL terms, the code, execution errors, numerical results, and final answer all belong to the trajectory. The code interpreter is the environment. Tool calls and natural language answers generated by the assistant are actions. Standard output (stdout) and standard error (stderr) are observations.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-5-retool.png" alt="Multi-turn code execution and outcome rewards in ReTool" width="90%">
    <p>Figure 8.5. Multi-turn code execution and outcome rewards in ReTool</p>
</div>

ReTool needs no separate bonus for calling a tool. The trajectory-level advantage carries the final answer reward back to earlier code actions. Tool use that helps a trajectory succeed receives a positive signal, while redundant or misleading calls in failed trajectories are discouraged.

### 8.4.2 Cold start, training data, and the tool protocol

The original ReTool approach has two stages.

1. **Cold-start SFT.** Trajectories with code calls and execution feedback teach the model the protocol and basic interaction patterns.
2. **Reinforcement learning.** The model generates its own rollouts and learns when and how to use tools from the final answer reward.

The cold start helps the initial policy generate a reasonable fraction of valid tool calls. If the base model cannot produce the required format, almost all early trajectories may fail. GRPO then gets little useful signal from comparisons within a group.

Our example uses Qwen3.5, which already supports native function calling. We go directly to the second stage in PyTRIO and omit a separate cold-start SFT pipeline. This is an important difference from the original paper. If you switch to a base model that lacks tool-calling skills, prepare SFT data first and verify that the model produces enough valid calls to support RL.

The RL data comes from DAPO-Math-17k. The original problems come wrapped in a common template that requires `Answer: $Answer`. This conflicts with our `\boxed{}` format, so `prepare_data.py` removes the wrapper and keeps only the problem and reference answer.

<!-- code:69 -->

As in Search-R1, the training examples supply neither reference code nor a prescribed number of tool calls. The policy must explore whether to call the interpreter and what code to generate.

We give the interpreter a structured tool definition.

<!-- code:70 -->

The parser in `protocol.py` also applies strict rules to tool calls. Python code can contain comparison operators, quotes, and multiple lines, so the parser checks only the number of calls, their position, and whether the code is empty.

<!-- code:71 -->

Parsing has three possible outcomes. `tool` sends code to the execution environment, `answer` ends the trajectory for outcome scoring, and `invalid` ends the trajectory and counts as a wrong answer. The system leaves incomplete calls invalid even when the intended format looks obvious. Guessing how to fix them would make the action definition inconsistent across training examples.

The rollout state machine resembles Search-R1's. The environment action changes from `search(query)` to `code_interpreter(code)`. Each trajectory runs under the following constraints.

- Maximum number of code calls.
- Maximum number of assistant turns.
- Token limits for a single generation and its execution result.
- Token limit for the whole trajectory.
- Time limit for each execution.
- Concurrency limit for the local executor.

Python variables and process state do not persist between calls. The model must redefine the data it needs each time. This makes each trajectory easier to interpret and reduces implicit dependencies between executions.

### 8.4.3 Appending execution results to the sampled token sequence

ReTool must also avoid decoding and retokenizing the assistant's text. The code in `protocol.py` uses a placeholder assistant message to extract the template's closing tokens, then appends the observation tokens for the actual execution result to the original completion.

<!-- code:72 -->

Qwen's chat template can repartition the sampled text into reasoning and content. The placeholder lets us determine the fixed template boundaries while taking the model's actual actions directly from `completion_tokens`. The next turn's `prompt_tokens` must begin with the entire token sequence of the previous turn. Otherwise, `train.py` refuses to construct the `Datum`.

### 8.4.4 Outcome rewards and the interpreter feedback mask

We extract the last $\boxed{}$ expression at the end of the final response and use `math_verify` to check the prediction for mathematical equivalence to the reference answer.

<!-- code:73 -->

We assign the following reward.

$$R(\tau)=\begin{cases}+1, & \text{correct final answer},\\ -1, & \text{incorrect answer or invalid format}.\end{cases}$$

We then center the rewards across trajectories for the same problem to obtain the advantages.

$$A_i=R(\tau_i)-\bar R.$$

Code execution results are environment observations. They belong in the model's context but must be excluded from the policy loss. The ReTool paper calls this the **interpreter feedback mask**. We use the same token alignment as in Search-R1.

| Token span | Kept in context? | Old log probability | Advantage |
| --- | --- | --- | --- |
| Initial prompt | Yes | 0 | 0 |
| Assistant reasoning and code calls | Yes | Rollout log probability | Trajectory advantage |
| stdout, stderr, or timeout message | Yes | 0 | 0 |
| Final answer | Yes | Rollout log probability | Trajectory advantage |

The example uses PyTRIO's PPO loss.

<!-- code:74 -->

The original ReTool paper used PPO in its reinforcement learning stage. We retain the multi-turn code trajectories, outcome reward, and interpreter feedback mask, and add group sampling and centered advantages for each question. GRPO provides the relative advantages, and PPO clipping controls the policy update.

We use asymmetric bounds for the probability ratio. When the current-to-old policy ratio falls below 0.8 or rises above 1.28, PPO clipping limits the incentive to move further in the corresponding direction. Whatever clipping parameters you choose, refresh the rollout sampler from the current weights before every training step.

### 8.4.5 Code execution and the limits of local isolation

Executing model-generated code carries real risks. The local subprocess in `sandbox.py` runs with the following safeguards.

- Start Python with an argument list, bypassing the shell.
- Create a separate process for every call.
- Set a wall-clock timeout and a CPU time limit.
- Terminate the entire subprocess group on timeout.
- Limit the thread count of numerical libraries such as BLAS.
- Write stdout and stderr to temporary files and limit how much the parent reads back.
- Limit the number of concurrent executions.
- Strip special markers that could disrupt the chat template.

The entry point is `LocalPythonSandbox.run_code()`. It embeds the generated code in a short bootstrap program that sets the CPU limit, then passes it to a new Python process through an argument list.

<!-- code:75 -->

The subprocess writes stdout and stderr to temporary files instead of `PIPE`. The parent reads only a limited number of bytes from the end of each file, so even continuous printing cannot fill the parent's memory with the entire output. The option `start_new_session=True` creates a separate process group. On timeout, `killpg()` terminates the whole group at once.

We convert each execution result into a single tool observation.

<!-- code:76 -->

A successful run returns stdout. A syntax error or runtime exception returns the original stderr, and a timeout returns a fixed error message. The current `run_code()` implementation never inserts `print()` for the model, so the system prompt explicitly asks the model to print the values it wants to inspect. A successful program that prints nothing produces an empty observation string.

These measures primarily control accidental infinite loops, excessive output, and resource use. They provide no trustworthy security boundary. A local subprocess may still read files accessible to the account, access the network, inspect inherited environment variables, or exploit vulnerabilities on the host.

Before running ReTool, take the following precautions.

1. Never execute model-generated code directly on a host containing production credentials, private keys, or sensitive data.
2. Use a disposable container, a low-privilege virtual machine, or a dedicated sandbox service.
3. Disable network access by default, use a read-only file system, and expose as few directories as possible.
4. Remove unrelated environment variables and cloud service credentials.
5. Set hard limits on CPU, memory, process count, disk space, and execution time.
6. Record code, exit status, and resource metrics so you can audit unusual trajectories.

In the tool description, “independent execution” means that calls share no Python state. The host remains exposed. Use an isolated environment even for a short trial.

### 8.4.6 Advancing a multi-turn code rollout

The module `rollout.py` stores trainable assistant actions, full trajectory state, and pending code calls separately. Pending calls contain code the assistant has generated but the interpreter has yet to run.

<!-- code:77 -->

The function `begin_advance()` consumes one assistant output and decides whether to end the trajectory or send code for execution.

<!-- code:78 -->

Many trajectories may request code execution in the same round. These calls can run concurrently, but each trajectory must wait for its own observation before generating another turn.

<!-- code:79 -->

The function `finish_advance()` calls `format_tool_content()` from the previous section and then `build_next_prompt()` from Section 8.4.3 to maintain token continuity. If the result is too long, `fit_tool_content()` repeatedly trims it from the front, preserving the end where tracebacks and final values usually appear. If the result still exceeds the trajectory budget, that trajectory ends.

The first round branches as in Search-R1. For each problem, we submit one prompt with `num_samples=group_size`. Each returned sequence gets an independent trajectory through `copy.deepcopy(root)`. Once execution results arrive, the branches have different prompts. Subsequent requests use `num_samples=1` until the model gives a final answer or runs out of code calls, turns, or tokens.

Only after every trajectory finishes does the state machine call `score_trajectory()` and then `assign_group_advantages()`. A traceback can influence the code generated later in its own trajectory without entering the context of other branches in the group.

### 8.4.7 Training ReTool with PyTRIO

First, create a sampling client with the current weights and generate multi-turn trajectories for each problem.

<!-- code:80 -->

The function `rollout_batch()` performs five tasks.

1. Sample `group_size` branches for the same problem in the first round.
2. Parse the `code_interpreter` call in each branch.
3. Run the generated code concurrently and append the tool observations.
4. Continue sampling unfinished trajectories.
5. Extract final answers, compute rewards, and assign group-relative advantages.

Each training step calls `save_weights_and_get_sampling_client()` again to ensure that rollout log probabilities come from the current policy before the update. If all trajectories for a problem succeed or all fail, the centered advantages are all zero. The function `build_training_datums()` skips that group. If no `Datum` remains, the step skips `optim_step()`.

Next, convert each complete trajectory into a `Datum`. ReTool's `build_datum()` follows the same prefix extension rules as Section 8.3.6. Here is the core loop.

<!-- code:81 -->

The tokens in `delta_observation` include the initial problem, assistant end-of-turn markers, and stdout, stderr, or timeout messages. They all receive zero advantage. The assistant's reasoning, code calls, and final answer share the trajectory advantage. This implements the interpreter feedback mask.

Because trajectories vary greatly in length, the code dynamically packs them into micro-batches.

<!-- code:82 -->

PyTRIO averages the samples in each call to `forward_backward()`. When micro-batches differ in size, directly accumulating their gradients gives smaller batches too much weight. We scale the advantages by each micro-batch's share of the total trajectory count.

$$\sum_k \frac{n_k}{N}\mathrm{mean}(\mathcal L_k) = \mathrm{mean}(\mathcal L_{\mathrm{global}}).$$

Dynamic batching therefore preserves the gradient of the global sample mean while changing how the work is scheduled.

### 8.4.8 Running and evaluating ReTool

The example directory contains the following files.

| File | Purpose |
| --- | --- |
| `prepare_data.py` | Prepare the DAPO-Math-17k training and development sets |
| `data.py` | Load math problems in a common format |
| `protocol.py` | Define the code tool and multi-turn message protocol |
| `sandbox.py` | Execute Python code and record resource metrics |
| `rollout.py` | Run the multi-turn state machine for generation, execution, and observation |
| `reward.py` | Extract $\boxed{}$ expressions and check mathematical equivalence |
| `train.py` | Build feedback masks and micro-batches and run PPO |
| `eval.py` | Evaluate both text-only and ReTool modes |
| `analysis.py` | Summarize metrics across checkpoints |

The script `prepare_data.py` prepares DAPO-Math-17k for RL in `train.jsonl` and sets aside 50 problems in `dev.jsonl` for quick checks. For the full evaluation, `eval.py` uses a fixed set of 30 AIME 2025 problems to avoid reporting results on training examples.

In ReTool mode, the same multi-turn state machine generates `val_n` candidates per problem.

<!-- code:83 -->

In `text-only` mode, the script registers no code tool and samples `val_n` single-turn answers to the same problem. Both modes write per-problem results to JSONL and summarize the following metrics.

- `Average@N` measures accuracy across all generated candidates.
- `Pass@N` measures the fraction of problems with at least one correct candidate.
- `format_rate` measures the fraction of responses with a valid, extractable `\boxed{}` answer.
- `mean_code_calls` and `mean_turns` describe tool usage and trajectory length.

When comparing checkpoints, hold at least the problem set, `val_n`, temperature, top-p, maximum trajectory length, and answer extraction logic fixed. When comparing text-only and ReTool modes, also report execution latency and the number of code calls.

First, prepare the data.

<!-- code:84 -->

Once you have confirmed that the code executor runs in isolation, run a one-step trial.

<!-- code:85 -->

With AIME 2025 available locally, run the no-tool baseline first, then evaluate ReTool with the same sampling parameters.

<!-- code:86 -->

To evaluate a trained model, add the same `--model-path trio://...` to both commands. Keep the sampling settings identical across the base model and checkpoint in both text-only and ReTool modes so you can isolate differences due to training or tool access.

Training metrics should cover the task, the policy, and the environment.

- **Task outcomes** include accuracy, the fraction of valid $\boxed{}$ answers, and the fraction of degenerate groups.
- **Tool behavior** includes the code call rate, mean calls per trajectory, and accuracy on trajectories with no calls.
- **Self-correction** measures how often the model retries and eventually answers correctly after an error on the first execution.
- **Environment health** includes the success, exception, and timeout rates, along with mean latency.
- **Policy stability** metrics include the PPO probability ratio, clip fraction, and response length.
- **System efficiency** covers time spent on rollouts, code execution, remote training, and checkpointing.

Run text-only and ReTool evaluations on the same problems with the same sampling parameters and answer grader to measure the benefit of tool access. Report the additional latency and execution costs of tool use as well, since higher accuracy often comes with more environment calls.

We have moved from single-turn outcome rewards in GRPO and token-level teacher feedback in OPD to multi-turn environment interactions in Search-R1 and ReTool. The chapter summary brings all four examples together in a common sequence of rollouts, feedback, advantages, and policy updates.

## Chapter summary

Starting with GRPO, we built an RL training loop for language models and extended it to agents.

GRPO samples several responses to the same question and computes group-relative advantages without training a separate value model. The policy generates rollouts, the environment assigns rewards, and the update loss optimizes the model using the ratio of current to old policy probabilities. Training depends on a reliable reward, correct token alignment, and timely sampler refreshes to keep rollouts on-policy.

OPD keeps on-policy rollouts and replaces rule-based rewards with the teacher's token-level probability feedback on student trajectories. Reverse KL supplies a dense signal for each action, allowing a smaller model to learn from the teacher on states it actually visits. Before training, check tokenizer compatibility, reasoning styles, and how well the teacher's strengths complement the student's capabilities.

Search-R1 and ReTool extend trajectories to multi-turn interactions with an environment. Search results and code execution outputs remain in context, while an observation mask excludes them from the policy loss. The model's queries, code, reasoning, and final answers share a trajectory-level outcome signal. Both examples reuse GRPO's group sampling and relative advantages with different tool protocols, environments, and rewards.

All four examples follow the same PyTRIO data flow.

$$\text{current policy}\rightarrow\text{diverse rollouts}\rightarrow\text{environment or teacher feedback}\rightarrow\text{token-level advantage}\rightarrow\text{policy update}\rightarrow\text{new policy}.$$

When designing a new agentic RL task, start with five questions.

1. What actions can the agent take, and what observations will the environment return?
2. When does a trajectory end, and how do we enforce its budget?
3. Does the reward reliably reflect the ultimate task objective?
4. Which tokens represent policy actions, and which must be masked?
5. Are the rollouts, old log probabilities, advantages, and current weights correctly aligned?

Once you can verify the answers to all five questions, you have a foundation for turning a tool demo into an RL training task.

> **Further study.** This chapter focuses on GRPO, OPD, Search-R1, and ReTool. For other methods and environments such as OPSD, DAPO, GSPO, and ALFWorld, see the author's ongoing [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab) project. It collects algorithm explanations, runnable code, and records of real training runs.

## References

1. Shao, Z. et al. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). 2024.
2. Schulman, J. et al. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 2017.
3. Agarwal, R. et al. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649). 2023.
4. Li, Y. et al. [Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016). 2026.
5. Sun, J. et al. [EasyOPD: An Easy-to-use On-Policy Distillation Framework for Large Language Models](https://arxiv.org/abs/2607.11012). 2026.
6. Jin, B. et al. [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516). 2025.
7. Feng, J. et al. [ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536). 2025.
8. PyTRIO. [Loss Function Guide](https://docs.pytrio.com/docs/guide/loss_fn).
9. PyTRIO. [Search-R1 Example](https://docs.pytrio.com/docs/example/search-r1).
10. Agentic-RL Lab (KMnO4-zx). [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab).
