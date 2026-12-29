"""用单步问答演示 RLHF：从成对偏好训练奖励模型，再用 PPO 更新策略。

在仓库根目录运行 python docs/chapter6/code/rlhf.py，只需安装 PyTorch。
每个问题的回答限制为一个词，因此可以用一行 logits 表示下一词分布。
查表模型只用于观察训练过程，不能泛化到新问题。
"""

import torch
import torch.nn.functional as F
from torch.distributions import Categorical


# 每条标注依次为问题、偏好回答和另一个回答。
PAIRS = [
    ("企鹅是鸟类吗？", "是", "否"),
    ("鲸鱼是鱼类吗？", "否", "是"),
    ("蝙蝠是鸟类吗？", "否", "是"),
    ("海豚是哺乳动物吗？", "是", "否"),
]
ANSWERS = ("是", "否")


def train_reward_model():
    # 每行对应一个问题，每列对应一个回答。奖励是分数，无需归一化。
    scores = torch.nn.Parameter(torch.zeros(len(PAIRS), len(ANSWERS)))
    optimizer = torch.optim.Adam([scores], lr=0.05)
    rows = torch.arange(len(PAIRS))
    chosen = [ANSWERS.index(a) for _, a, _ in PAIRS]
    rejected = [ANSWERS.index(b) for _, _, b in PAIRS]

    for _ in range(30):
        # Bradley-Terry 模型：偏好回答得分越高，观察到该标注的概率越大。
        margin = scores[rows, chosen] - scores[rows, rejected]
        loss = -F.logsigmoid(margin).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return scores.detach()  # 更新策略时固定奖励模型


def train_policy(rewards, beta=0.2, clip=0.2):
    logits = torch.nn.Parameter(torch.zeros_like(rewards))
    optimizer = torch.optim.Adam([logits], lr=0.05)
    # 参考策略固定在训练起点。实际训练时通常使用 SFT 模型。
    ref_log_probs = logits.detach().clone().log_softmax(dim=-1)
    rows = torch.arange(len(PAIRS))

    for _ in range(20):
        with torch.no_grad():
            # 每轮用当前策略为每个问题采样 32 次，固定本轮的旧策略。
            old = Categorical(logits=logits)
            actions = old.sample((32,))
            old_log_probs = old.log_prob(actions)
            # 采样对数概率差的期望是 KL(旧策略 || 参考策略)。
            log_ratio = old_log_probs - ref_log_probs[rows, actions]
            returns = rewards[rows, actions] - beta * log_ratio
            # 单步任务用同一问题的平均回报作基线，省去单独的价值网络。
            advantages = returns - returns.mean(dim=0)

        # 在同一批样本上更新多次。分母是采样时的旧策略概率。
        for _ in range(4):
            new_log_probs = Categorical(logits=logits).log_prob(actions)
            ratio = (new_log_probs - old_log_probs).exp()
            clipped = ratio.clamp(1 - clip, 1 + clip)
            loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return logits.detach().softmax(dim=-1)


if __name__ == "__main__":
    torch.manual_seed(42)
    rewards = train_reward_model()
    probs = train_policy(rewards)
    for i, (question, answer, _) in enumerate(PAIRS):
        p = probs[i, ANSWERS.index(answer)].item()
        print(f"{question}  偏好回答「{answer}」的概率：50.0% → {p:.1%}")
