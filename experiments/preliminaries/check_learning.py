"""第 2.4 节。复现五人超图的一轮决策、结算和同步更新。"""
import numpy as np

from experiments.preliminaries.check_hypergraph import example
from src.shared_learning import SharedLearning
from src.trust import policy


def one_round():
    """固定抽样数仅用于手算核对，返回更新前后的个体概率和 Q 值。"""
    g = example()
    sim = SharedLearning(w=1.5, r=0.6, eta=0.1, tau=1.).simulator(g)
    # 一行代表一次重复，五列依次为 B1、B2、B3、C1、C2。
    # 每个个体只有一个抽样数，参加多个群组时重复使用同一个动作。
    draws = np.array([[.1, .2, .8, .3, .9]])
    q = np.zeros((1, g.n, 2))
    before = policy(q, g.ni, sim.game)
    first = draws < before  # True 表示投资或守信
    rewards = sim.reward(first)

    # step 使用同一份抽样数，内部从本轮开始时的 Q 同时计算所有更新。
    updated = sim.step(q, draws)
    after = policy(updated, g.ni, sim.game)
    return draws[0], before[0], first[0], rewards[0], updated[0], after[0]


if __name__ == "__main__":
    draws, before, first, rewards, q, after = one_round()
    print("个体  抽样数  首动作概率  动作  即时收益       新Q值对       下轮首动作概率")
    for i, name in enumerate(("B1", "B2", "B3", "C1", "C2")):
        actions = "IN" if i < 3 else "TU"
        action = actions[0 if first[i] else 1]
        print(f"{name}     {draws[i]:.1f}       {before[i]:.1f}     {action}"
              f"    {rewards[i]+0.:.4f}   ({q[i,0]:.5f}, {q[i,1]:.5f})   {after[i]:.6f}")
    for role, idx in (("投资者", slice(0, 3)), ("受托人", slice(3, 5))):
        print(f"{role}  本轮平均概率 {before[idx].mean():.6f}  "
              f"实际频率 {first[idx].mean():.6f}  下轮平均概率 {after[idx].mean():.6f}")
