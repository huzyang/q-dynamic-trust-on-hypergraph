"""核对第二章图 2-1。给定联合动作，只计算单局收益，不运行随机实验。"""
import numpy as np

from src.shared_learning import SharedLearning
from src.trust import Graph


def model():
    # 全图只有一个群组。顶点依次是投资者 1、投资者 2、受托人 1、受托人 2。
    graph = Graph(ni=2, nt=2, gi=2, edges=[[0, 1, 2, 3]])
    # 这组数值只为手算演示，不作为正式实验默认参数。
    params = SharedLearning(w=1.5, r=0.6, eta=0.1, tau=1.0)
    return params.simulator(graph)


def example():
    actions = np.array([[True, False, True, False],
                        [True, True,  True, False]])
    return model().reward(actions)


def one_round():
    # 零初值使所有正动作的概率为 1/2。固定抽样数来复现图中第二行。
    # 最后一位抽到 0.8，选择失信，其余三位都选正动作。
    q = np.zeros((1, 4, 2))
    draws = np.array([[.1, .2, .3, .8]])
    return model().step(q, draws)[0]


if __name__ == "__main__":
    print("列顺序为投资者 1、投资者 2、受托人 1、受托人 2")
    for label, payoffs in zip(("一人投资", "两人投资"), example()):
        print(label, " ".join(f"{v + 0.0:8.3f}" for v in payoffs))
    print("第二种情形更新后的四行 Q 值")
    print(one_round())
