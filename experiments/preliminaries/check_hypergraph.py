"""第 2.2–2.3 节图 2-2 的可复核例子。只结算一轮指定动作，不抽样。"""
import numpy as np

from src.shared_learning import SharedLearning
from src.trust import Graph


def example():
    # 数组下标 0、1、2 对应 B1、B2、B3，3、4 对应 C1、C2。
    return Graph(ni=3, nt=2, gi=2, edges=[
        [0, 1, 3, 4],
        [0, 2, 3, 4],
        [1, 2, 3, 4],
    ])


def incidence(graph):
    """小图展示用。每行对应一个人，每列对应一条超边。"""
    b = np.zeros((graph.n, len(graph.edges)), dtype=int)
    b[graph.edges, np.arange(len(graph.edges))[:, None]] = 1
    return b


def rewards(graph):
    # B1、B2 投资，B3 不投资。C1 守信，C2 失信。每人跨组使用同一动作。
    actions = np.array([[True, True, False, True, False]])
    # 给定动作后，只用到博弈参数 w 和 λ（代码参数 r）。
    model = SharedLearning(w=1.5, r=.6, eta=.1, tau=1.)
    return model.simulator(graph).reward(actions)[0]


if __name__ == "__main__":
    g = example()
    b = incidence(g)
    print("行按 B1、B2、B3、C1、C2 排列，列按 e1、e2、e3 排列")
    print(b)
    print("每人超度", b.sum(axis=1))
    print("各组投资者数和受托人数", b[:g.ni].sum(axis=0), b[g.ni:].sum(axis=0))
    # 矩阵 H @ H.T 的对角元为超度，非对角元为共同参组次数。
    print("B1 与其余四人的共同参组次数", (b @ b.T)[0, 1:])
    print("五人的平均收益", rewards(g) + 0.)
