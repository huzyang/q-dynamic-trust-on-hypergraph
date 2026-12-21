"""中文工作稿的共同参数入口。保留 trust.py 以便逐字节复核早期实验。"""
from dataclasses import dataclass
from math import isfinite
from numbers import Real

from .trust import Game, Graph, Simulator


@dataclass(frozen=True, kw_only=True)
class SharedLearning:
    """一次设定全体个体的参数。w、r 属于博弈，eta、tau 属于学习规则。"""

    w: float
    r: float
    eta: float  # 每轮实际学习率，适用于两种角色
    tau: float  # 逆温度，直接乘以 Q 值之差

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} 必须为有限实数，不能按角色传入两个值")
        if not (self.w > 0 and 0 < self.r < 1):
            raise ValueError("博弈参数要求 w > 0 且 0 < r < 1")
        if not (0 < self.eta <= 1 and self.tau >= 0):
            raise ValueError("学习参数要求 0 < eta <= 1 且 tau >= 0")

    def game(self) -> Game:
        """把同一个逆温度用于两角色。旧接口的相对学习速度固定为 (1, 1)。"""
        return Game(w=self.w, r=self.r, tau=(self.tau, self.tau), alpha=(1., 1.))

    def simulator(self, graph: Graph) -> Simulator:
        """每人每轮抽样一次，跨组复用动作，平均收益后只更新所选动作。"""
        # 底层计算 eta_R = eps * alpha_R，因此这里只传一次共同学习率。
        return Simulator(graph, self.game(), eps=self.eta)
