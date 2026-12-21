# q-dynamic-trust-on-hypergraph
基于角色感知超图的非对称多人信任博弈多智能体 Q 学习动力学

## 当前研究版本

中文工作稿从第二章开始逐节复核。全体个体采用同一个学习率和同一个逆温度。同一角色内等超度，投资者和受托人的超度可以不同。初始 Q 值的分布和正式实验参数待定。下列示例只验证一轮计算。

### 先复核第二章

在仓库根目录运行。当前小例子只依赖 Python 和 NumPy，已用 Python 3.14.4 与 NumPy 2.3.5 测试。

~~~bash
python3 -B -m experiments.preliminaries.check_payoffs
python3 -B -m unittest discover -s test -p 'test_shared_learning.py' -v
~~~

图 2-1 以投资者 1、投资者 2、受托人 1、受托人 2 为列。两行的个人收益依次是

~~~text
一人投资    -0.200    0.000    0.300    0.500
两人投资    -0.125   -0.125    0.750    1.250
~~~

程序还用预先给定的四个抽样数演示第二种情形的同步更新。示例不写数据文件，不改变旧实验。图的可编辑源文件在 [ch2_payoffs.svg](experiments/preliminaries/ch2_payoffs.svg)，是手算示意图。

### 按用途查找代码

| 用途 | 入口 | 读代码时注意 |
|---|---|---|
| 当前模型参数 | [src/shared_learning.py](src/shared_learning.py) | 从 SharedLearning 进入。只传一个 eta、一个 tau，内部固定两个角色相对速度均为 1 |
| 超图与微观规则 | [src/trust.py](src/trust.py) | Graph 验证角色、边与超度。policy 计算概率。Simulator.reward 求组均收益，step 同步更新 |
| 单轮核对 | [experiments/preliminaries/](experiments/preliminaries/) | 仅放预备知识的可手算例子 |
| 理论计算 | [src/trust.py](src/trust.py)、[src/equilibria.py](src/equilibria.py) | targets 与 transport 实现旧版平均场收益和分布特征线，equilibria 实现同质约简。后续逐节复核 |
| 固定图与结构 | [src/graph_drift.py](src/graph_drift.py)、[src/network_stability.py](src/network_stability.py)、[src/composition.py](src/composition.py) | 分别处理接触矩阵、固定图漂移与稳定性、群组构成 |
| 验证与测试 | [test/test_shared_learning.py](test/test_shared_learning.py)、[test/](test/) | 前者对应中文工作稿，其他文件含早期一般模型的回归测试 |
| 以前的实验与作图 | [experiments/README.md](experiments/README.md)、[outputs/](outputs/) | 包括原始逐次观测、汇总和图。旧脚本可能覆盖同名文件，复现请使用独立副本 |

### 共同参数入口示例

~~~python
from src.shared_learning import SharedLearning
from src.trust import Graph

graph = Graph(ni=2, nt=2, gi=2, edges=[[0, 1, 2, 3]])
demo = SharedLearning(w=1.5, r=0.6, eta=0.1, tau=1.0)
sim = demo.simulator(graph)
~~~

个体按投资者在前、受托人在后的顺序编号。Q 数组形状为（重复次数，人数，2），最后一维在投资者中依次为投资、不投资，在受托人中依次为守信、失信。抽样数数组形状为（重复次数，人数）。每人每轮只取一个抽样数，所有参与的小组复用同一动作。

### 旧版复核与后续数据管理

以前的 Game 接口允许两角色参数不同。旧实验中出现的逆温度组合 (4, 1)、(30, 1) 及不同学习速度等设置，不满足本轮共同参数约束。旧版文件保留以便检查历史结果，不能直接合入新模型的结果表。以下命令只读检查已有记录并运行全套测试。

~~~bash
python3 -B -m experiments.audit
OPENBLAS_NUM_THREADS=1 python3 -B -m unittest discover -s test
~~~

后续按小节另建实验目录。每个正式实验先写参数与随机种子，保存图结构、初值、逐次原始数据和代码版本，再单独生成汇总和图。绘图从已核对的数据读取，不在绘图时重新采样。
