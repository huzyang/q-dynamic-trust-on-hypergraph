# q-dynamic-trust-on-hypergraph
基于角色感知超图的非对称多人信任博弈多智能体 Q 学习动力学

## 当前研究版本

中文工作稿从第二章开始逐节复核。全体个体采用同一个学习率和同一个逆温度。同一角色内等超度，投资者和受托人的超度可以不同。初始 Q 值的分布和正式实验参数待定。下列示例只验证一轮计算。

中文工作稿用 B 和 C 分别表示银行（投资者）和客户（受托人），动作按 I、N 和 T、U 排列。代码沿用原接口。ni、nt 分别对应两类人口数，gi、gt 分别对应两类组内人数。Game.r 表示相对生产率 λ，Simulator.reward 返回每个个体的超度归一化即时收益。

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

### 第 2.2–2.3 节的重叠群组

[图 2-2 源文件](experiments/preliminaries/ch2_hypergraph.svg)与[核对程序](experiments/preliminaries/check_hypergraph.py)使用同一张五人超图。运行下列命令即可检查关联矩阵、每人超度、共同参组次数与组均收益。

~~~bash
python3 -B -m experiments.preliminaries.check_hypergraph
python3 -B -m unittest discover -s test -p 'test_preliminaries_graph.py' -v
~~~

图 2-2 的超图有 5 个不同节点，3 条超边均为四人组。每条超边各有两名投资者和两名受托人。个体超度 $k_i$ 对应代码的 `graph.degree[i]`。投资者的共同超度 $k_B=2$，受托人的共同超度 $k_C=3$。B1 在两个组里都遇到 C1 和 C2。指定动作后，B1 的组均收益为 -0.1625。示例中的稠密矩阵只用于小图核对。

[图 2-3 源文件](experiments/preliminaries/ch2_rewards.svg)展示 B1 和 C1 的逐组结算。两人分别参加两组和三组，平均收益为 −0.1625 和 0.45。

### 第 2.4 节的动作选择与同步更新

[五人单轮程序](experiments/preliminaries/check_learning.py)沿用图 2-2 的群组和第 2.3 节的动作。初值全为零，学习率 0.1，逆温度 1。表中“首动作”对银行指投资，对客户指守信。固定抽样数仅用于讲解，程序不写入正式实验数据。

~~~bash
python3 -B -m experiments.preliminaries.check_learning
python3 -B -m unittest discover -s test -p 'test_preliminaries_learning.py' -v
~~~

[图 2-4 源文件](experiments/preliminaries/ch2_learning.svg)使用输出表的最后两行。C1 和 C2 的下轮守信概率分别约为 0.511248 和 0.481259。[单轮测试](test/test_preliminaries_learning.py)还遍历 32 种联合动作，在三组参数下用逐坐标公式检查向量化更新，另检验守信收益低于原估值的情形。

输出的本轮平均概率对应 $\bar{x}^t,\bar{y}^t$，本轮实际频率对应 $\hat{x}^t,\hat{y}^t$。对照理论时按同一时点比较。实际频率由动作得到，程序无需将它作为额外的状态变量。第 2.4.5 节的两项检查遍历全部联合动作，分别核对按组和按人统计的比例，以及按联合概率加权后的平均频率。

### 第 3.1–3.2 节的邻居构型与收益重写

[构型核对程序](experiments/configurations/check_rewards.py)按超边顺序排除焦点本人，保留每组的投资与守信人数。固定邻居动作，分别代入本人的两个候选动作。用有理数计算构型收益，再与第二章模拟器逐组结算的结果对照。以下命令只做小图穷举，无须随机种子，不写入实验数据。

~~~bash
python3 -B -m experiments.configurations.check_rewards
python3 -B -m unittest discover -s test -p 'test_configurations.py' -v
~~~

- [图 3-1 源文件](experiments/configurations/ch3_configuration.svg)沿用图 2-2 的五人图。B1 有 12 种可实现构型，逐组取值的组合共 36 种。C1 的对应数量为 16 和 216。
- [图 3-2 源文件](experiments/configurations/ch3_contrast.svg)使用另一张六人图。固定 B1 投资，只交换 C1、C2 的动作。取 λ = 0.6 和 w = 1.5，两种情形下 B1 的组均收益分别为 −0.125 和 −0.200。
- [专项测试](test/test_configurations.py)核对手算值、可实现构型、收益公式、反例、边界情形和群组换序。两图在三个 w 取值下共对照 3,264 次，绝对误差容限为 1e-12。

### 第 3.3 节的构型概率与平均场近似

[概率核对程序](experiments/configurations/check_probabilities.py)把完整构型的加权平均、逐组边缘分布的期望和第二章模拟器的条件平均分别算一次。运行以下命令无需随机种子，只在终端输出结果。

~~~bash
python3 -B -m experiments.configurations.check_probabilities
python3 -B -m unittest discover -s test -p 'test_configuration_probabilities.py' -v
~~~

- [图 3-3](experiments/configurations/ch3_joint_probability.svg)对照两组守信人数的联合概率。五人图的目标构型概率为 1/8，误作独立会得到 1/16。
- [图 3-4](experiments/configurations/ch3_expectation_paths.svg)展示引理 2 的两条精确计算路径。程序用有理数检查它们相等，再对照浮点模拟器。两套个人概率、三个 w 取值、五人各两个动作，共核对 60 个条件期望。
- [专项测试](test/test_configuration_probabilities.py)还覆盖六人图、空邻居集合和概率边界。输出中的“均值代入”将本轮有限群体的平均概率代入式 (3.28)，只检查单轮局部概率替换的影响。

### 第 3.4 节的非线性期望收益

[解析核对程序](experiments/expected_rewards/check_analytic.py)用有理数比较第 3.3 节的逐构型求和与定理 1，另对照已有浮点函数 `src.trust.targets`。程序先打印两个手算例子，再核对 3,000 组参数下的 12,000 项动作收益。[专项测试](test/test_analytic_rewards.py)还检查指定本人投资时的人数概率、阈值和导数。均无需随机数。

~~~bash
python3 -B -m experiments.expected_rewards.check_analytic
python3 -B -m unittest discover -s test -p 'test_analytic_rewards.py' -v
~~~

[绘图程序](experiments/expected_rewards/plot_analytic.py)从公式生成图 3-5 至图 3-7。绘图需要 Inkscape 和 Noto Sans CJK SC 字体。以下命令在指定目录写入 SVG 和 PNG，重复运行将更新同名图。

~~~bash
python3 -B -m experiments.expected_rewards.plot_analytic outputs/ch3_4
~~~

- `ch3_focal_counts` 比较普通群组和已知本人投资时的计数权重。
- `ch3_output_threshold` 展示人均期望产出和守信阈值。
- `ch3_role_payoffs` 比较两类角色的动作收益差。横轴为投资概率，未模拟时间演化。

### 第 3.5 节的个体 Q 值动力学

[速度场](src/individual_dynamics.py)以实际轮次为单位。`fixed_round_drift` 输入全体个人 Q 值、固定图和共同学习参数，逐组计算条件收益。`mean_field_round_drift` 另接收两个群体概率 `x,y`，以定理 1 计算收益。返回值均为每轮速度，形状为 (N, 2)，已包含学习率和动作概率。求解器的步长以轮为单位，不再乘一次学习率。旧版 `src.trust.transport` 在相对速度均为 1 时使用辅助时间，若要对齐第 t 轮，该接口的积分时长为 ηt。

[核对程序](experiments/individual_dynamics/check_drift.py)用五人和六人超图的联合动作穷举，分别检查 1,188 个条件均值和 1,188 个条件方差。[专项测试](test/test_individual_dynamics.py)另检查时间尺度、异质邻居的平均场速度差和逆温度为零时的解析算例。运行无需随机种子。

~~~bash
python3 -B -m experiments.individual_dynamics.check_drift
python3 -B -m unittest discover -s test -p 'test_individual_dynamics.py' -v
~~~

[绘图程序](experiments/individual_dynamics/plot_drift.py)复用第 3.4 节的 SVG 工具，需 Inkscape 和 Noto Sans CJK SC。依次生成图 3-8 的条件增量、图 3-9 的两步近似、图 3-10 的轮次与辅助时间对照。重复运行会更新输出目录中的同名图。

~~~bash
python3 -B -m experiments.individual_dynamics.plot_drift outputs/ch3_5
~~~

### 按用途查找代码

| 用途 | 入口 | 读代码时注意 |
|---|---|---|
| 当前模型参数 | [src/shared_learning.py](src/shared_learning.py) | 从 SharedLearning 进入。只传一个 eta、一个 tau，内部固定两个角色相对速度均为 1 |
| 超图与微观规则 | [src/trust.py](src/trust.py) | Graph 验证角色、边与超度。policy 计算概率。Simulator.reward 求组均收益，step 同步更新 |
| 单轮核对 | [experiments/preliminaries/](experiments/preliminaries/) | 仅放预备知识的可手算例子 |
| 邻居构型、收益与概率 | [experiments/configurations/](experiments/configurations/) | 第 3.1–3.3 节的四张示意图、构型枚举、即时收益与条件期望核对 |
| 非线性期望收益 | [experiments/expected_rewards/](experiments/expected_rewards/) | 第 3.4 节的解析式、原始求和、参数网格及绘图 |
| 个体动力学 | [src/individual_dynamics.py](src/individual_dynamics.py)、[核对与绘图](experiments/individual_dynamics/) | 第 3.5 节两个速度场显式保留共同学习率 |
| 理论计算 | [src/trust.py](src/trust.py)、[src/equilibria.py](src/equilibria.py) | targets 的四个平均场收益已按第 3.4 节核对，transport 的分布特征线与 equilibria 的同质约简留待后续复核 |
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
