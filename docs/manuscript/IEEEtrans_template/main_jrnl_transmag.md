# 基于角色感知超图的非对称多人信任博弈多智能体 Q 学习动力学

<span style="color: #C56A00;">本文档为 **main_jrnl_transmag.tex** 已有研究正文的中文阅读稿，当前包含第 II 节及第 III-A、III-B 节；公式、符号与英文稿对应。绿色标注本轮新增内容，橙色标注本轮修改内容。英文模板中的占位章节不计为已完成正文。</span>

## II. 模型与预备知识（Model and Preliminaries）

### A. 非对称多人信任博弈（Asymmetric Multiplayer Trust Game）

考虑一个由 $N$ 个智能体组成的总体，其角色划分为 $\mathcal{V}=\mathcal{V}_{I}\mathbin{\dot{\cup}}\mathcal{V}_{T}$。其中，集合 $\mathcal{V}_I$ 包含 $N_I$ 个投资者，集合 $\mathcal{V}_T$ 包含 $N_T$ 个受托人，并且 $N=N_I+N_T$。以 $R_i\in\{I,T\}$ 表示智能体 $i$ 的固定角色，该角色在整个学习过程中保持不变。投资者在总体中的比例定义为 $\rho_I=N_I/N$，受托人比例为 $1-\rho_I$。投资者可以选择投资或不投资，受托人可以选择采取可信行为或不可信行为。为避免行动标签与角色标签 $I,T$ 或时间索引 $t$ 发生混淆，两类角色的行动集合分别为 $\mathcal{A}_{I}=\{\mathtt{in},\mathtt{no}\}$ 和 $\mathcal{A}_{T}=\{\mathtt{tr},\mathtt{un}\}$。

每次一次性博弈均在一个局部群组中进行。该群组包含 $g_I$ 个投资者和 $g_T$ 个受托人，其中 $g=g_I+g_T$、$1\leq g_I\leq N_I$ 且 $1\leq g_T\leq N_T$。

由此，$N_I$ 和 $N_T$ 始终表示全局总体中两类智能体的数量，而 $g_I$ 和 $g_T$ 表示单个交互群组的固定角色构成；一般情况下，局部群组规模满足 $g<N$。决定智能体如何组成各个局部群组的高阶交互拓扑将在第 II-B 节中定义。在任意一个群组内，以 $c_{\mathrm{in}}\in\{0,\ldots,g_I\}$ 表示采取投资行动的投资者数量，以 $c_{\mathrm{tr}}\in\{0,\ldots,g_T\}$ 表示采取可信行动的受托人数量。

本文沿用文献 [1] 非对称多人信任博弈中的固定角色设定和角色相关行动集合，并将其非线性投资聚合机制应用于局部群组。具体而言，当群组内有 $c_{\mathrm{in}}$ 个投资者进行投资时，所产生的投资总价值定义为

$$
F_{w}(c_{\mathrm{in}})=
\begin{cases}
\dfrac{1-w^{c_{\mathrm{in}}}}{1-w}, & w>0,\; w\neq 1,\\[5pt]
c_{\mathrm{in}}, & w=1,
\end{cases}
\tag{1}
$$

其中，$F_w(0)=0$。参数 $w$ 决定新增一项投资所产生的边际价值：当 $0<w<1$ 时，投资聚合表现为边际收益递减；当 $w=1$ 时，投资价值呈线性累积；当 $w>1$ 时，投资之间产生协同作用，表现为边际收益递增。上述局部收益构造显式保留了群组规模 $g$，与高阶多智能体学习模型中使用一条超边表示一次群体交互的方式一致 [2]。

<span style="color: #C56A00;">本文采用 Lim 和 Masuda [1] 不含制度激励的基准净收益约定。$F_w(c_{\mathrm{in}})/g_T$ 给出每个受托人的收益尺度，$r\in(0,1)$ 表示亲社会策略的相对生产率。不可信受托人获得该基准收益，可信受托人获得其 $r$ 倍；投资者群体从可信交互中获得的总净收益等于可信受托人群体的总收益，并在进行投资的投资者之间均分。此外，每个投资者因每个不可信受托人承担 $1/g_T$ 的损失。因此，当 $c_{\mathrm{in}}\geq1$ 时，四类行动的单次博弈收益分别为</span>

$$
\pi_{\mathtt{in}}(c_{\mathrm{in}},c_{\mathrm{tr}})
=\frac{c_{\mathrm{tr}}}{g_T}
\frac{rF_w(c_{\mathrm{in}})}{c_{\mathrm{in}}}
-\left(1-\frac{c_{\mathrm{tr}}}{g_T}\right).
\tag{2}
$$

$$
\pi_{\mathtt{no}}=0.
\tag{3}
$$

$$
\pi_{\mathtt{tr}}(c_{\mathrm{in}})
=\frac{r}{g_T}F_w(c_{\mathrm{in}}).
\tag{4}
$$

$$
\pi_{\mathtt{un}}(c_{\mathrm{in}})
=\frac{1}{g_T}F_w(c_{\mathrm{in}}).
\tag{5}
$$

<span style="color: #C56A00;">式 (2) 的第一项表示可信交互带来的净收益，第二项表示不可信交互造成的损失。这些量采用博弈净收益约定，并非对固定资金池进行守恒分账，因而 $r$ 不是返还比例。式 (2) 仅在焦点投资者选择 $\mathtt{in}$ 时使用，此时必有 $c_{\mathrm{in}}\geq1$。当 $c_{\mathrm{in}}=0$ 时，两类受托人的收益为零，且无需计算投资行动的收益。当 $g_I=g_T=1$ 时，$(\mathtt{in},\mathtt{tr})$ 对应净收益 $(r,r)$，$(\mathtt{in},\mathtt{un})$ 对应 $(-1,1)$，投资者选择 $\mathtt{no}$ 时对应 $(0,0)$，从而恢复二人信任博弈。</span>

上述收益映射具有内在的角色非对称性：进行投资的投资者收益同时取决于投资人数 $c_{\mathrm{in}}$ 和可信受托人数 $c_{\mathrm{tr}}$，而两类受托人的收益均只取决于投资人数 $c_{\mathrm{in}}$。这一差异将在第 III 节的角色相关邻居配置和 Q 值动力学中得到保留。

### B. 超图上的角色感知高阶交互（Role-Aware Higher-Order Interactions on Hypergraphs）

<span style="color: #C56A00;">超边用于表示局部群组中所有成员共同参与的一次交互，而非若干独立的二人博弈。本文采用固定的角色感知超图 $\mathcal H=(\mathcal V_I,\mathcal V_T,\mathcal E)$，其中 $\mathcal E=\{e_\ell\}_{\ell=1}^{L}$，两类角色集合互不相交。每条超边包含互不重复的智能体，对应一次多人信任博弈。具体而言，</span>

$$
e_{\ell}=\mathcal{I}_{\ell}\mathbin{\dot{\cup}}\mathcal{T}_{\ell},
\qquad
\mathcal{I}_{\ell}\subseteq\mathcal{V}_{I},\quad
\mathcal{T}_{\ell}\subseteq\mathcal{V}_{T},
$$

并且每条超边具有固定的角色构成：

$$
|\mathcal{I}_{\ell}|=g_{I},\qquad
|\mathcal{T}_{\ell}|=g_{T},\qquad
|e_{\ell}|=g=g_{I}+g_{T},
\quad \forall e_{\ell}\in\mathcal{E}.
\tag{6}
$$

因此，$\mathcal{H}$ 不仅在超边规模上是 $g$-均匀的，而且在每条超边的角色构成上也是均匀的。该定义将全局总体规模 $(N_I,N_T)$ 与局部群组构成 $(g_I,g_T)$ 明确区分开来，并不要求 $g=N$。

![角色感知均匀超图及焦点超边中的策略收益流](figures/fig_role_aware_payoffs_review20260916.png)

<span style="color: #C56A00;">**图 1｜角色感知群组交互与净收益约定。** (a) 一个完整示例满足 $g_I=2$、$g_T=1$、$N_I=3$、$N_T=3$、$L=3$。每个投资者属于两条超边（$k_I=2$），每个受托人属于一条超边（$k_T=1$）；重复标签表示同一个智能体。(b) 局部行动计数确定收益尺度及四类行动收益。箭头表示函数依赖关系，不表示资金转移守恒。$r$ 为亲社会策略的相对生产率；各条超边均使用式 (2)–(5) 的收益映射。</span>

如图 1(a) 所示，当一个顶点同时属于多条超边时，系统便产生高阶交互重叠。共享智能体的行动及学习状态会在原本不同的局部博弈之间形成耦合。该拓扑可由关联矩阵 $\mathbf{B}=[b_{i\ell}]\in\{0,1\}^{N\times L}$ 表示，其中

$$
b_{i\ell}=
\begin{cases}
1, & i\in e_{\ell},\\
0, & i\notin e_{\ell}.
\end{cases}
\tag{7}
$$

智能体 $i$ 的超度定义为

$$
d_i=\sum_{\ell=1}^{L}b_{i\ell},
\tag{8}
$$

其数值等于该智能体参与的局部多人信任博弈数量。

<span style="color: #C56A00;">后续理论限定于角色正则超图：所有投资者具有相同的正超度 $k_I$，所有受托人具有相同的正超度 $k_T$。结合固定的超边角色构成，这一设定保证同一角色的关联槽位数量一致，但不意味着其邻居集合相同、邻居状态独立或统计行为同质。闭合所需的额外均场假设将在第 III-A 节明确给出。所有智能体具有共同超度 $k_I=k_T=k$ 的情形作为特例包含在内。</span>

需要强调的是，超边规模均匀与顶点关联正则是两个不同的拓扑性质。若所有投资者的超度均为 $k_I$，所有受托人的超度均为 $k_T$，则分别对两类角色的“顶点--超边”关联次数进行双重计数，可得

$$
N_I k_I=L g_I,\qquad N_T k_T=L g_T.
\tag{9}
$$

式 (9) 是由关联次数双重计数得到的角色正则超图必要可行性条件，而不是收益函数的额外假设。在所有智能体具有共同超度 $k_I=k_T=k$ 的特殊情形下，还有 $Nk=Lg$，并且必须满足

$$
\frac{N_I}{N_T}=\frac{g_I}{g_T},
\qquad\text{等价地}\qquad
\rho_I=\frac{g_I}{g}.
\tag{10}
$$

<span style="color: #C56A00;">因此，共同超度不能独立于全局角色比例与超边内角色比例任意指定。本文仅考虑满足式 (6)、(9) 且各列对应互不重复超边的可实现关联矩阵，不将上述计数恒等式断言为任意参数组合的充分可行条件。仿真前需要实际构造并核验所采用的超图。固定角色构成的限制区别于只约束超边规模的 $g$-均匀超图 [2]。</span>

给定时刻 $t$ 的联合行动分布，超边 $e_\ell$ 内采取投资行动的投资者数量和采取可信行动的受托人数量分别为

$$
c_{\mathrm{in}}^{(\ell)}(t)
=\sum_{i\in\mathcal{V}_{I}}b_{i\ell}
\mathbb{I}\{a_i(t)=\mathtt{in}\}.
\tag{11}
$$

$$
c_{\mathrm{tr}}^{(\ell)}(t)
=\sum_{i\in\mathcal{V}_{T}}b_{i\ell}
\mathbb{I}\{a_i(t)=\mathtt{tr}\}.
\tag{12}
$$

其中，$\mathbb{I}\{\cdot\}$ 为<span style="color: #C56A00;">指示函数，括号内条件成立时取 1，否则取 0</span>。上述计数满足 $0\leq c_{\mathrm{in}}^{(\ell)}\leq g_I$ 和 $0\leq c_{\mathrm{tr}}^{(\ell)}\leq g_T$，并唯一确定式 (2)--(5) 中的单局收益，如图 1(b) 所示。换言之，超图拓扑决定哪些智能体共同构成一个局部策略环境，而收益映射仅取决于该超边内部按角色区分的策略计数。智能体在其所关联的多条超边上如何聚合收益，将在第 II-C 节结合角色相关学习规则进一步定义。

### C. 角色相关 Q 学习与 Boltzmann 探索（Role-Dependent Q-Learning and Boltzmann Exploration）

<span style="color: #C56A00;">本文采用带 Boltzmann 探索的无状态 Q 学习，延续文献 [2]–[5] 的分布动力学建模路线。每轮被视为终止的阶段博弈：受托人在未观察本轮实际投资人数时即选定 $\mathtt{tr}$ 或 $\mathtt{un}$。“投资—返还”解释用于确定收益，不构成可观测的 Markov 状态。因此，每个智能体学习两个无条件行动价值；若受托人以 $c_{\mathrm{in}}$ 为条件选择行动，则属于另一种学习模型。</span>

每个投资者 $i\in\mathcal{V}_I$ 和每个受托人 $i\in\mathcal{V}_T$ 分别维护 Q 值向量

$$
\mathbf{Q}_{i,I}(t)=
\begin{bmatrix}
Q_{i,I}(\mathtt{in},t)\\
Q_{i,I}(\mathtt{no},t)
\end{bmatrix},
\qquad
\mathbf{Q}_{i,T}(t)=
\begin{bmatrix}
Q_{i,T}(\mathtt{tr},t)\\
Q_{i,T}(\mathtt{un},t)
\end{bmatrix}.
$$

对于一般角色 $R\in\{I,T\}$ 及其可选行动 $a\in\mathcal{A}_R$，标量 $Q_{i,R}(a,t)$ 表示智能体 $i$ 在不断变化的多智能体环境中采取行动 $a$ 时对即时收益的估计。本文始终保留角色索引 $R$，因为投资者与受托人的行动空间、收益映射和学习参数均不相同。

<span style="color: #00864A;">给定本轮开始前所有智能体的 Q 值，不同智能体独立抽取行动。全部奖励由同一个联合行动配置计算，随后所有智能体同步更新。一个智能体在多条关联超边中复用同一行动，并不意味着它在重复关联槽位上独立抽样。</span>

在每一轮中，智能体 $i$ 只抽取一个行动 $a_i(t)\in\mathcal{A}_{R_i}$，并在其参与的全部超边中采用该行动。随后，根据式 (11) 和 (12) 计算各条超边内的局部策略计数，再根据式 (2)--(5) 计算智能体在每条关联超边中的收益。为避免超度较大的智能体仅因参与更多博弈而具有不同的收益数值尺度，本文将智能体在其关联的 $d_i$ 条超边上获得的平均收益定义为即时学习奖励：

$$
u_i(t)=\frac{1}{d_i}\sum_{\ell=1}^{L}b_{i\ell}
\pi_{a_i(t)}
\left(c_{\mathrm{in}}^{(\ell)}(t),
c_{\mathrm{tr}}^{(\ell)}(t)\right),
\qquad d_i\geq 1.
\tag{13}
$$

其中，$\pi_{\mathtt{in}}$ 同时依赖两个策略计数，$\pi_{\mathtt{no}}=0$；对于 $\pi_{\mathtt{tr}}$ 和 $\pi_{\mathtt{un}}$，第二个参数不影响其取值，具体定义见式 (2)--(5)。在角色正则超图中，投资者满足 $d_i=k_I$，受托人满足 $d_i=k_T$；当式 (10) 的共同超度条件成立时，所有智能体均有 $d_i=k$。式 (13) 的平均化处理使超图结构主要通过改变智能体所经历的局部交互构成影响学习过程，而不会使超度直接、机械地放大学习目标。

<!-- 本轮删除：方格构造插话，原样移存于审阅记录 relocated_lattice_note.md。 -->

沿用多智能体 Q 学习文献中的表述，时刻 $t$ 智能体 $i$ 的策略（agent policy）由角色依赖的混合策略向量 $\mathbf{x}_{i,R}(t)=\big[x_{i,R}(a,t)\big]_{a\in\mathcal{A}_R}$ 表示，并满足 $\sum_{a\in\mathcal{A}_R}x_{i,R}(a,t)=1$。

智能体 $i$ 按照下列 Boltzmann 规则选择行动 $a$：

$$
x_{i,R}(a,t)=
\frac{\exp\!\left[\tau_R Q_{i,R}(a,t)\right]}
{\displaystyle\sum_{a'\in\mathcal{A}_R}
\exp\!\left[\tau_R Q_{i,R}(a',t)\right]}.
\tag{14}
$$

其中，$\tau_R\geq 0$ 为角色相关的 Boltzmann **逆温度**参数。当 $\tau_R=0$ 时，各个行动被等概率选择；随着 $\tau_R$ 增大，探索程度下降；当 $\tau_R\rightarrow\infty$ 时，策略趋于贪婪选择，若多个行动具有相同的最大 Q 值，则在这些行动之间均匀选择。由于 $\tau_R$ 在式 (14) 中作为 Q 值的乘数出现，将其称为逆温度能够避免与“温度位于指数分母中”的另一种参数约定混淆。

对于任一角色的二元行动集合，令 $a_R^{+}$ 表示关注的行动，$a_R^{-}$ 表示另一行动，并统一定义 Q 值差 $\Delta Q_{i,R}(t)=Q_{i,R}(a_R^{+},t)-Q_{i,R}(a_R^{-},t)$。

在式 (14) 中，将行动 $a_R^{+}$ 对应概率的分子和分母同时除以 $\exp[\tau_RQ_{i,R}(a_R^{+},t)]$，即可得到统一的 Logistic 形式

$$
x_{i,R}(a_R^{+},t)
=\frac{1}{1+\exp[-\tau_R\Delta Q_{i,R}(t)]},
\qquad
x_{i,R}(a_R^{-},t)=1-x_{i,R}(a_R^{+},t).
$$

对于投资者，$(a_I^{+},a_I^{-})=(\mathtt{in},\mathtt{no})$；对于受托人，$(a_T^{+},a_T^{-})=(\mathtt{tr},\mathtt{un})$。该 Logistic 形式通过角色相关逆温度 $(\tau_I,\tau_T)$ 保留了两类智能体探索强度的差异。

获得即时奖励 $u_i(t)$ 后，智能体 $i$ 仅更新本轮被选行动的 Q 值：

$$
Q_{i,R_i}(a_i(t),t+1)
\leftarrow Q_{i,R_i}(a_i(t),t)
+\eta_{R_i}\big[u_i(t)-Q_{i,R_i}(a_i(t),t)\big].
\tag{15}
$$

<span style="color: #C56A00;">其中，$0<\eta_R\leq1$ 为角色相关学习率，未选行动的 Q 值保持不变。本文估计即时阶段收益，不包含折扣延续项 $\gamma\max_{a'}Q(s',a')$。这一终止阶段目标属于模型选择；“无状态”本身并不意味着所有重复博弈学习模型都必须舍去延续价值。</span>

上述微观学习规则定义了基于智能体的动力学。第 III 节将通过对角色相关的邻居配置求平均，并追踪由此产生的 Q 值分布输运，推导其总体层面的对应动力学。

## III. 角色感知超图上的 Q 学习动力学（Q-Learning Dynamics on Role-Aware Hypergraphs）

### A. 角色相关局部配置（Role-Dependent Local Configurations）

<span style="color: #C56A00;">沿用 Chu 等 [4]、Shi 等 [2] 及 Liu 等 [5] 的配置建模路线，本节依次定义局部配置、计算条件收益，再对配置求平均以获得 Q 值漂移。本文区分焦点角色，并保留每条关联超边中的行动计数。一般而言，非线性投资聚合以及投资者收益对两类角色计数的共同依赖，使实际奖励无法仅由跨超边汇总后的总计数恢复。</span>

考虑角色为 $R\in\{I,T\}$ 的焦点智能体 $i$。在角色正则超图上有 $d_i=k_R$，并以 $s\in\{1,\ldots,k_R\}$ 作为该焦点智能体所关联超边的局部索引。排除焦点智能体后，每条关联超边包含 $m_{I|R}=g_I-\mathbb I\{R=I\}$ 个投资者槽位和 $m_{T|R}=g_T-\mathbb I\{R=T\}$ 个受托人槽位。令 $z_{I,s}$ 表示第 $s$ 条关联超边中除焦点外选择 $\mathtt{in}$ 的投资者数，令 $z_{T,s}$ 表示其中选择 $\mathtt{tr}$ 的受托人数。焦点智能体的完整邻居配置及其配置空间定义为

$$
\boldsymbol\omega_R=((z_{I,1},z_{T,1}),\ldots,(z_{I,k_R},z_{T,k_R}))\in\Omega_R,
\tag{16}
$$

$$
\Omega_R=\prod_{s=1}^{k_R}
\big(\{0,\ldots,m_{I|R}\}\times\{0,\ldots,m_{T|R}\}\big).
\tag{17}
$$

<span style="color: #C56A00;">向量 $\boldsymbol\omega_R$ 逐条记录关联超边中的两类行动计数，$\Omega_R$ 为这些计数的笛卡尔积包络空间。焦点投资者具有 $k_I(g_I-1)$ 个投资者槽位和 $k_Ig_T$ 个受托人槽位；焦点受托人具有 $k_Tg_I$ 个投资者槽位和 $k_T(g_T-1)$ 个受托人槽位。这些是关联次数，不是互异邻居数或全局人口数。若同一邻居出现在多条超边中，它在相应槽位上的行动必然相同。因此，固定重叠超图上实际可实现的配置可能只占 $\Omega_R$ 的一个子集。</span>

若焦点智能体选择候选行动 $a\in\mathcal A_R$，则第 $s$ 条关联超边中的完整投资者计数和可信受托人计数分别为 $z_{I,s}+\mathbb I\{R=I,a=\mathtt{in}\}$ 和 $z_{T,s}+\mathbb I\{R=T,a=\mathtt{tr}\}$。将二者直接代入既有收益映射 $\pi_a$，再对 $k_R$ 条关联超边求平均，得到给定邻居配置时的条件奖励

$$
\begin{aligned}
r_R(a\mid\boldsymbol\omega_R)
=\frac{1}{k_R}\sum_{s=1}^{k_R}\pi_a\!\Big(&
z_{I,s}+\mathbb I\{R=I,a=\mathtt{in}\},\\[-2pt]
&z_{T,s}+\mathbb I\{R=T,a=\mathtt{tr}\}\Big).
\end{aligned}
\tag{18}
$$

<span style="color: #C56A00;">配置分布的闭合采用两个假设：每个角色 $S$ 的邻居槽位均使用相同的行动概率 $\bar x_S(t)$，且该概率不依赖焦点 Q 值；所有关联槽位按相互独立处理。这同时引入了邻居同质化和槽位独立近似，对应文献 [5] 补充材料附录 B 中以总体平均策略替代邻居策略的思路。在此闭合下定义</span>

$$
\color{#C56A00}
\begin{aligned}
f_R(\boldsymbol\omega_R,t)
&=\prod_{s=1}^{k_R}\Big[
\binom{m_{I|R}}{z_{I,s}}\bar x_I(t)^{z_{I,s}}[1-\bar x_I(t)]^{m_{I|R}-z_{I,s}}\\
&\quad\times
\binom{m_{T|R}}{z_{T,s}}\bar x_T(t)^{z_{T,s}}[1-\bar x_T(t)]^{m_{T|R}-z_{T,s}}\Big].
\end{aligned}
\tag{19}
$$

由于每个因子均为归一化的二项分布质量函数，故有 $\sum_{\boldsymbol\omega_R\in\Omega_R}f_R(\boldsymbol\omega_R,t)=1$。式 (19) 中的两个角色平均策略定义为

$$
\bar{x}_I(t)=\frac{1}{N_I}\sum_{j\in\mathcal V_I}x_{j,I}(\mathtt{in},t).
\tag{20}
$$

$$
\bar{x}_T(t)=\frac{1}{N_T}\sum_{j\in\mathcal V_T}x_{j,T}(\mathtt{tr},t).
\tag{21}
$$

<span style="color: #C56A00;">式 (20)、(21) 是行动概率的总体平均，而非本轮实际行动比例。角色正则性使同一角色内均匀抽取关联槽位与均匀抽取顶点具有相同的边际权重，但不保证每个焦点邻域都代表该角色总体。式 (19) 对所设定的独立、同参数槽位分布成立；对固定超图则通常是近似：不同邻居可能具有不同策略，共享邻居造成重复槽位依赖，局部策略也可能与焦点 Q 值相关。仅增大总体规模不能消除这些效应。概率位于端点时，二项概率质量采用 $0^0=1$ 的约定。</span>

具体而言，投资者满足

$$
r_I(\mathtt{in}\mid\boldsymbol\omega_I)=\frac1{k_I}\sum_{s=1}^{k_I}\pi_{\mathtt{in}}(z_{I,s}+1,z_{T,s}).
\tag{22}
$$

$$
r_I(\mathtt{no}\mid\boldsymbol\omega_I)=0.
\tag{23}
$$

而受托人满足

$$
r_T(\mathtt{tr}\mid\boldsymbol\omega_T)=\frac1{k_T}\sum_{s=1}^{k_T}\pi_{\mathtt{tr}}(z_{I,s}).
\tag{24}
$$

$$
r_T(\mathtt{un}\mid\boldsymbol\omega_T)=\frac1{k_T}\sum_{s=1}^{k_T}\pi_{\mathtt{un}}(z_{I,s}).
\tag{25}
$$

式 (22)--(25) 揭示了核心收益非对称性：投资者收益同时依赖投资者侧和受托人侧的邻居行动组成 $(z_{I,s},z_{T,s})$，而受托人收益只依赖投资者侧的邻居行动组成。

<span style="color: #C56A00;">**引理 1（角色条件闭合下的期望收益）：** 在式 (19) 指定的配置分布下，角色 $R$ 采取候选行动 $a\in\mathcal A_R$ 的期望收益为</span>

$$
\mu_R^a(t)=\sum_{\boldsymbol\omega_R\in\Omega_R}f_R(\boldsymbol\omega_R,t)r_R(a\mid\boldsymbol\omega_R),
\tag{26}
$$

<span style="color: #C56A00;">**证明：** 归一化二项概率质量的乘积在 $\Omega_R$ 上定义一个概率测度。对式 (18) 的配置收益按该测度求期望，即得式 (26)。该恒等式在上述闭合内部成立，并不声称该测度等于固定超图上的真实联合配置分布。</span>

<span style="color: #00864A;">期望收益可化为单条超边上的期望。省略时间变量，令 $Z\sim\operatorname{Bin}(g_I-1,\bar x_I)$、$Y\sim\operatorname{Bin}(g_I,\bar x_I)$。利用同一超边内两类角色计数在闭合下的独立性，有</span>
\color{#00864A}
\begin{aligned}
\mu_I^{\mathtt{in}}&=r\bar x_T\,\mathbb E\!\left[\frac{F_w(Z+1)}{Z+1}\right]-(1-\bar x_T),\\
\mu_I^{\mathtt{no}}&=0,\\
\mu_T^{\mathtt{tr}}&=\frac{r}{g_T}\mathbb E[F_w(Y)],\qquad
\mu_T^{\mathtt{un}}=\frac{1}{g_T}\mathbb E[F_w(Y)].
\end{aligned}
$<span style="color: #00864A;">这是因为期望的线性性与各超边相同的边际分布给出 $k_R^{-1}\sum_{s=1}^{k_R}\mathbb E[\pi_a]=\mathbb E[\pi_a]$。因此，固定 $(g_I,g_T)$ 时，该闭合的平均奖励不显式依赖超度。这并不说明随机学习过程与超度无关，因为奖励波动和邻域相关性已经被舍去。非线性期望仍须按有限二项和计算，不能替换为平均计数对应的收益。</span>

<span style="color: #C56A00;">微观条件期望需要与均场替代明确区分。令 $\mathcal F_t$ 包含固定超图及第 $t$ 轮行动选择前的完整历史。以 $P_i(\boldsymbol\omega_R\mid\mathcal F_t)$ 表示焦点智能体邻居配置的真实分布，不可实现配置的概率为零，并定义</span>
$$
\widetilde\mu_i^a(t)=\sum_{\boldsymbol\omega_R\in\Omega_R}
P_i(\boldsymbol\omega_R\mid\mathcal F_t)
r_R(a\mid\boldsymbol\omega_R).
$$
<span style="color: #C56A00;">由于不同智能体的行动抽样在给定 $\mathcal F_t$ 后独立，上式也是以智能体 $i$ 选择 $a$ 为条件的期望奖励。由被选行动更新规则，有</span>
$$
\mathbb E[Q_{i,R}(a,t+1)-Q_{i,R}(a,t)\mid a_i(t)=a,\mathcal F_t]
=\eta_R[\widetilde\mu_i^a(t)-Q_{i,R}(a,t)].
$$
<span style="color: #C56A00;">若未选择 $a$，对应增量为零。对行动选择事件求平均，得到精确恒等式</span>
$$
\mathbb E[Q_{i,R}(a,t+1)-Q_{i,R}(a,t)\mid\mathcal F_t]
=\eta_Rx_{i,R}(a,t)[\widetilde\mu_i^a(t)-Q_{i,R}(a,t)].
\tag{27}
$$<span style="color: #C56A00;">随后采用 $P_i\approx f_R$，才将 $\widetilde\mu_i^a$ 替换为 $\mu_R^a$；这一步属于额外闭合，而非全期望公式的直接结果。以 $x_R(a\mid\mathbf Q_R)$ 表示式 (14) 在一般角色 $R$ 的 Q 值向量上的取值。在以轮数为单位的连续时间坐标上，得到均场漂移</span>
$$
v_R^a(\mathbf Q_R,t)=\eta_Rx_R(a\mid\mathbf Q_R)[\mu_R^a(t)-Q_R(a)].
\tag{28}
$$

<span style="color: #C56A00;">由于每轮仅更新被选行动的坐标，行动概率只出现一次；这一处理与 Liu 等 [5] 引理 3 及补充材料附录 C 的期望增量计算一致。其中 $\mu_I^{\mathtt{in}}$ 依赖两个角色均值，而 $\mu_T^{\mathtt{tr}}$、$\mu_T^{\mathtt{un}}$ 仅直接依赖 $\bar x_I$。第 III-B 节将描述由上述角色相关漂移场输运的 Q 值分布。</span>

### B. Q 值分布的耦合演化（Coupled Evolution of Q-Value Distributions）

<span style="color: #00864A;">以下描述第 III-A 节闭合所定义的均场替代系统，而非有限超图随机过程的精确降维。同一角色共享一个漂移场依赖于该闭合。首先假设角色分布具有密度，且 $\tau_R$ 有限；含原子质量的分布则可按下述弱形式解释为概率测度。</span>

下面将个体层面的 Q 值更新提升到总体层面：把同一角色的智能体视为在该角色 Q 值空间中输运的概率质量。投资者占据二维空间中的一点 $\mathbf Q_I=[Q_I(\mathtt{in}),Q_I(\mathtt{no})]^{\mathsf T}\in\mathcal Q_I\simeq\mathbb R^2$，受托人占据 $\mathbf Q_T=[Q_T(\mathtt{tr}),Q_T(\mathtt{un})]^{\mathsf T}\in\mathcal Q_T\simeq\mathbb R^2$。分别以 $p_I(\mathbf Q_I,t)$ 和 $p_T(\mathbf Q_T,t)$ 表示两类智能体的 Q 值概率密度。二者均非负，并按角色分别归一化：

$$
\int_{\mathcal Q_I}p_I(\mathbf Q_I,t)\,d\mathbf Q_I=1.
\tag{29}
$$

$$
\int_{\mathcal Q_T}p_T(\mathbf Q_T,t)\,d\mathbf Q_T=1.
\tag{30}
$$

<span style="color: #C56A00;">其中，$d\mathbf Q_R=\prod_{a\in\mathcal A_R}dQ_R(a)$。有限总体的经验测度为 $\nu_R^N(t)=N_R^{-1}\sum_{i\in\mathcal V_R}\delta_{\mathbf Q_{i,R}(t)}$，其中 $\delta$ 为 Dirac 测度。对经验测度积分可精确恢复角色平均策略；以模型中的角色分布替代该经验测度，得到密度闭合</span>

$$
\bar x_I(t)=\int_{\mathcal Q_I}
x_I(\mathtt{in}\mid\mathbf Q_I)
p_I(\mathbf Q_I,t)\,d\mathbf Q_I.
\tag{31}
$$

$$
\bar x_T(t)=\int_{\mathcal Q_T}
x_T(\mathtt{tr}\mid\mathbf Q_T)
p_T(\mathbf Q_T,t)\,d\mathbf Q_T.
\tag{32}
$$

这里，$x_R(a\mid\mathbf Q_R)$ 是式 (14) 的 Boltzmann 行动概率在 Q 值点 $\mathbf Q_R$ 处的取值。式 (31) 和式 (32) 将两类密度场转化为角色平均行动概率，进而为式 (19) 的局部配置概率提供闭合变量。

<span style="color: #00864A;">连续时间近似采用共同的小步长缩放。令 $\eta_R=\varepsilon\alpha_R$，其中 $\alpha_I,\alpha_T>0$ 固定，并以 $\vartheta=\varepsilon n$ 表示离散轮数 $n$ 对应的慢时间。固定博弈参数且初始 Q 值有界时，奖励与 Q 值均保持有界，因为被选坐标的更新是旧值与有界奖励的凸组合。对任意具有紧支撑的二阶连续可微测试函数 $\varphi$，在上述闭合下作一步 Taylor 展开，可得</span> 

$$
\frac{\mathbb E[\Delta\varphi\mid\mathbf Q_R]}{\varepsilon}
=\sum_{a\in\mathcal A_R}\partial_{Q_R(a)}\varphi\,
\alpha_R x_R(a\mid\mathbf Q_R)[\mu_R^a-Q_R(a)]+O(\varepsilon).
$$



<span style="color: #00864A;">固定 $(\alpha_I,\alpha_T)$ 并形式上令 $\varepsilon\to0$ 时，二阶贡献消失；换回以轮数为单位的时间 $t=\vartheta/\varepsilon$，即恢复式 (28) 的漂移。因此，不能在保持非零学习率不变的同时直接将一轮视为无穷小时间。该生成元论证借鉴文献 [5] 定理 1 的测试函数路线，支持的是给定闭合下的一阶输运近似，而不是任意固定图系统的收敛定理。</span>

<span style="color: #C56A00;">在以轮数为单位的时间尺度上，定义以行动 $a$ 被选中为条件的期望增量为</span>

$$
g_R^a(\mathbf Q_R,t)
=\eta_R\big[\mu_R^a(t)-Q_R(a)\big],
\qquad a\in\mathcal A_R.
\tag{33}
$$

由于式 (33) 已经以“行动 $a$ 被选中”为条件，因此 $g_R^a$ 中不含行动选择概率。其次，对行动是否被选择这一随机事件求平均，得到无条件期望变化率（即平均漂移）$v_R^a=x_R(a\mid\mathbf Q_R)g_R^a$，它与式 (28) 完全一致。最后，沿行动 $a$ 所对应 Q 值坐标方向的有符号概率通量为

$$
\begin{aligned}
J_R^a(\mathbf Q_R,t)
&=p_R(\mathbf Q_R,t)v_R^a(\mathbf Q_R,t)\\
&=p_R(\mathbf Q_R,t)x_R(a\mid\mathbf Q_R)g_R^a(\mathbf Q_R,t).
\end{aligned}
\tag{34}
$$

<span style="color: #C56A00;">因此，Boltzmann 概率在通量中只出现一次；再次相乘会重复计算行动选择事件。</span>

![图 2：角色相关 Q 值分布的耦合输运](figures/fig_coupled_qvalue_transport.png)

**图 2｜角色相关 Q 值分布的耦合输运。** (a) 投资者密度 $p_I$ 位于以 $Q_I(\mathtt{in})$ 和 $Q_I(\mathtt{no})$ 为行动坐标的二维空间中；虚线无穷小区域 $\mathcal B_I$ 通过相对两侧的有符号通量 $J_I^{\mathtt{in}}$ 和 $J_I^{\mathtt{no}}$ 获得或损失概率质量。(b) 受托人密度 $p_T$ 在不同的行动坐标 $Q_T(\mathtt{tr})$ 和 $Q_T(\mathtt{un})$ 中以相同方式演化。(c) 两类密度及其角色相关 Boltzmann 映射共同确定 $(\bar x_I,\bar x_T)$；二者进一步确定局部配置概率 $f_R$ 和期望收益 $\mu_R^a$。条件速度 $g_R^a$ 不含行动概率；对行动选择求平均得到 $v_R^a=x_Rg_R^a$，概率通量为 $J_R^a=p_Rv_R^a$，连续性方程再将更新后的密度反馈至同一闭合链。蓝色和橙色分别表示投资者与受托人各自的动作集、收益映射和角色相关学习参数 $(\eta_R,\tau_R)$，紫色连线表示跨角色耦合。密度等高线仅用于概念示意，不代表仿真数据。

<span style="color: #00864A;">将一阶生成元按角色分布求平均，得到弱形式演化关系</span>

$$
\frac{d}{dt}\int\varphi p_R\,d\mathbf Q_R
=\sum_{a\in\mathcal A_R}\int
\partial_{Q_R(a)}\varphi\,v_R^a p_R\,d\mathbf Q_R.
$$

<span style="color: #00864A;">分部积分给出分布意义下的 $\partial_t p_R=-\sum_a\partial_{Q_R(a)}(p_Rv_R^a)$。偏导数作用于整个通量，包括依赖 Q 值的漂移。该弱形式也适用于原子初始测度，不要求相同的初始 Q 值能够自行产生平滑密度。</span>

图 2(a)、(b) 展示了分布方程背后的质量守恒。对任一角色 $R$，考虑无穷小矩形 $\mathcal B_R=\prod_{a\in\mathcal A_R}[q_R(a),q_R(a)+dq_R(a)]$，其面积为 $dV_R=\prod_{a\in\mathcal A_R}dq_R(a)$。角色 $R$ 的概率质量守恒给出

$$
\frac{d}{dt}\int_{\mathcal B_R}p_R(\mathbf Q_R,t)\,d\mathbf Q_R
=-\int_{\partial\mathcal B_R}\mathbf J_R(\mathbf Q_R,t)
\mathbin{\cdot}\mathbf n_R\,dS.
\tag{35}
$$

其中，$\mathbf J_R=[J_R^a]_{a\in\mathcal A_R}$，$\mathbf n_R$ 是边界外法向单位向量。令 $\mathbf e_a$ 为坐标 $Q_R(a)$ 方向的单位向量，并令 $dS_R^a=dV_R/dq_R(a)$ 表示法向为该坐标方向的任一边界面的长度。沿每个坐标方向，上侧面的流出通量与下侧面的流入通量之差满足

$$
\begin{aligned}
\frac{\partial p_R(\mathbf q_R,t)}{\partial t}dV_R
&=-\sum_{a\in\mathcal A_R}
\Big[J_R^a(\mathbf q_R+dq_R(a)\mathbf e_a,t)\\[-2pt]
&\hspace{6em}-J_R^a(\mathbf q_R,t)\Big]dS_R^a
+o(dV_R).
\end{aligned}
\tag{36}
$$

将式 (36) 两端除以 $dV_R$，利用 $dS_R^a/dV_R=1/dq_R(a)$，并令 $dq_R(a)\rightarrow0$，即可分别得到投资者和受托人的连续性方程：

$$
\frac{\partial p_I}{\partial t}
=-\frac{\partial J_I^{\mathtt{in}}}{\partial Q_I(\mathtt{in})}
-\frac{\partial J_I^{\mathtt{no}}}{\partial Q_I(\mathtt{no})}.
\tag{37}
$$

$$
\frac{\partial p_T}{\partial t}
=-\frac{\partial J_T^{\mathtt{tr}}}{\partial Q_T(\mathtt{tr})}
-\frac{\partial J_T^{\mathtt{un}}}{\partial Q_T(\mathtt{un})}.
\tag{38}
$$

<span style="color: #C56A00;">式 (37)、(38) 省略了参数 $(\mathbf Q_R,t)$。在密度和通量光滑时，控制体推导是上述弱形式的经典表达。若边界法向通量的积分为零，例如在 $\mathbb R^2$ 上通量充分衰减，则各角色的总概率质量守恒。在有界数值域上，零通量边界需要与漂移及初始支撑相容；任意截断正在输运的密度不一定保留原有动力学。</span>

上述两个连续性方程并非相互独立，而是构成非对称耦合系统。在任意时刻 $t$，$p_I$ 和 $p_T$ 先通过式 (31)、(32) 确定 $(\bar x_I,\bar x_T)$；这两个均值决定式 (19) 的 $f_R$，对不同局部配置加权后再通过式 (26) 得到 $\mu_R^a$；最后，$\mu_R^a$ 依次确定式 (33) 的 $g_R^a$、式 (28) 的 $v_R^a$ 和式 (34) 的 $J_R^a$。其耦合具有方向上的非对称性：$p_I$ 改变 $\bar x_I$，从而影响两个角色的期望收益；$p_T$ 改变 $\bar x_T$，从而影响投资者的期望收益。尽管 $f_T$ 的完整表达含有受托人槽位因子，但由于式 (24)、(25) 的受托人收益不依赖 $z_{T,s}$，对该归一化因子求和后，$\bar x_T$ 将从 $\mu_T^a$ 中消去。

<span style="color: #C56A00;">式 (37)、(38) 是确定性均场替代系统的一阶连续性方程，舍去了有限步长下行动选择与奖励的随机性；仅增大总体规模不能消除单个智能体的这类随机性。若建立有限步长波动模型，需要实际 Q 增量的二阶条件矩及明确的时间缩放，不能以平均漂移的平方代替。角色正则性提供共同的关联槽位数量，邻居同质化闭合则提供同角色内的共同漂移。超度异质或显式保留相关性的描述不在本文当前范围内。</span>

<span style="color: #C56A00;">本文将 Lim 和 Masuda [1] 的非对称信任收益，与 Hu 等 [3] 的 Q 值分布框架、Chu 等 [4] 的规则图配置方法、Shi 等 [2] 的超图交互设定，以及 Liu 等 [5] 的期望增量与弱形式推导相结合。研究重点是在第 II-B 节限定的特殊超图上耦合两类角色分布。给定初始角色分布，配置概率、期望收益、策略积分和通量共同闭合两个输运方程。它们对离散固定超图过程的定量准确性仍需后续检验，此处不声称已经完成数值验证。</span>

## 参考文献

[1] I. S. Lim and N. Masuda, “To Trust or Not to Trust: Evolutionary Dynamics of an Asymmetric $N$-Player Trust Game,” *IEEE Transactions on Evolutionary Computation*, vol. 28, pp. 117–131, 2024, doi: 10.1109/TEVC.2023.3244537.

[2] J. Shi, C. Liu, and J. Liu, “Hypergraph-Based Model for Modeling Multi-Agent Q-Learning Dynamics in Public Goods Games,” *IEEE Transactions on Network Science and Engineering*, <span style="color: #C56A00;">vol. 11, no. 6, pp. 6169–6179, Nov./Dec. 2024, doi: 10.1109/TNSE.2024.3473941.</span>

[3] S. Hu, C.-W. Leung, and H.-F. Leung, “Modelling the Dynamics of Multiagent Q-Learning in Repeated Symmetric Games: A Mean Field Theoretic Approach,” in *Advances in Neural Information Processing Systems*, vol. 32, pp. 12125–12135, 2019.

[4] C. Chu, Y. Li, J. Liu, S. Hu, X. Li, and Z. Wang, “A Formal Model for Multiagent Q-Learning Dynamics on Regular Graphs,” in *Proceedings of the 31st International Joint Conference on Artificial Intelligence*, pp. 194–200, 2022, doi: 10.24963/ijcai.2022/28.

<span style="color: #00864A;">[5] J. Liu, G. Jiang, C. Chu, Y. Li, Z. Wang, and S. Hu, “A formal model for multiagent Q-learning on graphs,” *Science China Information Sciences*, vol. 68, no. 9, Art. no. 192206, 2025, doi: 10.1007/s11432-024-4289-6.</span>
