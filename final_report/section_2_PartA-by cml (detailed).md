# §2 方差分解与统计推断：零基础手把手数学推导讲义

> **阅读说明**：本文档专为“**完全不看代码、只把每一个数学概念、符号、垂直/协方差为 0 的证明、无偏公式以及推断原理从头到尾看懂**”而写。哪怕你只记得大一《概率论与数理统计》里的期望 $\mathbb{E}$、方差 $\operatorname{Var}$ 和协方差 $\mathrm{Cov}$，也能顺着每一步无障碍读完。

---

## First of all：实验三维结构、符号总表与“到底在比谁”

正式看公式之前，先把所有字母和术语钉死，避免后面把“地图（`map`）”“事件种子（`seed`）”和“策略（`strategy`）”混为一谈。

### 0.1 实验数据的三维结构：`150 map × 20 seed × 5 strategy = 15,000 局`

你可以把正式仿真数据 `sim_v2_one_layer/results.csv` 想象成一个三维魔方：
1. **第一维：150 张完全独立的 `map`（地图）**
   - 对应随机变量 **$M$**，下标用 **$m = 1, 2, \dots, N$**（本文 $N=150$，对应 `map_seed = 1000..1149`）。
   - **独立性**：每张 `map` 都是独立生成的（不同的节点布局、商店/战斗位置、战斗难度），**不同 `map` 之间完全独立**。
2. **第二维：每张 `map` 下的 20 个 `seed`（局内事件种子）**
   - 对应随机变量 **$U$**，下标用 **$t = 1, 2, \dots, T$**（本文 $T=20$，对应 `event_seed = 0..19`）。
   - **物理含义**：决定这一局里**不期而遇事件的结果、伏击难度、商店货架刷新**。可以理解成“同一张图打 20 次不同的发牌员抽签”。
3. **第三维：待比较的 $K$ 个 `strategy`（策略）**
   - 对应随机变量 **$S$**（**特别提醒：$S$ 是 Strategy 策略，不是 Seed 种子！**），下标用 **$j, \ell, a, b \in \{1, \dots, K\}$**。
   - **本文的两套策略池**：
     - **全 5 策略池（$K=5$）**：`CE-稳健`、`CE-均衡`、`CE-激进`、`固定`（`fixed`）、`贪心`（`greedy`）；
     - **4 自适应策略池（$K=4$）**：剔除 `fixed` 后剩下的 4 个会看图重规划的策略。

### 0.2 全篇符号速查表

| 符号 | 英文/中文含义 | 本文取值 | 一句话记住它 |
|---|---|---|---|
| $M,\ m$ | `map`（地图） | $m=1,\dots,N$（$N=150$） | 独立生成的 150 张地图，**全篇唯一的独立抽样单位** |
| $U,\ t$ | `seed`（局内事件种子） | $t=1,\dots,T$（$T=20$） | 每张 `map` 抽 20 次不期而遇/伏击/商店事件（`event_seed`） |
| $S,\ j,\ \ell$ | `strategy`（策略） | $j=1,\dots,K$（$K=5$ 或 $4$） | **注意 $S$ 指策略，不是 seed！** |
| $R_{m,j,t}$ | 单局终局战力得分 | 共 $150\times 20\times 5 = 15,000$ 局 | 在第 $m$ 张 `map` 上，用第 $j$ 个 `strategy`，打第 $t$ 个 `seed` 的得分 |
| $\bar{R}_{m,j\cdot}$ | 某个 `(map, strategy)` 的均分 | 对 $t=1,\dots,20$ 求平均 | 同一张 `map` $m$ 上，`strategy` $j$ 打完 20 个 `seed` 的平均分 |
| $\bar{R}_{m\cdot\cdot}$ | 某张 `map` 的总均分 | 对所有 $j, t$ 求平均 | **注意下标里的点 `·`**：哪一维变成 `·`，就代表把那一维全部平均掉 |
| $\bar{R}_{\cdot j\cdot}$ | 某个 `strategy` 的总均分 | 对所有 $m, t$ 求平均 | `strategy` $j$ 在全部 150 张 `map` × 20 个 `seed` 上的总平均分 |
| $\bar{R}_{\cdot\cdot\cdot}$ | 全局总均分 | 对 $m, j, t$ 全平均 | 全部 15,000 局的总平均分 |
| $\mu,\ A,\ B,\ C,\ \varepsilon$ | 五项分解分量 | — | 全局基准 + `map` 主效应 + `strategy` 主效应 + 交互 + 局内随机 |
| $\sigma_M^2,\ \sigma_S^2,\ \sigma_{MS}^2,\ \sigma_\varepsilon^2$ | 四项总体方差 | — | 四项波动成分各自占有的真实方差 |
| $\Sigma_m,\ \bar{\Sigma}$ | 同图内 `strategy` 协方差矩阵 | $K\times K$ 矩阵 | 描述同一张 `map` 同一个 `seed` 下，不同 `strategy` 之间手气同步的程度 |
| $\operatorname{tr}(\bar{\Sigma})$ | 矩阵 $\bar{\Sigma}$ 的**迹** | $5$ 个数相加 $= 14.7485$ | 就是矩阵**主对角线上 $K$ 个数字之和**（$\sum_{j=1}^K \bar{\Sigma}_{jj}$） |
| $\mathbf{1}^\top \bar{\Sigma} \mathbf{1}$ | 矩阵 $\bar{\Sigma}$ 的**全元素总和** | $25$ 个格子全加 $= 37.3300$ | 不用管转置符号，它就是把矩阵里**全部 $K\times K$ 个格子直接加起来**（$\sum_{j=1}^K\sum_{\ell=1}^K \bar{\Sigma}_{j\ell}$） |

### 0.3 一张表分清：不同章节到底在比较 `seed`、`strategy` 还是独立 `map`？

很多同学读晕，是因为没有看清**此刻比较的是哪一维**。先看下面这张“导航地图”：

| 章节 | 固定住谁？ | 真正拿来对比/算相关的是谁？ | 物理含义 |
|---|---|---|---|
| **§3.2（CRN 协方差 $\Sigma_m$）** | 固定同一张 `map` $m$、同一个 `seed` $t$ | **比较不同 `strategy` 之间**（$j$ vs $\ell$） | 同一局事件抽签下，5 个 `strategy` 的局内运气是不是同涨同跌？（结论：是，正相关 $+0.392$） |
| **§5.1（聚类相关性 $\rho$）** | 固定某一个 `strategy` $j$、同一张 `map` $m$ | **比较同一张 `map` 上不同 `seed` 之间**（$t$ vs $t'$） | 同一个 `strategy` 在同一张 `map` 上打 20 个 `seed`，是不是“图好大家一起高”？（结论：是，$\hat{\rho}=0.52\text{–}0.65$，所以 20 个 `seed` **不能**当独立样本） |
| **§5.2（CRN 配对 $t$ 检验）** | 先把每张 `map` 的 20 个 `seed` 平均掉 | **先同 `map` 同 `seed` 配对作差，再跨 150 张独立 `map` 比较两个 `strategy`**（$a$ vs $b$） | `strategy` $a$ 和 $b$ 的平均战力到底谁高谁低？（共 $\binom{5}{2}=10$ 对） |
| **§5.3（整图聚类 Bootstrap）** | 每张 `map` 内部 `20 seed × 5 strategy` 捆绑不动 | **在 150 张完全独立的 `map` 之间有放回重抽** | 给任意复杂指标（方差占比、$\eta_S$、$CVaR_{10}$）算 95% 置信区间 |
| **§5.4（Holm 校正）** | — | **同时比较 10 对 `strategy` 检验的 $p$ 值** | 防止一次做 10 次检验导致“假阳性”概率膨胀到 $40.1\%$ |

---

## 一、先用“2×2 手算小例子”看懂五个符号在干嘛

在看抽象字母之前，我们先看一个极简的游戏数据。假设只有 **2 张 `map`**（$M_1$ 普通图、$M_2$ 天胡图），**2 个 `strategy`**（$S_1$ 保守、$S_2$ 激进），每张 `map` 每个 `strategy` 各打 **2 个 `seed`**（$U_1, U_2$），终局战力 $R$ 如下：

| `map` \ `strategy` | $S_1$（保守）两局得分 | $S_1$ 均分 | $S_2$（激进）两局得分 | $S_2$ 均分 | **该 `map` 总均分** |
|---|---|---:|---|---:|---:|
| **$M_1$（普通图）** | $6,\ 8$ | **7** | $4,\ 6$ | **5** | **$(7+5)/2 = 6$** |
| **$M_2$（天胡图）** | $9,\ 11$ | **10** | $13,\ 15$ | **14** | **$(10+14)/2 = 12$** |
| **该 `strategy` 总均分** | — | **$(7+10)/2 = 8.5$** | — | **$(5+14)/2 = 9.5$** | **全局总均分 $\mu = 9$** |

现在，我们把每一局的得分 $R$ 拆成 **5 个加数**，看看每一项分别代表什么意思：

1. **全局总基准 $\mu = 9$**：所有地图、所有策略的平均水平。
2. **地图主效应 $A(M)$ = “该地图均分” $-$ “全局总均分”**：
   - $A(M_1) = 6 - 9 = -3$（说明 $M_1$ 先天比平均图差 3 分）；
   - $A(M_2) = 12 - 9 = +3$（说明 $M_2$ 先天比平均图好 3 分）。
3. **策略主效应 $B(S)$ = “该策略均分” $-$ “全局总均分”**：
   - $B(S_1) = 8.5 - 9 = -0.5$（保守策略平均比总体低 0.5 分）；
   - $B(S_2) = 9.5 - 9 = +0.5$（激进策略平均比总体高 0.5 分）。
4. **地图×策略交互效应 $C(M, S)$ = “该组合均分” $-$ $\mu$ $-$ $A(M)$ $-$ $B(S)$**：
   这一项最关键，它问的是：**“把地图本身的好坏和策略本身的强弱都扣掉之后，这个策略配这张图还有没有额外的化学反应？”**
   - 在 $M_1$ 配 $S_1$ 上：如果光靠“基准 + 地图 + 策略”，预测均分是 $9 + (-3) + (-0.5) = 5.5$，但实际均分是 $7$，多出来的 $+1.5$ 就是交互项 $C(M_1, S_1) = +1.5$（保守策略在普通/偏弱图上更稳，吃到了额外红利）；
   - 同理算另外三个格子：$C(M_1, S_2) = 5 - (9 - 3 + 0.5) = -1.5$；$C(M_2, S_1) = 10 - (9 + 3 - 0.5) = -1.5$；$C(M_2, S_2) = 14 - (9 + 3 + 0.5) = +1.5$。
   - 注意看：**每一行加起来都是 $0$**（$+1.5 - 1.5 = 0$），**每一列加起来也都是 $0$**！这不是巧合，后面证明就靠它。
5. **局内随机项 $\varepsilon$ = “单局得分” $-$ “该(地图, 策略)组合均分”**：
   - 比如 $M_1$ 上 $S_1$ 打出 $6$ 和 $8$（组合均分是 $7$），那么这两局的 $\varepsilon$ 分别是 $-1$ 和 $+1$，代表同一张图同一种策略下纯粹的“发牌员抽签手气”。

最后验证一下 $M_1$ 上 $S_1$ 第一局（得分 $6$）：
$$
\mu + A(M_1) + B(S_1) + C(M_1, S_1) + \varepsilon = 9 + (-3) + (-0.5) + (+1.5) + (-1) = 6.
$$
**一分不差！** 这就是公式
$$
R = \mu + A(M) + B(S) + C(M, S) + \varepsilon
$$
的物理含义：把每一局战力拆成“**全局底分 + 地图先天加成 + 策略平均加成 + 地图策略适配化学反应 + 局内抽签手气**”。

---

## 二、什么叫“垂直 / 正交 / $\mathrm{Cov}=0$”？为什么有了它总方差就能直接相加？

### 2.1 先想清楚：为什么我们那么执着于证明 $\mathrm{Cov}=0$？

回忆课本上两个随机变量相加的方差公式：
$$
\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\mathrm{Cov}(X, Y).
$$
如果 $\mathrm{Cov}(X, Y) \neq 0$，总方差就不能写成“$X$ 的方差 + $Y$ 的方差”，因为多出来的 $2\mathrm{Cov}(X,Y)$ 没法切干净到底算谁的（会有重复记账或互相抵消）。

现在我们有 4 个随机分量相加（常数 $\mu$ 方差为 0，不影响波动）：
$$
R - \mu = A + B + C + \varepsilon.
$$
把它平方再求期望（也就是求 $\operatorname{Var}(R)$），会展开成 **4 个平方项 + 6 个交叉项**：
$$
\begin{aligned}
\operatorname{Var}(R) &= \operatorname{Var}(A + B + C + \varepsilon) \\
&= \operatorname{Var}(A) + \operatorname{Var}(B) + \operatorname{Var}(C) + \operatorname{Var}(\varepsilon) \\
&\quad + 2\mathrm{Cov}(A, B) + 2\mathrm{Cov}(A, C) + 2\mathrm{Cov}(B, C) \\
&\quad + 2\mathrm{Cov}(A, \varepsilon) + 2\mathrm{Cov}(B, \varepsilon) + 2\mathrm{Cov}(C, \varepsilon).
\end{aligned}
$$
**几何直觉（为什么说“垂直 / 正交”）**：
在几何里，两个向量 $\vec{u}, \vec{v}$ 互相垂直（也叫**正交**），意思是它们的内积 $\vec{u}\cdot\vec{v}=0$；一旦垂直，就满足勾股定理 $\|\vec{u}+\vec{v}\|^2 = \|\vec{u}\|^2 + \|\vec{v}\|^2$。
在概率论里，对于两个均值为 $0$ 的随机变量 $X, Y$，协方差 $\mathrm{Cov}(X,Y)=\mathbb{E}[XY]$ 就是它们在随机变量空间里的“内积”！
- 说“几个分量互相**垂直 / 正交**”，意思就是**它们两两之间的协方差 $\mathrm{Cov}=0$**；
- 一旦这 6 个 $\mathrm{Cov}$ 全等于 $0$，上面那 6 个交叉项全部消失，总方差就变成了干干净净的“概率论勾股定理”：
$$
\operatorname{Var}(R) = \sigma_M^2 + \sigma_S^2 + \sigma_{MS}^2 + \sigma_\varepsilon^2.
$$
只有在这个等式成立时，我们才能理直气壮地说“地图占 $28.6\%$、策略占 $17.6\%$、交互占 $19.6\%$、局内随机占 $34.2\%$”，四块加起来严丝合缝等于 $100\%$。

---

### 2.2 证明前先备好两个小工具（一看就懂）

后面的证明只反复用到概率论里的两个基础性质，先用生活例子讲透：

1. **工具一：全期望公式（也叫重期望公式）**
   $$
   \mathbb{E}[X] = \mathbb{E}\big[\mathbb{E}[X \mid Y]\big].
   $$
   **直觉**：想知道全校学生的平均身高 $\mathbb{E}[X]$，可以先算出每个班的平均身高 $\mathbb{E}[X \mid Y=\text{班级}]$，再把所有班的平均身高取个平均（按人数加权）。算出来的数字一定和全校直接平均一模一样。

2. **工具二：条件期望里，“已经知道的量”可以当常数提出来**
   如果已经给定了 $Y$ 的取值，那么任何只和 $Y$ 有关的量 $g(Y)$ 在条件期望里就不再是随机的了，可以直接提到期望外面：
   $$
   \mathbb{E}\big[g(Y)\cdot X \;\big|\; Y\big] = g(Y)\cdot \mathbb{E}[X \mid Y].
   $$
   **直觉**：如果已知“当前就是 3 班”（$Y=3$），你想算“3 班每个人的身高 $X$ 乘以 3 班的班号 $g(Y)=3$”的平均值，当然等于“3 乘以 3 班的平均身高”。

---

### 2.3 一步不跳，完整证明 6 个 $\mathrm{Cov}=0$

先写出总体上四个分量的严格定义（$M$ 代表随机抽出的地图，$S$ 代表均匀随机选出的策略，$U$ 代表局内事件，$R=R(M,S,U)$）：
$$
\begin{aligned}
\mu &= \mathbb{E}[R], \\
A(M) &= \mathbb{E}[R \mid M] - \mu, \\
B(S) &= \mathbb{E}[R \mid S] - \mu, \\
C(M, S) &= \mathbb{E}[R \mid M, S] - \mu - A(M) - B(S), \\
\varepsilon &= R - \mathbb{E}[R \mid M, S].
\end{aligned}
$$
**前提条件**：在实验设计中，选哪个策略 $S$ 和随机抽到哪张图 $M$ 是完全独立的（$M \perp S$）。

#### 第一步：证明 4 个分量的期望都为 $0$，以及 3 个“条件期望归零”性质

1. **$\mathbb{E}[A(M)] = 0$**：利用工具一，
   $$
   \mathbb{E}[A(M)] = \mathbb{E}\big[\mathbb{E}[R \mid M] - \mu\big] = \mathbb{E}\big[\mathbb{E}[R \mid M]\big] - \mu = \mathbb{E}[R] - \mu = 0.
   $$
2. **$\mathbb{E}[B(S)] = 0$**：同理，
   $$
   \mathbb{E}[B(S)] = \mathbb{E}\big[\mathbb{E}[R \mid S]\big] - \mu = \mathbb{E}[R] - \mu = 0.
   $$
3. **$\mathbb{E}[C(M, S) \mid M] = 0$**（对应上面小例子里“每一行的 $C$ 加起来为 0”）：
   给定 $M$ 时，把 $C(M, S)$ 展开对 $S$ 求条件期望：
   $$
   \mathbb{E}[C(M, S) \mid M] = \mathbb{E}\big[\mathbb{E}[R \mid M, S] \;\big|\; M\big] - \mu - \mathbb{E}[A(M) \mid M] - \mathbb{E}[B(S) \mid M].
   $$
   - 第一项由重期望公式就是 $\mathbb{E}[R \mid M]$；
   - 第三项里 $A(M)$ 只依赖于已知的 $M$，所以 $\mathbb{E}[A(M) \mid M] = A(M) = \mathbb{E}[R \mid M] - \mu$；
   - 第四项因为 $S$ 与 $M$ 独立，给定 $M$ 不影响 $S$ 的分布，所以 $\mathbb{E}[B(S) \mid M] = \mathbb{E}[B(S)] = 0$。
   代入后全部抵消：
   $$
   \mathbb{E}[C(M, S) \mid M] = \mathbb{E}[R \mid M] - \mu - (\mathbb{E}[R \mid M] - \mu) - 0 = 0.
   $$
   再两边取期望，顺便得到 $\mathbb{E}[C(M,S)] = \mathbb{E}[\mathbb{E}[C(M,S)\mid M]] = 0$。
4. **$\mathbb{E}[C(M, S) \mid S] = 0$**（对应小例子里“每一列的 $C$ 加起来为 0”）：
   把上面第 3 条中的 $M$ 和 $S$ 角色对调，用完全一样的推导即得 $\mathbb{E}[C(M, S) \mid S] = 0$。
5. **$\mathbb{E}[\varepsilon \mid M, S] = 0$**：
   给定 $(M, S)$ 时，$\mathbb{E}[R \mid M, S]$ 已经是一个确定值，因此
   $$
   \mathbb{E}[\varepsilon \mid M, S] = \mathbb{E}\big[R - \mathbb{E}[R \mid M, S] \;\big|\; M, S\big] = \mathbb{E}[R \mid M, S] - \mathbb{E}[R \mid M, S] = 0.
   $$
   两边取期望即得 $\mathbb{E}[\varepsilon] = 0$。

#### 第二步：逐一证明全部 6 对协方差等于 $0$

因为 4 个分量的期望全是 $0$，所以任意两项的协方差就等于它们乘积的期望：$\mathrm{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y] = \mathbb{E}[XY]$。

1. **第 1 对：$\mathrm{Cov}(A, B) = 0$**
   因为地图 $M$ 与策略 $S$ 相互独立，所以 $A(M)$ 与 $B(S)$ 也相互独立：
   $$
   \mathrm{Cov}(A, B) = \mathbb{E}[A(M)B(S)] = \mathbb{E}[A(M)]\cdot\mathbb{E}[B(S)] = 0 \times 0 = 0.
   $$

2. **第 2 对：$\mathrm{Cov}(A, C) = 0$**
   先用工具一（按 $M$ 取条件期望），再用工具二（把只依赖 $M$ 的 $A(M)$ 提出来）：
   $$
   \mathrm{Cov}(A, C) = \mathbb{E}[A(M)C(M,S)] = \mathbb{E}\Big[\mathbb{E}\big[A(M)C(M,S) \;\big|\; M\big]\Big] = \mathbb{E}\Big[A(M)\cdot\underbrace{\mathbb{E}[C(M,S) \mid M]}_{=\,0}\Big] = 0.
   $$

3. **第 3 对：$\mathrm{Cov}(B, C) = 0$**
   同理，按 $S$ 取条件期望，把只依赖 $S$ 的 $B(S)$ 提出来：
   $$
   \mathrm{Cov}(B, C) = \mathbb{E}[B(S)C(M,S)] = \mathbb{E}\Big[\mathbb{E}\big[B(S)C(M,S) \;\big|\; S\big]\Big] = \mathbb{E}\Big[B(S)\cdot\underbrace{\mathbb{E}[C(M,S) \mid S]}_{=\,0}\Big] = 0.
   $$

4. **第 4 对：$\mathrm{Cov}(A, \varepsilon) = 0$**
   按 $(M, S)$ 取条件期望，给定 $(M,S)$ 时 $A(M)$ 是已知常数可以提出来：
   $$
   \mathrm{Cov}(A, \varepsilon) = \mathbb{E}[A(M)\varepsilon] = \mathbb{E}\Big[\mathbb{E}\big[A(M)\varepsilon \;\big|\; M, S\big]\Big] = \mathbb{E}\Big[A(M)\cdot\underbrace{\mathbb{E}[\varepsilon \mid M, S]}_{=\,0}\Big] = 0.
   $$

5. **第 5 对：$\mathrm{Cov}(B, \varepsilon) = 0$**
   完全同理，给定 $(M, S)$ 时 $B(S)$ 是已知常数：
   $$
   \mathrm{Cov}(B, \varepsilon) = \mathbb{E}[B(S)\varepsilon] = \mathbb{E}\Big[\mathbb{E}\big[B(S)\varepsilon \;\big|\; M, S\big]\Big] = \mathbb{E}\Big[B(S)\cdot\underbrace{\mathbb{E}[\varepsilon \mid M, S]}_{=\,0}\Big] = 0.
   $$

6. **第 6 对：$\mathrm{Cov}(C, \varepsilon) = 0$**
   完全同理，给定 $(M, S)$ 时 $C(M, S)$ 是已知常数：
   $$
   \mathrm{Cov}(C, \varepsilon) = \mathbb{E}[C(M,S)\varepsilon] = \mathbb{E}\Big[\mathbb{E}\big[C(M,S)\varepsilon \;\big|\; M, S\big]\Big] = \mathbb{E}\Big[C(M,S)\cdot\underbrace{\mathbb{E}[\varepsilon \mid M, S]}_{=\,0}\Big] = 0.
   $$

**大功告成！** 6 对协方差全为 $0$，因此四个分量在随机空间里两两正交，总方差严格等于四项方差之和：
$$
\operatorname{Var}(R) = \underbrace{\operatorname{Var}(A(M))}_{\sigma_M^2} + \underbrace{\operatorname{Var}(B(S))}_{\sigma_S^2} + \underbrace{\operatorname{Var}(C(M,S))}_{\sigma_{MS}^2} + \underbrace{\operatorname{Var}(\varepsilon)}_{\sigma_\varepsilon^2}.
$$

---

## 三、为什么不能直接用样本均分算方差？`CRN-Orth` 四条无偏公式推导

理论上分得一清二楚，但真拿 $N=150$ 张图、每图 $T=20$ 次事件的**有限样本**去估计 $\sigma_M^2, \sigma_S^2, \sigma_{MS}^2, \sigma_\varepsilon^2$ 时，有两个坑必须绕开。

### 3.1 第一个坑：有限样本均值里还混着“抽签噪音的尾巴”

以地图均分 $\bar{R}_{m\cdot\cdot}$ 为例。我们算的是这张图在 $T=20$ 次事件上的平均分，而不是无穷次事件上的真实期望 $\mathbb{E}[R\mid M=m]$：
$$
\bar{R}_{m\cdot\cdot} = \mu + A(m) + \underbrace{\bar{\varepsilon}_{m\cdot\cdot}}_{\text{20 次抽签的平均误差}}.
$$
如果你直接拿 150 个 $\bar{R}_{m\cdot\cdot}$ 去算样本方差，算出来的其实是：
$$
\mathbb{E}\big[\text{样本方差}(\bar{R}_{m\cdot\cdot})\big] = \sigma_M^2 + \operatorname{Var}(\bar{\varepsilon}_{m\cdot\cdot}).
$$
也就是说，**直接算一定会把一部分“局内随机噪音”误算成“地图差距”**，导致偏大！必须把后面那项噪音方差精准扣掉，才叫**无偏估计**。

### 3.2 第二个坑：CRN（同 `map` 同 `seed`）带来的不同 `strategy` 间正协方差

> **这一小节到底在比谁？** 固定同一张 `map` $m$ 和同一个 `seed` $t$，比较**不同 `strategy`（$j$ vs $\ell$）之间的局内手气误差 $\varepsilon$**。

在我们的实验里，同一张 `map` $m$ 的第 $t$ 个 `seed`，所有 $K=5$ 个 `strategy` 打的是**完全相同的事件序列**（`event_seed` 相同）。这意味着：
- 假如在 `map` #12 上，抽到 `seed` $t=0$ 时一连遇到两个好事件，5 个 `strategy` 往往**同时**比各自在该图上的平均分多拿 $+2$ 分；
- 抽到 `seed` $t=1$ 时刚好踩中伏击，5 个 `strategy` 往往**同时**少拿 $-3$ 分。

换句话说，**在固定同一张 `map` $m$ 时，不同 `strategy` 的局内随机误差 $\varepsilon_{m,1,t}, \dots, \varepsilon_{m,K,t}$ 并不是互相独立的**。我们把它们之间的波动与联动程度写成一张 $K\times K$ 的表格，叫做**单图组内协方差矩阵 $\Sigma_m$**：

| $\Sigma_m$（`map` $m$ 内部） | `strategy` 1（如 `CE-稳健`） | `strategy` 2（如 `CE-均衡`） | $\cdots$ | `strategy` $K$ |
|---|---|---|---|---|
| **`strategy` 1** | **$\Sigma_{m,11}$**：`strategy` 1 自己在 20 个 `seed` 上的方差 | **$\Sigma_{m,12}$**：`strategy` 1 与 2 共享同 `seed` 时的协方差 | $\cdots$ | $\Sigma_{m,1K}$ |
| **`strategy` 2** | $\Sigma_{m,21} = \Sigma_{m,12}$ | **$\Sigma_{m,22}$**：`strategy` 2 自己在 20 个 `seed` 上的方差 | $\cdots$ | $\Sigma_{m,2K}$ |
| $\vdots$ | $\vdots$ | $\vdots$ | $\ddots$ | $\vdots$ |
| **`strategy` $K$** | $\Sigma_{m,K1}$ | $\Sigma_{m,K2}$ | $\cdots$ | **$\Sigma_{m,KK}$** |

把这张表里的格子分成两类，就全懂了：
1. **主对角线上的 $K$ 个格子（$\Sigma_{m,jj}$）**：表示 `strategy` $j$ 自己在这张 `map` 上 20 个 `seed` 的局内波动方差；
2. **非对角线上的 $K(K-1)$ 个格子（$\Sigma_{m,j\ell}$，$j\neq \ell$）**：表示两个不同 `strategy` $j$ 和 $\ell$ 在同 `map` 同 `seed` 下局内手气的协方差。如果大家各抽各的 `seed`，这些格子全为 $0$；但在 CRN 下它们明显大于 $0$！

把 150 张独立 `map` 的协方差矩阵取平均，记作 $\bar{\Sigma} = \frac{1}{N}\sum_{m=1}^N \hat{\Sigma}_m$。在全 5 策略池实测数据里，这 25 个格子的真实数字汇总如下：
- **5 个对角线格子之和**（即 $\operatorname{tr}(\bar{\Sigma})$）$= \mathbf{14.7485}$，平均每个对角线格子 $= 14.7485 / 5 = \mathbf{2.9497}$；
- **20 个非对角线格子之和** $= \mathbf{22.5816}$，平均每个非对角线格子 $= 22.5816 / 20 = \mathbf{+1.1291}$（平均组内相关系数高达 **$0.392$**）；
- **全部 25 个格子总和**（即 $\mathbf{1}^\top \bar{\Sigma} \mathbf{1}$）$= 14.7485 + 22.5816 = \mathbf{37.3300}$。

记住这三个数：**`14.7485`（对角线和）**、**`22.5816`（非对角线和）**、**`37.3300`（全部格子总和）**，下一节推导每一步都会直接把它们代进去验证！

---

### 3.3 逐条推导 `CRN-Orth` 的 4 个无偏估计量（纯标量展开，不用矩阵黑话）

#### 第 0 步：先从数据里算出样本协方差矩阵 $\hat{\Sigma}_m$ 和 $\bar{\Sigma}$
在每张 `map` $m$ 上，我们有 $T=20$ 个 `seed`。对任意两个 `strategy` $j$ 和 $\ell$：
- 先算 `strategy` $j$ 在 `map` $m$ 上的 20 局均分 $\bar{R}_{m,j\cdot} = \frac{1}{T}\sum_{t=1}^T R_{m,j,t}$；
- 单局相对于该组合均分的偏差就是样本局内误差 $\hat{\varepsilon}_{m,j,t} = R_{m,j,t} - \bar{R}_{m,j\cdot}$；
- 把 $T=20$ 个 `seed` 乘起来除以 $T-1=19$，就得到 `map` $m$ 上 `strategy` $j$ 与 $\ell$ 的样本协方差：
  $$
  \hat{\Sigma}_{m,j\ell} = \frac{1}{T-1}\sum_{t=1}^T (R_{m,j,t} - \bar{R}_{m,j\cdot})(R_{m,\ell,t} - \bar{R}_{m,\ell\cdot}).
  $$
- 再把 150 张独立 `map` 平均：$\bar{\Sigma}_{j\ell} = \frac{1}{N}\sum_{m=1}^N \hat{\Sigma}_{m,j\ell}$。因为对每张 `map` 都有 $\mathbb{E}[\hat{\Sigma}_m] = \Sigma_m$，所以 $\mathbb{E}[\bar{\Sigma}] = \Sigma$（全地图平均组内协方差矩阵）。

下面用大一学过的“**和的方差 = 各项方差之和 + 两两协方差之和**”，逐条推导出 4 个估计量：

---

#### 1. 局内随机方差 $\hat{\sigma}_\varepsilon^2$
由于 $K$ 个 `strategy` 等概率各占 $1/K$，总体上“把地图和策略固定后，局内抽签还剩多少方差”就是 $K$ 个策略各自局内方差的平均（即 $\bar{\Sigma}$ 主对角线 $K$ 个格子的均值）：
$$
\hat{\sigma}_\varepsilon^2 = \frac{1}{K}\sum_{j=1}^K \bar{\Sigma}_{jj} = \frac{1}{K}\operatorname{tr}(\bar{\Sigma}).
$$
- **代入实测数字**：$\hat{\sigma}_\varepsilon^2 = 14.7485 / 5 = \mathbf{2.9497}$。

---

#### 2. 地图主效应方差 $\hat{\sigma}_M^2$
先看第 $m$ 张 `map` 的总均分 $\bar{R}_{m\cdot\cdot} = \frac{1}{K}\sum_{j=1}^K \bar{R}_{m,j\cdot}$。把分解式 $R = \mu + A + B + C + \varepsilon$ 代进去：
- 因为 $\sum_{j=1}^K B(j) = 0$ 且 $\sum_{j=1}^K C(m,j) = 0$，**策略主效应 $B$ 和交互项 $C$ 在对所有策略求平均后自动全部消掉**！
- 剩下的只有：
  $$
  \bar{R}_{m\cdot\cdot} = \mu + A(m) + \bar{\varepsilon}_{m\cdot\cdot}, \qquad \text{其中 } \bar{\varepsilon}_{m\cdot\cdot} = \frac{1}{K}\sum_{j=1}^K \bar{\varepsilon}_{m,j\cdot}.
  $$

现在算“20 个 `seed` 带来的平均噪音” $\bar{\varepsilon}_{m\cdot\cdot}$ 自身有多大方差。注意它是 $K$ 个策略平均误差之和再除以 $K$：
- 固定某一个 `seed` $t$ 时，5 个策略误差之和 $\sum_{j=1}^K \varepsilon_{m,j,t}$ 的方差等于**协方差矩阵 $\Sigma_m$ 的全部 $K\times K$ 个格子相加**（包含 $K$ 个方差对角线 + $K(K-1)$ 个协方差非对角线）：
  $$
  \operatorname{Var}\!\left(\sum_{j=1}^K \varepsilon_{m,j,t}\right) = \sum_{j=1}^K \Sigma_{m,jj} + \sum_{j\neq \ell} \Sigma_{m,j\ell} = \sum_{j=1}^K\sum_{\ell=1}^K \Sigma_{m,j\ell} = \mathbf{1}^\top \Sigma_m \mathbf{1}.
  $$
- 因为同图内 $T=20$ 个 `seed` 相互独立，先对 $T$ 个 `seed` 取平均会把方差除以 $T$，再对 $K$ 个策略取平均会把方差除以 $K^2$，所以：
  $$
  \operatorname{Var}(\bar{\varepsilon}_{m\cdot\cdot}) = \frac{1}{K^2 T}\sum_{j=1}^K\sum_{\ell=1}^K \Sigma_{m,j\ell} = \frac{\mathbf{1}^\top \Sigma_m \mathbf{1}}{K^2 T}.
  $$
- 对 $N=150$ 张独立 `map` 的均分 $\bar{R}_{m\cdot\cdot}$ 算样本方差（除以 $N-1$），其期望正好等于 $\sigma_M^2 + \frac{\mathbf{1}^\top \Sigma \mathbf{1}}{K^2 T}$。把噪音尾巴扣掉，就得到严格无偏估计：
  $$
  \hat{\sigma}_M^2 = \frac{1}{N-1}\sum_{m=1}^N (\bar{R}_{m\cdot\cdot} - \bar{R}_{\cdot\cdot\cdot})^2 - \frac{\mathbf{1}^\top \bar{\Sigma}\mathbf{1}}{K^2 T}.
  $$
- **代入实测数字**：150 张图均分的原始样本方差是 `2.5425`，噪音修正项是 $\frac{37.3300}{25\times 20} = 0.0747$，所以 $\hat{\sigma}_M^2 = 2.5425 - 0.0747 = \mathbf{2.4678}$。
- *(如果错把非对角格子 `22.5816` 当成 0，只会扣掉 `14.7485 / 500 = 0.0295`，少扣了 `0.0452`！)*

---

#### 3. 交互效应方差 $\hat{\sigma}_{MS}^2$
怎么把地图主效应 $A(m)$ 和策略主效应 $B(j)$ 都剔除干净，只留下交互项？分三小步走：

- **第一步（按行扣掉 `map` 均值 $\bar{R}_{m\cdot\cdot}$）**：
  $$
  \bar{R}_{m,j\cdot} - \bar{R}_{m\cdot\cdot} = B(j) + \underbrace{C(m,j) + (\bar{\varepsilon}_{m,j\cdot} - \bar{\varepsilon}_{m\cdot\cdot})}_{\text{记作 } Z_{m,j}}.
  $$
  这里 $Z_{m,j}$ 是第 $m$ 张 `map` 上“真实交互 $C(m,j)$ + 相对局内噪音 $(\bar{\varepsilon}_{m,j\cdot} - \bar{\varepsilon}_{m\cdot\cdot})$”。因为 $N=150$ 张 `map` 彼此独立同分布，所以向量 $Z_1, Z_2, \dots, Z_N$ **严格独立同分布且均值为 $0$**。
- **第二步（按列扣掉 `strategy` 均值，得到交互残差 $e_{m,j}$）**：
  对上式跨 $N$ 张 `map` 求平均，得 $\bar{R}_{\cdot j\cdot} - \bar{R}_{\cdot\cdot\cdot} = B(j) + \bar{Z}_{\cdot j}$。两式相减，策略主效应 $B(j)$ 也消掉了：
  $$
  e_{m,j} = (\bar{R}_{m,j\cdot} - \bar{R}_{m\cdot\cdot}) - (\bar{R}_{\cdot j\cdot} - \bar{R}_{\cdot\cdot\cdot}) = Z_{m,j} - \bar{Z}_{\cdot j}.
  $$
  由大一统计课的经典结论（$N$ 个 i.i.d. 样本减去自身均值再平方，期望会缩小 $\frac{N-1}{N}$ 倍，除以 $N-1$ 刚好把 $\frac{N-1}{N}$ 精确抵消，**不存在 $1/N$ 量级的中心化偏差**），记 $\mathrm{SS}_{MS} = T\sum_{m=1}^N\sum_{j=1}^K e_{m,j}^2$，就有严格等式：
  $$
  \mathbb{E}\!\left[\frac{\mathrm{SS}_{MS}}{T(N-1)K}\right] = \frac{1}{K}\sum_{j=1}^K \mathbb{E}[Z_{1,j}^2] = \underbrace{\frac{1}{K}\sum_{j=1}^K \mathbb{E}[C(M,j)^2]}_{\sigma_{MS}^2} + \frac{1}{K}\sum_{j=1}^K \mathbb{E}\!\left[(\bar{\varepsilon}_{m,j\cdot} - \bar{\varepsilon}_{m\cdot\cdot})^2\right].
  $$
- **第三步（用中学恒等式算出噪音项）**：
  利用“离差平方平均 = 平方的平均 $-$ 平均的平方”，即 $\frac{1}{K}\sum_{j=1}^K (x_j - \bar{x})^2 = \frac{1}{K}\sum_{j=1}^K x_j^2 - \bar{x}^2$：
  $$
  \frac{1}{K}\sum_{j=1}^K \mathbb{E}\!\left[(\bar{\varepsilon}_{m,j\cdot} - \bar{\varepsilon}_{m\cdot\cdot})^2\right]
  = \frac{1}{K}\sum_{j=1}^K \operatorname{Var}(\bar{\varepsilon}_{m,j\cdot}) - \operatorname{Var}(\bar{\varepsilon}_{m\cdot\cdot})
  = \frac{\operatorname{tr}(\Sigma)}{KT} - \frac{\mathbf{1}^\top\Sigma\mathbf{1}}{K^2 T}.
  $$
  把这团噪音扣掉，即得严格无偏估计：
  $$
  \hat{\sigma}_{MS}^2 = \frac{\mathrm{SS}_{MS}}{T(N-1)K} - \frac{\operatorname{tr}(\bar{\Sigma}) - \frac{1}{K}\mathbf{1}^\top\bar{\Sigma}\mathbf{1}}{KT}.
  $$
- **代入实测数字**：$\frac{\mathrm{SS}_{MS}}{T(N-1)K} = 1.7639$，噪音修正项 $= \frac{14.7485 - 37.3300/5}{5\times 20} = \frac{7.2825}{100} = 0.0728$，所以 $\hat{\sigma}_{MS}^2 = 1.7639 - 0.0728 = \mathbf{1.6911}$。

---

#### 4. 策略主效应方差 $\hat{\sigma}_S^2$
在固定 $K$ 个 `strategy`（不把它当成从无穷大策略库里抽样）的约定下，总体策略方差是 $\sigma_S^2 = \frac{1}{K}\sum_{j=1}^K B(j)^2$。看样本里的策略偏差：
$$
\bar{R}_{\cdot j\cdot} - \bar{R}_{\cdot\cdot\cdot} = B(j) + \bar{Z}_{\cdot j}, \qquad \text{其中 } \bar{Z}_{\cdot j} = \frac{1}{N}\sum_{m=1}^N Z_{m,j}.
$$
因为 $B(j)$ 是固定常数而 $Z_{1,j},\dots,Z_{N,j}$ 是 $N$ 张独立同分布 `map` 的零均值随机误差（同时包含了交互项抽样残差 $\bar{C}_{\cdot j}$ 和局内抽签残差），把 $N$ 个独立随机变量平均后，方差会精确缩小到原来的 $\frac{1}{N}$：
$$
\mathbb{E}\!\left[\frac{1}{K}\sum_{j=1}^K (\bar{R}_{\cdot j\cdot} - \bar{R}_{\cdot\cdot\cdot})^2\right]
= \sigma_S^2 + \frac{1}{N}\cdot\left(\frac{1}{K}\sum_{j=1}^K \mathbb{E}[Z_{1,j}^2]\right)
= \sigma_S^2 + \frac{1}{N}\,\mathbb{E}\!\left[\frac{\mathrm{SS}_{MS}}{T(N-1)K}\right].
$$
直接借用第 3 步算好的 $\frac{\mathrm{SS}_{MS}}{T(N-1)K}$ 除以 $N$ 扣掉，即得严格无偏估计：
$$
\hat{\sigma}_S^2 = \frac{1}{K}\sum_{j=1}^K (\bar{R}_{\cdot j\cdot} - \bar{R}_{\cdot\cdot\cdot})^2 - \frac{\mathrm{SS}_{MS}}{T N (N-1) K}.
$$
- **代入实测数字**：原始策略方差是 `1.5350`，扣掉 $\frac{1.7639}{150} = 0.0118$，得到 $\hat{\sigma}_S^2 = 1.5350 - 0.0118 = \mathbf{1.5232}$。

*(注：上述四个**方差分量**在有限样本下均为严格无偏估计；而由它们相除得到的**方差占比** $\hat{\sigma}_x^2 / \sum \hat{\sigma}^2$ 属于比值统计量，为一致/近似无偏估计。)*

### 3.4 对比主推口径 `CRN-Orth` 与旧版 `RE-ANOVA` 的三大差异

仓库里 `sim_v2_one_layer/summary.json` 原来自带的双因素随机效应方差分析（`RE-ANOVA`）和我们上面的 `CRN-Orth` 有 **3 个数学差异**：

| 对比维度 | `CRN-Orth`（本节主推） | `RE-ANOVA`（仓库原对照值） | 导致的数值差异 |
|---|---|---|---|
| **策略总体假设** | 策略池固定就是这 $K$ 个，权重各 $1/K$，分母用 $K$ | 把策略当成从无穷大策略库里随机抽的 $K$ 个，分母用 $K-1$ | `RE-ANOVA` 把 $\sigma_S^2$ 精确放大 $\frac{K}{K-1}$（5 池精确 **$1.25$ 倍**：`1.5232 → 1.9040`，贡献了总和虚高的全部 `+0.3808`）；在同等 CRN 修正下也会把 $\sigma_{MS}^2$ 放大 `1.25` 倍（`1.6911 → 2.1139`），叠加第 2 行反向偏误后实测为 `1.22` 倍（`2.0574`） |
| **CRN 正协方差** | 显式扣除组内协方差矩阵 $\bar{\Sigma}$ 的非对角项（$+1.129$） | 假定同图不同策略误差完全独立（默认非对角为 $0$） | `RE-ANOVA` 对 $\sigma_M^2$ **少减**噪音（偏高 $+0.0565$）、对 $\sigma_{MS}^2$ **多减**噪音（偏低 $-0.0565$）；两者等量互换，对四项分量总和的净影响严格为 **$0$** |
| **$\hat{\sigma}_M^2$ 减项** | 只扣纯局内随机抽签尾巴，不扣交互项 | 公式 $(\mathrm{MS}_A - \mathrm{MS}_{AB})/(TK)$ 把交互均方也减掉了 | `RE-ANOVA` 把随机策略模型下的 $\sigma_{MS}^2/K$（`-0.4228`）从 $\sigma_M^2$ 转入 $\sigma_{MS}^2$；与第 2 行的 `+0.0565` 叠加后，净效果是 $\sigma_M^2$ 少 `0.3663`（`2.4678 → 2.1015`）、$\sigma_{MS}^2$ 多 `0.3663`（`1.6911 → 2.0574`），两者之和严格不变（`4.1589`） |

**结果验证**：正因为 `CRN-Orth` 把这三点全部修正对了，实测 5 策略池下 4 个分量之和是 **`8.6318`**，和全部 15,000 局数据的直接观测总方差 **`8.6154`** 高度吻合；而 `RE-ANOVA` 的分量之和是 **`9.0126`**，比 `8.6318` 精确高出 **`0.3808`**——这 `+0.3808` **100% 来自策略项 $\sigma_S^2$ 采用随机抽样分母 $K-1$**，而 CRN 修正改变的是地图项 $M$ 与交互项 $M\times S$ 之间的拆分。

> **小贴士：为什么无偏估计有时可能算出负数？能不能截断成 0？**
> 当真实方差很小（比如接近 $0$）时，“原始平方和”减“平均噪音项”在某次有限样本抽签里可能恰好减成微小负数（例如 `sim_v2_one_layer/per_map_metrics.csv` 第 47 行 `map_id=45` 上，C 的逐图策略方差 `V_S` 为 `-0.1347`，约 `-0.135`）。这就像用称重差求净重偶尔会遇到 $-0.1\text{g}$ 的仪表误差。若强行把负数截断为 0，会把总体期望往正方向拉偏，因此**本文与仓库口径统一在报告时保留原值、不做截断**（仅注明其属于有限样本抽样误差）。

---

## 四、读懂“5 策略池 vs 4 自适应策略池”的真实数据结论

用上述 `CRN-Orth` 公式在 150 张图 × 20 次事件正式数据上跑出来的结果如下：

- **全 5 策略池（含“固定路线” `fixed`）**：
  - 地图 $M$：**28.6%** [22.1%, 35.3%]
  - 策略 $S$：**17.6%** [13.8%, 22.2%]
  - 交互 $M\times S$：**19.6%** [15.9%, 23.3%]
  - 局内随机 $\varepsilon$：**34.2%** [28.8%, 40.2%]
  - 总结：**广义运气（$M+\varepsilon$）占 62.8%，广义策略（$S+M\times S$）占 37.2%**——通俗讲就是“六分天注定，四分靠打拼”。

- **剔除 `fixed` 后的 4 自适应策略池（只看 `CE-稳健`、`CE-均衡`、`CE-激进`、`贪心`）**：
  - 地图 $M$：**39.2%** [30.7%, 46.7%]
  - 策略 $S$：**2.9%** [1.6%, 4.7%]（从 17.6% 断崖式暴跌！）
  - 交互 $M\times S$：**16.1%** [11.9%, 20.7%]
  - 局内随机 $\varepsilon$：**41.8%** [35.2%, 49.5%]
  - **最惊艳的结论**：一旦大家都是会看图重规划的正常玩家，纯靠死记硬背“哪套策略固定强”带来的策略主效应只剩 **2.9%**，而**交互项 $M\times S$（16.1%）是策略主效应的 5.65 倍**！这说明高手之间真正的差距在于“**看图下菜碟（因图制宜）**”，直接把接力棒交给了 §3（B 和 C 去研究地图质量 $Q(M)$）。

---

## 五、统计推断三大工具的完整数学推导

### 5.1 为什么不能把 3,000 个 `(map, seed)` 直接拿去做 $t$ 检验？（聚类相关性与有效样本量）

> **这一小节到底在比谁？** 固定某一个 `strategy`（比如只看 `CE-稳健`）和同一张 `map`，比较**这张 `map` 上不同 `seed`（$t$ vs $t'$）之间的相关性**。

很多同学容易犯一个错误：单策略表格里有 $150\ \text{map} \times 20\ \text{seed} = 3,000$ 行，就直接把 $n=3000$ 代进课本公式算标准误 $s/\sqrt{3000}$。**这是错的！**

打个比方：**你想研究全国学生的平均身高，随机抽了 150 个学生，但给每个人连续量了 20 次身高，凑出 3,000 个数字——这能算 3,000 个独立样本吗？** 当然不能！因为同一个人的 20 次测量高度捆绑在一起。

在我们的游戏里也一样：同一张 `map` 上抽 20 个 `seed`，它们共用同一张图的节点布局和战斗难度，所以这 20 个 `seed` 的得分两两之间存在正的**组内相关系数（ICC） $\rho > 0$**。设单局方差为 $\sigma^2$，求一张 `map` 上 $T=20$ 个 `seed` 平均分的真实方差：
$$
\begin{aligned}
\operatorname{Var}\!\left(\frac{1}{T}\sum_{t=1}^T X_t\right) &= \frac{1}{T^2}\left(\sum_{t=1}^T \operatorname{Var}(X_t) + \sum_{t\neq t'}\mathrm{Cov}(X_t, X_{t'})\right) \\
&= \frac{1}{T^2}\big(T\sigma^2 + T(T-1)\rho\sigma^2\big) = \frac{\sigma^2}{T}\underbrace{\big[1 + (T-1)\rho\big]}_{\text{方差膨胀因子 DEFF}}.
\end{aligned}
$$
以本批 `sim_v2_one_layer/results.csv` 的实测数据按单因素随机效应 ANOVA 估计各 `strategy` 在同 `map` 不同 `seed` 间的图内相关系数 $\hat{\rho} = \frac{\mathrm{MS}_b - \mathrm{MS}_w}{\mathrm{MS}_b + (T-1)\mathrm{MS}_w}$：五个 `strategy` 的实测 $\hat{\rho}$ 处于 **`0.521–0.646`**（`贪心` `0.521`、`CE-激进` `0.556`、`CE-均衡` `0.588`、`CE-稳健` `0.630`、`固定` `0.646`），在 $T = 20$ 下对应的方差膨胀因子高达 $\mathrm{DEFF} = 1 + 19\hat{\rho} \in [10.9, 13.3]$！即使看下文 §5.2 的 10 对策略配对差值 $D_{m,t}$，其同 `map` 不同 `seed` 间的相关系数也达到 `0.444–0.640`（$\mathrm{DEFF} \in [9.4, 13.2]$）。如果你假装 3,000 局彼此独立，算出来的标准误会比真实标准误缩小 $\sqrt{\mathrm{DEFF}} \approx \mathbf{3.30\text{–}3.64}$ **倍**（配对差值为 `3.07–3.64` 倍），导致假阳性满天飞。

**正确做法**：把同一张 `map` 的 $T=20$ 个 `seed` 先平均成一个单图均值，**不同 `map` 之间才是真正独立同分布的**，所以独立样本量永远是 **$N=150$ 张 `map`**（自由度 $\mathrm{df}=N-1=149$）。

---

### 5.2 CRN 配对 $t$ 检验与方差缩减率（VR）：到底怎么比较两个 `strategy`？

> **这一小节到底在比谁？** **先在每张 `map` 上把 20 个 `seed` 平均掉，然后跨 150 张完全独立的 `map`，比较两个 `strategy`（$a$ vs $b$）的均分差！**

#### 1. 为什么“同 `map` 同 `seed` 配对”比“各自独立抽 `map`”强得多？

先用大一方差公式看本质。假设我们要比较 `strategy` $a$ 和 `strategy` $b$ 在第 $m$ 张 `map` 上的 20-seed 均分 $\bar{R}_{m,a\cdot}$ 与 $\bar{R}_{m,b\cdot}$ 之差 $D_m^{ab} = \bar{R}_{m,a\cdot} - \bar{R}_{m,b\cdot}$：
$$
\operatorname{Var}(\bar{R}_{m,a\cdot} - \bar{R}_{m,b\cdot}) = \operatorname{Var}(\bar{R}_{m,a\cdot}) + \operatorname{Var}(\bar{R}_{m,b\cdot}) - 2\,\mathrm{Cov}(\bar{R}_{m,a\cdot}, \bar{R}_{m,b\cdot}).
$$
- **如果让 $a$ 和 $b$ 跑在不同的 `map` 上（非配对设计）**：两者没有关系，$\mathrm{Cov} = 0$，差的方差就是两家方差硬加在一起（$\operatorname{Var}(a) + \operatorname{Var}(b)$）。好 `map` 碰上坏 `map`，噪音巨大。
- **如果让 $a$ 和 $b$ 跑在同一张 `map`、同一批 `seed` 上（CRN 配对设计）**：遇到天胡图/好事件，$a$ 和 $b$ 一起高分；遇到阴间图/伏击，两者一起低分，所以 $\mathrm{Cov} > 0$。公式前面的**减号** $-2\mathrm{Cov}$ 会把两者的共性运气（`map` 本身好坏 + `seed` 本身好坏）精准抵消掉！

看一个 3 张 `map` 的极简数字例子你就秒懂了：
- `map` 1（天胡图）：$a$ 得 `12` 分，$b$ 得 `11` 分 $\implies$ 同图差 $D_1 = +1$；
- `map` 2（普通图）：$a$ 得 `8` 分，$b$ 得 `7` 分 $\implies$ 同图差 $D_2 = +1$；
- `map` 3（阴间图）：$a$ 得 `4` 分，$b$ 得 `3` 分 $\implies$ 同图差 $D_3 = +1$。
你看，如果只看单策略得分，$a$（`12, 8, 4`）和 $b$（`11, 7, 3`）各自的方差都非常大（都在 $\pm 4$ 分波动）；但**一旦在同一张 `map` 上配对相减**，差值永远是 `+1, +1, +1`，`map` 好坏的波动瞬间归零！

#### 2. CRN 方差缩减率（VR）与等效样本量放大倍数

我们把“配对相减后的方差”和“如果不配对直接相减的方差”一除，就定义出 **CRN 方差缩减率（Variance Reduction, VR）**：
$$
\mathrm{VR}_{ab} = 1 - \frac{\operatorname{Var}_{\text{配对}}(D_m^{ab})}{\operatorname{Var}_{\text{非配对}}(\bar{R}_{m,a\cdot}) + \operatorname{Var}_{\text{非配对}}(\bar{R}_{m,b\cdot})} = 1 - \frac{\mathrm{SE}_{\text{pair}}^2}{\mathrm{SE}_{\text{unpair}}^2}.
$$
- **实测手算验证（以 `CE-稳健` vs `CE-均衡` 为例）**：
  - 若不配对，标准误 $\mathrm{SE}_{\text{unpair}} = 0.2295$（方差 $= 0.2295^2 = 0.05267$）；
  - 用 CRN 同 `map` 同 `seed` 配对后，标准误骤降至 $\mathrm{SE}_{\text{pair}} = 0.1132$（方差 $= 0.1132^2 = 0.01281$）；
  - 代入公式：$\mathrm{VR} = 1 - \frac{0.01281}{0.05267} \approx \mathbf{75.7\%}$（方差直接砍掉四分之三！）；
  - **等效样本量放大倍数**：因为标准误的平方和样本量 $N$ 成反比，方差缩减 $75.7\%$ 意味着**用 150 张 `map` 跑出了相当于 $\frac{150}{1-0.7566} \approx \mathbf{616}$ 张独立 `map`（`4.11` 倍）的检验精度**！
- 全 10 对 `strategy` 比较中，CRN 共缩减了 **26.0%～75.7%** 的方差（`1.35～4.11` 倍等效样本量）。

#### 3. 配对 $t$ 检验与 95% 置信区间怎么算？

有了 150 张独立 `map` 的均分差 $D_1^{ab}, D_2^{ab}, \dots, D_{150}^{ab}$ 后，剩下的就是最标准的大一单样本 $t$ 检验（原假设 $H_0$: 两个策略真实均值相等，即 $\mathbb{E}[D_m^{ab}] = 0$）：
1. 算 150 张 `map` 差值的平均数 $\bar{D}^{ab} = \frac{1}{N}\sum_{m=1}^N D_m^{ab}$ 和样本标准差 $s_D$；
2. 算配对标准误 $\mathrm{SE}_{\text{pair}} = \frac{s_D}{\sqrt{N}}$；
3. 算 $t$ 统计量：$t = \frac{\bar{D}^{ab}}{\mathrm{SE}_{\text{pair}}}$，查自由度 $\mathrm{df} = N - 1 = 149$ 的 $t$ 分布表得双侧 $p$ 值，并用临界值 $t_{0.975, 149} = 1.9760$ 算 95% 置信区间：$\bar{D}^{ab} \pm 1.9760 \times \mathrm{SE}_{\text{pair}}$。

- **真刀真枪算两对实测数据**：
  - **显著的例子（`CE-稳健 − CE-均衡`）**：$\bar{D} = -0.7177$，$\mathrm{SE}_{\text{pair}} = 0.1132$ $\implies t = \frac{-0.7177}{0.1132} = \mathbf{-6.34}$（原始 $p = 2.61\times 10^{-9}$），95% CI $= -0.7177 \pm 1.9760 \times 0.1132 = \mathbf{[-0.941,\ -0.494]}$（整个区间都在 0 左边，稳健确实显著低于均衡）。
  - **不显著的例子（`CE-稳健 − 贪心`）**：$\bar{D} = -0.2123$，$\mathrm{SE}_{\text{pair}} = 0.1611$ $\implies t = \frac{-0.2123}{0.1611} = \mathbf{-1.32}$（原始 $p = 0.190$），95% CI $= -0.2123 \pm 1.9760 \times 0.1611 = \mathbf{[-0.531,\ +0.106]}$（区间横跨了 0，所以无法拒绝“两者均值相等”）。

---

### 5.3 整图聚类 Bootstrap（4,000 次）：复杂比值指标怎么算置信区间？

> **这一小节到底在比谁？** **把每张 `map` 内部的 `20 seed × 5 strategy` 捆绑成整体，在 150 张完全独立的 `map` 之间有放回地重抽。**

#### 1. 为什么不能继续用上面的 $t$ 分布公式？
上面的 $\bar{D} \pm 1.976\,\mathrm{SE}$ 只适合“简单的加减平均数”。但我们报告里有很多**非线性比值或分位数指标**，比如：
- A 的**方差占比** $\frac{\hat\sigma_M^2}{\hat\sigma_M^2 + \hat\sigma_S^2 + \hat\sigma_{MS}^2 + \hat\sigma_\varepsilon^2}$、**交互与主效应比值** $\frac{\hat\sigma_{MS}^2}{\hat\sigma_S^2}$；
- C 的分档策略重要性 $\eta_S = \frac{V_S}{V_S + V_U}$；
- D 的条件尾部均值 $CVaR_{10}$。

这些指标分子分母会同时随机波动，课本里没有现成的正态或 $t$ 分布标准误公式。**整图聚类 Bootstrap** 就是用计算机模拟“把同样的实验重新做 4,000 遍”来直接量出置信区间。

#### 2. 把它想成“150 个密封档案袋”（手把手看懂重抽过程）
想象我们有 **150 个密封档案袋**，第 $m$ 个袋子里装着 `map` $m$ 的全部家当（20 个 `seed` × 5 个 `strategy` = 100 局得分矩阵），**绝不拆开袋子**：
1. **抽样一次（第 $b=1$ 个平行宇宙）**：从这 150 个袋子里**有放回地**随机摸 150 次（比如摸到 `[map 42, map 7, map 42, map 109, ...]`，同一张 `map` 可能被摸到多次，有的 `map` 没被摸到）。
2. **完整重算一次**：把这 150 个袋子拼成一套新的 `150 × 20 × 5` 数据，从头到尾完整跑一遍 `CRN-Orth` 公式，记下此时算出的指标值 $\hat{\theta}^{*(1)}$（比如 5 策略池地图占比算出来是 `29.4%`）。
3. **重复 $B = 4,000$ 次**（全组统一固定随机数种子 `20261208`，保证结果可复现）：我们就收集到了 4,000 个“平行宇宙”的估计值 $\hat{\theta}^{*(1)}, \dots, \hat{\theta}^{*(4000)}$。
4. **排队切两端**：把这 4,000 个数字从小到大排成一排，扔掉最小的 2.5%（前 100 个）和最大的 2.5%（后 100 个），**第 2.5% 分位数到第 97.5% 分位数**就是 **95% 置信区间**（例如 `[22.1%, 35.3%]`）。

- **为什么绝对不能“按单局抽”或“按 `seed` 抽”？** 如果把袋子拆开随机抽单局，就人为破坏了同一张 `map` 内 20 个 `seed` 的相关性以及 CRN 配对结构，算出来的区间会严重偏窄。整图抽才能原汁原味保留图内一切相关性与分子分母联动关系。

---

### 5.4 Holm-Bonferroni 多重比较校正（附 10 对实测手算排队）

> **这一小节到底在比谁？** **同时把 10 对 `strategy` 的假设检验 $p$ 值放在一起排队校正。**

5 个 `strategy` 两两配对比较，一共有 $\binom{5}{2} = 10$ 次检验。

#### 1. 为什么要校正？（“买 10 张彩票”的假阳性膨胀）
假设这 10 对 `strategy` 实际上**全都毫无区别**（原假设全真），每次检验我们按 $\alpha = 0.05$（5% 冤假错案率）判断：
- 只做 1 次检验：误判“有区别”的概率是 $5\%$；
- 独立做 10 次检验：**10 次全都不误判**的概率是 $(1-0.05)^{10} = 0.5987$，反过来**至少错判 1 次**的概率高达：
  $$
  1 - (1 - 0.05)^{10} \approx \mathbf{40.1\%}!
  $$
  也就是说，只要多比几对，哪怕全是一堆随机数，也有四成概率被你“撞”出一个假显著！这种“在一组检验里至少犯一次假阳性”的概率，统计学上叫**族系误差率（FWER）**。

#### 2. 普通 Bonferroni vs Holm-Bonferroni 逐步校正
- **普通 Bonferroni（一刀切）**：由布尔不等式 $\mathbb{P}(\bigcup_{k=1}^m E_k) \le \sum_{k=1}^m \mathbb{P}(E_k)$，直接把每个原始 $p$ 值统一乘以 $m=10$（等价于把显著门槛从 `0.05` 收紧成 `0.005`）。缺点是太死板，把本来也很显著的中后排选手容易错杀。
- **Holm-Bonferroni（聪明的三步逐步校正）**：
  1. **第一步（从小到大排队）**：把 $m=10$ 个原始 $p$ 值排成 $p_{(1)} \le p_{(2)} \le \dots \le p_{(10)}$；
  2. **第二步（按剩余个数惩罚）**：第 $r$ 名只乘以“包括自己在内还剩多少个没过关”的个数 $(m - r + 1)$（第 1 名乘 `10`、第 2 名乘 `9`……第 10 名乘 `1`）；
  3. **第三步（取累积最大值，防止“名次倒挂”）**：
     $$
     p_{(r)}^{\mathrm{Holm}} = \min\!\left(1,\; \max_{j \le r}\big\{(m - j + 1)\,p_{(j)}\big\}\right).
     $$
     **为什么还要多加一个 $\max_{j \le r}$？** 看一个 2 行小例子就明白了：假如第 1 名 $p_{(1)} = 0.03$（乘 2 得 `0.06`），第 2 名 $p_{(2)} = 0.04$（乘 1 得 `0.04`）。如果不取累积最大值，就会出现“原始 $p$ 值更差的第 2 名，校正后反而比第 1 名更显著（`0.04 < 0.06`）”的荒谬倒挂！加上 $\max$ 后第 2 名至少也是 `0.06`，逻辑就完全自洽了。

#### 3. 10 对策略实测数据逐行排队表

把我们这次 10 对 `strategy` 的实测原始 $p$ 值真正排一遍序，重点看第 8、9、10 行是怎么算的：

| 排名 $r$ | 策略对 | 原始 $p_{(r)}$ | 乘数 $10-r+1$ | 乘积 $(10-r+1)p_{(r)}$ | Holm 校正后 $p^{\mathrm{Holm}}$ | 结论 ($\alpha=0.05$) |
|---:|---|---:|---:|---:|---:|---|
| 1 | `CE-激进 − 固定` | $5.63\times 10^{-39}$ | 10 | $5.63\times 10^{-38}$ | $5.63\times 10^{-38}$ | 显著 |
| 2 | `CE-均衡 − 固定` | $7.59\times 10^{-32}$ | 9 | $6.83\times 10^{-31}$ | $6.83\times 10^{-31}$ | 显著 |
| 3 | `CE-稳健 − 固定` | $1.34\times 10^{-25}$ | 8 | $1.07\times 10^{-24}$ | $1.07\times 10^{-24}$ | 显著 |
| 4 | `固定 − 贪心` | $2.54\times 10^{-24}$ | 7 | $1.78\times 10^{-23}$ | $1.78\times 10^{-23}$ | 显著 |
| 5 | `CE-稳健 − CE-激进` | $9.50\times 10^{-12}$ | 6 | $5.70\times 10^{-11}$ | $5.70\times 10^{-11}$ | 显著 |
| 6 | `CE-稳健 − CE-均衡` | $2.61\times 10^{-9}$ | 5 | $1.31\times 10^{-8}$ | $1.31\times 10^{-8}$ | 显著 |
| 7 | `CE-激进 − 贪心` | $4.86\times 10^{-9}$ | 4 | $1.95\times 10^{-8}$ | $1.95\times 10^{-8}$ | 显著 |
| 8 | `CE-均衡 − CE-激进` | $0.000345$ | 3 | $0.001035$ | $0.001035$ | 显著 |
| 9 | `CE-均衡 − 贪心` | $0.001514$ | 2 | $0.003027$ | $0.003027$ | 显著 |
| 10 | `CE-稳健 − 贪心` | **$0.189639$** | 1 | $0.189639$ | **$0.189639$** | **不显著** |

- **第 8 行**：$0.000345 \times 3 = 0.001035 < 0.05$，且大于前面第 7 行的值，直接过关！
- **第 9 行**：$0.001514 \times 2 = 0.003027 < 0.05$，顺利过关！
- **第 10 行**：只剩最后 1 个，乘数 $=1$，$0.189639 \times 1 = 0.189639 \ge 0.05$，**不显著**！

最终结论非常干净：10 对 `strategy` 中有 9 对经 Holm 校正后仍然极其显著（$p_{\mathrm{holm}} \le 0.0030$），**唯独 `CE-稳健` 与 `贪心` 的均值差（$-0.212, t=-1.32$）无法拒绝“均值相等”的原假设**——但两者暴毙率差了将近一倍（`3.73%` vs `7.40%`），这正好把均值之外的尾部风险问题留给 D（§4）去揭示！
