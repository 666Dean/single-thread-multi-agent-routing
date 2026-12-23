# 单线程多 Agent 协作算法

面向 **单线程串行多 Agent 协作路由问题**（Codeforces 2291A: *Multi-Agent Collaboration Routing*）的 Rust 2021 混合优化求解器实现（V10）。

## 问题简介

系统包含 $n$ 个 Agent，采用**单线程串行流水线**执行——**每个 Agent 恰好被调用一次**，需要为它们规划一个合法的执行排列 $\pi = (\pi_1, \pi_2, \dots, \pi_n)$：

1. **累计上下文成本**：初始提示长度为 $L_0$，每调用一个 Agent $i$ 会产生输出长度 `out[i]`，并累积到后续上下文中。Agent $i$ 接收当前已有上下文 token 并按输入单价 `price[i]` 计费，同时支付固定基础开销，总成本需满足预算约束 $\text{cost}(\pi) \le B$。
2. **相邻交接增益与风险**：当 Agent $v$ 紧接在 Agent $u$ 之后执行时，会带来协作质量增益 $G(u, v)$ 与交接错误风险 $E(u, v)$。
3. **结构与位置约束**：
   - **DAG 先序依赖**：若干有向约束 $(u, v)$ 要求 $u$ 必须在 $v$ 之前调用；
   - **执行位置窗口**：每个 Agent 只能在允许的步骤区间 $[\text{lo}_i, \text{hi}_i]$ 内被调用（读入时会基于拓扑序自动收紧上下界）。
4. **优化目标**：在满足所有硬约束的前提下，最大化对数形式综合评分：

$$\text{score}(\pi) = \ln\!\left(Q_{\text{base}} + \sum_{k=1}^{n-1} G(\pi_k, \pi_{k+1})\right) - \frac{\text{cost}(\pi)}{B} - 2 \times 10^{-6} \sum_{k=1}^{n-1} E(\pi_k, \pi_{k+1})$$

（内部将质量、增益与风险均按千分之一精度定点化为整数，避免累计浮点误差。）

## 算法架构

求解器位于 [`main_v10_cf.rs`](./main_v10_cf.rs)，面向约 **4.45 秒** 的运行时间预算设计了多阶段混合启发式与精确子程序：

| 阶段 | 核心模块 | 说明 |
| --- | --- | --- |
| 小规模精确求解 | `enumerate` | 当 $n \le 10$ 时直接带预算/依赖/窗口剪枝 DFS 枚举全局最优排列 |
| 可行解构造 | `construct`, `min_cost_window` | 按 Smith 比率（$\text{out}_i / \text{price}_i$）结合截止时间饱和策略进行正反向随机贪心构造；$n \le 21$ 时叠加精确状压 DP 优化成本 |
| 预算修复与窄窗口求解 | `budget_beam`, `frontier`, `anneal` | 当初始解超预算时，依次使用成对方向下界剪枝的 Beam Search、滑动窗口 Frontier 状压 DP、成本修复模拟退火与局部 15 阶状压 DP 修复可行性；当最大窗口跨度 $\le 30$ 时进一步用拉格朗日乘子二分 + Frontier DP 逼近精确解 |
| 无约束环覆盖初始化 | `assignment_seed` | 对无依赖/无窗口限制的实例，通过带虚拟端点的匈牙利算法求最小权环覆盖，再按最小损失拼接为哈密顿路径 |
| 主搜索阶段（≤ 4.05s） | `neighbors`, `live_links`, `mix`, `anneal`, `splice`, `chains` | 基于传递闭包与成本修正的候选邻域剪枝；采用自适应温度 **Gumbel Heat-Bath** 局部搜索（块平移、双块交换、跨锚点等长交换 `pair_step`、对称翻转、拉格朗日超预算惩罚）+ 前缀匹配精确路径交叉 `splice`；在预算极紧场景切换自适应模拟退火（含弱边切割 `fragment_edit`）；穿插最高 9 切口的有向奇数 $k$-opt 链重连（`chains`） |
| 终段精修（≤ 4.38s） | `refine`, `preferred_path` | 在无约束实例上构造对偶问题（反转排列并交换 `out`/`price`）做链重连，随后执行重叠窗口局部 Gumbel 精修与贪心偏好路径检查，并严格校验合法性回退 |

## 文件结构

```text
.
├── main_v10_cf.rs   # 完整 Rust 2021 单文件求解器源码
├── Cargo.toml       # Cargo 构建配置（指向根目录 main_v10_cf.rs）
└── README.md        # 算法说明文档
```

## 编译与运行

### 使用 Cargo

```bash
cargo build --release
./target/release/single-thread-multi-agent-routing < input.txt
```

### 使用 `rustc` 单文件编译

```bash
rustc -O --edition 2021 main_v10_cf.rs -o solver
./solver < input.txt
```

### 输入 / 输出格式

- **标准输入**：
  1. `n L0 budget`
  2. 随后 `n` 行，每行给出 Agent 的基础质量、输出长度 `out[i]`、输入单价 `price[i]` 及输出单价
  3. 两个 `n × n` 实数矩阵：协作质量增益矩阵 $G$ 与交接风险矩阵 $E$
  4. 依赖边数 `m` 及随后 `m` 行有向边 `u v`（1-indexed）
  5. `n` 行位置窗口 `lo[i] hi[i]`（1-indexed）
- **标准输出**：一行以空格分隔的 `1..n` 排列，表示最优单线程调用顺序。
