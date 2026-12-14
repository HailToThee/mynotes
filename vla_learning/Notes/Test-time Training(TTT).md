### Background:
1. Self-attention performs well in long context but has quadratic complexity.
2. Existing RNN layers have linear complexity, but their performance in long context is limited by the expressive power of their hidden states
![[Pasted image 20261125085014.png]]

左边为模型困惑度随计算量的变化情况，右边为模型困惑度随token index长度变化的情况

问题在于，如何保留RNN类似模型的O(1) state update 同时保留attention的expressive representation?

对于hidden state，能够根据当前的输入进行更新，更新的方向适应当前的输入，如何在更新的过程中保持先前的知识尽量不遗忘？
先前的RNN类似的方法使用当前输入进行加权更新
	1. RNN: $S_{t} = \gamma_t S_{t-1}+k_t^{\top}v_t$
	2. Mamba: $h_{t} = \bar{A}h_{t-1}+\bar{B}x_{t}$
由于存在缩放因子，先前的记忆很容易被抹除

![[Pasted image 20261125085534.png]]

TTT 提出的是使用一个learnable hiddenstate，使之能够在测试的时候随当前的输入进行更新。
$$\ell(W;x_t) = \| f(x_t;W)  - x_t \|^2 $$
这个任务会变得trivial， 模型只需要学会 $f(x) = x$ 即可实现损失为0，$W$ 学不到任何有价值的上下文。
引入 **Corrupted Input**. 参考denoise autoencoder，通过给输入的 $x_t$ 加噪，随机mask。

论文使用了进一步的可学习的投影，参考attention.
$$\ell(W;x_t) = \| f(\theta_Kx_t;W)  - \theta_Vx_t \|^2 $$
输出阶段使用 $\theta_Qx_t$ 计算 $z_t = f(\theta_Qx_t; W_t)$  后续送入MLP以及LMhead预测下一个token(这里theta Q似乎并没有在训练的时候显式参与？theta Q)

### Train

TTT 的训练本质上是一个**双层优化（Bi-level Optimization）**问题。下面以 `TTT-Linear`（省略 LayerNorm 与偏置 $b$ 以突出核心结构）为例，将前向过程与反向传播的公式完整展开。

* **内层快权重（Fast Weights / 隐藏状态）**：$W_t \in \mathbb{R}^{d \times d}$，在序列处理过程中随时间步 $t$ 动态更新。
* **外层慢权重（Slow Weights / 元参数）**：$\Theta = \{\theta_K, \theta_V, \theta_Q, W_0, \theta_\eta, \text{其余网络权重}\}$，只在训练阶段由外层优化器（如 AdamW）更新。

#### Inner Loop

给定输入序列 $x_1, x_2, \dots, x_T$，在每个时间步 $t$：

1. **三视图投影**：
   $$k_t = x_t \theta_K, \qquad v_t = x_t \theta_V, \qquad q_t = x_t \theta_Q$$
   *(这里采用行向量写法 $x_t \in \mathbb{R}^{1 \times d}$，与代码实现一致。)*

2. **内层自监督损失（Inner Loss）**：
   $$\ell(W_{t-1}; x_t) = \frac{1}{2} \| k_t W_{t-1} - v_t \|_2^2$$

3. **内层梯度与快权重更新**：
   记预测误差 $\Delta_t = k_t W_{t-1} - v_t$，动态学习率 $\eta_t = \eta_{\text{base}} \cdot \sigma(x_t \theta_\eta)$，则内层梯度为：
   $$g_t = \nabla_{W} \ell(W_{t-1}; x_t) = k_t^\top (k_t W_{t-1} - v_t) = k_t^\top \Delta_t$$
   快权重更新规则为：
   $$W_t = W_{t-1} - \eta_t \, g_t = W_{t-1} - \eta_t \, k_t^\top (k_t W_{t-1} - v_t)$$




#### Outer Loop
   $$z_t = q_t W_t$$
   $z_t$ 经后续 MLP 和 LM Head 得到词表预测分布 $P_\Theta(\cdot \mid x_{\le t})$，计算标准的 Next-Token Prediction 交叉熵损失：
   $$\mathcal{L}_{\text{outer}}(\Theta) = -\sum_{t=1}^{T} \log P_\Theta(x_{t+1} \mid x_{\le t})$$
外层训练的目标是求 $\nabla_\Theta \mathcal{L}_{\text{outer}}$。其中 $\theta_Q$ 直接作用在 $z_t = q_t W_t$ 上，梯度形式最简单；而 $\theta_K, \theta_V, \theta_\eta, W_0$ 的梯度必须**穿过内层更新公式 $W_t = W_{t-1} - \eta_t g_t$** 反向传播。

以任意影响 $W_t$ 的外层参数 $\theta \in \{\theta_K, \theta_V, \theta_\eta, W_0\}$ 为例，由链式法则：
$$\frac{\partial \mathcal{L}_{\text{outer}}}{\partial \theta} = \sum_{t=1}^{T} \text{Tr}\!\left( \left(\frac{\partial \mathcal{L}_{\text{outer}}}{\partial W_t}\right)^\top \frac{\mathrm{d} W_t}{\mathrm{d} \theta} \right), \qquad \text{其中 } \frac{\partial \mathcal{L}_{\text{outer}}}{\partial W_t} \text{ 接收来自 } z_t = q_t W_t \text{ 的上游梯度}$$

对更新公式 $W_t = W_{t-1} - \eta_t g_t$ 两边求全导数，得到梯度沿时间反向传播的递推关系：
$$\frac{\mathrm{d} W_t}{\mathrm{d} \theta} = \underbrace{\left( I - \eta_t \frac{\partial g_t}{\partial W_{t-1}} \right)}_{\text{状态转移雅可比}} \frac{\mathrm{d} W_{t-1}}{\mathrm{d} \theta} - \eta_t \frac{\partial g_t}{\partial \theta} - g_t \frac{\partial \eta_t}{\partial \theta}$$

展开其中的关键偏导项：

1. **内层 Hessian 项（二阶导数来源）**：
   $$\frac{\partial g_t}{\partial W_{t-1}} = \nabla_W^2 \ell(W_{t-1}; x_t) = k_t^\top k_t$$
   可见外层反向传播天然包含了内层损失的二阶导数（与 MAML 元学习完全同源）。

2. **对 $\theta_V$ 的直接梯度**：
   由于 $g_t = k_t^\top (k_t W_{t-1} - x_t \theta_V)$，所以：
   $$\frac{\partial g_t}{\partial \theta_V} \text{ 对应项使 } W_t \text{ 产生直接贡献 } +\eta_t \, k_t^\top x_t (\delta \theta_V)$$
   直觉上：外层梯度会调整 $\theta_V$，使得 $v_t = x_t \theta_V$ 成为最有利于后续预测 $x_{t+1}$ 的“重构目标”。

3. **对 $\theta_K$ 的直接梯度**：
   由于 $k_t = x_t \theta_K$ 在 $g_t = k_t^\top (k_t W_{t-1} - v_t)$ 中出现两次，其对 $k_t$ 的偏导包含两项：
   $$\mathrm{d} g_t = (\mathrm{d} k_t)^\top \Delta_t + k_t^\top (\mathrm{d} k_t \, W_{t-1})$$

4. **对初始权重 $W_0$ 的梯度**：
   初始步 $\frac{\mathrm{d} W_0}{\mathrm{d} W_0} = I$，上游梯度通过每一步的转移矩阵 $(I - \eta_t k_t^\top k_t)$ 累乘回传到 $W_0$。

#### Computation（Mini-batch + Dual Form）
在实际代码（如 PyTorch）中，并不需要手动推导并编码上述复杂的二阶雅可比连乘：
* 在 **Dual Form** 下，一个大小为 $b$ 的 mini-batch 的前向输出直接写成：
  $$Z = Q W_0 - \big(M_{\text{causal}} \odot (Q K^\top)\big)(\eta \odot \Delta), \qquad W_b = W_0 - K^\top(\eta \odot \Delta)$$
* 其中 $\Delta = K W_0 - V$。这个公式**完全由标准的矩阵乘法与逐元素乘法构成**，只要前向时不切断计算图，直接调用 `loss_outer.backward()`，自动微分引擎就会在后台等价地完成上述所有二阶梯度（包含 $\theta_K, \theta_V, \theta_Q, W_0, \theta_\eta$）的精确回传。