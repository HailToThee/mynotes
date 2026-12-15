### RoboTTT
focus on long context

当前模型在短上下文的任务上工作良好，但是长上下文对于诸如one-shot in-context imitation from human video demonstrations , on-the-fly improvement from a robot’s own deployment history很重要

quesition: 如何构建能够从任意长上下文中学习并利用的视觉运动策略？
1. TTT 提供了一个不错的先验: 由于它(etc. MLP)包含比RNN多得多的参数容量
2. 在部署中持续训练能保留显著特征、丢掉冗余特征，适应机器人观测和动作这种密集重复的流；(推测)
3. 传递权重使推理成本与上下文长度无关，而 Transformer 即使有 KV cache，推理仍随历史增长。

#### Backbone：
![[Pasted image 20261214205545.png]]
VLM backbone and Diffusion Transformer action head with TTT layers. At time step t, predict H-step chunk $A_t = [a_t, ..., a_{t+H-1}]$
TTT layer is after self and cross attention layers.

input: robot trajectory spanning T time steps $[R_1, \Phi_1, q_1, A'_1 ,...,]$, where $\Phi$ 是对应时间步的visual latent. R 是引入的 register tokens. 类似于Memorywam里面的gist  token, 负责通过cross attention提取visual部分 token 的信息， for computational efficiency.

#### TBPTT (for training)![[Pasted image 20261214212031.png]]
对于一个序列模型来说如何进行反向传播
如果全部历史都加载到模型里面，很容易导致OOM
所以应该分段进行梯度回传更新，具体而言，在不同的chunk内部进行更新，chunk之间直接截断(或者梯度可以更新几个chunk(slower)，但如果更新全部chunk的话就依然是BPTT)


#### Learning from context
整体的问题就是如何利用TTT来进行历史的记忆，这段历史不仅包括human demonstration, 同时也包括robot 中正确的trajectories 和错误的 trajectories.

首先在同一任务上pair了human video demonstration sequences 以及 robot trajectories
> 如何利用TTT来提取human demonstration中的信息？
	这里是串行提取，即：先让human demonstration 用来更新fast weight，轮到robot trajectories的时候再同时更新 fast weight 和 action loss.

> 在rollout过程中出现了错误，怎么办？
> 	使用DAgger聚合数据，不丢弃掉失败的动作，在失败的动作后提供人类修正拼接起来。也通过fast weight进行更新，而不更新flow matching loss，flow matching loss只有在人类纠正的时间步上进行更新。


![[Pasted image 20261214204739.png]]

observation 1: 随着预训练上下文长度的增加，闭环性能逐渐增强。(预训练上下文长度不同，之后都在 1K 上下文中后训练、再闭环评测。)

observation 2:**压缩器的更新规则很重要。** 接拼接过去观测并不可靠：Pup Go Car 上 GR00T N1.7 Hist. 只有 39.5%，反而低于无历史的 57%，论文归因于伪相关和推理时的时序分布外。这说明关键不是“有没有历史”，而是“怎么压缩历史”。

observation 3:- **失败动作作为上下文有价值，作为模仿目标没有价值。** 用同一批 DAgger 数据，标准 DAgger 平均提升 9%，DAgger 蒸馏 33%；而把机器人动作也当目标微调 GR00T N1.7，结果与只用纠正完全相同（都是 57%）。这支持“历史的价值在于条件化，不在于标签”。

### WAM-TTT
focus on in context learning

在训练时引入human video从而在部署的时候能够提供记忆。
![[Pasted image 20261215195112.png]]具体而言，将human video作为fast weight的KV，robot observation作为query.
形式上对于fastweight内部进行的对齐:
	 把无动作人类视频 $\boldsymbol{u}_h$ 依次经过 $L$ 个带 TTT 的 block，得到最终视频 latent；在该结果上计算人类侧视频预测损失 $\mathcal{L}_{\mathrm{vg}}^{\mathrm{human}}$，再加上每层用快权重从人类 key 重建人类 value 的损失 $\mathcal{L}_{\mathrm{KVM}}^{(\ell)}$，得到
![[Pasted image 20261215195350.png]]![[Pasted image 20261215195435.png]]
	这一步让人类视频把信息写入快权重。
outerloss:
![[Pasted image 20261215195458.png]]

 **反向传播并更新慢参数。** 梯度会穿过 TTT 残差和内层快权重更新回传，从而优化 WAM 参数 $\Theta_{\mathrm{WAM}}$、TTT 慢投影 $\theta_{\{K,V,Q,O\}}$ 以及快权重初始化 $W_{\mathrm{init}}$。每个训练样本结束后，适配得到的快权重被丢弃，下一个样本重新从 $W_{\mathrm{init}}$ 开始内循环。

推理：
![[Pasted image 20261215202727.png]]
推理的时候fastweight使用同样的更新范式。

所以比起RoboTTT来说，这里的human video被当作外部loss更新的一部分，同时也为human video设计了专门的人类侧快速权重更新。
这里值得注意的是robot和human对于fastweight而言在推理的时候也是对齐的。
同样的，它也是串行结构。


### RoboDemo
