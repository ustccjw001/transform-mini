# TypeScript Decoder-Only with Autograd Implementation

本项目提供了一个用原生 TypeScript 完全从头实现的 Decoder-Only 架构（类似于现代大语言模型如 GPT 系列的底层结构）。它不依赖于任何深度学习框架（如 TensorFlow.js 或 ONNX.js），纯粹依靠原生 `Float32Array` 计算实现了**前向传播**以及**自动微分 (Autograd) 反向传播**，因此您可以直接用它来演示和理解 Transformer 模型的训练过程。

## 目录结构

* `tensor.ts` - 基础张量计算模块。包含张量的基本操作（如 `matmul`, `add`, `softmax`）以及轻量级的**拓扑反向传播机制 (Autograd Engine)**。
* `layers.ts` - 包含神经网络基础层：全连接层 (`Linear`)、层归一化 (`LayerNorm`) 和前馈网络 (`PositionWiseFeedForward`)。实现了层参数暴露接口和复杂层的手动反向传播规则。
* `positional_encoding.ts` - 基于 Sine/Cosine 的位置编码模块。
* `attention.ts` - 包含缩放点积注意力和多头注意力机制 (`MultiHeadAttention`)，支持自注意力掩码 (Causal Mask)。
* `decoder_layer.ts` - 单层 Decoder 层结构（包含 Masked Self-Attention 和 FFN）。
* `decoder.ts` - 完整的 Transformer Decoder 模型。在此集成了**语言模型输出头 (LM Head)**，直接输出各个 Token 在词表上的 logits。
* `loss.ts` - 包含交叉熵损失函数 (`CrossEntropyLoss`) 的前向与反向传播。
* `optim.ts` - 包含随机梯度下降优化器 (`SGD`)，提供梯度清零和参数更新功能。
* `test.ts` - 单元测试和包含 5 个 Epoch 训练循环的运行示例。

## 前向传播阶段详情 (Forward Pass)

在模型推理或训练的前向计算中，数据依次经历以下 5 个核心环节：

### 1. 词嵌入与位置编码阶段 (Input & Embedding)
* **Token Embedding**：将离散的 Token IDs 作为索引查询 Embedding 权重表，转化为稠密的浮点特征向量 `[batch_size, seq_len, d_model]`。并将结果乘以缩放因子 $\sqrt{d_{model}}$。
* **Positional Encoding**：利用正弦和余弦函数生成绝对位置编码矩阵，并**加**到上一步的特征向量上。这一步使得原本“无序”的注意力机制能够感知序列中单词的先后顺序。

### 2. 掩蔽多头自注意力阶段 (Masked Multi-Head Self-Attention)
* **生成与切分 Q、K、V**：将特征分别通过三个线性层映射为 Query、Key 和 Value，并在特征维度被切分为 `num_heads` 个独立的头，以关注不同维度的信息。
* **计算注意力分数**：计算 $Q \times K^T / \sqrt{d_k}$。
* **施加 Causal Mask (因果掩码)**：加上一个上三角为 $-\infty$ 的掩码矩阵，强制当前 Token 只能与自己及之前的 Token 发生关联，从而防止“偷看”未来的词（这在自回归生成中至关重要）。
* **加权融合**：对分数做 Softmax 激活得到权重，再与 $V$ 相乘完成上下文特征的融合。最后将多个头拼接回原本维度并进行输出映射。

### 3. 残差连接与层归一化 (Add & Norm)
* **Residual Connection**：将输入自注意力的原始特征 `x` 与输出结果相加 `x + sublayer(x)`，以提供梯度直通的“高速公路”，防止深层网络梯度消失。
* **Layer Normalization**：在特征维度上进行标准化（减去均值并除以标准差），最后施加可学习的缩放参数 $\gamma$和平移参数 $\beta$，加速网络训练收敛。

### 4. 前馈神经网络阶段 (Position-wise Feed-Forward Network)
* 每一层 Decoder 中，特征在经过注意力混合上下文后，会独立在每个位置进入 FFN。
* FFN 由两层全连接层 (Linear) 和中间的 ReLU 激活函数构成。它负责将特征投射到更高维度（通常为 4 倍）进行复杂的非线性变换，然后再压缩回原维度。
* FFN 之后同样会再接一次**残差连接和 LayerNorm**。
*(上述 2、3、4 阶段构成一个 `DecoderLayer`。在完整模型中，该层被堆叠串联 N 次。)*

### 5. 输出阶段与预测 (LM Head)
* 经过多层 DecoderLayer 后，最终得到的特征 `[batch_size, seq_len, d_model]` 会送入最后一层**线性语言模型头 (LM Head)**。
* 该线性层将特征从 `d_model` 维度映射到词表大小 `vocab_size` 维度，输出 **Logits**。这些分数值后续可以直接配合 Softmax 转换为下一个词的预测概率分布。

## 训练与反向传播流程 (Training Loop)

前向传播结束后，紧接着会进入模型训练的闭环流程：

### 1. 损失计算 (Loss Computation)
* **Softmax 概率化**：将模型输出的 Logits 分数通过指数归一化转换为和为 1 的概率分布。
* **负对数似然 (NLL Loss)**：提取真实目标词（Target Token）对应位置的预测概率，并对其取负对数。模型预测得越准（概率越接近 1），Loss 越趋近 0。
* 最终对批次内的所有预测结果求平均，得到一个代表本次整体错误程度的**标量 Loss Tensor**。

### 2. 反向传播 (Autograd / Backward Pass)
* **构建计算图**：在我们的代码中，前向传播的每一步数学操作（`matmul`, `add` 等）都在后台悄悄记录了自身的父节点（`.prev`），并注册了偏导数计算的闭包规则（`_backward`）。
* **执行 `.backward()`**：调用 `loss.backward()` 后，Autograd 引擎会构建拓扑排序，并将 Loss 梯度初始化为 1.0。
* **链式法则回传**：按照计算图从后往前逆向执行所有 `_backward` 函数。误差像多米诺骨牌一样通过链式法则被逐层拆解、分配，最终累加到所有的可学习参数矩阵（如 `w_q`, `w_k`, `weight`, `gamma`）的 `.grad` 属性中。

### 3. 优化器参数更新 (Optimizer Step)
* **更新步进 (`optim.step()`)**：SGD 优化器拿着所有的参数对象，使用其累加好的梯度数据，依据公式 $W = W - \text{lr} \times \text{grad}$ 对其数值进行反向修正。
* **梯度清零 (`optim.zero_grad()`)**：在开启下一个批次的训练前，优化器将所有参数的 `.grad` 重置为 0，防止上一个批次的误差信息干扰新一轮的梯度计算。

这三个阶段（计算误差 -> 追溯误差 -> 修正参数并清零）构成了深度学习训练的完整闭环。

## 如何使用

可以直接运行包含完整训练循环的测试脚本来验证 Loss 下降：

```bash
# 确保安装了 ts-node
npm install -g ts-node
# 运行训练测试
npx ts-node -O '{"module":"commonjs"}' test.ts
```
运行后你将看到类似如下的输出，证明由于反向传播的介入，Loss 被成功降低了：
```
Epoch 1/5 | Loss: 4.5663 | 耗时: 12 ms
Epoch 2/5 | Loss: 4.3809 | 耗时: 2 ms
Epoch 3/5 | Loss: 4.1999 | 耗时: 1 ms
...
```

## 预测与推理阶段 (Inference / Generation)

当模型训练完毕，我们就可以使用它来进行自回归式的文本生成。我们在 `test.ts` 中模拟了这个大家熟知的 **GPT 对话生成** 流程。

### 推理循环的运作原理
Decoder-Only 架构（如 GPT）的文本生成本质上是在玩一个“单字接龙”游戏。其具体步骤如下：

1. **给出 Prompt (提示词)**：用户提供一段初始的输入，例如 `[10]`（在真实场景中可能是诸如“今天天气”这样的 Token IDs 序列）。
2. **前向计算**：将这段序列送入模型执行一次完整的前向传播，最终由 LM Head 输出一个形状为 `[1, seq_len, vocab_size]` 的 Logits 张量。
3. **提取尾部输出**：模型实际上输出了每个位置对应的“下一个预测词”。而在推理阶段，我们**只关心序列中最后一个词（末尾词）**输出的字典得分分布 `Logits[0, -1, :]`，因为这就是模型接力推算出的“下一个即将说出口的新词”。
4. **采样 (Sampling) 与确定**：
   * **Greedy Search (贪心搜索 / Argmax)**：这是最基础的做法。我们遍历这个长度为 `vocab_size` 的得分向量，找出数值最大的那个 Token ID 作为确定的预测词。
   * *(在真实的生成框架中，这里还可能引入 Temperature，Top-K，Top-p (Nucleus Sampling) 等采样算法来增加生成的多样性和随机性。)*
5. **拼接回溯 (Autoregressive loop)**：将第 4 步得出的这个新词追加到原始的 Prompt 数组尾部（例如变成了 `[10, 12]`）。然后拿着这个变长了一位的新数组，返回执行第 2 步，以此循环往复，直到生成指定的长度或者遇到特定的结束符 (`<EOS>`) 为止。

这种一次只产出一个字，又把新产出的字当做已知历史输入反复滚动循环的机制，也就是**自回归生成 (Autoregressive Generation)**。
