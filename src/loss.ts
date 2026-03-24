import { Tensor } from './tensor';

/**
 * 交叉熵损失函数 (Cross Entropy Loss)
 * 包含了 Softmax 计算和 NLL Loss
 */
export function cross_entropy_loss(logits: Tensor, targets: number[]): Tensor {
  // logits: [batch_size, seq_len, vocab_size]
  // targets: [batch_size * seq_len] 1D array
  const batch_seq = logits.shape[0] * logits.shape[1];
  const vocab_size = logits.shape[2];

  if (targets.length !== batch_seq) {
    throw new Error("Targets length must match batch_size * seq_len");
  }

  const out = Tensor.zeros([1]); // 标量 Loss
  out._prev = [logits];

  const probs = new Float32Array(logits.size);
  let total_loss = 0;

  // 1. Softmax 前向计算并计算 Loss
  for (let i = 0; i < batch_seq; i++) {
    let max_val = -Infinity;
    for (let j = 0; j < vocab_size; j++) {
      if (logits.data[i * vocab_size + j] > max_val) {
        max_val = logits.data[i * vocab_size + j];
      }
    }
    let sum_exp = 0;
    for (let j = 0; j < vocab_size; j++) {
      const e = Math.exp(logits.data[i * vocab_size + j] - max_val);
      probs[i * vocab_size + j] = e;
      sum_exp += e;
    }
    for (let j = 0; j < vocab_size; j++) {
      probs[i * vocab_size + j] /= sum_exp;
    }
    const target_idx = targets[i];
    // NLL Loss: -log(p(target))
    total_loss += -Math.log(probs[i * vocab_size + target_idx] + 1e-10);
  }

  // 平均 Loss
  out.data[0] = total_loss / batch_seq;

  // 2. 交叉熵反向传播机制
  // dLogits = (probs - targets_one_hot) / batch_seq
  out._backward = () => {
    const dLoss = out.grad[0] / batch_seq;
    for (let i = 0; i < batch_seq; i++) {
      const target_idx = targets[i];
      for (let j = 0; j < vocab_size; j++) {
        const indicator = j === target_idx ? 1.0 : 0.0;
        logits.grad[i * vocab_size + j] += (probs[i * vocab_size + j] - indicator) * dLoss;
      }
    }
  };

  return out;
}
