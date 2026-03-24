import { Tensor } from './tensor';

/**
 * 随机梯度下降优化器 (Stochastic Gradient Descent)
 */
export class SGD {
  params: Tensor[];
  lr: number;

  constructor(params: Tensor[], lr: number = 0.01) {
    this.params = params;
    this.lr = lr;
  }

  /**
   * 清空梯度
   */
  zero_grad() {
    for (const p of this.params) {
      p.zero_grad();
    }
  }

  /**
   * 执行单步参数更新
   */
  step() {
    for (const p of this.params) {
      for (let i = 0; i < p.size; i++) {
        p.data[i] -= this.lr * p.grad[i];
      }
    }
  }
}
