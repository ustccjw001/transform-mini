import { Tensor, add, matmul, relu } from './tensor';

/**
 * 线性全连接层 (Linear)
 * y = x * W + b
 */
export class Linear {
  weight: Tensor; // [in_features, out_features]
  bias: Tensor;   // [out_features]

  constructor(in_features: number, out_features: number) {
    this.weight = Tensor.randn([in_features, out_features]);
    this.bias = Tensor.zeros([out_features]);
  }

  forward(x: Tensor): Tensor {
    return add(matmul(x, this.weight), this.bias);
  }

  parameters(): Tensor[] {
    return [this.weight, this.bias];
  }
}

/**
 * Layer Normalization 模块
 */
export class LayerNorm {
  gamma: Tensor;
  beta: Tensor;
  eps: number;

  constructor(d_model: number, eps: number = 1e-5) {
    this.gamma = Tensor.zeros([d_model]);
    for (let i = 0; i < d_model; i++) this.gamma.data[i] = 1.0;
    this.beta = Tensor.zeros([d_model]);
    this.eps = eps;
  }

  forward(x: Tensor): Tensor {
    const out = Tensor.zeros(x.shape);
    const d_model = x.shape[x.shape.length - 1];
    const outerDim = x.size / d_model;

    const x_hat = new Float32Array(x.size);
    const std_arr = new Float32Array(outerDim);

    for (let i = 0; i < outerDim; i++) {
      let mean = 0;
      for (let j = 0; j < d_model; j++) mean += x.data[i * d_model + j];
      mean /= d_model;

      let variance = 0;
      for (let j = 0; j < d_model; j++) {
        const diff = x.data[i * d_model + j] - mean;
        variance += diff * diff;
      }
      variance /= d_model;

      const std = Math.sqrt(variance + this.eps);
      std_arr[i] = std;

      for (let j = 0; j < d_model; j++) {
        const normalized = (x.data[i * d_model + j] - mean) / std;
        x_hat[i * d_model + j] = normalized;
        out.data[i * d_model + j] = normalized * this.gamma.data[j] + this.beta.data[j];
      }
    }

    // 设置反向传播
    out._prev = [x, this.gamma, this.beta];
    out._backward = () => {
      for (let i = 0; i < outerDim; i++) {
        const std = std_arr[i];
        let sum_dxhat = 0;
        let sum_dxhat_xhat = 0;

        for (let j = 0; j < d_model; j++) {
          const idx = i * d_model + j;
          const dout = out.grad[idx];
          const xh = x_hat[idx];

          this.gamma.grad[j] += dout * xh;
          this.beta.grad[j] += dout;

          const dxhat = dout * this.gamma.data[j];
          sum_dxhat += dxhat;
          sum_dxhat_xhat += dxhat * xh;
        }

        for (let j = 0; j < d_model; j++) {
          const idx = i * d_model + j;
          const dxhat = out.grad[idx] * this.gamma.data[j];
          x.grad[idx] += (1.0 / std) * (dxhat - sum_dxhat / d_model - x_hat[idx] * sum_dxhat_xhat / d_model);
        }
      }
    };

    return out;
  }

  parameters(): Tensor[] {
    return [this.gamma, this.beta];
  }
}

/**
 * Position-wise Feed-Forward Network 模块
 */
export class PositionWiseFeedForward {
  w1: Tensor;
  b1: Tensor;
  w2: Tensor;
  b2: Tensor;

  constructor(d_model: number, d_ff: number) {
    this.w1 = Tensor.randn([d_model, d_ff]);
    this.b1 = Tensor.zeros([d_ff]);
    this.w2 = Tensor.randn([d_ff, d_model]);
    this.b2 = Tensor.zeros([d_model]);
  }

  forward(x: Tensor): Tensor {
    let out = matmul(x, this.w1);
    out = add(out, this.b1);
    out = relu(out);
    out = matmul(out, this.w2);
    out = add(out, this.b2);
    return out;
  }

  parameters(): Tensor[] {
    return [this.w1, this.b1, this.w2, this.b2];
  }
}
