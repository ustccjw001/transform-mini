import { Tensor, matmul, transpose, softmax, mul_scalar, add } from './tensor';

export class MultiHeadAttention {
  d_model: number;
  num_heads: number;
  d_k: number;
  d_v: number;

  w_q: Tensor;
  b_q: Tensor;
  w_k: Tensor;
  b_k: Tensor;
  w_v: Tensor;
  b_v: Tensor;
  w_o: Tensor;
  b_o: Tensor;

  constructor(d_model: number, num_heads: number) {
    if (d_model % num_heads !== 0) throw new Error(`d_model must be divisible by num_heads`);
    this.d_model = d_model;
    this.num_heads = num_heads;
    this.d_k = Math.floor(d_model / num_heads);
    this.d_v = this.d_k;

    this.w_q = Tensor.randn([d_model, d_model]);
    this.b_q = Tensor.zeros([d_model]);
    this.w_k = Tensor.randn([d_model, d_model]);
    this.b_k = Tensor.zeros([d_model]);
    this.w_v = Tensor.randn([d_model, d_model]);
    this.b_v = Tensor.zeros([d_model]);
    this.w_o = Tensor.randn([d_model, d_model]);
    this.b_o = Tensor.zeros([d_model]);
  }

  private splitHeads(x: Tensor): Tensor {
    const batch_size = x.shape[0];
    const seq_len = x.shape[1];
    
    const out = Tensor.zeros([batch_size, this.num_heads, seq_len, this.d_k]);
    for (let b = 0; b < batch_size; b++) {
      for (let s = 0; s < seq_len; s++) {
        for (let h = 0; h < this.num_heads; h++) {
          for (let d = 0; d < this.d_k; d++) {
            const val = x.get(b, s, h * this.d_k + d);
            out.set(val, b, h, s, d);
          }
        }
      }
    }

    out._prev = [x];
    out._backward = () => {
      for (let b = 0; b < batch_size; b++) {
        for (let s = 0; s < seq_len; s++) {
          for (let h = 0; h < this.num_heads; h++) {
            for (let d = 0; d < this.d_k; d++) {
              const out_idx = out.index([b, h, s, d]);
              const x_idx = x.index([b, s, h * this.d_k + d]);
              x.grad[x_idx] += out.grad[out_idx];
            }
          }
        }
      }
    };
    return out;
  }

  private concatHeads(x: Tensor): Tensor {
    const batch_size = x.shape[0];
    const num_heads = x.shape[1];
    const seq_len = x.shape[2];
    const d_k = x.shape[3];
    
    const out = Tensor.zeros([batch_size, seq_len, num_heads * d_k]);
    for (let b = 0; b < batch_size; b++) {
      for (let s = 0; s < seq_len; s++) {
        for (let h = 0; h < num_heads; h++) {
          for (let d = 0; d < d_k; d++) {
            const val = x.get(b, h, s, d);
            out.set(val, b, s, h * d_k + d);
          }
        }
      }
    }

    out._prev = [x];
    out._backward = () => {
      for (let b = 0; b < batch_size; b++) {
        for (let s = 0; s < seq_len; s++) {
          for (let h = 0; h < num_heads; h++) {
            for (let d = 0; d < d_k; d++) {
              const out_idx = out.index([b, s, h * d_k + d]);
              const x_idx = x.index([b, h, s, d]);
              x.grad[x_idx] += out.grad[out_idx];
            }
          }
        }
      }
    };
    return out;
  }

  private scaledDotProductAttention(q: Tensor, k: Tensor, v: Tensor, mask?: Tensor): Tensor {
    const k_t = transpose(k, 2, 3);
    let scores = matmul(q, k_t);
    scores = mul_scalar(scores, 1.0 / Math.sqrt(this.d_k));
    if (mask) scores = add(scores, mask);
    const attn_weights = softmax(scores);
    const context = matmul(attn_weights, v);
    return context;
  }

  forward(query: Tensor, key: Tensor, value: Tensor, mask?: Tensor): Tensor {
    let q = add(matmul(query, this.w_q), this.b_q);
    let k = add(matmul(key, this.w_k), this.b_k);
    let v = add(matmul(value, this.w_v), this.b_v);
    
    q = this.splitHeads(q);
    k = this.splitHeads(k);
    v = this.splitHeads(v);
    
    const context = this.scaledDotProductAttention(q, k, v, mask);
    const concatenated = this.concatHeads(context);
    const output = add(matmul(concatenated, this.w_o), this.b_o);
    
    return output;
  }

  parameters(): Tensor[] {
    return [
      this.w_q, this.b_q,
      this.w_k, this.b_k,
      this.w_v, this.b_v,
      this.w_o, this.b_o
    ];
  }
}
