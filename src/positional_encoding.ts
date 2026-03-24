import { Tensor, add } from './tensor';

/**
 * 位置编码 (Positional Encoding) 模块
 */
export class PositionalEncoding {
  d_model: number;
  max_len: number;
  pe: Tensor;

  constructor(d_model: number, max_len: number = 5000) {
    this.d_model = d_model;
    this.max_len = max_len;
    this.pe = Tensor.zeros([max_len, d_model]);
    
    for (let pos = 0; pos < max_len; pos++) {
      for (let i = 0; i < d_model; i += 2) {
        const div_term = Math.pow(10000, (i) / d_model);
        this.pe.set(Math.sin(pos / div_term), pos, i);
        if (i + 1 < d_model) {
          this.pe.set(Math.cos(pos / div_term), pos, i + 1);
        }
      }
    }
  }

  forward(x: Tensor): Tensor {
    const seq_len = x.shape[x.shape.length - 2];
    
    if (seq_len > this.max_len) {
      throw new Error(`Sequence length ${seq_len} exceeds max length ${this.max_len}`);
    }
    
    const pe_slice = Tensor.zeros([seq_len, this.d_model]);
    for (let pos = 0; pos < seq_len; pos++) {
      for (let i = 0; i < this.d_model; i++) {
        pe_slice.set(this.pe.get(pos, i), pos, i);
      }
    }
    
    const out = Tensor.zeros(x.shape);
    const batch_size = x.size / (seq_len * this.d_model);
    
    for (let b = 0; b < batch_size; b++) {
      for (let s = 0; s < seq_len; s++) {
        for (let d = 0; d < this.d_model; d++) {
          const val_x = x.data[b * seq_len * this.d_model + s * this.d_model + d];
          const val_pe = pe_slice.data[s * this.d_model + d];
          out.data[b * seq_len * this.d_model + s * this.d_model + d] = val_x + val_pe;
        }
      }
    }
    
    out._prev = [x];
    out._backward = () => {
      for (let i = 0; i < x.size; i++) {
        x.grad[i] += out.grad[i];
      }
    };
    
    return out;
  }
}
