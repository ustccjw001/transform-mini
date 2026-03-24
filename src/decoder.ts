import { Tensor, mul_scalar } from './tensor';
import { Linear } from './layers';
import { PositionalEncoding } from './positional_encoding';
import { DecoderLayer } from './decoder_layer';

export class Embedding {
  vocab_size: number;
  d_model: number;
  weight: Tensor; 

  constructor(vocab_size: number, d_model: number) {
    this.vocab_size = vocab_size;
    this.d_model = d_model;
    this.weight = Tensor.randn([vocab_size, d_model]);
  }

  forward(x: number[], shape: [number, number]): Tensor {
    const batch_size = shape[0];
    const seq_len = shape[1];
    
    if (x.length !== batch_size * seq_len) {
      throw new Error("Input array length does not match specified shape");
    }

    const out = Tensor.zeros([batch_size, seq_len, this.d_model]);
    
    for (let b = 0; b < batch_size; b++) {
      for (let s = 0; s < seq_len; s++) {
        const token_id = x[b * seq_len + s];
        if (token_id < 0 || token_id >= this.vocab_size) {
            throw new Error(`Token ID out of range`);
        }
        for (let d = 0; d < this.d_model; d++) {
          const val = this.weight.get(token_id, d);
          out.set(val, b, s, d);
        }
      }
    }

    out._prev = [this.weight];
    out._backward = () => {
      for (let b = 0; b < batch_size; b++) {
        for (let s = 0; s < seq_len; s++) {
          const token_id = x[b * seq_len + s];
          for (let d = 0; d < this.d_model; d++) {
            this.weight.grad[token_id * this.d_model + d] += out.grad[out.index([b, s, d])];
          }
        }
      }
    };
    
    return mul_scalar(out, Math.sqrt(this.d_model));
  }

  parameters(): Tensor[] {
    return [this.weight];
  }
}

export class TransformerDecoder {
  d_model: number;
  num_layers: number;
  
  embedding: Embedding;
  pos_encoding: PositionalEncoding;
  layers: DecoderLayer[];
  lm_head: Linear;

  constructor(
    vocab_size: number, 
    d_model: number = 512, 
    num_layers: number = 6, 
    num_heads: number = 8, 
    d_ff: number = 2048,
    max_seq_len: number = 5000
  ) {
    this.d_model = d_model;
    this.num_layers = num_layers;
    
    this.embedding = new Embedding(vocab_size, d_model);
    this.pos_encoding = new PositionalEncoding(d_model, max_seq_len);
    
    this.layers = [];
    for (let i = 0; i < num_layers; i++) {
      this.layers.push(new DecoderLayer(d_model, num_heads, d_ff));
    }

    // 语言模型输出头
    this.lm_head = new Linear(d_model, vocab_size);
  }

  static createLookAheadMask(seq_len: number): Tensor {
    const mask = Tensor.zeros([1, 1, seq_len, seq_len]);
    for (let i = 0; i < seq_len; i++) {
      for (let j = 0; j < seq_len; j++) {
        if (j > i) mask.set(-Infinity, 0, 0, i, j);
        else mask.set(0, 0, 0, i, j);
      }
    }
    return mask;
  }

  forward(input_tokens: number[], input_shape: [number, number]): Tensor {
    const seq_len = input_shape[1];
    const look_ahead_mask = TransformerDecoder.createLookAheadMask(seq_len);
    
    let x = this.embedding.forward(input_tokens, input_shape);
    x = this.pos_encoding.forward(x);
    
    for (let i = 0; i < this.num_layers; i++) {
      x = this.layers[i].forward(x, look_ahead_mask);
    }
    
    // 通过 Linear 层输出 logits: [batch_size, seq_len, vocab_size]
    const logits = this.lm_head.forward(x);
    return logits;
  }

  parameters(): Tensor[] {
    let params: Tensor[] = [];
    params.push(...this.embedding.parameters());
    for (const layer of this.layers) {
      params.push(...layer.parameters());
    }
    params.push(...this.lm_head.parameters());
    return params;
  }
}
