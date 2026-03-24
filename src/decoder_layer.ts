import { Tensor, add } from './tensor';
import { LayerNorm, PositionWiseFeedForward } from './layers';
import { MultiHeadAttention } from './attention';

export class DecoderLayer {
  self_attn: MultiHeadAttention;
  ffn: PositionWiseFeedForward;

  norm1: LayerNorm;
  norm2: LayerNorm;

  constructor(d_model: number, num_heads: number, d_ff: number) {
    this.self_attn = new MultiHeadAttention(d_model, num_heads);
    this.ffn = new PositionWiseFeedForward(d_model, d_ff);

    this.norm1 = new LayerNorm(d_model);
    this.norm2 = new LayerNorm(d_model);
  }

  forward(x: Tensor, look_ahead_mask?: Tensor): Tensor {
    let attn1 = this.self_attn.forward(x, x, x, look_ahead_mask);
    let out1 = this.norm1.forward(add(x, attn1));

    let ffn_output = this.ffn.forward(out1);
    let out2 = this.norm2.forward(add(out1, ffn_output));

    return out2;
  }

  parameters(): Tensor[] {
    return [
      ...this.self_attn.parameters(),
      ...this.ffn.parameters(),
      ...this.norm1.parameters(),
      ...this.norm2.parameters()
    ];
  }
}
