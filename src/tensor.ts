export class Tensor {
  shape: number[];
  data: Float32Array;
  grad: Float32Array;
  _backward: () => void;
  _prev: Tensor[];

  constructor(shape: number[], data?: Float32Array | number[]) {
    this.shape = shape;
    const size = shape.reduce((a, b) => a * b, 1);
    if (data) {
      if (data.length !== size) throw new Error(`Data size ${data.length} does not match shape ${shape}`);
      this.data = data instanceof Float32Array ? data : new Float32Array(data);
    } else {
      this.data = new Float32Array(size);
    }
    this.grad = new Float32Array(size);
    this._backward = () => {};
    this._prev = [];
  }

  get size(): number {
    return this.data.length;
  }

  static zeros(shape: number[]): Tensor {
    return new Tensor(shape);
  }

  static randn(shape: number[], std: number = 0.02): Tensor {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(size);
    for (let i = 0; i < size; i += 2) {
      const u1 = Math.random() || 1e-10;
      const u2 = Math.random();
      const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
      const z1 = Math.sqrt(-2.0 * Math.log(u1)) * Math.sin(2.0 * Math.PI * u2);
      data[i] = z0 * std;
      if (i + 1 < size) data[i + 1] = z1 * std;
    }
    return new Tensor(shape, data);
  }

  index(indices: number[]): number {
    let idx = 0;
    let stride = 1;
    for (let i = this.shape.length - 1; i >= 0; i--) {
      idx += indices[i] * stride;
      stride *= this.shape[i];
    }
    return idx;
  }

  get(...indices: number[]): number {
    return this.data[this.index(indices)];
  }

  set(val: number, ...indices: number[]) {
    this.data[this.index(indices)] = val;
  }

  clone(): Tensor {
    const out = new Tensor([...this.shape], new Float32Array(this.data));
    out._prev = [this];
    out._backward = () => {
      for (let i = 0; i < this.size; i++) {
        this.grad[i] += out.grad[i];
      }
    };
    return out;
  }

  zero_grad() {
    this.grad.fill(0);
  }

  // 拓扑排序并执行反向传播
  backward() {
    const topo: Tensor[] = [];
    const visited = new Set<Tensor>();

    const build_topo = (v: Tensor) => {
      if (!visited.has(v)) {
        visited.add(v);
        for (const child of v._prev) {
          build_topo(child);
        }
        topo.push(v);
      }
    };

    build_topo(this);

    // 假设当前节点为标量 Loss，初始化梯度为 1.0
    this.grad.fill(1.0);

    for (let i = topo.length - 1; i >= 0; i--) {
      topo[i]._backward();
    }
  }
}

export function matmul(A: Tensor, B: Tensor): Tensor {
  const K = A.shape[A.shape.length - 1];
  const M = A.shape[A.shape.length - 2];
  const N = B.shape[B.shape.length - 1];

  const batchDimsA = A.shape.slice(0, A.shape.length - 2);
  const batchDimsB = B.shape.slice(0, B.shape.length - 2);
  
  const batchSizeA = batchDimsA.reduce((a, b) => a * b, 1);
  const batchSizeB = batchDimsB.reduce((a, b) => a * b, 1);
  
  const resultShape = [...batchDimsA, M, N];
  const out = Tensor.zeros(resultShape);

  const strideA = M * K;
  const strideB = K * N;
  const strideC = M * N;

  for (let b = 0; b < batchSizeA; b++) {
    const b_idx_B = batchSizeB === 1 ? 0 : b;
    for (let i = 0; i < M; i++) {
      for (let j = 0; j < N; j++) {
        let sum = 0;
        for (let k = 0; k < K; k++) {
          sum += A.data[b * strideA + i * K + k] * B.data[b_idx_B * strideB + k * N + j];
        }
        out.data[b * strideC + i * N + j] = sum;
      }
    }
  }

  out._prev = [A, B];
  out._backward = () => {
    for (let b = 0; b < batchSizeA; b++) {
      const b_idx_B = batchSizeB === 1 ? 0 : b;
      for (let i = 0; i < M; i++) {
        for (let j = 0; j < N; j++) {
          const dC_val = out.grad[b * strideC + i * N + j];
          for (let k = 0; k < K; k++) {
            A.grad[b * strideA + i * K + k] += dC_val * B.data[b_idx_B * strideB + k * N + j];
            B.grad[b_idx_B * strideB + k * N + j] += A.data[b * strideA + i * K + k] * dC_val;
          }
        }
      }
    }
  };

  return out;
}

export function add(A: Tensor, B: Tensor): Tensor {
  const out = Tensor.zeros(A.shape);
  
  if (A.size === B.size) {
    for (let i = 0; i < A.size; i++) out.data[i] = A.data[i] + B.data[i];
    out._prev = [A, B];
    out._backward = () => {
      for (let i = 0; i < A.size; i++) {
        A.grad[i] += out.grad[i];
        B.grad[i] += out.grad[i];
      }
    };
  } else if (B.shape.length === 1 && B.shape[0] === A.shape[A.shape.length - 1]) {
    const innerDim = B.shape[0];
    for (let i = 0; i < A.size; i++) {
      out.data[i] = A.data[i] + B.data[i % innerDim];
    }
    out._prev = [A, B];
    out._backward = () => {
      for (let i = 0; i < A.size; i++) {
        A.grad[i] += out.grad[i];
        B.grad[i % innerDim] += out.grad[i];
      }
    };
  } else if (B.shape.length === 4 && A.shape.length === 4) { // Mask Add
    const seq1 = A.shape[2];
    const seq2 = A.shape[3];
    const bA = A.shape[0];
    const hA = A.shape[1];
    for (let b = 0; b < bA; b++) {
      for (let h = 0; h < hA; h++) {
        for (let s1 = 0; s1 < seq1; s1++) {
          for (let s2 = 0; s2 < seq2; s2++) {
             const idxA = b * (hA * seq1 * seq2) + h * (seq1 * seq2) + s1 * seq2 + s2;
             const idxB = s1 * seq2 + s2;
             out.data[idxA] = A.data[idxA] + B.data[idxB];
          }
        }
      }
    }
    out._prev = [A]; // Mask usually doesn't need gradients
    out._backward = () => {
      for (let i = 0; i < A.size; i++) {
        A.grad[i] += out.grad[i];
      }
    };
  } else {
    throw new Error(`Shape mismatch for add: ${A.shape} and ${B.shape}`);
  }
  return out;
}

export function mul_scalar(A: Tensor, val: number): Tensor {
  const out = Tensor.zeros(A.shape);
  for (let i = 0; i < A.size; i++) out.data[i] = A.data[i] * val;
  out._prev = [A];
  out._backward = () => {
    for (let i = 0; i < A.size; i++) {
      A.grad[i] += out.grad[i] * val;
    }
  };
  return out;
}

export function transpose(A: Tensor, dim1: number, dim2: number): Tensor {
  if (dim1 < 0) dim1 += A.shape.length;
  if (dim2 < 0) dim2 += A.shape.length;

  const newShape = [...A.shape];
  const temp = newShape[dim1];
  newShape[dim1] = newShape[dim2];
  newShape[dim2] = temp;

  const out = Tensor.zeros(newShape);

  function iterate(currDim: number, indices: number[]) {
    if (currDim === A.shape.length) {
      const oldIdx = A.index(indices);
      const newIndices = [...indices];
      const t = newIndices[dim1];
      newIndices[dim1] = newIndices[dim2];
      newIndices[dim2] = t;
      const newIdx = out.index(newIndices);
      out.data[newIdx] = A.data[oldIdx];
      return;
    }
    for (let i = 0; i < A.shape[currDim]; i++) {
      indices.push(i);
      iterate(currDim + 1, indices);
      indices.pop();
    }
  }
  iterate(0, []);

  out._prev = [A];
  out._backward = () => {
    function iterate_bw(currDim: number, indices: number[]) {
      if (currDim === A.shape.length) {
        const oldIdx = A.index(indices);
        const newIndices = [...indices];
        const t = newIndices[dim1];
        newIndices[dim1] = newIndices[dim2];
        newIndices[dim2] = t;
        const newIdx = out.index(newIndices);
        A.grad[oldIdx] += out.grad[newIdx];
        return;
      }
      for (let i = 0; i < A.shape[currDim]; i++) {
        indices.push(i);
        iterate_bw(currDim + 1, indices);
        indices.pop();
      }
    }
    iterate_bw(0, []);
  };
  return out;
}

export function softmax(A: Tensor): Tensor {
  const out = Tensor.zeros(A.shape);
  const innerDim = A.shape[A.shape.length - 1];
  const outerDim = A.size / innerDim;

  for (let i = 0; i < outerDim; i++) {
    let max = -Infinity;
    for (let j = 0; j < innerDim; j++) {
      const val = A.data[i * innerDim + j];
      if (val > max) max = val;
    }
    let sum = 0;
    for (let j = 0; j < innerDim; j++) {
      const exp = Math.exp(A.data[i * innerDim + j] - max);
      out.data[i * innerDim + j] = exp;
      sum += exp;
    }
    for (let j = 0; j < innerDim; j++) {
      out.data[i * innerDim + j] /= sum;
    }
  }

  out._prev = [A];
  out._backward = () => {
    for (let i = 0; i < outerDim; i++) {
      let sum_grad_out = 0;
      for (let j = 0; j < innerDim; j++) {
        sum_grad_out += out.grad[i * innerDim + j] * out.data[i * innerDim + j];
      }
      for (let j = 0; j < innerDim; j++) {
        const s = out.data[i * innerDim + j];
        A.grad[i * innerDim + j] += s * (out.grad[i * innerDim + j] - sum_grad_out);
      }
    }
  };
  return out;
}

export function relu(A: Tensor): Tensor {
  const out = Tensor.zeros(A.shape);
  for (let i = 0; i < A.size; i++) {
    out.data[i] = Math.max(0, A.data[i]);
  }
  out._prev = [A];
  out._backward = () => {
    for (let i = 0; i < A.size; i++) {
      A.grad[i] += (out.data[i] > 0 ? 1 : 0) * out.grad[i];
    }
  };
  return out;
}
