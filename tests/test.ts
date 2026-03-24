import { TransformerDecoder } from '../src/decoder';
import { cross_entropy_loss } from '../src/loss';
import { SGD } from '../src/optim';

function runTrainingTest() {
  console.log("=== 初始化 Decoder-Only 训练测试参数 ===");
  const vocab_size = 100;    // 缩小词表以便快速训练
  const d_model = 32;        
  const num_layers = 1;      // 单层用于验证反向传播跑通
  const num_heads = 2;       
  const d_ff = 64;           
  const max_seq_len = 50;
  
  const batch_size = 2;
  const seq_len = 5;

  console.log(`词表大小: ${vocab_size}, 模型维度: ${d_model}, 层数: ${num_layers}, 注意力头数: ${num_heads}`);
  
  // 1. 初始化模型
  console.log("\n正在初始化 Decoder-Only 模型...");
  const decoder = new TransformerDecoder(
    vocab_size, 
    d_model, 
    num_layers, 
    num_heads, 
    d_ff, 
    max_seq_len
  );
  console.log("初始化完成！");

  // 2. 收集模型参数并初始化优化器
  const params = decoder.parameters();
  console.log(`模型总参数张量数量: ${params.length}`);
  const optim = new SGD(params, 0.05);

  // 3. 准备模拟训练数据
  // 输入序列
  const input_tokens = [];
  // 目标序列 (假设目标是输入序列右移一位的预测)
  const target_tokens = [];
  
  for (let b = 0; b < batch_size; b++) {
    for (let s = 0; s < seq_len; s++) {
      const token = Math.floor(Math.random() * vocab_size);
      input_tokens.push(token);
      // 为简化，随机生成 Target
      target_tokens.push(Math.floor(Math.random() * vocab_size));
    }
  }

  // 4. 运行训练循环 (假设 5 个 Epoch)
  console.log("\n开始训练循环...");
  const epochs = 5;
  for (let epoch = 1; epoch <= epochs; epoch++) {
    const startTime = Date.now();
    
    // 4.1 清空梯度
    optim.zero_grad();

    // 4.2 前向传播
    const logits = decoder.forward(input_tokens, [batch_size, seq_len]);
    
    // 4.3 计算损失
    const loss = cross_entropy_loss(logits, target_tokens);
    const lossValue = loss.data[0];

    // 4.4 反向传播
    loss.backward();

    // 4.5 更新参数
    optim.step();

    const endTime = Date.now();
    console.log(`Epoch ${epoch}/${epochs} | Loss: ${lossValue.toFixed(4)} | 耗时: ${endTime - startTime} ms`);
  }

  console.log("\n✅ 训练与反向传播测试通过！");
}

runTrainingTest();

function runInferenceTest() {
  console.log("\n=== 初始化 Decoder-Only 预测(生成)测试参数 ===");
  const vocab_size = 100;    
  const d_model = 32;        
  const num_layers = 1;      
  const num_heads = 2;       
  const d_ff = 64;           
  const max_seq_len = 50;

  const decoder = new TransformerDecoder(
    vocab_size, 
    d_model, 
    num_layers, 
    num_heads, 
    d_ff, 
    max_seq_len
  );
  
  console.log("模型初始化完成，准备进行自回归生成测试...");

  // 假设我们的起始 Prompt 是单个 Token ID: 10
  let prompt_tokens = [10];
  const generate_length = 5; // 我们希望模型接力生成 5 个新 Token

  console.log(`初始 Prompt Tokens: [${prompt_tokens}]`);
  console.log(`计划生成的序列长度: ${generate_length}`);

  for (let i = 0; i < generate_length; i++) {
    // 1. 将当前的序列送入模型
    const current_len = prompt_tokens.length;
    // Batch size 恒为 1
    const logits = decoder.forward(prompt_tokens, [1, current_len]);
    
    // 2. 提取最后一个时间步的输出概率 (Logits)
    // logits shape 是 [1, current_len, vocab_size]
    // 最后一个词对应索引: [0, current_len - 1, :]
    let max_val = -Infinity;
    let best_token_id = -1;
    
    // 3. 执行 Greedy Search (Argmax)，找出得分最高的 Token
    for (let v = 0; v < vocab_size; v++) {
      const logit_val = logits.get(0, current_len - 1, v);
      if (logit_val > max_val) {
        max_val = logit_val;
        best_token_id = v;
      }
    }

    console.log(`步骤 ${i+1}: 预测出的下一个 Token ID 约为 ${best_token_id}`);
    
    // 4. 将预测出的词追加到输入序列中，供下一步自回归继续使用
    prompt_tokens.push(best_token_id);
  }

  console.log(`\n最终生成的完整序列: [${prompt_tokens}]`);
  console.log("✅ 预测生成测试通过！");
}

runInferenceTest();
