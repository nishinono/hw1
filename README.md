# hw1
ReLU常见变体
1. Leaky ReLU
- 定义：
  f(x) = x,           x > 0
       = αx,          x <= 0    （α 为很小常数，如 0.01）
- 作用：给负半轴保留小梯度，缓解死神经元。

2. PReLU (Parametric ReLU)
- 定义：
  f(x) = x,           x > 0
       = ax,          x <= 0    （a 为可学习参数）
- 作用：让负半轴斜率由数据学习，表达力更强。

3. RReLU (Randomized ReLU)
- 训练时：
  α ~ Uniform(l, u)
  f(x) = x,           x > 0
       = αx,          x <= 0
- 测试时：用 α 的期望值
- 作用：带一点随机正则化，可能提升泛化。

4. ReLU6
- 定义：f(x) = min(max(0, x), 6)
- 作用：对输出加上界，常用于移动端/量化网络（数值范围更可控）。

5. ELU (Exponential Linear Unit)
- 定义：
  f(x) = x,                    x > 0
       = α (exp(x) - 1),       x <= 0
- 作用：负半轴输出为负，有助于输出均值更接近 0；负半轴是平滑的。

6. SELU (Scaled ELU)
- 定义：
  f(x) = λx,                           x > 0
       = λ α (exp(x) - 1),             x <= 0
- 作用：在特定网络设置下可带来自归一化（self-normalizing）效果。

7. Softplus（平滑版 ReLU）
- 定义：f(x) = ln(1 + exp(x))
- 作用：ReLU 的平滑近似，处处可导，但计算比 ReLU 贵。


其他激活函数

A. GELU（Transformer 中常用）
- 精确形式：f(x) = x * Φ(x)    （Φ 为标准高斯分布 CDF）
- 常用近似：
  f(x) ≈ 0.5x * [ 1 + tanh( sqrt(2/π) * (x + 0.044715 x^3 ) ) ]
- 特点：平滑、效果好，常见于 BERT 等模型。

B. Swish / SiLU
- 定义：f(x) = x * σ(x)    （σ 为 sigmoid）
- 特点：平滑、非单调；在很多 CNN/检测网络里表现不错。

C. Mish
- 定义：f(x) = x * tanh( ln(1 + exp(x)) )
- 特点：平滑、非单调；有时能提升效果，但计算更贵。

D. Softsign
- 定义：f(x) = x / (1 + |x|)
- 特点：类似 tanh，但饱和更“慢”。

E. Hard-Swish（移动端常用近似）
- 定义：h-swish(x) = x * ReLU6(x + 3) / 6
- 特点：近似 swish，计算更便宜，适合轻量模型。

F. Maxout
- 定义：f(x) = max_i (w_i^T x + b_i)
- 特点：表达能力强，但参数量更大（相当于多条线性函数取最大）。
