# 05 · Scaling Law 拟合：方程、方法与可复现性

## 1. 本质

Scaling Law 拟合的本质：用**小规模实验的 loss** 去 extrapolate（外推）到大规模训练的预期表现。
但 **拟合方式本身会显著影响结论**。

ICLR 2025 的综述指出：超过 50 篇相关论文中，45 篇使用幂律（power law）量化趋势，但大多数**未报告复现所需的关键细节**
——包括拟合的具体方程形式、训练配置、优化方法等。这些因素的变化可能导致关于“最优 token 与参数比”等问题的结论出现分歧。

## 2. 实操建议

- **明确记录拟合方程**，例如：
  - 单变量：`L(N) = a · N^(-α) + c`
  - 联合（Zhang et al. 2022）：`L(N, D) = E + A / N^α + B / D^β`
- **控制变量**：固定架构、优化器、学习率调度，只改变规模
- **预算效率**：SL² 方法提出用不确定性感知的主动实验选择，仅用约 **10%** 的总训练预算就能接近全量拟合的效果

## 3. 本仓库实现（`python/llm_stack/scaling_law.py`）

### 单变量 `fit_power_law(N, loss) -> PowerLawFit(a, alpha, c, rmse)`

- 对固定的 `α`，模型对 `(a, c)` 是**线性**的：`L = a · x + c`（`x = N^(-α)`），直接最小二乘
- 对 `α` 做一维网格搜索（1500 点）+ 最优解附近局部细化（401 点），约束 `a > 0, c >= 0`
- 输出 `rmse`，并在测试中用已知参数 `(a=400, α=0.34, c=1.69)` 的合成数据验证能把参数恢复到 < 1% 误差

### 联合 `fit_joint_scaling(N, D, loss) -> JointScalingFit(e, a, alpha, b, beta, rmse)`

- 给定 `(α, β)`，对 `(E, A, B)` 线性最小二乘
- 对 `(α, β)` 做 40×40 粗网格 + 局部细化，约束 `A,B > 0, E >= 0`
- 测试中合成数据 `E=1.69, A=406.4, α=0.34, B=410.7, β=0.28`，恢复误差 `< 5%`

### 最优分配示意 `optimal_n_d_allocation(compute_flops, fit)`

约束 `C ≈ 6ND` 下最小化 `L(N, D)`，拉格朗日条件 `α·A·N^(-α) = β·B·D^(-β)`，
对 `log N` 做二分求根得到 `(N*, D*)`，`D*/N*` 即最优 token 与参数比（Chinchilla 约 20）。

测试还带有小噪声鲁棒性测试（相对误差 < 5e-3）与外推单调性检查（更大的 N 必须给出更低的预测 loss）。

### C#（.NET 8）：`csharp/src/ScalingLaw.cs` + `csharp/src/Program.cs`

- `PowerLawFitter.Fit(n, loss)`：与 Python `fit_power_law` 同算法（固定 alpha 时 2×2 正规方程最小二乘，
  alpha 1500 点网格 + 局部 401 点细化，约束 `a > 0, c >= 0`）
- `Program.cs` 是无第三方依赖的自检入口：恢复已知参数、确定性 LCG + Box-Muller 噪声鲁棒性、非法输入抛 `ArgumentException`
- CI 用 `scripts/build_csharp.sh`（`dotnet build -c Release` + `dotnet run --no-build`）编译并运行

## 4. 工程提示与踩坑

- **`c`（不可约损失 E）不能为负**：不加约束时有限样本的拟合可能给出负的 `c`，外推会得出荒谬结论
- **别在 log-loss 上拟合幂律**：常见错误。`log(aN^-α + c)` 不是线性函数；要么拟合 `L` 本身（本实现），要么在 `c` 很大时近似处理并记录假设
- **数据点覆盖范围决定外推可信度**：拟合只应外推 1-2 个数量级；超过就要标注不确定性
- **记录一切**：架构、优化器、学习率调度、tokenizer、数据配比、拟合代码版本与随机种子
- 工业界常用的 scaling 工具（Chinchilla 的 `scaling_laws`、Besiroglu 的复现）都在 `third_party/llm-foundry` 里有讨论和引用

## 5. 可操作入口

```bash
cd python
pytest -q tests/test_scaling_law.py -v
python -c "
import numpy as np
from llm_stack.scaling_law import fit_power_law
n = np.logspace(7, 11, 12)
loss = 400 * n**-0.34 + 1.69
print(fit_power_law(n, loss))"
```

上游参考：`third_party/llm-from-scratch`（21 个训练点拟合 L(N,D)）、`third_party/llm-foundry`（FLOPs 预算、Chinchilla/Besiroglu 缩放律）。