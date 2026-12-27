using LlmStack.ScalingLaw;

// C# 自检入口（无第三方测试框架依赖）：dotnet run -c Release
int checks = 0;
int failures = 0;

void Check(bool condition, string message)
{
    checks++;
    if (!condition)
    {
        failures++;
        Console.Error.WriteLine($"[FAIL] {message}");
    }
}

double[] LogSpace(double start, double end, int count)
{
    var arr = new double[count];
    for (int i = 0; i < count; i++)
    {
        double t = count == 1 ? 0.0 : (double)i / (count - 1);
        arr[i] = Math.Pow(10.0, start + (end - start) * t);
    }
    return arr;
}

// ---- 1. 无噪声合成数据：恢复已知参数 ----
{
    const double aTrue = 400.0, alphaTrue = 0.34, cTrue = 1.69;
    double[] n = LogSpace(7, 11, 12);
    double[] loss = n.Select(x => aTrue * Math.Pow(x, -alphaTrue) + cTrue).ToArray();
    PowerLawFit fit = PowerLawFitter.Fit(n, loss);
    Console.WriteLine($"[fit] a={fit.A:F3} alpha={fit.Alpha:F6} c={fit.C:F4} rmse={fit.Rmse:E3}");

    Check(fit.Rmse < 1e-4, $"exact fit rmse too large: {fit.Rmse}");
    Check(Math.Abs(fit.Alpha - alphaTrue) < 0.01, $"alpha not recovered: {fit.Alpha}");
    Check(Math.Abs(fit.A - aTrue) / aTrue < 0.05, $"a not recovered: {fit.A}");
    Check(Math.Abs(fit.C - cTrue) < 0.05, $"c not recovered: {fit.C}");
    Check(fit.Predict(10.0 * n[^1]) < fit.Predict(n[^1]), "extrapolation must be monotonically decreasing");
    Check(fit.Predict(1e15) > 0.5 * cTrue, "extrapolation must stay above the irreducible loss");
}

// ---- 2. 小噪声鲁棒性（确定性 LCG + Box-Muller） ----
{
    double[] n = LogSpace(6, 10, 20);
    ulong state = 123456789UL;
    double NextUniform()
    {
        state = state * 6364136223846793005UL + 1442695040888963407UL;
        return ((state >> 11) + 1) / (double)(1UL << 53);
    }
    double NextGaussian()
    {
        double u1 = NextUniform();
        double u2 = NextUniform();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    const double aTrue = 100.0, alphaTrue = 0.28, cTrue = 2.0;
    double[] loss = n.Select(x => aTrue * Math.Pow(x, -alphaTrue) + cTrue + 1e-3 * NextGaussian()).ToArray();
    PowerLawFit fit = PowerLawFitter.Fit(n, loss);
    Check(Math.Abs(fit.Alpha - alphaTrue) < 0.03, $"noisy alpha off: {fit.Alpha}");
    Check(fit.Rmse < 5e-3, $"noisy rmse too large: {fit.Rmse}");
}

// ---- 3. 非法输入应抛出 ArgumentException ----
{
    bool threw = false;
    try
    {
        PowerLawFitter.Fit(new[] { 1.0, 2.0 }, new[] { 1.0, 0.5 });
    }
    catch (ArgumentException)
    {
        threw = true;
    }
    Check(threw, "fewer than 3 points should throw ArgumentException");

    threw = false;
    try
    {
        PowerLawFitter.Fit(new[] { 1.0, -2.0, 3.0 }, new[] { 1.0, 0.5, 0.2 });
    }
    catch (ArgumentException)
    {
        threw = true;
    }
    Check(threw, "non-positive N should throw ArgumentException");
}

Console.WriteLine($"csharp scaling_law: {checks} checks, {failures} failures");
return failures == 0 ? 0 : 1;