namespace LlmStack.ScalingLaw;

/// <summary>幂律拟合结果：L(N) = A * N^(-Alpha) + C。</summary>
public sealed record PowerLawFit(double A, double Alpha, double C, double Rmse)
{
    public double Predict(double n) => A * Math.Pow(n, -Alpha) + C;
}

/// <summary>
/// Scaling Law 幂律拟合（C# 移植自 python/llm_stack/scaling_law.py 的 fit_power_law）。
/// 对固定 alpha，模型 L = a * x + c（x = N^(-alpha)）是线性的，用 2x2 正规方程最小二乘求解；
/// 对 alpha 做网格搜索（1500 点）+ 最优解附近局部细化（401 点），约束 a &gt; 0 且 c &gt;= 0。
/// </summary>
public static class PowerLawFitter
{
    public static PowerLawFit Fit(IReadOnlyList<double> n, IReadOnlyList<double> loss, int alphaGridPoints = 1500)
    {
        if (n.Count != loss.Count || n.Count < 3)
        {
            throw new ArgumentException("need at least 3 (N, L) pairs with matching lengths");
        }
        for (int i = 0; i < n.Count; i++)
        {
            if (!(n[i] > 0))
            {
                throw new ArgumentException("N must be positive");
            }
        }
        if (alphaGridPoints < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(alphaGridPoints), "need at least 2 grid points");
        }

        const double alphaMin = 0.01;
        const double alphaMax = 1.5;
        double bestRmse = double.PositiveInfinity;
        PowerLawFit? best = null;

        double step = (alphaMax - alphaMin) / (alphaGridPoints - 1);
        for (int k = 0; k < alphaGridPoints; k++)
        {
            double alpha = alphaMin + step * k;
            if (TryFitAtAlpha(n, loss, alpha, out PowerLawFit candidate) && candidate.Rmse < bestRmse)
            {
                bestRmse = candidate.Rmse;
                best = candidate;
            }
        }
        if (best is null)
        {
            throw new InvalidOperationException("no valid (a>0, c>=0) fit found; check the data");
        }

        // 局部细化：在最优 alpha 附近 ±10*step 范围内再做 401 点搜索
        double center = best.Alpha;
        for (int k = 0; k < 401; k++)
        {
            double alpha = center + (k - 200) * (10.0 * step / 200.0);
            if (alpha <= 1e-4)
            {
                continue;
            }
            if (TryFitAtAlpha(n, loss, alpha, out PowerLawFit candidate) && candidate.Rmse < bestRmse)
            {
                bestRmse = candidate.Rmse;
                best = candidate;
            }
        }
        return best;
    }

    private static bool TryFitAtAlpha(
        IReadOnlyList<double> n,
        IReadOnlyList<double> loss,
        double alpha,
        out PowerLawFit fit)
    {
        fit = null!;
        int m = n.Count;
        double sxx = 0.0, sx = 0.0, sxy = 0.0, sy = 0.0;
        for (int i = 0; i < m; i++)
        {
            double x = Math.Pow(n[i], -alpha);
            double y = loss[i];
            sxx += x * x;
            sx += x;
            sxy += x * y;
            sy += y;
        }
        double det = sxx * m - sx * sx;
        if (Math.Abs(det) < 1e-300)
        {
            return false;
        }
        double a = (sxy * m - sx * sy) / det;
        double c = (sxx * sy - sx * sxy) / det;
        if (a <= 0.0 || c < 0.0)
        {
            return false;
        }

        double sse = 0.0;
        for (int i = 0; i < m; i++)
        {
            double pred = a * Math.Pow(n[i], -alpha) + c;
            double r = loss[i] - pred;
            sse += r * r;
        }
        fit = new PowerLawFit(a, alpha, c, Math.Sqrt(sse / m));
        return true;
    }
}