using System.Runtime.CompilerServices;
using Covary.Numerics.Distributions;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

/// <summary>Both ends and the middle. The right answer is given where there is a formula for it.</summary>
internal sealed class Distributions : IArea
{
    private static readonly double[] Small = [0, 1e-300, 1e-20, 1e-6, 0.01];
    private static readonly double[] Points = [.. Small, 0.3, 0.5, 1, 2, 3.7, 10, 50, 1e3, 1e6, double.NaN];
    private static readonly double[] BothSides = [.. Points.Select(x => -x), .. Points];

    public string Name => "Distributions";

    public IEnumerable<Question> Questions() =>
    [
        .. Ends(BothSides, () => Normal.FromStandardDeviation(0, 1)),
        .. Ends(BothSides, () => Normal.FromStandardDeviation(1e6, 1e-3)),
        .. Ends(BothSides, () => new StudentT(1), below: x => Math.Atan2(1, -x) / Math.PI),
        .. Ends(BothSides, () => new StudentT(3)),
        .. Ends(BothSides, () => new StudentT(1e6)),
        .. Ends(BothSides, () => new Laplace(0, 1), below: x => x < 0 ? Math.Exp(x) / 2 : 1 - Math.Exp(-x) / 2),
        .. Ends(BothSides, () => new Logistic(0, 1), below: x => 1 / (1 + Math.Exp(-x))),
        .. Ends(BothSides, () => new Cauchy(0, 1)),
        .. Ends(BothSides, () => new GeneralizedExtremeValue(0, 1, 0), below: x => Math.Exp(-Math.Exp(-x))),
        .. Ends(BothSides, () => new GeneralizedExtremeValue(0, 1, 0.3)),
        .. Ends(BothSides, () => new GeneralizedExtremeValue(0, 1, -1e-9)),
        .. Ends(Points, () => new Exponential(2), below: x => OneMinusExp(2 * x)),
        .. Ends(Points, () => new Gamma(1, 2), below: x => OneMinusExp(2 * x)),
        .. Ends(Points, () => new Gamma(1e-3, 1)),
        .. Ends(Points, () => new Gamma(1e4, 1e2)),
        .. Ends(Points, () => new ChiSquared(1)),
        .. Ends(Points, () => new ChiSquared(300)),
        .. Ends(Points, () => new FisherF(2, 5)),
        .. Ends(Points, () => new FisherF(1, 1e6)),
        .. Ends(Points, () => new Weibull(2, 3)),
        .. Ends(Points, () => new LogNormal(Normal.FromStandardDeviation(0, 1))),
        .. Ends(Points, () => new InverseGaussian(1, 0.1)),
        .. Ends(Points, () => new Pareto(1, 2), below: x => x < 2 ? 0 : 1 - 2 / x),
        .. Ends(Points, () => new GeneralizedPareto(0, 1, 0), below: x => OneMinusExp(x)),
        .. Ends(Points, () => new GeneralizedPareto(0, 1, -0.5)),
        .. Ends(Points, () => new GeneralizedPareto(0, 1, 1e-9)),
        .. Ends(Points, () => new Triangular(0, 0, 1)),
        .. Ends(Points, () => new Beta(1, 1), below: x => Math.Min(x, 1)),
        .. Ends(Points, () => new Beta(1e-3, 2)),
        .. Ends(Points, () => new Beta(500, 700)),
        .. Counts(),
        .. CountQuantiles(),
        .. WeibullTail(),
    ];

    private static IEnumerable<Question> Ends(
        double[] points, Func<IContinuousDistribution> make, Func<double, double>? below = null,
        [CallerArgumentExpression(nameof(make))] string code = "")
    {
        code = "q => " + code["() => ".Length..];
        foreach (var x in points)
        {
            object? known = below is null || double.IsNaN(x) ? null : below(x);
            yield return Ask(new { x }, q => make().Density(q.x), code: code + ".Density(q.x)");
            yield return Ask(new { x }, q => make().LogDensity(q.x), code: code + ".LogDensity(q.x)");
            yield return Ask(
                new { x }, q => make().CumulativeProbability(q.x), known, code: code + ".CumulativeProbability(q.x)");
            yield return Ask(new { x }, q => make().ProbabilityAbove(q.x), code: code + ".ProbabilityAbove(q.x)");
        }

        foreach (var p in new[] { 0, 1e-300, 1e-20, 1e-6, 0.01, 0.3, 0.5, 0.9, 1 - 1e-6, 1 - 1e-15, 1 })
        {
            yield return Ask(new { p }, q => make().Quantile(q.p), code: code + ".Quantile(q.p)");
        }
    }

    /// <summary>1 - exp(-y), also for a tiny y, where double.ExpM1 loses its digits.</summary>
    private static double OneMinusExp(double y) => 2 * Math.Tanh(y / 2) / (1 + Math.Tanh(y / 2));

    private static IEnumerable<Question> Counts()
    {
        var grid =
            from n in new[] { 1, 10, 1000, 1_000_000 }
            from p in new[] { 0, 1e-9, 0.01, 0.5, 0.999, 1 }
            from share in new[] { 0, 0.01, 0.5, 0.9, 1 }
            select (n, p, share);
        foreach (var (n, p, share) in grid)
        {
            var k = (int)(n * share);
            yield return Ask(new { n, p, k }, q => new Binomial(q.n, q.p).LogProbability(q.k));
            yield return Ask(new { n, p, k }, q => new Binomial(q.n, q.p).CumulativeProbability(q.k));
            yield return Ask(new { n, p, k }, q => new Binomial(q.n, q.p).ProbabilityAbove(q.k));
            yield return Ask(new { mean = n * p, k }, q => new Poisson(q.mean).LogProbability(q.k));
            yield return Ask(new { mean = n * p, k }, q => new Poisson(q.mean).CumulativeProbability(q.k));
            yield return Ask(new { mean = n * p, k }, q => new Poisson(q.mean).ProbabilityAbove(q.k));
        }
    }

    private static IEnumerable<Question> CountQuantiles()
    {
        // a cumulative probability this close to 1 has lost its digits. The last p is the largest double below 1
        double[] low = [1e-9, 0.02, 0.3, 0.5, 0.9];
        double[] high = [0.9999999, 1 - 1e-9, 1 - 1e-12, 1 - 1e-14, 1 - 1e-15, 1 - 3e-16, Math.BitDecrement(1)];
        foreach (var p in low.Concat(high))
            foreach (var size in new[] { 3, 100, 10_000, 1_000_000 })
            {
                yield return Ask(new { p, size }, q => new Binomial(q.size, 0.5).Quantile(q.p));
                yield return Ask(new { p, size }, q => new Binomial(q.size, 0.01).Quantile(q.p));
                yield return Ask(new { p, size }, q => new Poisson(q.size).Quantile(q.p));
                yield return Ask(
                    new { p, size }, q => NegativeBinomial.CountingFailures(2.5, 10 / (q.size + 10.0)).Quantile(q.p));

                // the first k with (1 - 1 / size)^k at most 1 - p. None of these powers is 1 - p itself
                var success = 1.0 / size;
                yield return Ask(
                    new { p, success }, q => Geometric.CountingTrials(q.success).Quantile(q.p),
                    known: Math.Max(1, Math.Ceiling(Math.Log(1 - p) / LogOnePlus(-success))));

                // these two add up one count after another, which takes long for a million
                if (size > 10_000) continue;
                yield return Ask(new { p, size }, q => new Hypergeometric(2 * q.size, q.size, q.size).Quantile(q.p));
                yield return Ask(new { p, size }, q => new BetaBinomial(q.size, new Beta(2, 3)).Quantile(q.p));
            }
    }

    private static IEnumerable<Question> WeibullTail()
    {
        // P(X > x) = exp(-power), where power = (x / scale)^shape. A power of 20 gives 2e-9, and 690 gives 1e-300
        foreach (var shape in new[] { 0.5, 2, 30, 1e3, 1e6 })
            foreach (var scale in new[] { 1e-6, 3, 1e6 })
                foreach (var power in new double[] { 20, 50, 200, 690 })
                {
                    // x rounds, and a large shape multiplies that. So work out the power again, from x - scale, which
                    // does not round close to the scale
                    var x = scale * Math.Pow(power, 1 / shape);
                    var logScaled = shape < 100 ? Math.Log(x / scale) : LogOnePlus((x - scale) / scale);
                    var exact = Math.Exp(shape * logScaled);

                    // exp(-690) loses 3 of the 14 digits or so that the power has. A log keeps them
                    yield return Ask(
                        new { shape, scale, x }, q => new Weibull(q.shape, q.scale).ProbabilityAbove(q.x),
                        known: Math.Exp(-exact), within: 1e-10);
                    yield return Ask(
                        new { shape, scale, x }, q => new Weibull(q.shape, q.scale).LogDensity(q.x),
                        known: Math.Log(shape / scale) + (shape - 1) * logScaled - exact, within: 1e-11);
                }
    }

    /// <summary>log(1 + y) = y - y^2 / 2 + y^3 / 3 - ... for a tiny y, where 1 + y would round it.</summary>
    private static double LogOnePlus(double y) =>
        Math.Abs(y) > 0.01 ? Math.Log(1 + y) : Enumerable.Range(1, 10).Sum(k => -Math.Pow(-y, k) / k);
}
