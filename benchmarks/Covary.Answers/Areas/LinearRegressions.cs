using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

/// <summary>Ordinary and Bayesian lines.</summary>
internal sealed class LinearRegressions : IArea
{
    public string Name => "Linear regression";

    public IEnumerable<Question> Questions()
    {
        var random = new Random(1);
        for (var i = 0; i < 400; i++)
        {
            // exact lines, with x such as a year or a time in seconds
            var n = random.Next(4, 10);
            var moved = new[] { 0, 2000, 1e6, 1.7e9 }[random.Next(4)];
            var unit = new[] { 1, 1e-6, 1e6 }[random.Next(3)];
            var (slope, intercept) = (random.Next(-5, 6), random.Next(-9, 10));
            double[] x = [.. Enumerable.Range(0, n).Select(k => (double)(k + random.Next(0, 2) * 10))];
            yield return Ask(
                new
                {
                    x = x.Select(v => v + moved).ToArray(),
                    y = x.Select(v => (intercept + slope * v) * unit).ToArray(),
                },
                q => LinearRegression.Fit(q.x, q.y).Slopes, known: slope * unit, within: 1e-6);

            // two inputs that are nearly the same, or are the same
            var own = i % 4 == 0 ? 0 : Math.ScaleB(1, -random.Next(0, 34));
            double[] second = [.. x.Select((v, k) => v + own * (k % 3))];
            yield return Ask(
                new
                {
                    x = Matrix<double>.Create(n, 2, (k, j) => j == 0 ? x[k] : second[k]),
                    y = x.Select((v, k) => 2 * v + 3 * second[k] + intercept).ToArray(),
                },
                q => LinearRegression.Fit(q.x, q.y).Slopes,
                known: own == 0 ? null : new double[] { 2, 3 }, within: 1e-3);
        }

        for (var i = 0; i < 150; i++)
        {
            var unit = new[] { 1, 1e-6, 1e6 }[random.Next(3)];
            var spread = new[] { 1e-3, 1, 1e3 }[random.Next(3)] * unit;
            double[] x = [1, 2, 3, 4, 5, 6, 7, 8];
            double[] y = [.. x.Select(v => (2 * v + (random.NextDouble() - 0.5) * (i % 5 == 0 ? 0 : 1)) * unit)];
            var prior = 2 * unit;
            foreach (var at in new[] { -100, 0, 1.9, 2, 2.1, 100 })
            {
                yield return Ask(
                    new { x, y, prior, spread, at = at * unit },
                    q => BayesianLinearRegression.Fit(q.x, q.y, Normal.FromStandardDeviation(q.prior, q.spread))
                        .Slope(0).CumulativeProbability(q.at));
            }

            foreach (var probability in new[] { 1e-12, 1e-3, 0.5, 0.999 })
            {
                yield return Ask(
                    new { x, y, prior, spread, probability },
                    q => BayesianLinearRegression.Fit(q.x, q.y, Normal.FromStandardDeviation(q.prior, q.spread))
                        .Slope(0).Quantile(q.probability));
            }

            yield return Ask(
                new { x, y, prior, spread },
                q => BayesianLinearRegression.Fit(q.x, q.y, Normal.FromStandardDeviation(q.prior, q.spread))
                    .Combination([0]).Quantile(0.5),
                known: i % 5 == 0 ? null : 0.0);
        }
    }
}
