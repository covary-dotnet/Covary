using Covary.Numerics.Calculus;
using Covary.Numerics.Regression;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

/// <summary>The parameters are chosen first, and the points lie on the curve.</summary>
internal sealed class NonlinearRegressions : IArea
{
    public string Name => "Nonlinear regression";

    public IEnumerable<Question> Questions()
    {
        var random = new Random(1);
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7];
        double Near(double value) => value * (0.85 + 0.3 * random.NextDouble());

        for (var i = 0; i < 100; i++)
        {
            var unit = new[] { 1, 1, 1e-6, 1e6 }[random.Next(4)];
            var constant = new[] { 0, 1, 1e4, 1e8 }[random.Next(4)] * unit;
            var (a, b) = (random.Next(1, 9) * unit, random.Next(1, 9) / 4.0);
            double[] known = [a, b], start = [Near(a), Near(b)];

            yield return Ask(
                new { x, y = x.Select(v => a * (v - b) + constant).ToArray(), constant, start },
                q => NonlinearRegression.Fit(q.x, q.y, (x, p) => p[0] * (x - p[1]) + q.constant, q.start).Parameters,
                known, within: 1e-5);
            yield return Ask(
                new { x, y = x.Select(v => a * Math.Exp(-b * v) + constant).ToArray(), constant, start },
                q => NonlinearRegression.Fit(
                    q.x, q.y, (x, p) => p[0] * Dual.Exp(-p[1] * x) + q.constant, q.start).Parameters,
                known, within: 1e-5);
            yield return Ask(
                new { x, y = x.Select(v => a * v / (b + v) + constant).ToArray(), constant, start },
                q => NonlinearRegression.Fit(
                    q.x, q.y, (x, p) => p[0] * x / (p[1] + x) + q.constant, q.start).Parameters,
                known, within: 1e-5);

            // every y is the same, so any rate fits
            yield return Ask(
                new { x, y = x.Select(_ => constant).ToArray(), constant, start },
                q => NonlinearRegression.Fit(
                    q.x, q.y, (x, p) => p[0] * Dual.Exp(-p[1] * x) + q.constant, q.start).Parameters,
                known: NoAnswer);
        }

        // down to 0 at a corner, and flat from there. The corner lies on a point, or between two
        var corners =
            from corner in new[] { 2, 3, 4, 2.5, 3.3 }
            from slope in new[] { 1e-3, 1, 2, 5, 1e3 }
            from off in new[] { -0.3, 0.1, 0.3 }
            select (corner, slope, off);
        foreach (var (corner, slope, off) in corners)
        {
            double[] y = [.. x.Select(v => slope * Math.Max(0, corner - v))];
            var fit = new
            {
                x,
                y,
                errors = y.Select(v => slope / 10 + v / 10).ToArray(),
                start = new[] { slope / 2, corner + off },
            };
            yield return Ask(
                fit,
                q => NonlinearRegression.Fit(
                    q.x, q.y, q.errors, (x, p) => x < p[1] ? p[0] * (p[1] - x) : 0 * p[0], q.start).Parameters,
                known: new[] { slope, corner }, within: 1e-6);

            // down and up again
            double[] v = [.. x.Select(value => slope * Math.Abs(corner - value))];
            yield return Ask(
                new { x, y = v, errors = v.Select(value => slope / 10 + value / 10).ToArray(), fit.start },
                q => NonlinearRegression.Fit(
                    q.x, q.y, q.errors, (x, p) => p[0] * Dual.Abs(x - p[1]), q.start).Parameters,
                known: new[] { slope, corner }, within: 1e-6);
        }

        // 2 exp(-30) is lost beside 10,000, so any rate above 30 fits
        foreach (var rate in new double[] { 10, 20, 30, 40, 50 })
            foreach (var constant in new double[] { 1, 1e4 })
            {
                yield return Ask(
                    new
                    {
                        x,
                        y = x.Select(v => 2 * Math.Exp(-rate * v) + constant).ToArray(),
                        constant,
                        start = new[] { 2, rate },
                    },
                    q => NonlinearRegression.Fit(
                        q.x, q.y, (x, p) => p[0] * Dual.Exp(-p[1] * x) + q.constant, q.start).Parameters,
                    known: 2 * Math.Exp(-rate) < 1e-16 * constant ? NoAnswer : null);
            }

        // a parabola worked out in float, far from x = 0, where its steps hide what the parameters do
        foreach (var far in new double[] { 0, 30, 300, 3000 })
        {
            yield return Ask(
                new { x = x.Select(v => v + far).ToArray(), start = new[] { 2.1, -3.01, 0.51 } },
                q => NonlinearRegression.Fit(
                    q.x, q.x.Select(x => (double)(float)(2 - 3 * x + 0.5 * x * x)).ToArray(),
                    (x, p) => (p[0] + p[1] * x + p[2] * x * x) is var y ? y + ((float)y.Value - y.Value) : 0,
                    q.start).Parameters,
                known: new[] { 2, -3, 0.5 }, within: 0.1);
        }
    }
}
