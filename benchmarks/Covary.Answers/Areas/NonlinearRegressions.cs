using System.Runtime.CompilerServices;
using Covary.Numerics.Calculus;
using Covary.Numerics.Regression;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

/// <summary>The parameters are chosen first. The points lie on the curve, or up to 1% beside it.</summary>
internal sealed class NonlinearRegressions : IArea
{
    private sealed record Points(double[] x, double[] y, double constant, double[] start);

    public string Name => "Nonlinear regression";

    public IEnumerable<Question> Questions()
    {
        var random = new Random(1);
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7];
        double Near(double value) => value * (0.85 + 0.3 * random.NextDouble());

        for (var i = 0; i < 200; i++)
        {
            var noise = i % 2 == 0 ? 0 : 0.02;
            var unit = new[] { 1, 1, 1e-6, 1e6 }[random.Next(4)];
            var constant = new[] { 0, 1, 1e4, noise == 0 ? 1e8 : 10 }[random.Next(4)] * unit;
            var (a, b) = (random.Next(1, 9) * unit, random.Next(1, 9) / 4.0);
            double[] known = [a, b], start = [Near(a), Near(b)];

            Points On(Func<double, double, double, double> curve) => new(
                x, [.. x.Select(v => curve(v, a, b) + constant + noise * a * (random.NextDouble() - 0.5))],
                constant, start);

            Question Fit(
                Func<double, double, double, double> curve, Func<Points, object> call,
                [CallerArgumentExpression(nameof(call))] string code = "")
            {
                var points = On(curve);
                return noise == 0 ? Ask(points, call, known, within: 1e-5, code: code)
                    : Ask(points, call, within: 1e-5, isRight: found => IsClosest(curve, points, found), code: code);
            }

            yield return Fit(
                (x, a, b) => a * (x - b),
                q => NonlinearRegression.Fit(q.x, q.y, (x, p) => p[0] * (x - p[1]) + q.constant, q.start).Parameters);
            yield return Fit(
                (x, a, b) => a * Math.Exp(-b * x),
                q => NonlinearRegression.Fit(
                    q.x, q.y, (x, p) => p[0] * Dual.Exp(-p[1] * x) + q.constant, q.start).Parameters);
            yield return Fit(
                (x, a, b) => a * x / (b + x),
                q => NonlinearRegression.Fit(
                    q.x, q.y, (x, p) => p[0] * x / (p[1] + x) + q.constant, q.start).Parameters);

            // every y is the same, so any rate fits
            yield return Ask(
                new Points(x, [.. x.Select(_ => constant)], constant, start),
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
                new
                {
                    x = x.Select(v => v + far).ToArray(),
                    y = x.Select(v => v + far).Select(x => (double)(float)(2 - 3 * x + 0.5 * x * x)).ToArray(),
                    start = new[] { 2.1, -3.01, 0.51 },
                },
                q => NonlinearRegression.Fit(
                    q.x, q.y, (x, p) => (p[0] + p[1] * x + p[2] * x * x) is var y ? y + ((float)y.Value - y.Value) : 0,
                    q.start).Parameters,
                known: far > 30 ? null : new[] { 2, -3, 0.5 }, within: 0.1); // further out, others give the same floats
        }
    }

    // the sum of squares is lowest where a step up and a step down of each parameter raise it equally
    private static bool IsClosest(Func<double, double, double, double> curve, Points points, double[] found)
    {
        double Sum(double a, double b) => points.x.Zip(points.y, (x, y) =>
            Math.Pow(curve(x, a, b) + points.constant - y, 2)).Sum();

        const double Step = 1e-5;
        var (a, b) = (found[0], found[1]);
        return IsLowest(Sum(a * (1 - Step), b), Sum(a * (1 + Step), b))
            && IsLowest(Sum(a, b * (1 - Step)), Sum(a, b * (1 + Step)));

        // a parabola through the three has its lowest point (down - up) / (up + down - 2 at) / 2 steps away
        bool IsLowest(double down, double up) =>
            Math.Abs(down - up) <= 0.2 * (up + down - 2 * Sum(a, b));
    }
}
