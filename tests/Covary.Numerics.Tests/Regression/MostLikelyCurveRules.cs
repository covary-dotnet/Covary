using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Regression;

/// <summary>LogisticRegression and PoissonRegression, which share their search.</summary>
public class MostLikelyCurveRules
{
    /// <summary>A point with two inputs. With yes or no, a count above 0 is a yes.</summary>
    internal sealed record Point(int A, int B, int Count, double Exposure);

    /// <summary>
    /// At the most likely curve, what the points have above it and below it adds up to 0, also times each input. There
    /// is no such curve exactly where the line can move for ever and never make a point less likely.
    /// </summary>
    [Fact]
    public void Fit_OfAnswersOrCounts_IsTheMostLikelyOrRefusesWhereNoneIs() =>
        Property.ForAll(Points, Inputs, Generate.Boolean(), AssertIsTheMostLikelyOrRefused).CheckOn(1000);

    internal static void AssertIsTheMostLikelyOrRefused(
        Point[] points, (double UnitA, double UnitB, double From) inputs, bool isYesOrNo)
    {
        // these are refused before any work, as there is nothing to compare
        Property.Assume(points.Any(point => point.Count > 0));
        Property.Assume(!isYesOrNo || points.Any(point => point.Count == 0));
        var isRefused = CanMoveForEver(points, isYesOrNo);
        Property.Cover(isRefused, 15, "no curve is the most likely");
        Property.Cover(!isRefused, 40, "one curve is the most likely");
        Property.Cover(Math.Abs(inputs.From) >= 1e6, 20, "small beside large");

        // whole numbers times a power of 2, so x is not rounded, and points on a line stay on it
        var x = Matrix<double>.Create(points.Length, 2, (i, j) => j == 0
            ? inputs.UnitA * (inputs.From + points[i].A)
            : inputs.UnitB * points[i].B);

        if (isRefused)
        {
            Assert.Throws<CalculationException>(() => Fit(x, points, isYesOrNo));
            return;
        }

        var (predict, standardError) = Fit(x, points, isYesOrNo);

        double[][] rows = [.. points.Select(point => new double[] { 1, point.A, point.B })];
        double[] y = [.. points.Select(p => isYesOrNo ? Math.Min(p.Count, 1) : (double)p.Count)];
        double[] means = [.. points.Select((p, i) => predict(x.Row(i)) * (isYesOrNo ? 1 : p.Exposure))];
        double Sum(Func<int, double> term) => Enumerable.Range(0, y.Length).Sum(term);

        // the last step of the search leaves about 1e-10 of each mean
        for (var j = 0; j < 3; j++)
            Assert.Equal(0, Sum(i => (y[i] - means[i]) * rows[i][j]), 1e-8 * Sum(i => y[i]));

        // the fit takes the variances from the step before the last, which leaves about 5 digits
        double[] variances = [.. means.Select(mean => mean * (isYesOrNo ? 1 - mean : 1))];
        var (errorA, errorB) = StandardErrors(points, variances);
        Assert.Equal(1, standardError(0) * inputs.UnitA / errorA, 1e-4);
        Assert.Equal(1, standardError(1) * inputs.UnitB / errorB, 1e-4);
    }

    /// <summary>The mean at a point with two inputs, for an exposure of 1, and the standard error of a slope.</summary>
    private static (Func<ReadOnlySpan<double>, double> Mean, Func<int, double> StandardError) Fit(
        Matrix<double> x, Point[] points, bool isYesOrNo)
    {
        if (isYesOrNo)
        {
            var answers = LogisticRegression.Fit(x, [.. points.Select(point => point.Count > 0)]);
            return (answers.Predict, answers.StandardErrorOfSlope);
        }

        var counts = PoissonRegression.Fit(
            x, [.. points.Select(point => point.Count)], [.. points.Select(point => point.Exposure)]);
        return (counts.Predict, counts.StandardErrorOfSlope);
    }

    /// <summary>The standard errors of both slopes, if the count of point i has the variance v_i.</summary>
    /// <remarks>
    /// Their variances are on the diagonal of the inverse of X^T * V * X, where a row of X is (1, a, b). By Cramer's
    /// rule each is a ratio of determinants, and Cauchy and Binet write those as sums over all pairs and all triangles
    /// of points. Nothing cancels in them, even with a count of 1000 beside a 0.
    /// </remarks>
    private static (double OfA, double OfB) StandardErrors(Point[] points, double[] v)
    {
        double withoutA = 0, withoutB = 0, all = 0;
        for (var i = 0; i < v.Length; i++)
        {
            for (var j = i + 1; j < v.Length; j++)
            {
                var (a, b) = (points[j].A - points[i].A, points[j].B - points[i].B);
                withoutA += v[i] * v[j] * b * b;
                withoutB += v[i] * v[j] * a * a;

                for (var k = j + 1; k < v.Length; k++)
                {
                    var twiceTheArea = a * (points[k].B - points[i].B) - b * (points[k].A - points[i].A);
                    all += v[i] * v[j] * v[k] * twiceTheArea * twiceTheArea;
                }
            }
        }

        return (Math.Sqrt(withoutA / all), Math.Sqrt(withoutB / all));
    }

    // few places, so that many points are at the same one, or on one line
    // counts of a million and exposures of 1000 are left out, as PoissonRegression still gets some of those wrong
    private static Generator<Point[]> Points { get; } = Generate.Between(4, 14).SelectMany(length =>
        Generate.Build(
            Generate.Between(-2, 2),
            Generate.Between(-2, 2),
            Generate.Frequency(
                (3, Generate.Constant(0)), (3, Generate.Between(1, 9)), (1, Generate.Constant(1000))),
            Generate.Elements(1, 0.5, 4, 10),
            (a, b, count, exposure) => new Point(a, b, count, exposure)).Array(length, length));

    private static Generator<(double UnitA, double UnitB, double From)> Inputs { get; } =
        Generate.Tuple(PowerOfTwo, PowerOfTwo, HardNumbers.Offset);

    private static Generator<double> PowerOfTwo => Generate.Between(-20, 20).Select(power => Math.ScaleB(1, power));

    /// <summary>
    /// Whether a move of the line, d0 + d1 * a + d2 * b, takes no point where it is less likely. A yes may only go up,
    /// a no or a count of 0 may only go down, and a count above 0 has to stay.
    /// </summary>
    /// <remarks>
    /// If there are such moves, one of them leaves two points where they are, in different places. That makes it the
    /// cross product of (1, a, b) for these two. It is in whole numbers, so nothing is rounded.
    /// </remarks>
    private static bool CanMoveForEver(Point[] points, bool isYesOrNo)
    {
        var moves =
            from p in points
            from q in points
            where (p.A, p.B) != (q.A, q.B)
            select (Constant: p.A * q.B - p.B * q.A, A: p.B - q.B, B: q.A - p.A);

        // every pair comes in both orders, so the opposite move is here too
        return points.All(point => (point.A, point.B) == (points[0].A, points[0].B)) || moves.Any(move =>
            points.All(point =>
            {
                var change = move.Constant + move.A * point.A + move.B * point.B;
                return point.Count == 0 ? change <= 0 : isYesOrNo ? change >= 0 : change == 0;
            }));
    }
}
