using Covary.Tests;
using QuickCheck;
using QuickCheck.Choices;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>A column that is a mix of others adds nothing to a fit, so the least sum of squares is the same.</summary>
public class QuadraticLeastSquaresRules
{
    // each share of a column is 0.7 or so, and a limit stops those that can take each other's place
    private const double Most = 100;

    [Fact]
    public void Minimize_WithAColumnThatIsAMixOfOthersAndALimitForEach_HasTheValueWithoutIt() =>
        Property.ForAll(Generate.From(source =>
        {
            int Whole(int least, int most) => source.Draw(Generate.Between(least, most));
            var random = new Random(Whole(0, int.MaxValue - 1));
            var rows = source.Draw(Generate.Elements(10, 30, 100, 1000, 2000));

            // readings of one or two digits, a constant, and a target that follows from them but for some noise
            var columns = Enumerable.Range(0, Whole(1, 3)).Select(j => Enumerable.Range(0, rows)
                .Select(_ => Math.Round(random.NextDouble() * 60, j % 3)).ToArray()).ToList();
            if (Whole(0, 1) == 0) columns.Add([.. Enumerable.Repeat(1.0, rows)]);
            double[] target = [.. Enumerable.Range(0, rows).Select(r =>
                Math.Round(columns.Sum(column => 0.7 * column[r]) + 5 * random.NextDouble(), 1))];

            var (a, b) = (columns[0], columns[^1]);
            double[] mix = Whole(0, 2) switch
            {
                0 => a,
                1 => [.. a.Select(value => value / 2.54)],
                _ => [.. a.Zip(b, (p, q) => p + q)],
            };
            var least = Whole(0, 1) == 0 ? 0 : -Most;
            var at = Whole(0, columns.Count);
            var wider = Fit([.. columns[..at], mix, .. columns[at..]], target, least);
            return (Without: Fit(columns, target, least), With: wider, Size: target.Sum(value => value * value));
        }), drawn =>
        {
            QuadraticAssert.IsLowestToElevenDigits(drawn.Without, reach: Most);
            QuadraticAssert.IsLowestToElevenDigits(drawn.With, reach: Most);

            Assert.Equal(drawn.Without.Minimize().Value, drawn.With.Minimize().Value, 1e-12 * drawn.Size);
        }).CheckOn(50);

    // the least of (F x - b)^2 is that of x . F^T F x - 2 b . F x, and b . b more
    private static QuadraticCase Fit(List<double[]> columns, double[] target, double least) => new(
        [.. columns.Select(a => columns.Select(b => 2 * Dot(a, b)).ToArray())],
        [.. columns.Select(a => -2 * Dot(a, target))],
        [],
        [.. columns.Select(_ => least)],
        [.. columns.Select(_ => Most)]);

    private static double Dot(double[] a, double[] b)
    {
        // one after another, as a caller adds them up
        var sum = 0.0;
        for (var i = 0; i < a.Length; i++) sum += a[i] * b[i];

        return sum;
    }
}
