using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// What holds for every program of a kind, on random ones. The names say which kind, because QuadraticProgram refuses a
/// few of the others: those are in <see cref="QuadraticProgramKnownFaults"/>.
/// </summary>
public class QuadraticProgramRules
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Minimize_WhenEachInputIsSquaredAndEachMetLimitHasAPrice_FindsTheValueThatWasChosen() =>
        Property.ForAll(Held, drawn =>
        {
            var (program, value) = drawn;
            Property.Cover(program.Rows.Length > 1, 40, "two or more constraints");

            QuadraticAssert.IsLowestToElevenDigits(program, reach: 100, value);
        }).CheckOn(100, turns: 2);

    [Fact]
    public void Minimize_WhenThoseAreCountedInOtherUnits_FindsTheSameValue() =>
        Property.ForAll(
            Held.SelectMany(drawn => Generate.Tuple(
                Generate.Constant(drawn),
                PowerOf2.Array(drawn.Program.Inputs + 1, drawn.Program.Inputs + 1),
                PowerOf2.Array(drawn.Program.Rows.Length, drawn.Program.Rows.Length))),
            drawn =>
            {
                // powers of 2 round nothing, so in fractions the two are the same program
                var ((program, value), units, rowUnits) = drawn;
                var other = program.InUnits(units[..^1], rowUnits, units[^1]);

                Assert.Equal(value, other.Minimize().Value / units[^1], 1e-11 * (1 + Math.Abs(value)));
            }).CheckOn(100, turns: 2);

    [Fact]
    public void Minimize_ForMixturesSeparationsAndControl_FindsTheLowest() =>
        Property.ForAll(
            Generate.OneOf(RealProgram.Mixture, RealProgram.Separation, RealProgram.Control),
            program => QuadraticAssert.IsLowestToElevenDigits(program, reach: 1000)).CheckOn(100, turns: 2);

    /// <summary>
    /// Chooses the lowest point and what each limit that it meets is worth, at least 1, and works out the costs from
    /// those: c = A^T y + s - H x. Whole numbers are all there is, so the value is right to the last digit.
    /// </summary>
    private static Generator<(QuadraticCase Program, double Value)> Held { get; } = Generate.From(source =>
    {
        int Whole(int least, int most) => source.Draw(Generate.Between(least, most));

        var n = Whole(1, 12);
        double[] Factors(int most) => [.. Enumerable.Range(0, n).Select(_ => (double)Whole(-most, most))];

        // each input has a square of its own beside those that it shares
        double[][] squares = [.. Enumerable.Range(0, Whole(0, n)).Select(_ => Factors(3))];
        double[][] hessian = [.. Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n).Select(j =>
            squares.Sum(square => square[i] * square[j]) + (i == j ? 1 : 0)).ToArray())];
        double[] x = [.. Enumerable.Range(0, n).Select(_ => (double)Math.Max(0, Whole(-3, 9)))];
        double[] costs = [.. hessian.Select((row, i) => (x[i] == 0 ? Whole(1, 9) : 0) - Dot(row, x))];

        // no more constraints with a price than inputs that are between their limits
        var rows = new List<Row>();
        for (var count = Whole(0, x.Count(at => at > 0)); count > 0; count--)
        {
            var (factors, price) = (Factors(9), Whole(1, 5) * (2 * Whole(0, 1) - 1));
            for (var i = 0; i < n; i++) costs[i] += price * factors[i];
            var sum = Dot(factors, x);
            rows.Add(Whole(0, 2) == 0 ? new(factors, sum, sum)
                : price > 0 ? new(factors, sum, Infinity)
                : new(factors, -Infinity, sum));
        }

        if (Whole(0, 1) == 1)
        {
            var factors = Factors(9);
            rows.Add(new(factors, -Infinity, Dot(factors, x) + Whole(1, 9)));
        }

        var program = new QuadraticCase(
            hessian, costs, [.. rows], new double[n], [.. x.Select(_ => Whole(0, 1) == 0 ? 10 : Infinity)]);
        return (program, OptimalityJudge.ValueAt(program, x).ToDouble());
    });

    private static Generator<double> PowerOf2 => Generate.Between(-30, 30).Select(power => Math.ScaleB(1, power));

    private static double Dot(double[] a, double[] b) => a.Zip(b, (p, q) => p * q).Sum();
}
