using QuickCheck;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// Programs of up to four inputs with small whole numbers, whose answer nobody knows beforehand. Many limits meet in
/// one point, inputs can be held at one value or be without limits, and some programs have no answer.
/// </summary>
internal static class SmallQuadratic
{
    public static Generator<QuadraticCase> Any { get; } = Generate.From(source =>
    {
        int Whole(int least, int most) => source.Draw(Generate.Between(least, most));

        var n = Whole(1, 4);
        double[] Factors(int most) => [.. Enumerable.Range(0, n).Select(_ => (double)Whole(-most, most))];

        // 2^-20 is about 1e-6. One input can be nearly without effect
        var small = Whole(0, 3) == 3 ? Math.ScaleB(1, -Whole(1, 20)) : 1;
        double[] Shrunk(double[] factors) => [small * factors[0], .. factors[1..]];

        double[][] squares = [.. Enumerable.Range(0, Whole(0, n + 1)).Select(_ => Shrunk(Factors(3)))];
        Row[] rows = [.. Enumerable.Range(0, Whole(0, 4)).Select(_ =>
        {
            var (factors, limit) = (Shrunk(Factors(3)), Whole(-6, 12));
            return Whole(0, 3) switch
            {
                0 => new Row(factors, double.NegativeInfinity, limit),
                1 => new Row(factors, limit, double.PositiveInfinity),
                2 => new Row(factors, limit, limit + Whole(0, 3)),
                _ => new Row(factors, limit, limit),
            };
        })];
        (double Lower, double Upper)[] limits = [.. Enumerable.Range(0, n).Select(_ => Whole(0, 6) switch
        {
            0 or 1 => (0, 5),
            2 => (0, double.PositiveInfinity),
            3 => (-3, 4),
            4 => (double.NegativeInfinity, double.PositiveInfinity),
            5 => (double.NegativeInfinity, 2),
            _ => (1.0, 1.0),
        })];

        return new QuadraticCase(
            [.. Enumerable.Range(0, n).Select(i =>
                Enumerable.Range(0, n).Select(j => squares.Sum(square => square[i] * square[j])).ToArray())],
            Factors(5), rows, [.. limits.Select(limit => limit.Lower)], [.. limits.Select(limit => limit.Upper)]);
    });
}
