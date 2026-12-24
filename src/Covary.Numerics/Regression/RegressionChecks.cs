using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Statistics.CategoryNames;

namespace Covary.Numerics.Regression;

/// <summary>
/// What the regressions share: their checks, the rows of each group, and leaving inputs out. A row of x is a point, and
/// a column is an input.
/// </summary>
internal static class RegressionChecks
{
    /// <summary>Checks that y has a value for each row of x.</summary>
    public static void CheckSameCount<T>(Matrix<double> x, ReadOnlySpan<T> y)
    {
        if (x.Rows != y.Length)
            throw new ArgumentException($"x has {x.Rows} points, but y has {y.Length} values", nameof(y));
    }

    /// <summary>The rows of each group, in the order of their first rows, once the names are checked.</summary>
    public static Dictionary<string, int[]> RowsOfGroups<T>(ReadOnlySpan<string> groups, ReadOnlySpan<T> y)
    {
        if (groups.Length != y.Length)
            throw new ArgumentException(
                $"y has {y.Length} values, but groups has {groups.Length}. Give one for each reading", nameof(groups));

        for (var i = 0; i < groups.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(groups[i]))
                throw new ArgumentException($"groups[{i}] is missing", nameof(groups));
        }

        var rows = groups.ToArray().Index()
            .GroupBy(reading => reading.Item, reading => reading.Index)
            .ToDictionary(group => group.Key, group => group.ToArray());
        CheckNoneAlike(rows.Keys, nameof(groups), nameof(groups));

        return rows;
    }

    /// <summary>Checks that the inputs and the intercept are linearly independent.</summary>
    public static void CheckIndependent(Matrix<double> x)
    {
        // Fahrenheit = 32 + 1.8 * Celsius, so a pair of slopes can grow without limit while the line stays the same
        // the 32 needs the intercept, which is a column of ones. An input that never varies is a multiple of that alone
        // this has to look at x itself. Measured from its mean, 38.4 becomes 1.2 but keeps the rounding error of 38.4,
        // and that can pass for a real difference between the two
        var withOnes = Matrix<double>.Create(x.Rows, x.Columns + 1, (i, j) => j == 0 ? 1 : x[i, j - 1]);

        // the ones are never the dependent column: no scaled column is longer, and Qr picks the first of the longest
        if (Qr<double>.TryFactorize(withOnes, out var dependent) is null) throw NotIndependent(dependent - 1);
    }

    public static CalculationException NotIndependent(int input) => new(
        $"Input {input} is the same at every point, or a linear combination of the others, to within rounding, so " +
        "its slope could be anything. If there is a column for every category, leave one category out");

    /// <summary>Checks that there is an input with this number.</summary>
    public static void CheckInput(int input, int count)
    {
        if (input < 0 || input >= count)
            throw new ArgumentOutOfRangeException(
                nameof(input), input, $"The number of inputs is {count}, and the first is input 0");
    }

    /// <summary>Checks that there is at least one input in the range, and none that does not exist.</summary>
    public static (int First, int Count) CheckInputs(Range inputs, int count)
    {
        var first = inputs.Start.GetOffset(count);
        var end = inputs.End.GetOffset(count);
        if (first < 0 || end > count || first >= end)
            throw new ArgumentOutOfRangeException(
                nameof(inputs), inputs, $"The number of inputs is {count}, so give a range inside 0..{count}, with " +
                "at least one input. The end is left out, so 1..4 is inputs 1, 2 and 3");

        return (first, end - first);
    }

    /// <summary>The same points, without the columns of some inputs.</summary>
    public static Matrix<double> WithoutInputs(Matrix<double> x, int first, int count) =>
        Matrix<double>.Create(x.Rows, x.Columns - count, (i, j) => x[i, j < first ? j : j + count]);

    /// <summary>Checks that a new point x has a value for each input.</summary>
    public static void CheckInputCount(ReadOnlySpan<double> x, int count)
    {
        if (x.Length != count)
            throw new ArgumentException(
                $"This takes one point, and the number of inputs is {count}, but the length of x is {x.Length}. " +
                "Give a value for each input. For many points, predict each of them", nameof(x));
    }
}
