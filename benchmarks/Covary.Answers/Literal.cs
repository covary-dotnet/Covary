using System.Globalization;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Answers;

/// <summary>Writes a value as C#, with every digit.</summary>
internal static class Literal
{
    public static string Of(object? value) => value switch
    {
        double number => Of(number),
        double[] numbers => $"[{string.Join(", ", numbers.Select(Of))}]",
        double[][] rows => $"[{string.Join(", ", rows.Select(Of))}]",
        Matrix<double> matrix => $"Matrix<double>.From([{string.Join(", ", RowsOf(matrix).Select(Of))}])",
        LinearConstraint[] constraints => $"[{string.Join(", ", constraints.Select(Of))}]",
        IFormattable other => other.ToString(null, CultureInfo.InvariantCulture),
        _ => throw new NotSupportedException($"A question cannot have a {value?.GetType().Name} yet"),
    };

    public static double[][] RowsOf(Matrix<double> matrix) =>
        [.. Enumerable.Range(0, matrix.Rows).Select(i => matrix.Row(i).ToArray())];

    private static string Of(double number) => number switch
    {
        double.PositiveInfinity => "double.PositiveInfinity",
        double.NegativeInfinity => "double.NegativeInfinity",
        double.NaN => "double.NaN",
        0 when double.IsNegative(number) => "-0.0",
        _ => Shortest(number),
    };

    // the "R" of .NET 10 leaves out the last digit of 2^-25
    private static string Shortest(double number)
    {
        var text = number.ToString("R", CultureInfo.InvariantCulture);
        return double.Parse(text, CultureInfo.InvariantCulture) == number ? text
            : number.ToString("G17", CultureInfo.InvariantCulture);
    }

    private static string Of(LinearConstraint constraint)
    {
        var factors = Of(constraint.Factors.ToArray());
        return constraint switch
        {
            { Lower: double.NegativeInfinity } => $"LinearConstraint.AtMost({factors}, {Of(constraint.Upper)})",
            { Upper: double.PositiveInfinity } => $"LinearConstraint.AtLeast({factors}, {Of(constraint.Lower)})",
            _ when constraint.Lower == constraint.Upper =>
                $"LinearConstraint.Exactly({factors}, {Of(constraint.Lower)})",
            _ => $"LinearConstraint.Between({factors}, {Of(constraint.Lower)}, {Of(constraint.Upper)})",
        };
    }
}
