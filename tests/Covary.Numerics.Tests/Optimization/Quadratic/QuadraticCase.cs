using System.Globalization;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>A limit on a sum of the inputs. An infinity means that there is none on that side.</summary>
internal sealed record Row(double[] Factors, double Lower, double Upper);

/// <summary>A quadratic program as plain numbers, which prints itself as a call that can be pasted and run.</summary>
internal sealed record QuadraticCase(double[][] Hessian, double[] Costs, Row[] Rows, double[] Lower, double[] Upper)
{
    public int Inputs => Costs.Length;

    public QuadraticProgram Minimize() => QuadraticProgram.Minimize(
        Inputs == 0 ? new Matrix<double>(0, 0) : Matrix<double>.From(Hessian),
        Costs,
        [.. Rows.Select(row => LinearConstraint.Between(row.Factors, row.Lower, row.Upper))],
        Lower,
        Upper);

    /// <summary>The same program for the inputs in another order.</summary>
    public QuadraticCase Reorder(int[] inputs, int[] rows) => new(
        [.. inputs.Select(i => inputs.Select(j => Hessian[i][j]).ToArray())],
        Pick(Costs, inputs),
        [.. rows.Select(k => Rows[k] with { Factors = Pick(Rows[k].Factors, inputs) })],
        Pick(Lower, inputs),
        Pick(Upper, inputs));

    /// <summary>
    /// The same program where 1 of input i is called units[i], and each row and the value is counted in a unit of its
    /// own. With powers of 2 nothing is rounded.
    /// </summary>
    public QuadraticCase InUnits(double[] units, double[] rowUnits, double valueUnit) => new(
        [.. Hessian.Select((row, i) =>
            row.Select((bend, j) => bend * valueUnit / units[i] / units[j]).ToArray())],
        [.. Costs.Select((cost, i) => cost * valueUnit / units[i])],
        [.. Rows.Select((row, k) => new Row(
            [.. row.Factors.Select((factor, i) => factor * rowUnits[k] / units[i])],
            row.Lower * rowUnits[k],
            row.Upper * rowUnits[k]))],
        [.. Lower.Select((limit, i) => limit * units[i])],
        [.. Upper.Select((limit, i) => limit * units[i])]);

    public override string ToString() =>
        $"""
        QuadraticProgram.Minimize(
            Matrix<double>.From([{string.Join(", ", Hessian.Select(Text))}]),
            {Text(Costs)},
            [{string.Join(", ", Rows.Select(Text))}],
            {Text(Lower)},
            {Text(Upper)})
        """;

    private static double[] Pick(double[] values, int[] order) => [.. order.Select(i => values[i])];

    private static string Text(Row row) => row switch
    {
        { Lower: double.NegativeInfinity, Upper: < double.PositiveInfinity } =>
            $"LinearConstraint.AtMost({Text(row.Factors)}, {Text(row.Upper)})",
        { Upper: double.PositiveInfinity, Lower: > double.NegativeInfinity } =>
            $"LinearConstraint.AtLeast({Text(row.Factors)}, {Text(row.Lower)})",
        _ when row.Lower == row.Upper => $"LinearConstraint.Exactly({Text(row.Factors)}, {Text(row.Lower)})",
        _ => $"LinearConstraint.Between({Text(row.Factors)}, {Text(row.Lower)}, {Text(row.Upper)})",
    };

    private static string Text(double[] numbers) => $"[{string.Join(", ", numbers.Select(Text))}]";

    // 17 digits are always enough to tell a double from the next one
    private static string Text(double number) =>
        double.IsPositiveInfinity(number) ? "double.PositiveInfinity"
        : double.IsNegativeInfinity(number) ? "double.NegativeInfinity"
        : double.Parse(number.ToString("R", CultureInfo.InvariantCulture), CultureInfo.InvariantCulture) == number
            ? number.ToString("R", CultureInfo.InvariantCulture)
            : number.ToString("G17", CultureInfo.InvariantCulture);
}
