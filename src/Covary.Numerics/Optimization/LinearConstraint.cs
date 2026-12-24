using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// A limit on a sum of the inputs, each times a factor. $3x + 2y \le 18$ is <c>AtMost([3, 2], 18)</c>, and AtLeast,
/// Exactly and Between are written in the same way.
/// </summary>
public sealed class LinearConstraint
{
    private readonly double[] _factors;

    private LinearConstraint(ReadOnlySpan<double> factors, double lower, double upper)
    {
        CheckValues(factors, nameof(factors));

        _factors = factors.ToArray();
        Lower = lower;
        Upper = upper;
    }

    /// <summary>One factor for each input, and 0 for an input that is not in the sum.</summary>
    public ReadOnlySpan<double> Factors => _factors;

    /// <summary>The least that the sum may be, or minus infinity.</summary>
    public double Lower { get; }

    /// <summary>The most that the sum may be, or infinity.</summary>
    public double Upper { get; }

    /// <summary>The sum may not be above a limit: $3x + 2y \le 18$ is <c>AtMost([3, 2], 18)</c>.</summary>
    public static LinearConstraint AtMost(ReadOnlySpan<double> factors, double upper)
    {
        CheckFinite(upper, nameof(upper));

        return new LinearConstraint(factors, double.NegativeInfinity, upper);
    }

    /// <summary>The sum may not be below a limit: $x + y \ge 1$ is <c>AtLeast([1, 1], 1)</c>.</summary>
    public static LinearConstraint AtLeast(ReadOnlySpan<double> factors, double lower)
    {
        CheckFinite(lower, nameof(lower));

        return new LinearConstraint(factors, lower, double.PositiveInfinity);
    }

    /// <summary>The sum has to have this value: $x + y = 1$ is <c>Exactly([1, 1], 1)</c>.</summary>
    public static LinearConstraint Exactly(ReadOnlySpan<double> factors, double value)
    {
        CheckFinite(value, nameof(value));

        return new LinearConstraint(factors, value, value);
    }

    /// <summary>An infinity means that there is no limit on that side.</summary>
    public static LinearConstraint Between(ReadOnlySpan<double> factors, double lower, double upper)
    {
        if (!IsRange(lower, upper))
            throw new ArgumentException($"lower is {lower}, but upper is {upper}", nameof(lower));

        return new LinearConstraint(factors, lower, upper);
    }

    /// <summary>True if there is a number from lower to upper. NaN fails the first test.</summary>
    internal static bool IsRange(double lower, double upper) =>
        lower <= upper && lower < double.PositiveInfinity && upper > double.NegativeInfinity;
}
