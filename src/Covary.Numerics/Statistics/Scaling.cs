namespace Covary.Numerics.Statistics;

/// <summary>
/// Standardises values: $z = (x - \bar{x}) / s$ moves them to a mean of 0 and a standard deviation of 1, and
/// $x = \bar{x} + sz$ back to their own units.
/// </summary>
public sealed class Scaling
{
    private Scaling(double offset, double scale)
    {
        Offset = offset;
        Scale = scale;
    }

    /// <summary>The mean of the values.</summary>
    public double Offset { get; }

    /// <summary>
    /// The sample standard deviation of the values, or 1 if there is only one value, or if it is at most 1e-15 of their
    /// mean.
    /// </summary>
    public double Scale { get; }

    /// <summary>
    /// Measures the mean and the spread of the values. Use the same Scaling for new points, so that they line up with
    /// these. If the values do not vary, Scale is 1, so they all become 0, and a new value its distance from them.
    /// </summary>
    public static Scaling Fit(ReadOnlySpan<double> values)
    {
        var mean = values.Mean();

        // one value, or values that are all equal, have no spread to divide by
        var scale = values.Length > 1 ? values.SampleStandardDeviation() : 0;
        if (Rounding.IsOnlyRounding(scale, mean)) scale = 1;

        return new Scaling(mean, scale);
    }

    /// <summary>Standardises one value: $(x - \bar{x}) / s$.</summary>
    public double Apply(double value) => (value - Offset) / Scale;

    /// <summary>Standardises each of the values.</summary>
    public double[] Apply(ReadOnlySpan<double> values)
    {
        var scaled = new double[values.Length];
        for (var i = 0; i < scaled.Length; i++)
        {
            scaled[i] = Apply(values[i]);
        }

        return scaled;
    }

    /// <summary>Puts a standardised value back into its own units: $\bar{x} + sz$.</summary>
    public double Undo(double scaled) => scaled * Scale + Offset;

    /// <summary>Puts standardised values back into their own units.</summary>
    public double[] Undo(ReadOnlySpan<double> scaled)
    {
        var values = new double[scaled.Length];
        for (var i = 0; i < values.Length; i++)
        {
            values[i] = Undo(scaled[i]);
        }

        return values;
    }

    /// <summary>Puts a standard deviation back into the original units.</summary>
    public double UndoSpread(double standardDeviation)
    {
        // a standard deviation is a typical distance from the mean, and in any distance the offset cancels:
        // (a * Scale + Offset) - (b * Scale + Offset) = (a - b) * Scale
        return standardDeviation * Scale;
    }
}
