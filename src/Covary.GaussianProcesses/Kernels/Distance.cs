namespace Covary.GaussianProcesses.Kernels;

/// <summary>The distance between two points, measured in length scales, of which each input has its own.</summary>
internal sealed class Distance(ReadOnlySpan<double> lengthScales)
{
    public const string WhatToDo =
        "Give it a length scale for each input, as in new Rbf([6, 1000], 50), or choose inputs with On, as in On(0)";

    private readonly double[] _scales = Check(lengthScales);

    public int InputCount => _scales.Length;
    public double[] LengthScales => [.. _scales];
    public IEnumerable<double> Logs => _scales.Select(scale => Math.Log(scale));

    public static double[] ScalesFrom(ReadOnlySpan<double> logs) => [.. logs.ToArray().Select(Math.Exp)];

    /// <summary>The square of the distance, r^2.</summary>
    public double Squared(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        // r^2 = sum_i(d_i^2), where d_i = (x1_i - x2_i) / l_i
        // dividing by l_i puts every input on the same scale, so hours and metres can be added
        var sum = 0.0;
        for (var i = 0; i < _scales.Length; i++)
        {
            var d = (x1[i] - x2[i]) / _scales[i];
            sum += d * d;
        }

        return sum;
    }

    /// <summary>Writes the derivative for the log of each length scale, given the one for r^2.</summary>
    public void WriteGradient(
        double derivative, ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        // let s_i = log l_i, so d(d_i)/ds_i = -d_i, and d(r^2)/ds_i = 2 * d_i * -d_i = -2 * d_i^2
        // the longer the scale of an input, the smaller its d_i, so one that does not matter can fade out
        for (var i = 0; i < _scales.Length; i++)
        {
            var d = (x1[i] - x2[i]) / _scales[i];
            destination[i] = -2 * d * d * derivative;
        }
    }

    /// <summary>Returns a copy, so changing the caller's array later does not change the kernel.</summary>
    private static double[] Check(ReadOnlySpan<double> lengthScales)
    {
        if (lengthScales.IsEmpty)
            throw new ArgumentException("At least one length scale is required", nameof(lengthScales));

        return
        [
            .. lengthScales.ToArray()
                .Select((scale, i) => Kernel.CheckSetting(scale, $"{nameof(lengthScales)}[{i}]"))
        ];
    }
}
