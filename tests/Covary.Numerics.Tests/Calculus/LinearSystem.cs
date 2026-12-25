using Complex = System.Numerics.Complex;
using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Calculus;

/// <summary>
/// A pair of values that turns by Turn radians over the range, while it dies away by exp(-Decay). It begins at
/// (First, Second). Without a turn, these are two separate decays.
/// </summary>
internal sealed record Mode(double Decay, double Turn, int First, int Second)
{
    // as first + i * second, the pair is one complex number c with c' = Eigenvalue * c
    internal Complex Eigenvalue => new(-Decay, -Turn);

    internal Complex Start => new(First, Second);
}

/// <summary>
/// y' = A * y, built from the eigenvalues of A, so that the answer is known. Every value of y is a sum of the modes,
/// which begin at a size of Unit and last for Length.
/// </summary>
/// <remarks>
/// Mix holds whole numbers from -1 to 1, so that adding the modes and taking them apart again loses hardly a digit.
/// </remarks>
internal sealed record LinearSystem(Mode[] Modes, int[] Mix, double Length, double Unit, double Tolerance)
{
    /// <summary>The size of the largest eigenvalue, times the length of the range.</summary>
    internal double Fastest => Modes.Max(mode => mode.Eigenvalue.Magnitude);

    internal double[] Start => ValueAt(0);

    public double[] ValueAt(double t) =>
        Combine(mode => Unit * mode.Start * Complex.Exp(mode.Eigenvalue * (t / Length)));

    /// <summary>What the Runge-Kutta method of order 4 should give at the end.</summary>
    public double[] ValueAfterSteps(int steps) => Combine(mode =>
    {
        // for c' = z * c each step multiplies by the start of the Taylor series of e^z
        var z = mode.Eigenvalue / steps;
        var factor = 1 + z * (1 + z / 2 * (1 + z / 3 * (1 + z / 4)));
        var c = Unit * mode.Start;
        for (var i = 0; i < steps; i++) c *= factor;

        return c;
    });

    public Vector<double> Slope(Vector<double> y)
    {
        var modes = y.ToArray();
        for (var i = 1; i < modes.Length; i++) modes[i - 1] -= Mix[i] * modes[i];
        for (var i = modes.Length - 1; i > 0; i--) modes[i] -= Mix[i] * modes[i - 1];

        var next = 0;
        return Vector<double>.From(Combine(
            mode => mode.Eigenvalue / Length * new Complex(modes[next++], modes[next++])));
    }

    private double[] Combine(Func<Mode, Complex> valueOf)
    {
        double[] y = [.. Modes.Select(valueOf).SelectMany(c => new[] { c.Real, c.Imaginary })];

        // add a multiple of each value to the next one, and then of each to the one before. Slope undoes both
        for (var i = 1; i < y.Length; i++) y[i] += Mix[i] * y[i - 1];
        for (var i = y.Length - 1; i > 0; i--) y[i - 1] += Mix[i] * y[i];

        return y;
    }

    /// <summary>Decays by up to 10^fastest over the range, where 0 is a sum that never changes.</summary>
    public static Generator<LinearSystem> Draw(int fastest)
    {
        var mode = Generate.Build(
            Generate.Frequency((1, Generate.Constant(0.0)), (3, HardNumbers.Positive(-6, fastest))),
            Generate.Frequency((1, Generate.Constant(0.0)), (1, HardNumbers.Positive(-2, 0))),
            Generate.Between(1, 9),
            Generate.Between(1, 9),
            (decay, turn, first, second) => new Mode(decay, turn, first, second));

        // a larger unit would ask for more digits than a double has, where a value passes through 0
        return
            from modes in mode.Array(1, 3)
            from mix in Generate.Between(-1, 1).Array(2 * modes.Length, 2 * modes.Length)
            from length in HardNumbers.Unit
            from backwards in Generate.Boolean()
            from unit in Generate.Between(0, 6)
            from digits in Generate.Between(5, 11)
            select new LinearSystem(
                modes, mix, backwards ? -length : length, 1 / Math.Pow(10, unit), 1 / Math.Pow(10, digits));
    }
}
