using System.Numerics;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// The size of a number as a double, for an algorithm that takes complex numbers too. They have no order, so there is
/// no largest one, but their sizes can be compared.
/// </summary>
internal static class NumberSize
{
    /// <summary>The distance from 0: 5 for -5, and also 5 for 3 + 4i, by Pythagoras.</summary>
    public static double Magnitude<T>(T value) where T : INumberBase<T> => double.CreateChecked(T.Abs(value));

    /// <summary>The magnitude of the entry furthest from 0, or 0 if there are none.</summary>
    public static double LargestMagnitude<T>(Vector<T> vector) where T : INumberBase<T>
    {
        var largest = 0.0;
        foreach (var value in vector)
        {
            largest = Math.Max(largest, Magnitude(value));
        }

        return largest;
    }

    /// <summary>
    /// The k where a positive number is between 2^k and 2^(k + 1), or 0 for 0. Dividing by 2^k rounds nothing.
    /// </summary>
    public static int Exponent<T>(T value) where T : IFloatingPointIeee754<T> =>
        // as a double, because Half.ILogB of .NET 10 is wrong below the smallest normal number, 6.1e-5
        value == T.Zero ? 0 : Math.ILogB(double.CreateChecked(value));
}
