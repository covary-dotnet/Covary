using System.Numerics;
using System.Runtime.InteropServices;

namespace Covary.Numerics;

internal static class Rounding
{
    /// <summary>
    /// The gap between 1 and the next number, about 2e-16 for a double and 1e-7 for a float. A result has a relative
    /// error of at most half of this.
    /// </summary>
    public static T MachineEpsilon<T>() where T : IFloatingPointIeee754<T> => T.BitIncrement(T.One) - T.One;

    /// <summary>MachineEpsilon for a type that may be Complex, which holds two doubles.</summary>
    public static double MachineEpsilonAsDouble<T>() where T : INumberBase<T> => T.One switch
    {
        float => MachineEpsilon<float>(),
        Half => (double)MachineEpsilon<Half>(),
        _ => MachineEpsilon<double>()
    };

    /// <summary>The distance from x to the next double, further from 0.</summary>
    public static double GapAt(double x) => Math.BitIncrement(Math.Abs(x)) - Math.Abs(x);

    /// <summary>
    /// Adds x * y to a sum, and what rounding loses in the two steps to lost. Together, sum + lost has about twice the
    /// digits of T.
    /// </summary>
    public static (T Sum, T Lost) AddProduct<T>(T sum, T lost, T x, T y) where T : IFloatingPointIeee754<T>
    {
        // FusedMultiplyAdd rounds only once, at its end, so this is exactly what the product loses
        var product = x * y;
        var ofProduct = T.FusedMultiplyAdd(x, y, -product);

        // with 3 digits, 100 + 0.234 is 100. Then added is 0, so 0.234 of the product was lost, and nothing of the sum
        var next = sum + product;
        var added = next - sum;
        var ofSum = sum - (next - added) + (product - added);

        return (next, lost + (ofProduct + ofSum));
    }

    /// <summary>AddProduct for every x[i] * y[i], in the vectors of the processor.</summary>
    public static (T Sum, T Lost) AddProducts<T>(T sum, T lost, ReadOnlySpan<T> x, ReadOnlySpan<T> y)
        where T : IFloatingPointIeee754<T>
    {
        // the vector instructions do not check the lengths, so do that here
        y = y[..x.Length];

        var i = 0;
        if (typeof(T) == typeof(double) || typeof(T) == typeof(float))
        {
            // each place of a vector has a sum of its own. The steps are those of AddProduct
            var (sums, losts) = (Vector<T>.Zero, Vector<T>.Zero);
            for (; i <= x.Length - Vector<T>.Count; i += Vector<T>.Count)
            {
                var left = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(x), (nuint)i);
                var right = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(y), (nuint)i);

                var product = left * right;
                var ofProduct = FusedMultiplyAdd(left, right, -product);

                var next = sums + product;
                var added = next - sums;
                losts += ofProduct + (sums - (next - added) + (product - added));
                sums = next;
            }

            for (var k = 0; k < Vector<T>.Count; k++) (sum, lost) = AddProduct(sum, lost + losts[k], sums[k], T.One);
        }

        for (; i < x.Length; i++) (sum, lost) = AddProduct(sum, lost, x[i], y[i]);

        return (sum, lost);
    }

    /// <summary>x * y + z, rounded once, for vectors of double or float.</summary>
    private static Vector<T> FusedMultiplyAdd<T>(Vector<T> x, Vector<T> y, Vector<T> z) => typeof(T) == typeof(double)
        ? Vector.FusedMultiplyAdd(x.As<T, double>(), y.As<T, double>(), z.As<T, double>()).As<double, T>()
        : Vector.FusedMultiplyAdd(x.As<T, float>(), y.As<T, float>(), z.As<T, float>()).As<float, T>();

    /// <summary>
    /// 16 gaps between doubles at x. In a shorter step, points that should be apart may round to the same double.
    /// </summary>
    public static double ShortestStep(double x) => 16 * GapAt(x);

    /// <summary>
    /// Whether a standard deviation is so small that rounding values of this size could have caused it.
    /// </summary>
    public static bool IsOnlyRounding(double deviation, double size)
    {
        // values such as 0.1 + 0.2 and 0.3 should be equal, and differ only by rounding
        // doubles of this size are 1e-16 to 2e-16 of it apart, so a spread under 1e-15 of it is only a few steps
        return deviation <= 1e-15 * Math.Abs(size);
    }
}
