using System.Numerics;

namespace Covary.Numerics;

/// <summary>
/// A pair of doubles, whose sum is the number: about 32 digits. The low part holds what rounding took from the high
/// one, so 1 + 1e-20 is (1, 1e-20).
/// </summary>
/// <remarks>
/// The algorithms and their numbers are those of Joldes, Muller and Popescu, Tight and rigorous error bounds for basic
/// building blocks of double-word arithmetic (2017), https://doi.org/10.1145/3121432. The size of a number is that of a
/// double, so below about 1e-292 the low part has no room left, and digits are lost.
/// </remarks>
internal readonly record struct DoubleDouble(double High, double Low = 0) :
    IAdditionOperators<DoubleDouble, DoubleDouble, DoubleDouble>,
    ISubtractionOperators<DoubleDouble, DoubleDouble, DoubleDouble>,
    IMultiplyOperators<DoubleDouble, DoubleDouble, DoubleDouble>,
    IDivisionOperators<DoubleDouble, DoubleDouble, DoubleDouble>,
    IUnaryNegationOperators<DoubleDouble, DoubleDouble>
{
    /// <summary>
    /// The most that rounding does to a + b * c, as a share of its terms: 3 * 2^-106 for the sum, and 5 * 2^-106 for
    /// the product.
    /// </summary>
    public const double LastDigit = 1.0 / (1L << 52) / (1L << 51);

    public static implicit operator DoubleDouble(double value) => new(value);

    /// <summary>Off by at most 3 * 2^-106 of the sum, also where the terms cancel (algorithm 6).</summary>
    public static DoubleDouble operator +(DoubleDouble a, DoubleDouble b)
    {
        var high = Sum(a.High, b.High);
        var low = Sum(a.Low, b.Low);
        var both = SumOfOrdered(high.High, high.Low + low.High);

        return SumOfOrdered(both.High, low.Low + both.Low);
    }

    public static DoubleDouble operator -(DoubleDouble value) => new(-value.High, -value.Low);

    public static DoubleDouble operator -(DoubleDouble a, DoubleDouble b) => a + -b;

    /// <summary>Off by at most 5 * 2^-106 of the product (algorithm 12).</summary>
    public static DoubleDouble operator *(DoubleDouble a, DoubleDouble b)
    {
        // (a + a') * (b + b') = a * b + a * b' + a' * b + a' * b'. Only the first has to be exact, and a product that
        // is rounded once more gives what the first rounding took
        var product = a.High * b.High;
        var lost = Math.FusedMultiplyAdd(a.High, b.High, -product);
        var rest = Math.FusedMultiplyAdd(a.Low, b.High, Math.FusedMultiplyAdd(a.High, b.Low, a.Low * b.Low));

        return SumOfOrdered(product, lost + rest);
    }

    /// <summary>Off by at most 16 * 2^-106 of the quotient (algorithm 17).</summary>
    public static DoubleDouble operator /(DoubleDouble a, DoubleDouble b)
    {
        // long division with two digits, each as long as a double: 1 / 3 is 0.33, and 1 - 3 * 0.33 leaves 0.01 to
        // divide
        var first = a.High / b.High;
        var taken = b * first;
        var left = a.High - taken.High + (a.Low - taken.Low);

        return SumOfOrdered(first, left / b.High);
    }

    /// <summary>The square root of a number above 0.</summary>
    public static DoubleDouble Sqrt(DoubleDouble value)
    {
        // one step of Newton's method doubles the digits: (r + e)^2 = value gives e = (value - r^2) / 2r, but for e^2
        var root = Math.Sqrt(value.High);
        var left = value - (DoubleDouble)root * root;

        return SumOfOrdered(root, left.High / (2 * root));
    }

    /// <summary>a + b exactly, as the rounded sum and what it lost (algorithm 2, 2Sum).</summary>
    private static DoubleDouble Sum(double a, double b)
    {
        var sum = a + b;
        var ofA = sum - b;
        var ofB = sum - ofA;

        return new(sum, a - ofA + (b - ofB));
    }

    /// <summary>The same with fewer steps, where a is 0 or no smaller than b (algorithm 1, Fast2Sum).</summary>
    private static DoubleDouble SumOfOrdered(double a, double b)
    {
        var sum = a + b;

        return new(sum, b - (sum - a));
    }
}
