using System.Numerics;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// A whole number times a power of 2. Every double is one, and so are their sums and products, so a judge that adds up
/// in these has no rounding of its own.
/// </summary>
internal readonly record struct Exact(BigInteger Whole, int Power) : IComparable<Exact>
{
    public static implicit operator Exact(double value)
    {
        if (!double.IsFinite(value)) throw new ArgumentOutOfRangeException(nameof(value), value, "must be finite");

        // the last 52 bits of a double are its digits, and the 11 before them its power of 2
        var bits = BitConverter.DoubleToInt64Bits(value);
        var power = (int)(bits >> 52 & 0x7FF);
        var digits = bits & (1L << 52) - 1;
        if (power > 0) digits |= 1L << 52; // the first digit is always 1, and is left out
        else power = 1;

        return new(value < 0 ? -digits : digits, power - 1075);
    }

    public int Sign => Whole.Sign;

    public static Exact operator +(Exact a, Exact b)
    {
        if (a.Whole.IsZero) return b;
        if (b.Whole.IsZero) return a;

        return a.Power >= b.Power ? new((a.Whole << (a.Power - b.Power)) + b.Whole, b.Power) : b + a;
    }

    public static Exact operator -(Exact value) => new(-value.Whole, value.Power);

    public static Exact operator -(Exact a, Exact b) => a + -b;

    public static Exact operator *(Exact a, Exact b) => new(a.Whole * b.Whole, a.Power + b.Power);

    public int CompareTo(Exact other) => (this - other).Sign;

    public static bool operator <(Exact a, Exact b) => a.CompareTo(b) < 0;

    public static bool operator >(Exact a, Exact b) => a.CompareTo(b) > 0;

    public static bool operator <=(Exact a, Exact b) => a.CompareTo(b) <= 0;

    public static bool operator >=(Exact a, Exact b) => a.CompareTo(b) >= 0;

    public static Exact Abs(Exact value) => new(BigInteger.Abs(value.Whole), value.Power);

    /// <summary>The nearest double, or one beside it.</summary>
    public double ToDouble() => Divide(Whole, 1, Power);

    /// <summary>above / below * 2^power, to the last digit or two.</summary>
    public static double Divide(BigInteger above, BigInteger below, int power = 0)
    {
        if (above.IsZero) return 0;

        // keep 64 digits of the quotient, and leave the rest of the size to ScaleB
        var shift = 64 - (int)(above.GetBitLength() - below.GetBitLength());
        var quotient = shift >= 0 ? (above << shift) / below : above / (below << -shift);

        return Math.ScaleB((double)quotient, power - shift);
    }
}
