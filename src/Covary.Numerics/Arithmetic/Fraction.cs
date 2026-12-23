using System.Numerics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Arithmetic;

/// <summary>
/// An exact fraction in lowest terms, so $\tfrac{2}{4}$ becomes $\tfrac{1}{2}$. Only ToDouble rounds.
/// </summary>
/// <remarks>Write a half as <c>new Fraction(1, 2)</c>. In C#, <c>1 / 2</c> divides whole numbers and gives 0.</remarks>
public readonly record struct Fraction : IComparable<Fraction>
{
    // new Fraction[10] sets every field to 0. Storing one less makes those 0/1 and not 0/0
    private readonly BigInteger _denominatorLessOne;

    /// <summary>The denominator cannot be 0. A negative one moves its sign to the numerator.</summary>
    public Fraction(BigInteger numerator, BigInteger denominator)
    {
        ArgumentOutOfRangeException.ThrowIfZero(denominator);

        // dividing by the greatest common divisor leaves one way to write each number: 2/4 = 1/2
        var divisor = WholeNumbers.GreatestCommonDivisor(numerator, denominator);

        // 1/-2 is the same number as -1/2, so keep the sign in the numerator
        if (denominator.Sign < 0) divisor = -divisor;

        Numerator = numerator / divisor;
        _denominatorLessOne = denominator / divisor - 1;
    }

    // adding 1/1 + 1/2 + 1/3 and so on outgrows the 19 digits of a long before 1/50
    public BigInteger Numerator { get; }

    public BigInteger Denominator => _denominatorLessOne + 1;

    // ----- conversions ------

    public static implicit operator Fraction(long value) => new(value, 1);

    /// <summary>
    /// The exact number the double holds. For 0.1 that is 3602879701896397/36028797018963968 and not 1/10,
    /// because a double cannot hold 1/10. Use 0.1m or new Fraction(1, 10) to get 1/10.
    /// </summary>
    public static explicit operator Fraction(double value)
    {
        CheckFinite(value, nameof(value));

        // a double is a whole number divided or multiplied by a power of 2, so enough doublings leave a whole number:
        // 0.625 = 1.25 / 2 = 2.5 / 4 = 5 / 8
        var denominator = BigInteger.One;
        while (!double.IsInteger(value))
        {
            value *= 2;
            denominator *= 2;
        }

        return new Fraction(new BigInteger(value), denominator);
    }

    /// <summary>The number exactly as written, so 0.1m gives 1/10.</summary>
    public static explicit operator Fraction(decimal value)
    {
        // a decimal is a whole number divided by a power of 10: 0.25 = 2.5 / 10 = 25 / 100
        var denominator = BigInteger.One;
        while (!decimal.IsInteger(value))
        {
            value *= 10;
            denominator *= 10;
        }

        return new Fraction(new BigInteger(value), denominator);
    }

    /// <summary>The value as a double, right to about 15 digits. Past 1.8e308 it is infinity.</summary>
    public double ToDouble()
    {
        // the first 100 binary digits are enough, as a double keeps 53. ScaleB puts back the ones dropped
        var topExtra = (int)Math.Max(Numerator.GetBitLength() - 100, 0);
        var bottomExtra = (int)Math.Max(Denominator.GetBitLength() - 100, 0);
        var ratio = (double)(Numerator >> topExtra) / (double)(Denominator >> bottomExtra);

        return Math.ScaleB(ratio, topExtra - bottomExtra);
    }

    // ----- arithmetic ------

    public static Fraction operator +(Fraction a, Fraction b)
    {
        // p/q + r/s = (p * s + r * q) / (q * s), which the constructor reduces: 1/2 + 1/6 = 8/12 = 2/3
        return new Fraction(
            a.Numerator * b.Denominator + b.Numerator * a.Denominator,
            a.Denominator * b.Denominator);
    }

    public static Fraction operator -(Fraction a, Fraction b) => a + -b;

    public static Fraction operator -(Fraction value) => new(-value.Numerator, value.Denominator);

    public static Fraction operator *(Fraction a, Fraction b) =>
        new(a.Numerator * b.Numerator, a.Denominator * b.Denominator);

    public static Fraction operator /(Fraction a, Fraction b)
    {
        if (b.Numerator.IsZero) throw new DivideByZeroException();

        // dividing by r/s multiplies by s/r
        return new Fraction(a.Numerator * b.Denominator, a.Denominator * b.Numerator);
    }

    // ----- ordering ------

    public int CompareTo(Fraction other)
    {
        // over the same denominator, compare the numerators: 2/3 = 10/15 is larger than 3/5 = 9/15
        return (Numerator * other.Denominator).CompareTo(other.Numerator * Denominator);
    }

    public static bool operator <(Fraction a, Fraction b) => a.CompareTo(b) < 0;

    public static bool operator >(Fraction a, Fraction b) => a.CompareTo(b) > 0;

    public static bool operator <=(Fraction a, Fraction b) => a.CompareTo(b) <= 0;

    public static bool operator >=(Fraction a, Fraction b) => a.CompareTo(b) >= 0;

    /// <summary>For example 5/6 or -1/2, and just 3 for a whole number.</summary>
    public override string ToString() => Denominator.IsOne ? $"{Numerator}" : $"{Numerator}/{Denominator}";
}
