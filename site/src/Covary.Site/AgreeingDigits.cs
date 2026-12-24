using System.Globalization;
using System.Numerics;

namespace Covary.Site;

/// <summary>Counts how many digits of an answer agree with a reference, up to the 16 that a double can show.</summary>
public static class AgreeingDigits
{
    public const int Most = 16;

    /// <summary>-log10(|ours - reference| / |reference|), but no less than 0 and no more than 16.</summary>
    /// <remarks>
    /// The reference has more digits than a double can hold, so it is text, such as 3.5898514970063764853e-5. Both
    /// numbers become whole numbers on the same scale, and then the subtraction does not round.
    /// </remarks>
    /// <exception cref="ArgumentException">Our answer is not a finite number, or the reference is 0.</exception>
    public static double Count(double ours, string reference)
    {
        var (digits, power) = ReadNumber(reference);
        if (!double.IsFinite(ours)) throw new ArgumentException($"{ours} has no digits to compare", nameof(ours));
        if (digits.IsZero) throw new ArgumentException("no share of 0 can be worked out", nameof(reference));
        if (ours == 0) return 0;

        // ours = whole / 2^shift exactly, because a double has 53 binary digits
        var shift = 52 - Math.ILogB(ours);
        var whole = new BigInteger(Math.ScaleB(ours, shift));

        // both times 2^shift and 10^-power, where these are more than 1
        var a = whole * BigInteger.Pow(2, Math.Max(0, -shift)) * BigInteger.Pow(10, Math.Max(0, -power));
        var b = digits * BigInteger.Pow(2, Math.Max(0, shift)) * BigInteger.Pow(10, Math.Max(0, power));

        return a == b
            ? Most
            : Math.Clamp(BigInteger.Log10(BigInteger.Abs(b)) - BigInteger.Log10(BigInteger.Abs(a - b)), 0, Most);
    }

    /// <summary>-1.25e-3 is -125 times 10^-5.</summary>
    private static (BigInteger Digits, int Power) ReadNumber(string number)
    {
        var parts = number.Split('e', 'E');
        var decimals = parts[0].Split('.').ElementAtOrDefault(1)?.Length ?? 0;
        var power = parts.Length > 1 ? int.Parse(parts[1], CultureInfo.InvariantCulture) : 0;

        return (BigInteger.Parse(parts[0].Replace(".", ""), CultureInfo.InvariantCulture), power - decimals);
    }
}
