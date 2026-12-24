using System.Numerics;

namespace Covary.Numerics.Calculus;

/// <summary>
/// A dual number $a + b\varepsilon$, where $\varepsilon^2 = 0$: a value $a$ and its derivative $b$ with respect to one
/// chosen input. Arithmetic keeps both, so a calculation ends with its exact derivative, apart from rounding.
/// </summary>
/// <remarks>
/// For the derivative of $f$ at 2, take <c>f(new Dual(2, 1)).Derivative</c>, because $x$ changes at the same rate as
/// itself. For several inputs, use Gradient, for several outputs too, Jacobian, and for second derivatives, Hessian. A
/// function that is missing here needs its value, and its derivative times <c>x.Derivative</c>: the arctangent is
/// <c>new Dual(Math.Atan(x.Value), x.Derivative / (1 + x.Value * x.Value))</c>.
/// <para>
/// Comparisons ignore the derivative, so the result has that of the branch it takes. Where a step on the way is
/// infinite or infinitely steep, it can be 0 or NaN although the true one is finite: $x \sqrt{x}$ gives NaN at 0.
/// </para>
/// </remarks>
/// <param name="value">The value $a$.</param>
/// <param name="derivative">
/// The derivative $b$. Take 1 for the input that you differentiate by, and 0 for a constant.
/// </param>
public readonly partial struct Dual(double value, double derivative) : INumberBase<Dual>
{
    /// <summary>The value $a$.</summary>
    public double Value => value;

    /// <summary>The derivative $b$.</summary>
    public double Derivative => derivative;

    /// <summary>A constant, whose derivative is 0.</summary>
    public static implicit operator Dual(double value) => new(value, 0);

    // ----- arithmetic ------

    /// <summary>The sum, with the derivative $a' + b'$.</summary>
    public static Dual operator +(Dual a, Dual b) => new(a.Value + b.Value, a.Derivative + b.Derivative);

    /// <summary>The difference, with the derivative $a' - b'$.</summary>
    public static Dual operator -(Dual a, Dual b) => new(a.Value - b.Value, a.Derivative - b.Derivative);

    /// <summary>The value and the derivative with their signs changed.</summary>
    public static Dual operator -(Dual x) => new(-x.Value, -x.Derivative);

    /// <summary>The product, with the derivative $a'b + ab'$ (the product rule).</summary>
    public static Dual operator *(Dual a, Dual b)
    {
        // move the input by a small h, and a becomes a + a' * h:
        // (a + a' * h) * (b + b' * h) = a * b + (a' * b + a * b') * h + a' * b' * h^2
        // the derivative is what multiplies h, which is the product rule. Dual numbers define h^2 as 0
        // for x * x at 3, that is 1 * 3 + 3 * 1 = 6
        return new Dual(a.Value * b.Value, a.Derivative * b.Value + a.Value * b.Derivative);
    }

    /// <summary>The quotient, with the derivative $(a'b - ab') / b^2$ (the quotient rule).</summary>
    public static Dual operator /(Dual a, Dual b)
    {
        // q = a / b means q * b = a, so the product rule gives q' * b + q * b' = a'. Solve that for q'
        var quotient = a.Value / b.Value;

        return new Dual(quotient, (a.Derivative - quotient * b.Derivative) / b.Value);
    }

    // ----- functions ------

    /// <summary>At 0 the slope jumps from -1 to 1, and this gives 0, halfway between them.</summary>
    public static Dual Abs(Dual x)
    {
        if (x.Value == 0) return 0;

        return x.Value < 0 ? -x : x;
    }

    /// <summary>The larger of $a$ and $b$. If they are equal, the derivative is halfway between theirs.</summary>
    public static Dual Max(Dual a, Dual b) => Choose(Math.Max(a.Value, b.Value), a, b);

    /// <summary>The smaller of $a$ and $b$. If they are equal, the derivative is halfway between theirs.</summary>
    public static Dual Min(Dual a, Dual b) => Choose(Math.Min(a.Value, b.Value), a, b);

    /// <summary>At 0 the derivative is infinite, unless that of $x$ is 0. Then this one is 0 too.</summary>
    public static Dual Sqrt(Dual x)
    {
        var root = Math.Sqrt(x.Value);

        // the root of -0.0 is -0.0, and dividing by that would turn the infinite slope around
        return Chain(x, root, 1 / (2 * Math.Abs(root)));
    }

    /// <summary>
    /// $x$ to a power. Either can change with the input, so this covers both $x^2$ and $2^x$. If the power changes, $x$
    /// must be 0 or more, or the derivative is NaN.
    /// </summary>
    public static Dual Pow(Dual x, Dual power)
    {
        var value = Math.Pow(x.Value, power.Value);

        // if only x changes, the derivative is power * x^(power - 1). For x^0 = 1 that is 0, even at x = 0
        var fromBase = power.Value == 0 ? 0 : power.Value * Math.Pow(x.Value, power.Value - 1);

        // if only the power changes, x^power = exp(power * log(x)) has derivative x^power * log(x)
        // 0^power stays at 0 for every power above 0, although log(0) is infinite
        var fromPower = value == 0 ? 0 : value * Math.Log(x.Value);

        // Chain leaves out the one that does not change. (-3)^2 has a derivative, but log(-3) has no value
        return new Dual(value, Chain(x, value, fromBase).Derivative + Chain(power, value, fromPower).Derivative);
    }

    /// <summary>$e$ to the power $x$, which is its own derivative.</summary>
    public static Dual Exp(Dual x)
    {
        var exp = Math.Exp(x.Value);

        return Chain(x, exp, exp);
    }

    /// <summary>The natural logarithm.</summary>
    public static Dual Log(Dual x)
    {
        // Abs only matters at -0.0, as in Sqrt. Below 0 there is no logarithm
        return Chain(x, Math.Log(x.Value), 1 / Math.Abs(x.Value));
    }

    /// <summary>The sine of $x$, with the derivative $x' \cos x$.</summary>
    /// <param name="x">The angle in radians.</param>
    public static Dual Sin(Dual x) => Chain(x, Math.Sin(x.Value), Math.Cos(x.Value));

    /// <summary>The cosine of $x$, with the derivative $-x' \sin x$.</summary>
    /// <inheritdoc cref="Sin" path="/param" />
    public static Dual Cos(Dual x) => Chain(x, Math.Cos(x.Value), -Math.Sin(x.Value));

    /// <summary>The tangent of $x$, with the derivative $x' (1 + \tan^2 x)$.</summary>
    /// <inheritdoc cref="Sin" path="/param" />
    public static Dual Tan(Dual x)
    {
        var tan = Math.Tan(x.Value);

        return Chain(x, tan, 1 + tan * tan);
    }

    /// <summary>
    /// The hyperbolic tangent: an S-shaped curve from -1 to 1, as between the layers of a neural network.
    /// </summary>
    public static Dual Tanh(Dual x)
    {
        // the derivative is also 1 - tanh^2, but that loses its digits where tanh is close to 1
        var cosh = Math.Cosh(x.Value);

        return Chain(x, Math.Tanh(x.Value), 1 / (cosh * cosh));
    }

    // ----- comparisons ------

    /// <summary>Whether $a = b$. The derivatives do not count.</summary>
    public static bool operator ==(Dual a, Dual b) => a.Value == b.Value;

    /// <summary>Whether $a \ne b$. The derivatives do not count.</summary>
    public static bool operator !=(Dual a, Dual b) => a.Value != b.Value;

    /// <summary>Whether $a &lt; b$. The derivatives do not count.</summary>
    public static bool operator <(Dual a, Dual b) => a.Value < b.Value;

    /// <summary>Whether $a > b$. The derivatives do not count.</summary>
    public static bool operator >(Dual a, Dual b) => a.Value > b.Value;

    /// <summary>Whether $a \le b$. The derivatives do not count.</summary>
    public static bool operator <=(Dual a, Dual b) => a.Value <= b.Value;

    /// <summary>Whether $a \ge b$. The derivatives do not count.</summary>
    public static bool operator >=(Dual a, Dual b) => a.Value >= b.Value;

    /// <summary>Compares the values and ignores the derivatives, like the operators.</summary>
    public bool Equals(Dual other) => Value.Equals(other.Value);

    /// <summary>Whether it is a Dual with the same value. The derivatives do not count.</summary>
    public override bool Equals(object? obj) => obj is Dual other && Equals(other);

    /// <summary>The hash code of the value.</summary>
    public override int GetHashCode() => Value.GetHashCode();

    /// <summary>For example 9 (derivative 6).</summary>
    public override string ToString() => $"{Value} (derivative {Derivative})";

    /// <summary>The value of a function f at x, and its derivative there: f'(x) * x'.</summary>
    internal static Dual Chain(Dual x, double value, double derivative)
    {
        // the chain rule: if x changes 2 times as fast as the input, and f 3 times as fast as x, f changes 6 times as
        // fast as the input
        //
        // a constant x keeps f constant, even where f is infinitely steep and 0 * infinity would give NaN
        // an x that is only level at this point, like x^3 at 0, looks the same and also gets 0
        return new Dual(value, x.Derivative == 0 ? 0 : derivative * x.Derivative);
    }

    private static Dual Choose(double chosen, Dual a, Dual b)
    {
        if (a.Value == b.Value) return new Dual(chosen, (a.Derivative + b.Derivative) / 2);

        // Equals, because NaN == NaN is false
        return chosen.Equals(a.Value) ? a : b;
    }
}
