using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Sampling;

/// <summary>
/// A lower and an upper limit for each unknown. A sampler moves y, which has no limits, in place of x: the log of x for
/// one that stays above 0, and the log-odds for one between 0 and 1.
/// </summary>
internal sealed class Limits
{
    // without its limit, a standard deviation goes below 0. There Normal throws, and Math.Log gives NaN
    private const string Advice = "If such a value makes no sense, give a lower or an upper limit, such as a lower " +
        "limit of 0 for a standard deviation. If no limit describes it, return minus infinity there";

    private readonly Vector<double> _lower;
    private readonly Vector<double> _upper;

    private Limits(Vector<double> lower, Vector<double> upper)
    {
        _lower = lower;
        _upper = upper;
    }

    /// <summary>The limits of the caller, where a list that was left out means none.</summary>
    public static Limits Checked(
        ReadOnlySpan<double> initial, ReadOnlySpan<double> lower, ReadOnlySpan<double> upper)
    {
        var n = initial.Length;
        if (!IsLeftOut(lower) && lower.Length != n)
            throw new ArgumentException($"Expected {n} limits, but got {lower.Length}", nameof(lower));
        if (!IsLeftOut(upper) && upper.Length != n)
            throw new ArgumentException($"Expected {n} limits, but got {upper.Length}", nameof(upper));

        var lowest = Vector<double>.Create(n, _ => double.NegativeInfinity);
        var highest = Vector<double>.Create(n, _ => double.PositiveInfinity);
        for (var i = 0; i < n; i++)
        {
            if (!IsLeftOut(lower)) lowest[i] = lower[i];
            if (!IsLeftOut(upper)) highest[i] = upper[i];

            // not initial <= lowest || ..., so that a limit of NaN is refused too
            if (!(lowest[i] < initial[i] && initial[i] < highest[i]))
                throw new ArgumentException(
                    $"initial[{i}] is {initial[i]}, but must be above {lowest[i]} and below {highest[i]}",
                    nameof(initial));
        }

        return new Limits(lowest, highest);
    }

    /// <summary>Refuses limits so far from the guess that rounding would leave only a few different draws.</summary>
    public void CheckDistance(ReadOnlySpan<double> initial, ReadOnlySpan<double> initialSpread)
    {
        for (var i = 0; i < initial.Length; i++)
        {
            // for x = lower + e^y at 1e16 above the limit, y is 37. Doubles there are 7e-15 apart, and so x moves in
            // steps of 7e-15 * 1e16 = 70. Ask for about 70 such steps in one spread, as Nuts needs some to compare a
            // gradient with the values
            var distance = Math.Min(initial[i] - _lower[i], _upper[i] - initial[i]);
            if (double.IsFinite(distance) && initialSpread[i] < 5e-13 * distance)
                throw new ArgumentException(
                    $"initialSpread[{i}] is {initialSpread[i]}, but the nearest limit is {distance:G3} away from " +
                    $"initial[{i}], where rounding hides such small steps. Give closer limits, or infinity for none",
                    nameof(initialSpread));
        }
    }

    /// <summary>Whether every value is finite, and inside its limits but not on one.</summary>
    public bool Contain(Vector<double> x)
    {
        for (var i = 0; i < x.Length; i++)
        {
            if (!double.IsFinite(x[i]) || x[i] <= _lower[i] || x[i] >= _upper[i]) return false;
        }

        return true;
    }

    public Vector<double> ToFree(Vector<double> x) => Vector<double>.Create(x.Length, i => KindOf(i) switch
    {
        Kind.None => x[i],
        Kind.Lower => Math.Log(x[i] - _lower[i]),
        Kind.Upper => Math.Log(_upper[i] - x[i]),
        _ => Math.Log((x[i] - _lower[i]) / (_upper[i] - x[i]))
    });

    /// <summary>Undoes <see cref="ToFree"/>.</summary>
    public Vector<double> FromFree(Vector<double> y) => Vector<double>.Create(y.Length, i => KindOf(i) switch
    {
        Kind.None => y[i],
        Kind.Lower => _lower[i] + Math.Exp(y[i]),
        Kind.Upper => _upper[i] - Math.Exp(y[i]),
        _ => BetweenLimits(y[i], i)
    });

    private double BetweenLimits(double y, int unknown)
    {
        // x = lower + width / (1 + e^-y), which is also upper - width / (1 + e^y)
        // count from the nearer limit, or rounding would lose a small distance to it. Written with e^-|y|, which cannot
        // overflow, that distance is width * e^-|y| / (1 + e^-|y|)
        var small = Math.Exp(-Math.Abs(y));
        var distance = (_upper[unknown] - _lower[unknown]) * (small / (1 + small));

        return y < 0 ? _lower[unknown] + distance : _upper[unknown] - distance;
    }

    /// <summary>
    /// The log density of y, from the caller's function of x. It is minus infinity where x is outside the limits.
    /// </summary>
    /// <exception cref="CalculationException">The function fails, or gives NaN or infinity.</exception>
    public double LogDensityAt(Func<Vector<double>, double> logDensity, Vector<double> y)
    {
        // a value can round onto its limit, where a standard deviation of 0 has no density, or to infinity
        var x = FromFree(y);
        if (!Contain(x)) return double.NegativeInfinity;

        double value;
        try
        {
            value = logDensity(x);
        }
        catch (Exception error) when (error is ArgumentException or CalculationException or ArithmeticException)
        {
            throw new CalculationException(
                $"The log density failed at p = {FromFree(y)}. {Advice}", error);
        }

        // leaving such a point out would cut off a part of the distribution without a word
        if (double.IsNaN(value) || double.IsPositiveInfinity(value))
            throw new CalculationException(
                $"The log density is {value} at p = {FromFree(y)}, but must be a number. {Advice}");

        return value + LogDerivative(y);
    }

    /// <summary>The same with its gradient by y.</summary>
    /// <exception cref="CalculationException">As above, or the gradient is not finite.</exception>
    public Evaluation<double> EvaluateAt(Func<Vector<double>, Evaluation<double>> logDensity, Vector<double> y)
    {
        var ofX = default(Evaluation<double>);
        var value = LogDensityAt(x => (ofX = logDensity(x)).Value, y);
        if (double.IsNegativeInfinity(value)) return new Evaluation<double>(value, new Vector<double>(y.Length));

        CheckFiniteGradient(ofX.Gradient, y);

        return new Evaluation<double>(value, Vector<double>.Create(y.Length, i =>
        {
            // the chain rule, and then the derivative of log |dx / dy|, which was added to the value
            var size = Math.Exp(LogDerivative(y[i], i));
            return KindOf(i) switch
            {
                Kind.None => ofX.Gradient[i],
                Kind.Lower => ofX.Gradient[i] * size + 1,
                Kind.Upper => ofX.Gradient[i] * -size + 1,
                _ => ofX.Gradient[i] * size - Math.Tanh(y[i] / 2)
            };
        }));
    }

    private void CheckFiniteGradient(Vector<double> gradient, Vector<double> y)
    {
        if (gradient.Length != y.Length)
            throw new ArgumentException(
                $"logDensity gave a gradient of {gradient.Length} values for {y.Length} unknowns", "logDensity");

        for (var i = 0; i < y.Length; i++)
        {
            if (!double.IsFinite(gradient[i]))
                throw new CalculationException(
                    $"The gradient by p[{i}] is {gradient[i]} at p = {FromFree(y)}, but must be finite. {Advice}");
        }
    }

    /// <summary>
    /// The log of the size of dx / dy, added up over the unknowns. Add it to the log density of x for that of y.
    /// </summary>
    private double LogDerivative(Vector<double> y)
    {
        // a density is probability per unit, so a change of unit changes it: p(y) = p(x) * |dx / dy|
        // for x = e^y, 1 unit of y at x = 100 covers about 100 units of x, and only 1 at x = 1. So dx / dy = e^y
        // leaving it out is a common mistake, and gives another distribution without an error
        var sum = 0.0;
        for (var i = 0; i < y.Length; i++) sum += LogDerivative(y[i], i);
        return sum;
    }

    /// <summary>
    /// How far to move each y at first: as far as initialSpread moves x. A y that stands for a log moves by at most 2,
    /// which is already a factor of 7.
    /// </summary>
    public Vector<double> FirstSteps(Vector<double> y, Vector<double> initialSpread) => Vector<double>.Create(
        y.Length,
        i => KindOf(i) == Kind.None
            ? initialSpread[i]
            : Math.Min(initialSpread[i] / Math.Exp(LogDerivative(y[i], i)), 2));

    private double LogDerivative(double y, int unknown) => KindOf(unknown) switch
    {
        Kind.None => 0,
        Kind.Lower or Kind.Upper => y,

        // width * s * (1 - s), where s = 1 / (1 + e^-y). It is the same for -y, so use the side that cannot overflow
        _ => Math.Log(_upper[unknown] - _lower[unknown]) - Math.Abs(y) - 2 * Math.Log(1 + Math.Exp(-Math.Abs(y)))
    };

    private Kind KindOf(int unknown) => (double.IsFinite(_lower[unknown]), double.IsFinite(_upper[unknown])) switch
    {
        (false, false) => Kind.None,
        (true, false) => Kind.Lower,
        (false, true) => Kind.Upper,
        (true, true) => Kind.Both
    };

    private enum Kind
    {
        None,
        Lower,
        Upper,
        Both
    }
}
