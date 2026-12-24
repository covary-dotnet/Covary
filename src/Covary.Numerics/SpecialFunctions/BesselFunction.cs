using System.Numerics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// The Bessel functions $J_\nu$, $Y_\nu$, $I_\nu$ and $K_\nu$ of any order $\nu$ from 0 up, whole or not. $J$ and $Y$
/// are the waves of something round, such as a drum or a ripple, and $I$ and $K$ are the growth and decay of heat in a
/// cylinder.
/// </summary>
/// <remarks>
/// $J$ and $Y$ solve $x^2 y'' + x y' + (x^2 - \nu^2) y = 0$. $I$ and $K$ solve $x^2 y'' + x y' - (x^2 + \nu^2) y = 0$.
/// </remarks>
public static class BesselFunction
{
    // J and Y take one step for each order, up to x
    private const double LargestOrder = 1_000_000;

    // below this, the second term of the series for J and I is less than 1e-16 of the first
    private const double SmallX = 1e-8;

    // up to here the log of gamma(order + 1) comes from its series, with all of its digits
    private const double SmallOrder = 0.02;

    // closer to 0 than this, numbers on the way to Y and K are too large for a double
    private const double SmallestX = 1e-300;

    /// <summary>The Bessel function of the first kind, which is finite at 0.</summary>
    /// <param name="order">From 0 to 1,000,000.</param>
    /// <param name="x">At least 0. For a whole order $n$, $J_n(-x) = (-1)^nJ_n(x)$.</param>
    /// <remarks>
    /// About 14 digits are right, or 12 for an order near 1,000,000, for answers down to $10^{-300}$. For an order
    /// below $x$ it is a wave of height $\sqrt{2 / (\pi x)}$. Close to one of its zeros, such as 2.4048 for order 0,
    /// the error is about $10^{-14}$ of that height, or $10^{-12}$ for an order near 1,000,000, and not of $J$, which
    /// is nearly 0.
    /// </remarks>
    public static double J(double order, double x)
    {
        CheckOrder(order);
        CheckNotNegative(x, nameof(x));
        if (x == 0) return order == 0 ? 1 : 0;

        // the series is (x / 2)^v / gamma(v + 1) * (1 - (x / 2)^2 / (v + 1) + ...)
        if (x < SmallX) return Math.Pow(x / 2, order) * Math.Exp(-GammaFunction.Log(order + 1));

        var (hankel, next) = Hankel(order, x);
        if (order <= x) return hankel.Real;

        // for an order above x, J falls towards 0 while Y grows, and Hankel has lost J in the rounding of Y
        // J(v + 1) * Y(v) - J(v) * Y(v + 1) = 2 / (pi * x), and with the ratio of the two J this gives J(v)
        var (y, nextY) = (hankel.Imaginary, next.Imaginary);
        if (double.IsInfinity(nextY)) return 0;
        return 2 / (Math.PI * x * (RatioOfOrders(order, x, sign: -1) * y - nextY));
    }

    /// <summary>The Bessel function of the second kind, which is minus infinity at 0.</summary>
    /// <param name="order">From 0 to 1,000,000.</param>
    /// <param name="x">At least $10^{-300}$.</param>
    /// <remarks>As accurate as <see cref="J"/>. It is minus infinity where it is too large for a double.</remarks>
    public static double Y(double order, double x)
    {
        CheckOrder(order);
        CheckNotTooSmall(x);

        // close to 0, Y is -gamma(v) / pi * (2 / x)^v, which is -1 / (pi * v * J), and the rest of it is about J
        if (x < SmallX)
        {
            var j = J(order, x);
            if (j < 1e-8) return -1 / (Math.PI * order * j);
        }

        return Hankel(order, x).Value.Imaginary;
    }

    /// <summary>The modified Bessel function of the first kind, which grows like $e^x / \sqrt{x}$.</summary>
    /// <param name="order">From 0 to 1,000,000.</param>
    /// <param name="x">At least 0. For a whole order $n$, $I_n(-x) = (-1)^nI_n(x)$.</param>
    /// <remarks>
    /// About 12 digits are right, or 9 for an order near 1,000,000. It is infinity above about $x = 713$, where LogI
    /// still has a value.
    /// </remarks>
    public static double I(double order, double x) => Math.Exp(LogI(order, x));

    /// <summary>The modified Bessel function of the second kind, which falls like $e^{-x} / \sqrt{x}$.</summary>
    /// <param name="order">From 0 to 1,000,000.</param>
    /// <param name="x">At least $10^{-300}$.</param>
    /// <remarks>
    /// About 12 digits are right, or 9 for an order near 1,000,000. It is 0 above about $x = 742$, where LogK still has
    /// a value.
    /// </remarks>
    public static double K(double order, double x) => Math.Exp(LogK(order, x));

    /// <summary>
    /// The log of $I$, for an $x$ or an order where $I$ itself is too large or too small for a double.
    /// </summary>
    /// <param name="order">From 0 to 1,000,000.</param>
    /// <param name="x">At least 0.</param>
    public static double LogI(double order, double x)
    {
        CheckOrder(order);
        CheckNotNegative(x, nameof(x));
        if (x == 0) return order == 0 ? 0 : double.NegativeInfinity;

        // At an order v close to 0 and small x, I is close to 1. Take the logs of its parts instead of rounding I to 1.
        // It is (x / 2)^v / gamma(v + 1) * (1 + z / (v + 1) + z^2 / (2! * (v + 1) * (v + 2)) + ...), z = (x / 2)^2.
        if (order < SmallOrder && x <= 1)
        {
            var z = (x / 2) * (x / 2);
            var term = z / (order + 1);
            var sum = term;
            for (var k = 2; term > 1e-17 * sum; k++)
            {
                term *= z / (k * (order + k));
                sum += term;
            }

            // For tiny sums, log(1 + sum) rounds to sum; this also avoids halving a subnormal number.
            var logOfSeries = sum < 1e-16 ? sum : SmallArguments.LogOnePlus(sum);
            return order * (Math.Log(x) - Math.Log(2)) - GammaFunction.LogNearOne(order) + logOfSeries;
        }

        // the same first term as for J
        if (x < SmallX) return order * (Math.Log(x) - Math.Log(2)) - GammaFunction.Log(order + 1);

        // I(v) * K(v + 1) + I(v + 1) * K(v) = 1 / x, and with the ratio of the two I this gives I(v)
        // the ratio takes about 6 * root(x) steps. Above 1e10 it is close to 1, and a log of 1e10 hides the difference
        var ratioOfI = x < 1e10 ? RatioOfOrders(order, x, sign: 1) : 1;
        var logNextK = LogAreaOfK(order + 1, x);
        var ratioOfK = Math.Exp(LogAreaOfK(order, x) - logNextK);

        return -Math.Log(x) - logNextK - Math.Log(1 + ratioOfI * ratioOfK);
    }

    /// <summary>
    /// The log of $K$, for an $x$ or an order where $K$ itself is too small or too large for a double.
    /// </summary>
    /// <param name="order">From 0 to 1,000,000.</param>
    /// <param name="x">At least $10^{-300}$.</param>
    public static double LogK(double order, double x)
    {
        CheckOrder(order);
        CheckNotTooSmall(x);

        return LogAreaOfK(order, x);
    }

    private static double LogAreaOfK(double order, double x)
    {
        // K is half the area under exp(order * t - x * cosh(t)), for t from minus to plus infinity
        // the peak is where the derivative of the exponent is 0, at sinh(t) = order / x. There x * cosh(t) is
        // root(order^2 + x^2), which is also the curvature. Take the height of the peak out, and measure from there
        // with cosh(peak + s) - cosh(peak) = 2 * sinh(peak + s / 2) * sinh(s / 2)
        var peak = Math.Asinh(order / x);
        var curvature = double.Hypot(order, x);
        double Height(double s) => Math.Exp(order * s - 2 * Math.Sinh(peak + s / 2) * Math.Sinh(s / 2) * x);

        // walk away from the peak on both sides, until a height is too small to matter
        var step = TrapeziumStep(curvature);
        var sum = Height(0);
        foreach (var direction in new[] { step, -step })
        {
            double height;
            var k = 0;
            do
            {
                k++;
                height = Height(k * direction);
                sum += height;
            } while (height > 1e-17 * sum);
        }

        return order * peak - curvature + Math.Log(step * sum / 2);
    }

    /// <summary>J + i * Y, the Hankel function, for this order and the next.</summary>
    internal static (Complex Value, Complex Next) Hankel(double order, double x)
    {
        // J(v + 1) = 2 * v / x * J(v) - J(v - 1), and the same for Y. Once the order is above x, Y grows and J falls
        // any error grows like Y. That does no harm to Y itself, but an error of 1e-16 in J(1, 1) becomes about 1e-8
        // in J(10, 1), which is only 2.6e-10
        var v = order - Math.Floor(order);
        var (value, next) = SmallOrderHankel(v, x);
        while (v < order)
        {
            if (double.IsInfinity(next.Imaginary)) return (next, next);

            v++;
            (value, next) = (next, 2 * v / x * next - value);
        }

        return (value, next);
    }

    /// <summary>The same, for an order below 1.</summary>
    private static (Complex Value, Complex Next) SmallOrderHankel(double order, double x)
    {
        // J + i * Y is 2 / (pi * i) * exp(-i * pi / 2 * order) * K(order, -i * x), and K is half the area in LogAreaOfK
        // there exp(i * x * cosh(t)) oscillates and never fades, so take the path of steepest descent instead:
        // on t = s + i * atan(sinh(s)), cosh(t) is 1 + i * sinh(s) * tanh(s). That leaves the constant exp(i * x)
        // and exp(-x * sinh(s) * tanh(s)), which only fades
        var (area, nextArea) = (Complex.Zero, Complex.Zero);
        var step = TrapeziumStep(x);
        double fade;
        var k = 0;
        do
        {
            var s = k * step;
            var (sinh, cosh) = (Math.Sinh(s), Math.Cosh(s));
            var t = new Complex(s, Math.Atan(sinh));
            var derivative = new Complex(1, 1 / cosh);
            fade = Math.Exp(-x * sinh * sinh / cosh);

            // s and -s together give exp(order * t) + exp(-order * t) = 2 * cosh(order * t). At s = 0 there is only one
            var height = (k == 0 ? 0.5 : 1) * fade * derivative;
            area += height * Complex.Cosh(order * t);
            nextArea += height * Complex.Cosh((order + 1) * t);
            k++;
        } while (fade * Math.Exp(2 * k * step) > 1e-17);

        // the next order turns by another exp(-i * pi / 2) = -i
        var turn = new Complex(double.CosPi(order / 2), -double.SinPi(order / 2));
        var wave = new Complex(Math.Cos(x), Math.Sin(x)) * turn * (2 * step / Math.PI);
        return (-Complex.ImaginaryOne * wave * area, -wave * nextArea);
    }

    /// <summary>
    /// I(order + 1) / I(order) for a sign of 1, and J(order + 1) / J(order) for -1, if the order is above x.
    /// </summary>
    private static double RatioOfOrders(double order, double x, int sign)
    {
        // the recurrence in Hankel, divided by J(v), says that J(v) / J(v - 1) = x / (2 * v - x * J(v + 1) / J(v))
        // putting it into itself again and again gives a fraction that starts far out and works down to this order
        // in this direction J grows, so an error fades. For I the sign is plus
        return x / ContinuedFraction.Evaluate(2 * (order + 1), n => (sign * x * x, 2 * (order + 1 + n)));
    }

    /// <summary>
    /// The step for a curve that fades on both sides, and is like exp(-curvature * s^2 / 2) at its peak.
    /// </summary>
    internal static double TrapeziumStep(double curvature)
    {
        // on such a curve the trapezium rule is far better than its name: each time the step is halved, the number of
        // right digits about doubles, or better. These steps give 15
        return Math.Min(0.09, 0.45 / Math.Sqrt(curvature));
    }

    private static void CheckOrder(double order)
    {
        if (order is not (>= 0 and <= LargestOrder))
            throw new ArgumentOutOfRangeException(
                nameof(order), order, "order must be from 0 to 1,000,000");
    }

    private static void CheckNotTooSmall(double x)
    {
        CheckFinite(x, nameof(x));
        if (x < SmallestX) throw new ArgumentOutOfRangeException(nameof(x), x, "x must be at least 1e-300");
    }
}
