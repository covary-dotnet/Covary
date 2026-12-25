using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Calculus;

/// <summary>
/// The derivative of a function, $f'(x) = \lim_{h \to 0} (f(x + h) - f(x)) / h$, estimated from its values on both
/// sides of $x$.
/// </summary>
public static class Derivative
{
    // the estimates have to agree to within this relative error. The answer is usually right to 10 digits or more
    private const double Accuracy = 1e-7;

    // a slope that is small beside f(x) has fewer digits to give, but at least 4 have to be clear of rounding error
    private const double AccuracyBesideRounding = 1e-4;

    // sin(4 * pi * x) is 0 at 1, 1/2 and 1/4, so from 0 the first three slopes agree by accident
    private const int FewestSteps = 4;

    // the last step is 2^-19 of the first, about 2 millionths
    private const int MostSteps = 20;

    private const string OutsideHint = ". If f has values closer to x, use a smaller largestStep";

    /// <summary>Estimates the derivative of $f$ at $x$, usually to 10 digits or more.</summary>
    /// <param name="f">A function with a value everywhere within largestStep of $x$, on both sides.</param>
    /// <param name="x">Where to find the slope.</param>
    /// <param name="largestStep">
    /// How far from $x$ to start. Choose a distance over which $f$ bends gently: 1 for $\sin(x)$ at any $x$, 0.001 for
    /// $\sin(1000 x)$, and $|x| / 2$ for $1 / x$ or $\log(x)$. Ten times too long or too short rarely matters, if $f$
    /// has values that far out.
    /// </param>
    /// <remarks>
    /// Detail finer than about an eighth of largestStep can be missed. A slope that is small beside $f(x)$ keeps fewer
    /// digits: 5 at $10^{-8} |f(x)| / h$, where $h$ is largestStep, and 4 at $3 \times 10^{-9}$ of $|f(x)| / h$. Below
    /// that a curve can throw, and below $1.8 \times 10^{-10}$ a line does too. It is given as 0 if $f$ moves by at
    /// most two gaps between doubles, or if rounding hides it and slopes further out are $10^7$ times larger.
    /// <para>
    /// Calculate $f$ in double, and without large numbers that cancel: rounding can hide the slope of a float, or of
    /// <c>1e9 + Math.Sin(x) - 1e9</c>. This usually throws, but the estimates can agree by accident, and then the slope
    /// is wrong without an error.
    /// </para>
    /// <para>If $f$ can be written with Dual, that gives the exact derivative.</para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The estimates do not agree, as at a corner or a jump. They may differ by $10^{-7}$ of the steepest slope nearby,
    /// and by up to $10^{-4}$ of the slope at $x$ where $f(x)$ is large beside it. Or the rounding of $f$ hides the
    /// slope, or $f$ is not finite at a point it uses.
    /// </exception>
    public static double At(Func<double, double> f, double x, double largestStep) =>
        At(f, x, largestStep, allowedError: 0);

    /// <summary>The same, but an error of up to allowedError is accepted, however small the slope is.</summary>
    internal static double At(Func<double, double> f, double x, double largestStep, double allowedError)
    {
        ArgumentNullException.ThrowIfNull(f);
        CheckFinite(x, nameof(x));
        CheckPositive(largestStep, nameof(largestStep));
        if (x + largestStep == x)
            throw new ArgumentOutOfRangeException(
                nameof(largestStep), largestStep, $"largestStep is too small to move x, which is {x}");

        // the derivative is the limit of (f(x + step) - f(x)) / step as the step shrinks, and it has to be the same
        // from both sides. For |x| at 0 it is -1 from the left and 1 from the right, so there is no derivative
        // tiny steps lose digits, as sin(1 + 1e-10) and sin(1) share their first 10. Extrapolate from longer ones
        var valueAtX = f.FiniteValueAt(x);
        var roundingError = Rounding.MachineEpsilon<double>() * Math.Abs(valueAtX);
        var largestChange = 0.0; // the furthest that any value of f has been from f(x)
        var steepest = new double[MostSteps]; // the steeper side at each step, before extrapolation
        var lastVisible = 0; // the shortest step where f moved by clearly more than its rounding error
        double? largestHidden = null; // set if rounding could hide a slope as large as this
        double[] left = [];
        double[] right = [];

        for (var i = 0; i < MostSteps; i++)
        {
            // take x away again, so that this is the real distance to x + step after rounding
            var step = x + largestStep * Math.Pow(0.5, i) - x;
            if (step == 0) break;

            var changeLeft = valueAtX - f.FiniteValueAt(x - step, OutsideHint);
            var changeRight = f.FiniteValueAt(x + step, OutsideHint) - valueAtX;
            var change = Math.Max(Math.Abs(changeLeft), Math.Abs(changeRight));
            largestChange = Math.Max(largestChange, change);
            steepest[i] = change / step;
            if (change > 10 * roundingError) lastVisible = i;

            var (previousLeft, previousRight) = (left, right);
            left = Extrapolate(previousLeft, changeLeft / step);
            right = Extrapolate(previousRight, changeRight / step);
            if (i + 1 < FewestSteps) continue;

            // sin(x)^2 + cos(x)^2 is always 1, but some values come out as 0.9999999999999999, the double next to 1.
            // The slopes between those are only noise, so f is flat if it never moved by more than two such gaps
            var largestValue = Math.Abs(valueAtX) + largestChange;
            if (largestChange <= 2 * (Math.BitIncrement(largestValue) - largestValue)) return 0;

            // entry 0 is the slope before extrapolation. Measure the error relative to that, as the derivative can be 0
            var slope = (left[^1] + right[^1]) / 2;
            var allowed = Math.Max(allowedError, Accuracy * steepest[i]);

            // 1 + 1e-8 * x changes by 1e-9 for a step of 1/8, which leaves 7 of its 16 digits for the slope, and a
            // shorter step leaves fewer. Extrapolation makes the rounding error up to 8 times larger
            // below a thousandth of the first step, estimates that agree are more often ripples of f than its slope
            var slopeError = 10 * roundingError / step;
            if (i < MostSteps / 2)
            {
                if (slopeError <= AccuracyBesideRounding * Math.Abs(slope)) allowed = Math.Max(allowed, slopeError);
                else if (HaveConverged(previousLeft, left, previousRight, right, slopeError))
                    largestHidden ??= Math.Abs(slope) + slopeError;
            }

            // dividing by a shorter step makes rounding matter more, and then agreement proves nothing
            // go on, as 1 + x^3 - x is 1 at -1, 0 and 1: for a step of 1 its slope at 0 is 0, which allows no error
            if (roundingError / step > allowed) continue;

            if (HaveConverged(previousLeft, left, previousRight, right, allowed)) return slope;
        }

        // x^20 is so flat at 0 that its slopes shrink faster than extrapolation forgets the longer steps. Halving the
        // step divides the slope of x^n by 2^(n - 1), so 12 halvings divide it by 2^24, 17 million, if n is 3, and by
        // more if f is flatter. With any slope at x itself they would stop shrinking
        if (steepest[lastVisible] < Accuracy * steepest[Math.Max(0, lastVisible - 12)]) return 0;

        if (largestHidden is { } hidden)
            throw new CalculationException(
                $"The estimates of f'({x}) do not converge: the rounding of f({x}) = {valueAtX} could hide a slope " +
                $"as large as {hidden:G2}. Take a large constant out of f, or use a longer largestStep");

        throw new CalculationException(
            $"The estimates of f'({x}) do not converge: {left[^1]:G6} from the left and {right[^1]:G6} from the " +
            $"right. Use a largestStep well below {largestStep}, unless f has a corner or a jump, or is rounded, as " +
            "a float is");
    }

    /// <summary>Whether the best estimate has stopped moving on each side, and both sides agree.</summary>
    private static bool HaveConverged(
        double[] previousLeft, double[] left, double[] previousRight, double[] right, double allowed) =>
        Math.Abs(left[^1] - previousLeft[^1]) <= allowed
        && Math.Abs(right[^1] - previousRight[^1]) <= allowed
        && Math.Abs(right[^1] - left[^1]) <= allowed;

    /// <summary>
    /// Adds the slope for half the last step. Entry j of the result has j parts of the error taken out, and the last
    /// entry is the best estimate.
    /// </summary>
    private static double[] Extrapolate(double[] previous, double slope)
    {
        // Richardson extrapolation. For x^3 at 2 the slope to 2 + step is 12 + 6 * step + step^2, and we want the 12
        //   step 1:    19
        //   step 1/2:  15.25    11.5
        //   step 1/4:  13.5625  11.875  12
        // halving the step halves 6 * step, so 2 * 15.25 - 19 = 11.5 has none of it. What is left is 12 - 2 * step^2,
        // for the newer step. That error falls to a quarter each time, so (4 * 11.875 - 11.5) / 3 = 12
        var row = new double[previous.Length + 1];
        row[0] = slope;
        for (var j = 1; j < row.Length; j++)
        {
            // the same as (2^j * new - old) / (2^j - 1)
            row[j] = row[j - 1] + (row[j - 1] - previous[j - 1]) / (Math.Pow(2, j) - 1);
        }

        return row;
    }
}
