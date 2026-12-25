using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Calculus;

/// <summary>
/// Solves an ordinary differential equation $y' = f(t, y)$, where you give the slope $f$. It starts from a known value
/// of $y$ (an initial value problem), or from conditions at both ends (a boundary value problem).
/// </summary>
/// <remarks>
/// SolveAdaptively chooses its own steps to meet a tolerance, so start with that one. SolveStiff is for when that one
/// needs far too many. Solve takes the number of steps you give it, which suits evenly spaced times, such as one value
/// for each day. SolveBoundaryValues is for conditions at both ends.
/// </remarks>
public static partial class DifferentialEquation
{
    // SolveAdaptively and SolveStiff take at least this many, unless the range is only a few doubles wide. While
    // nothing happens, every step looks good enough, and without a limit they would grow until one passed over a heater
    // that is on for a short time
    private const int FewestSteps = 100;

    // with a tolerance of 1e-8, a sine wave takes about 65 steps for each period, so this is enough for 1500 periods
    private const int MostSteps = 100_000;

    /// <summary>
    /// Estimates $y$ at evenly spaced times over a range, from its value at the start, with the classic Runge-Kutta
    /// method. There are <c>steps + 1</c> times, and the last value is $y$ at the end.
    /// </summary>
    /// <param name="slope">How fast $y$ changes, from the time $t$ and the value of $y$ then.</param>
    /// <param name="initial">What $y$ is at the start of range.</param>
    /// <param name="range">
    /// The time where $y$ is known and the time to stop at, in the units of $t$ in slope. <c>(5, 0)</c> goes backwards
    /// in time.
    /// </param>
    /// <param name="steps">How many steps to take, all of the same length. Try 100 first, and then 200.</param>
    /// <remarks>
    /// Too few steps can give a wrong answer without an error, so solve again with twice as many until it settles. Once
    /// two such answers are close, and differ by $d$, the second is off by about $d / 15$, and can be off by more than
    /// $d$ if slope jumps.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The estimate stops being finite, as after $y' = y^2$ blows up.
    /// </exception>
    public static Trajectory<double> Solve(
        Func<double, double, double> slope, double initial, (double From, double To) range, int steps)
    {
        ArgumentNullException.ThrowIfNull(slope);
        CheckFinite(initial, nameof(initial));

        // one value is a vector of length 1
        var path = Solve((t, y) => [slope(t, y[0])], [initial], range, steps);

        return OneValue(path);
    }

    /// <summary>
    /// The same for several values that affect each other, such as a position and a velocity. The slope of each value
    /// goes in the same place as the value.
    /// </summary>
    /// <inheritdoc
    /// cref="Solve(Func{double, double, double}, double, ValueTuple{double, double}, int)"
    /// path="/param" />
    /// <inheritdoc
    /// cref="Solve(Func{double, double, double}, double, ValueTuple{double, double}, int)"
    /// path="/remarks" />
    /// <exception cref="CalculationException">
    /// The estimate stops being finite, as after $y' = y^2$ blows up.
    /// </exception>
    public static Trajectory<Vector<double>> Solve(
        Func<double, Vector<double>, Vector<double>> slope,
        ReadOnlySpan<double> initial,
        (double From, double To) range,
        int steps)
    {
        CheckProblem(slope, initial, range);
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);

        var (from, to) = range;
        var times = Enumerable.Range(0, steps + 1).Select(i => double.Lerp(from, to, i / (double)steps)).ToArray();
        var values = new Vector<double>[steps + 1];

        values[0] = Vector<double>.From(initial);

        for (var i = 0; i < steps; i++)
        {
            values[i + 1] = RungeKuttaStep(slope, values[i], times[i], times[i + 1]);
            CheckIsFinite(values[i + 1], times[i + 1]);
        }

        return Path(times, values, (y, t, time) => RungeKuttaStep(slope, y, t, time));
    }

    /// <summary>
    /// Solves $y' = f(t, y)$ over a range, from the value of $y$ at the start, with the Runge-Kutta method of Dormand
    /// and Prince. It adapts the step size: short where $y$ changes quickly and long where it does not, so the times
    /// are not evenly spaced.
    /// </summary>
    /// <param name="slope">How fast $y$ changes, from the time $t$ and the value of $y$ then.</param>
    /// <param name="initial">What $y$ is at the start of range.</param>
    /// <param name="range">
    /// The time where $y$ is known and the time to stop at, in the units of $t$ in slope. <c>(5, 0)</c> goes backwards
    /// in time.
    /// </param>
    /// <param name="tolerance">
    /// The error to allow in each step, in the units of $y$, or as a share of $|y|$ where that is above 1. Try
    /// $10^{-8}$ first.
    /// </param>
    /// <param name="until">
    /// Ends the path at the first time when this becomes true, such as <c>(t, y) => y &lt; 1</c>, or
    /// <c>(t, y) => y[0] &lt; 0</c> if $y$ holds the height of a ball first. If it is true at the start, it has to
    /// become false first. The end of range is the latest time to look.
    /// </param>
    /// <remarks>
    /// The errors of the steps add up, so solve again with a tolerance 100 times smaller to see how many digits are
    /// right. Both must be far smaller than $y$ usually is, or the two can agree on a wrong answer. Where slope jumps,
    /// or becomes infinitely steep, as $\sqrt{t - 5}$ does at 5, end there and start again, because a step over that
    /// can be off by more than 1,000 times the tolerance. A change of slope shorter than 1/100 of the range can be
    /// missed.
    /// <para>
    /// The tolerance must be about 1,000 times smaller than a constant beside $y$ too, such as $K$ in
    /// $y' = -y / (K + y)$. If not, a step can take $y$ below $-K$, where it falls for ever without an error.
    /// <c>Math.Max(0, y)</c> in place of every $y$ prevents that.
    /// </para>
    /// <para>
    /// until is looked at after each step, so a change that turns back within one is missed, as where $y$ only touches
    /// a limit. For the highest point of a ball, use its speed: <c>y[1] &lt; 0</c>.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The steps become too short, as where $y' = y^2$ blows up, 100,000 of them are not enough, or until has not
    /// become true by the end of range.
    /// </exception>
    public static Trajectory<double> SolveAdaptively(
        Func<double, double, double> slope,
        double initial,
        (double From, double To) range,
        double tolerance,
        Func<double, double, bool>? until = null)
    {
        ArgumentNullException.ThrowIfNull(slope);
        CheckFinite(initial, nameof(initial));

        var path = SolveAdaptively(
            (t, y) => [slope(t, y[0])],
            [initial],
            range,
            tolerance,
            until is null ? null : (t, y) => until(t, y[0]));

        return OneValue(path);
    }

    /// <summary>The same for several values that affect each other. Each of them has to meet the tolerance.</summary>
    /// <inheritdoc
    /// cref="SolveAdaptively(Func{double, double, double}, double, ValueTuple{double, double}, double,
    /// Func{double, double, bool})"
    /// path="/param" />
    /// <inheritdoc
    /// cref="SolveAdaptively(Func{double, double, double}, double, ValueTuple{double, double}, double,
    /// Func{double, double, bool})"
    /// path="/remarks" />
    /// <exception cref="CalculationException">
    /// The steps become too short, as where $y' = y^2$ blows up, 100,000 of them are not enough, or until has not
    /// become true by the end of range.
    /// </exception>
    public static Trajectory<Vector<double>> SolveAdaptively(
        Func<double, Vector<double>, Vector<double>> slope,
        ReadOnlySpan<double> initial,
        (double From, double To) range,
        double tolerance,
        Func<double, Vector<double>, bool>? until = null)
    {
        CheckProblem(slope, initial, range);
        CheckPositive(tolerance, nameof(tolerance));

        var (from, to) = range;
        var times = new List<double> { from };
        var values = new List<Vector<double>> { Vector<double>.From(initial) };
        var atStart = SlopeAt(slope, from, values[0]);

        Vector<double> Step(Vector<double> y, double t, double time) =>
            DormandPrinceStep(slope, y, SlopeAt(slope, t, y), t, time).Y;
        bool IsTrueAt(double t, Vector<double> y) => until is not null && until(t, y[..]);
        var wasTrue = IsTrueAt(from, values[0]);

        // begin with the longest step, and shorten it if the error is too large. Both are negative backwards in time
        var shortest = Rounding.ShortestStep(Math.Max(Math.Abs(from), Math.Abs(to)));
        var longest = Math.CopySign(Math.Max(Math.Abs(to - from) / FewestSteps, shortest), to - from);
        // if until is true at the start, it may be false only briefly, as in a bounce, so begin with the shortest
        var step = wasTrue ? Math.CopySign(shortest, longest) : longest;

        while (times[^1] != to)
        {
            var (t, y) = (times[^1], values[^1]);
            CheckCanContinue(t, step, times.Count - 1, IfStiff);

            // end exactly at to. Stretch the last step by up to a tenth, so that no tiny one is left over
            var next = Math.Abs(to - t) <= 1.1 * Math.Abs(step) ? to : t + step;
            var (yNext, atNext, error) = DormandPrinceStep(slope, y, atStart, t, next);
            var scaledError = LargestScaledError(error, y, tolerance);

            // if a path starts infinitely steep, as for y' = root(t) from 0, this error is 37 times too small. So the
            // first step also has to agree with two halves of it, up to rounding, which can move y by a few 1e-16 of y
            if (scaledError <= 1 && times.Count == 1)
            {
                var middle = (t + next) / 2;
                var halves = Step(Step(y, t, middle), middle, next);
                var beyondRounding = Vector<double>.Create(
                    y.Length, i => Math.Max(0, Math.Abs(yNext[i] - halves[i]) - 1e-15 * Math.Abs(yNext[i])));
                var difference = LargestScaledError(beyondRounding, y, tolerance);
                if (difference > 1) scaledError = difference;
            }

            // the last slope of this step is also the first of the next one ("first same as last")
            if (scaledError <= 1)
            {
                times.Add(next);
                values.Add(yNext);
                atStart = atNext;

                var isTrue = IsTrueAt(next, yNext);
                if (isTrue && !wasTrue)
                {
                    // it became true somewhere in this step, so take a shorter one that ends there
                    times[^1] = FirstTime(time => IsTrueAt(time, Step(y, t, time)), t, next);
                    values[^1] = Step(y, t, times[^1]);
                    return Path(times.ToArray(), values.ToArray(), Step);
                }

                wasTrue = isTrue;
            }

            step = NextStep(next - t, scaledError, order: 5, longest);
        }

        // the first change from false to true ends the path, so wasTrue now means that until was true at every step
        if (until is not null) throw NeverBecameTrue(wasTrue, from, to);

        return Path(times.ToArray(), values.ToArray(), Step);
    }

    private static CalculationException NeverBecameTrue(bool wasAlwaysTrue, double from, double to) => new(wasAlwaysTrue
        ? $"until was true at every step from t = {from} to {to}, but it has to be false first. It may be the " +
          "wrong way round, or the path may begin past the limit"
        : $"until did not become true at any step from t = {from} to {to}. Make the range longer, or " +
          $"add || t {(from <= to ? ">=" : "<=")} {to} to until if the path may end there");

    /// <summary>When a condition becomes true, if it is false at the time before and true at the one after.</summary>
    private static double FirstTime(Func<double, bool> isTrue, double before, double after)
    {
        // halve the gap until its ends are neighbouring doubles
        while (true)
        {
            var middle = (before + after) / 2;
            if (middle == before || middle == after) return after;

            if (isTrue(middle)) after = middle;
            else before = middle;
        }
    }

    /// <summary>A path that finds y between two of its times with a shorter step from the first one.</summary>
    private static Trajectory<Vector<double>> Path(
        double[] times, Vector<double>[] values, Func<Vector<double>, double, double, Vector<double>> step)
    {
        // the caller may change what it gets, so keep these values and give copies away
        var copies = Array.ConvertAll(values, y => y[..]);

        return new Trajectory<Vector<double>>(times, copies, (i, time) =>
        {
            if (time == times[i]) return values[i][..];

            // repeat the whole step first. Without that, a slope that used the counter of a loop gave a wrong number
            // without a word. A sum in parallel can round differently each time, so allow for that in each value
            var (start, end) = (values[i], values[i + 1]);
            var again = step(start, times[i], times[i + 1]);
            var isSame = Enumerable.Range(0, end.Length).All(
                j => Math.Abs(again[j] - end[j]) <= 1e-9 * (Math.Abs(start[j]) + Math.Abs(end[j])));
            if (!isSame)
                throw new InvalidOperationException(
                    "Repeating a step no longer ends where it did. slope may use a variable that has changed since, " +
                    "such as the counter of a loop, or a random number");

            var y = step(start, times[i], time);
            CheckIsFinite(y, time);
            return y;
        });
    }

    /// <summary>The same solution, with a double in place of each vector of length 1.</summary>
    private static Trajectory<double> OneValue(Trajectory<Vector<double>> path) =>
        new(path.Times, path.Values.Select(y => y[0]).ToArray(), (_, time) => path.At(time)[0]);

    private static void CheckIsFinite(Vector<double> y, double t)
    {
        if (!TensorPrimitives.IsFiniteAll(y.AsSpan()))
            throw new CalculationException(
                $"The solution is no longer finite at t = {t}. It may grow without limit near there, need more " +
                "steps, or reach a point where slope has no value");
    }

    private static void CheckProblem(
        Func<double, Vector<double>, Vector<double>> slope,
        ReadOnlySpan<double> initial,
        (double From, double To) range)
    {
        ArgumentNullException.ThrowIfNull(slope);
        CheckValues(initial, nameof(initial));
        CheckRange(range);
    }

    private static void CheckRange((double From, double To) range)
    {
        if (!double.IsFinite(range.From) || !double.IsFinite(range.To))
            throw new ArgumentOutOfRangeException(nameof(range), range, "both ends of range must be finite");
        if (!double.IsFinite(range.To - range.From))
            throw new ArgumentOutOfRangeException(
                nameof(range), range, $"range is too long, as the distance from {range.From} to {range.To} overflows");
    }

    private static Vector<double> SlopeAt(
        Func<double, Vector<double>, Vector<double>> slope, double time, Vector<double> value)
    {
        // copy both ways, because slope may change the vector it is given, or reuse the one it returns
        var result = slope(time, value[..])[..];
        if (result.Length != value.Length)
            throw new ArgumentException(
                $"slope must give as many values as y has, {value.Length}, but gave {result.Length}", nameof(slope));

        return result;
    }

    private static Vector<double> RungeKuttaStep(
        Func<double, Vector<double>, Vector<double>> slope, Vector<double> y, double t, double next)
    {
        // the slope changes during the step, so measure it four times, each time using the last slope to estimate y
        // for y' = y from 1, with a step of 1, the slopes are 1, 1.5, 1.75 and 2.75
        var step = next - t;
        var middle = (t + next) / 2;

        var atStart = SlopeAt(slope, t, y);
        var atMiddle = SlopeAt(slope, middle, y + step / 2 * atStart);
        var atMiddleAgain = SlopeAt(slope, middle, y + step / 2 * atMiddle);
        var atEnd = SlopeAt(slope, next, y + step * atMiddleAgain);

        // Simpson's rule averages a curve as (start + 4 * middle + end) / 6. The middle was measured twice, so each
        // one counts 2. The example gives 1 + (1 + 3 + 3.5 + 2.75) / 6 = 2.708, and the exact answer is e = 2.718
        return y + step / 6 * (atStart + 2 * atMiddle + 2 * atMiddleAgain + atEnd);
    }

    /// <summary>Gives y at next, the slope there, and an estimate of the error of this step.</summary>
    private static (Vector<double> Y, Vector<double> Slope, Vector<double> Error) DormandPrinceStep(
        Func<double, Vector<double>, Vector<double>> slope, Vector<double> y, Vector<double> k1, double t, double next)
    {
        // an embedded pair: the same slopes give one answer of order 5, which matches the Taylor series of y up to h^5,
        // and one of order 4. They differ by about the error of the second. Keep the first, which is usually closer
        //
        // Dormand and Prince solved for these fractions in 1980. Each row adds up to the part of the step it covers,
        // as in 3/40 + 9/40 = 3/10
        var h = next - t;

        var k2 = SlopeAt(slope, t + h / 5, y + h / 5 * k1);
        var k3 = SlopeAt(slope, t + h * 3 / 10, y + h * (3.0 / 40 * k1 + 9.0 / 40 * k2));
        var k4 = SlopeAt(slope, t + h * 4 / 5, y + h * (44.0 / 45 * k1 - 56.0 / 15 * k2 + 32.0 / 9 * k3));
        var k5 = SlopeAt(
            slope,
            t + h * 8 / 9,
            y + h * (19372.0 / 6561 * k1 - 25360.0 / 2187 * k2 + 64448.0 / 6561 * k3 - 212.0 / 729 * k4));
        var k6 = SlopeAt(
            slope,
            next,
            y + h * (9017.0 / 3168 * k1 - 355.0 / 33 * k2 + 46732.0 / 5247 * k3 + 49.0 / 176 * k4
                     - 5103.0 / 18656 * k5));

        var yNext = y + h * (35.0 / 384 * k1 + 500.0 / 1113 * k3 + 125.0 / 192 * k4 - 2187.0 / 6784 * k5
                             + 11.0 / 84 * k6);
        var k7 = SlopeAt(slope, next, yNext);

        // the answer of order 5 minus the one of order 4, so these fractions add up to 0
        var error = h * (71.0 / 57600 * k1 - 71.0 / 16695 * k3 + 71.0 / 1920 * k4 - 17253.0 / 339200 * k5
                         + 22.0 / 525 * k6 - 1.0 / 40 * k7);

        return (yNext, k7, error);
    }

    /// <summary>The largest error, divided by what is allowed, so a step is good enough at 1 or less.</summary>
    private static double LargestScaledError(Vector<double> error, Vector<double> y, double tolerance)
    {
        var largest = 0.0;
        for (var i = 0; i < y.Length; i++)
        {
            // tolerance * |y| alone would allow no error at all where y passes through 0
            var allowed = tolerance * Math.Max(1, Math.Abs(y[i]));
            largest = Math.Max(largest, Math.Abs(error[i]) / allowed);
        }

        // slope had no value somewhere in this step, such as root(y) below 0. A shorter step may stay clear of it
        return double.IsNaN(largest) ? double.PositiveInfinity : largest;
    }

    /// <summary>The length to try after a step with this error, whether it was good enough or not.</summary>
    private static double NextStep(double step, double scaledError, int order, double longest)
    {
        // scaledError = c * step^order, so step * scaledError^(-1 / order) would make it 1. If the order is 5 and the
        // error is 32 times too large, that is half of the step. Aim for 0.9 of it, because a step that fails is
        // wasted, and limit the factor, because the rule only holds for short steps
        var factor = Math.Pow(scaledError, -1.0 / order);
        var next = step * Math.Clamp(0.9 * factor, 0.2, 5);
        return Math.Abs(next) > Math.Abs(longest) ? longest : next;
    }

    private const string IfStiff =
        "Solve a shorter range, or try a tolerance 100 times larger: if that does not get about twice as far, the " +
        "equation is probably stiff, so use SolveStiff";

    private static void CheckCanContinue(double t, double step, int stepsTaken, string advice)
    {
        // the slopes are measured at 6 times that have to be different doubles, and the closest are 4/5 and 8/9 of a
        // step. In the shortest step they are 16 * 4/45 = 1.4 gaps between doubles apart
        if (Math.Abs(step) < Rounding.ShortestStep(t))
            throw new CalculationException(
                $"The steps became too short at t = {t}. The solution may grow without limit near there, or reach a " +
                "point where slope jumps far or has no value");

        if (stepsTaken >= MostSteps)
            throw new CalculationException($"The solution only reached t = {t} after {stepsTaken} steps. {advice}");
    }
}
