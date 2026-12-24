using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Calculus;

public static partial class DifferentialEquation
{
    // the error of a step shrinks with its length to this power. At a tolerance of 1e-8, order 4 needs 2 to 9 times as
    // many steps, and above 6 each step costs more than it saves
    private const int StiffOrder = 6;

    private const string IfSwinging =
        "Use a larger tolerance or a shorter range if y has to follow every swing, or look whether slope jumps as y " +
        "passes a value, and holds y there";

    /// <summary>
    /// Solves a stiff equation, where a part of $y$ settles far faster than the rest, such as heat in a rod or a
    /// chemical reaction. SolveAdaptively then needs tiny steps to the end, and this does not. It uses the implicit
    /// Euler method, with Richardson extrapolation.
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
    /// Ends the path at the first time when this becomes true, such as <c>(t, y) => y &lt; 1</c>. It works as in
    /// SolveAdaptively.
    /// </param>
    /// <remarks>
    /// Where slope jumps as $y$ passes a value, end there with until and start again, because no tolerance notices that
    /// jump. If it jumps at 0 and $y$ dies away, end once $y$ is small, such as <c>y[0] &lt; 1e-12</c>, because after
    /// that rounding decides the sign of $y$. A change of slope shorter than 1/100 of the range can be missed. The
    /// errors of the steps add up, so solve again with a tolerance 100 times smaller to see how many digits are right.
    /// <para>
    /// Each step solves simultaneous equations, one for each value of $y$, so its time grows with the cube of their
    /// number. A few hundred is about the most that is practical. slope has to give a number a little beside $y$ too,
    /// not only at $y$.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The steps become too short, as where $y' = y^2$ blows up, 100,000 of them are not enough, slope has no value
    /// close to $y$, or until has not become true by the end of range.
    /// </exception>
    public static Trajectory<double> SolveStiff(
        Func<double, double, double> slope,
        double initial,
        (double From, double To) range,
        double tolerance,
        Func<double, double, bool>? until = null)
    {
        ArgumentNullException.ThrowIfNull(slope);
        CheckFinite(initial, nameof(initial));

        var path = SolveStiff(
            (t, y) => [slope(t, y[0])],
            [initial],
            range,
            tolerance,
            until is null ? null : (t, y) => until(t, y[0]));

        return OneValue(path);
    }

    /// <summary>The same for several values that affect each other. Each of them has to meet the tolerance.</summary>
    /// <inheritdoc
    /// cref="SolveStiff(Func{double, double, double}, double, ValueTuple{double, double}, double,
    /// Func{double, double, bool})"
    /// path="/param" />
    /// <inheritdoc
    /// cref="SolveStiff(Func{double, double, double}, double, ValueTuple{double, double}, double,
    /// Func{double, double, bool})"
    /// path="/remarks" />
    /// <exception cref="CalculationException">
    /// The steps become too short, as where $y' = y^2$ blows up, 100,000 of them are not enough, slope has no value
    /// close to $y$, or until has not become true by the end of range.
    /// </exception>
    public static Trajectory<Vector<double>> SolveStiff(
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

        Vector<double> Step(Vector<double> y, double t, double time) => StiffStep(slope, y, t, time, tolerance).Y;
        bool IsTrueAt(double t, Vector<double> y) => until is not null && until(t, y[..]);
        var wasTrue = IsTrueAt(from, values[0]);

        // begin with the shortest step. A long one can jump over a fast swing or growth, and see no error
        var shortest = Rounding.ShortestStep(Math.Max(Math.Abs(from), Math.Abs(to)));
        var longest = Math.CopySign(Math.Max(Math.Abs(to - from) / FewestSteps, shortest), to - from);
        var step = Math.CopySign(shortest, longest);

        while (times[^1] != to)
        {
            var (t, y) = (times[^1], values[^1]);
            CheckCanContinue(t, step, times.Count - 1, IfSwinging);

            // end exactly at to, as in SolveAdaptively
            var next = Math.Abs(to - t) <= 1.1 * Math.Abs(step) ? to : t + step;
            var (yNext, error) = StiffStep(slope, y, t, next, tolerance);
            var scaledError = LargestScaledError(error, y, tolerance);

            if (scaledError <= 1)
            {
                times.Add(next);
                values.Add(yNext);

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

            step = NextStep(next - t, scaledError, StiffOrder, longest);
        }

        if (until is not null) throw NeverBecameTrue(wasTrue, from, to);

        return Path(times.ToArray(), values.ToArray(), Step);
    }

    /// <summary>Gives y at next, and an estimate of the error of this step.</summary>
    private static (Vector<double> Y, Vector<double> Error) StiffStep(
        Func<double, Vector<double>, Vector<double>> slope, Vector<double> y, double t, double next, double tolerance)
    {
        // take the step in 1 part, in 2, and so on up to 6. From those, estimate what infinitely many would give
        //
        // where y dies away to 1e-317, a move of 1e-8 * |y| is 0. One of 1e-8 would pass the bend of
        // log(Math.Max(1e-300, y)) and give a derivative of 7e10, not 0. Solving with that rounds y to 1e-24, and then
        // the log jumps from -691 to -55. So move by at least 1e-308, because doubles below that begin to lose digits
        var jacobian = JacobianAt(slope, y, t, tolerance, size: 1e-300);
        var (yNext, lessExact) = Extrapolate(parts => ImplicitEuler(slope, jacobian, y, t, next, parts));

        // the check below fails at every length for a very fast part, such as a sensor that follows a switch, because
        // no step can end closer to the jump than rounding allows. So leave it out for the shortest steps. 1000 leaves
        // room for 4 tries to get past the jump, each at most 5 times shorter
        if (Math.Abs(next - t) < 1000 * Rounding.ShortestStep(t)) return (yNext, yNext - lessExact);

        var missed = MissedJump(slope, jacobian, y, t, next);

        return (yNext, Vector<double>.Create(y.Length, i => Math.Abs(yNext[i] - lessExact[i]) + Math.Abs(missed[i])));
    }

    /// <summary>Estimates y at next with Euler's implicit method, in a number of equal parts.</summary>
    private static Vector<double> ImplicitEuler(
        Func<double, Vector<double>, Vector<double>> slope,
        Matrix<double> jacobian,
        Vector<double> y,
        double t,
        double next,
        int parts)
    {
        // Euler's method takes the slope at the start: yNext = y + h * slope(y). For y' = -1000 * y and h = 0.01, that
        // is y - 10 * y = -9 * y, which swings further with every step
        // the implicit one takes the slope at the end: yNext = y + h * slope(yNext), so yNext = y / 11, which settles
        //
        // now yNext is on both sides, but slope(yNext) is about slope(y) + J * (yNext - y), where J is the Jacobian. So
        // (I - h * J) * (yNext - y) = h * slope(y), which are simultaneous equations
        var h = (next - t) / parts;
        var matrix = Matrix<double>.Identity(y.Length) - h * jacobian;
        var isFinite = Enumerable.Range(0, y.Length).All(i => TensorPrimitives.IsFiniteAll(matrix.Row(i)));
        if (!isFinite) return NoValue(y.Length);

        var equations = Lu<double>.Factorize(matrix);
        for (var part = 1; part <= parts; part++)
        {
            var change = h * SlopeAt(slope, t + part * h, y);

            // slope may have no value here, and the equations no answer, as with h = 1 for y' = y. Then the error of
            // the step is NaN, so a shorter one follows
            if (!TensorPrimitives.IsFiniteAll(change.AsSpan())) return NoValue(y.Length);
            try
            {
                // this can be uncertain, because the step estimates its own error, and a shorter one follows if needed
                y += equations.SolveUnchecked(change);
            }
            catch (CalculationException)
            {
                return NoValue(y.Length);
            }
        }

        return y;
    }

    /// <summary>
    /// Estimates what a calculation with infinitely many parts would give, from its results with 1 to 6 parts. The
    /// second result leaves out the last correction, so the two differ by about its error.
    /// </summary>
    private static (Vector<double> Result, Vector<double> LessExact) Extrapolate(Func<int, Vector<double>> resultWith)
    {
        // Richardson extrapolation: with n parts the error is a / n + b / n^2 + ..., so combine the results so that one
        // term after another disappears
        // for y' = y from 1, the implicit method over 0.1 gives 1 / 0.9 = 1.11111 in 1 part and 1 / 0.95^2 = 1.10803
        // in 2. The error has about halved, so the rest is about 0.00308. That leaves 1.10495, and e^0.1 is 1.10517
        var previous = new Vector<double>[StiffOrder];
        for (var parts = 1; ; parts++)
        {
            var row = new Vector<double>[StiffOrder];
            row[0] = resultWith(parts);
            for (var k = 1; k < parts; k++)
            {
                // these two errors are as parts - k to parts, so the first is this share of their difference
                row[k] = row[k - 1] + (parts - k) / (double)k * (row[k - 1] - previous[k - 1]);
            }

            if (parts == StiffOrder) return (row[^1], row[^2]);
            previous = row;
        }
    }

    /// <summary>How much y can be off if slope jumps soon after t, as when a heater switches on.</summary>
    private static Vector<double> MissedJump(
        Func<double, Vector<double>, Vector<double>> slope,
        Matrix<double> jacobian,
        Vector<double> y,
        double t,
        double next)
    {
        // every part takes the slope at its end, so none of them sees the slope at t. The first part ends closer to t
        // the more parts there are, so extrapolating the slopes there should give the one at t. If it does not, slope
        // jumps in between, and a step with only the difference as its slope says how much y can be off
        var (atStart, _) = Extrapolate(parts => SlopeAt(slope, t + (next - t) / parts, y));
        var difference = atStart - SlopeAt(slope, t, y);

        return ImplicitEuler((_, _) => difference, jacobian, y, t, next, parts: 1) - y;
    }

    private static Vector<double> NoValue(int length) => Vector<double>.Create(length, _ => double.NaN);

    /// <summary>
    /// Estimates how much each slope changes with each value, by changing one value a little, as in DerivativesAt.
    /// </summary>
    private static Matrix<double> JacobianAt(
        Func<double, Vector<double>, Vector<double>> slope,
        Vector<double> y,
        double t,
        double tolerance,
        double size = 0)
    {
        // half of the digits are enough, because the extrapolation makes up for a matrix that is a little wrong. So
        // slope can be an ordinary function, without Dual
        var atStart = SlopeAt(slope, t, y);
        if (!TensorPrimitives.IsFiniteAll(atStart.AsSpan()))
            throw new CalculationException(
                $"slope has no value where the solution got to, at t = {t}. The solution may grow without limit near " +
                "there, or a value that settles at 0 ended up slightly below it: then use Math.Max(1e-300, y) inside " +
                "a root or a log");

        Vector<double> Slope(Vector<double> value) => SlopeAt(slope, t, value);
        var columns = DerivativesAt(Slope, y, atStart, size);

        // if slope jumps at 0, as when a tank begins to drain, the jump divided by so tiny a move is infinite. Then
        // move by 1e-8 * |y| after all, or by 1e-8 where that is 0
        for (var j = 0; j < y.Length; j++)
        {
            if (!TensorPrimitives.IsFiniteAll(columns[j].AsSpan()))
                columns[j] = DerivativeAt(Slope, y, atStart, j, size: 0);
        }

        var failed = Array.FindIndex(columns, column => !TensorPrimitives.IsFiniteAll(column.AsSpan()));
        if (failed >= 0)
            throw new CalculationException(
                $"slope has no value, or changes without limit, at t = {t} if y[{failed}] changes a little, to " +
                $"{MovedALittle(y, failed)[failed]}. Keep the inside of a root or a log above 0, as with " +
                "Math.Max(1e-300, y)");

        // near 0 a move of 1e-8 * |y| can round away: for (1 + y)^2 - 1 at y = 1e-9 it is 1e-17, and 1 + y stays the
        // same. One of 0.1 * tolerance, 1e-8 * longerSize, is longer, but wrong where slope bends, as log(y) does near
        // 0. A bend shows twice as far too, so take the longer move only if that agrees to 1%, and the short one is off
        // by over 10%, which the extrapolation does not make up for. Take the whole column, so that what one slope
        // loses another still gains
        var longerSize = 1e7 * tolerance;
        for (var j = 0; j < y.Length; j++)
        {
            if (Math.Abs(y[j]) >= longerSize) continue;

            var longer = DerivativeAt(Slope, y, atStart, j, longerSize);
            if (AreClose(columns[j], longer, share: 0.1)) continue;
            if (AreClose(DerivativeAt(Slope, y, atStart, j, 2 * longerSize), longer, share: 0.01)) columns[j] = longer;
        }

        return Matrix<double>.Create(y.Length, y.Length, (i, j) => columns[j][i]);
    }

    /// <summary>Whether each value of first is that of second, give or take a share of it.</summary>
    private static bool AreClose(Vector<double> first, Vector<double> second, double share) =>
        Enumerable.Range(0, first.Length).All(i => Math.Abs(first[i] - second[i]) <= share * Math.Abs(second[i]));

    /// <summary>
    /// The derivatives of f by each value of y in turn. Each move is a small share of that value, or of size if larger.
    /// </summary>
    private static Vector<double>[] DerivativesAt(
        Func<Vector<double>, Vector<double>> f, Vector<double> y, Vector<double> atY, double size = 0)
    {
        return [.. Enumerable.Range(0, y.Length).Select(j => DerivativeAt(f, y, atY, j, size))];
    }

    private static Vector<double> DerivativeAt(
        Func<Vector<double>, Vector<double>> f, Vector<double> y, Vector<double> atY, int j, double size)
    {
        var moved = MovedALittle(y, j, size);

        return (f(moved[..]) - atY) / (moved[j] - y[j]);
    }

    private static Vector<double> MovedALittle(Vector<double> y, int j, double size = 0)
    {
        var moved = y[..];
        moved[j] += 1e-8 * Math.Max(Math.Abs(y[j]), size);
        if (moved[j] == y[j]) moved[j] += 1e-8;

        return moved;
    }
}
