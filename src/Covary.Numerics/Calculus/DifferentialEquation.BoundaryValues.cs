using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Calculus;

public static partial class DifferentialEquation
{
    // from a good guess Newton's method needs fewer than 10
    private const int MostNewtonSteps = 100;

    // a step of this share of the tolerance is the last, because the next one would be far shorter still. The first try
    // for the derivatives of the conditions moves y as far
    private const double ShortestChange = 0.01;

    /// <summary>
    /// Solves $y' = f(t, y)$ where $y$ is not known at the start, but has to meet conditions at both ends of the range
    /// (a boundary value problem), such as a beam that rests on two supports. It uses collocation: a cubic for each
    /// interval, which has the slope that the equation asks for at both ends and in the middle.
    /// </summary>
    /// <param name="slope">How fast $y$ changes, from the time or place $t$ and the value of $y$ there.</param>
    /// <param name="conditions">
    /// Takes $y$ at the start and at the end of range, and gives as many numbers as $y$ has, which should all be 0. For
    /// a first value of 0 at the start and 1 at the end, write <c>(start, end) => [start[0], end[0] - 1]</c>.
    /// </param>
    /// <param name="guess">
    /// Roughly what $y$ is at each $t$. If slope and conditions are linear in $y$, <c>t => [0, 0]</c> is enough. If
    /// there are several solutions, it decides which of them you get.
    /// </param>
    /// <param name="range">The start and the end, in the units of $t$ in slope.</param>
    /// <param name="tolerance">
    /// The error to allow in each value of $y$, in its units, or as a share of its largest size over the range if that
    /// is above 1. Try $10^{-8}$ first.
    /// </param>
    /// <remarks>
    /// It measures the error, by solving again with every interval halved. The tolerance has to be far below $y$
    /// itself, such as the sag of a beam in metres. A change of slope shorter than 1/200 of the range can be missed.
    /// Two conditions that say the same can get an answer if only rounding tells them apart, as when a constant that
    /// cancels in one of them rounds by more than the tolerance. If many $y$ meet a condition, as with
    /// <c>Math.Min(y, 1) = 1</c>, one of them can come back.
    /// <para>
    /// An exception does not prove that there is no solution. Try another guess, or solve an easier problem first, such
    /// as one with a smaller load, and pass the At of its path as the guess. For an unknown constant, such as a
    /// frequency, add a value to $y$ whose slope is 0, and one more condition.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The steps from the guess lead to no solution, the conditions do not decide $y$ or have no value for the guess or
    /// just beside it, slope has no value on the way, or 100,000 intervals are not enough for the tolerance. Or
    /// rounding moves $y$ by over a hundredth of the tolerance, as with $10^{-15}$ for a $y$ near 1.
    /// </exception>
    public static Trajectory<Vector<double>> SolveBoundaryValues(
        Func<double, Vector<double>, Vector<double>> slope,
        Func<Vector<double>, Vector<double>, Vector<double>> conditions,
        Func<double, Vector<double>> guess,
        (double From, double To) range,
        double tolerance)
    {
        ArgumentNullException.ThrowIfNull(slope);
        ArgumentNullException.ThrowIfNull(conditions);
        ArgumentNullException.ThrowIfNull(guess);
        CheckRange(range);
        if (range.From == range.To)
            throw new ArgumentOutOfRangeException(nameof(range), range, "range must have two different ends");
        CheckPositive(tolerance, nameof(tolerance));

        double[] times =
        [
            .. Enumerable.Range(0, FewestSteps + 1)
                .Select(i => double.Lerp(range.From, range.To, i / (double)FewestSteps))
        ];
        var (values, reach) = Collocate(slope, conditions, times, ValuesOf(guess, slope, times), tolerance);
        var curve = new Cubics(slope, times, values);

        while (true)
        {
            // halve the intervals where the cubic does not follow slope well enough in between
            var largest = LargestValues(curve.Values);
            var tooLong = Enumerable.Range(0, curve.Intervals)
                .Where(i => curve.LargestMiss(i, largest, tolerance) > 1)
                .ToHashSet();

            // small misses can still add up. So if there is none, halve every interval, and see how far y moves
            // the error falls with the 4th power of the length, to 1/16, so the new one is about 1/15 of that distance
            var isLastCheck = tooLong.Count == 0;
            var (finerTimes, before) = curve.Halve(i => isLastCheck || tooLong.Contains(i));
            var (after, finerReach) = Collocate(slope, conditions, finerTimes, before, tolerance);
            curve = new Cubics(slope, finerTimes, after);

            var isClose = before.Zip(after, (old, y) => LargestScaledError(y - old, largest, tolerance)).Max() <= 1;
            if (isLastCheck && isClose)
            {
                // a * sin(t) is 0 at 0 and at pi for every a, but for the cubics only a = 0 is. As it is their error
                // that decides y, the reach grows 16 times when that falls. Else it stays about the same
                if (reach.Zip(finerReach, (old, finer) => finer / old).Max() > 2) throw Undecided();

                return new Trajectory<Vector<double>>(finerTimes, [.. after.Select(y => y[..])], curve.At);
            }

            reach = finerReach;
        }
    }

    /// <summary>
    /// Finds y at these times so that it meets the conditions and every cubic follows slope, with Newton's method.
    /// Reach is how far y moves if one condition changes by 1, for each of them.
    /// </summary>
    private static (Vector<double>[] Y, double[] Reach) Collocate(
        Func<double, Vector<double>, Vector<double>> slope,
        Func<Vector<double>, Vector<double>, Vector<double>> conditions,
        double[] times,
        Vector<double>[] y,
        double tolerance)
    {
        for (var step = 0; step < MostNewtonSteps; step++)
        {
            // as in Root.Near: the equations at y + change are about equations(y) + J * change, so make that 0
            var (lu, move) = FactorizeJacobian(slope, conditions, times, y, tolerance);
            var change = NewtonStep(lu, Equations(slope, conditions, times, y));

            // too long a step makes things worse, so halve it until the step after it, with the same J, is shorter, or
            // too short to matter. Of 240 random problems, 19 had no answer with a limit of 1e-4, 14 with 1e-7
            var length = 1.0;
            var (trial, next) = Try(length);
            while (!(LargestChange(next, y, tolerance) < Math.Max(ShortestChange, LargestChange(change, y, tolerance))))
            {
                // so close to a solution every step gets shorter, unless rounding is all that is left of it
                if (LargestChange(change, y, 1e-10) <= 1)
                    throw new CalculationException(
                        "Rounding moves y by more than the tolerance allows, so use a larger one");

                length /= 2;
                if (length < 1e-7) throw NoSolution("The steps from the guess get stuck");
                (trial, next) = Try(length);
            }

            // next is only as good as J. A log near 0 is so steep that every step is short, and where two conditions
            // say the same, J is made of rounding errors. So see what the conditions do if y moves
            if (LargestChange(next, y, tolerance) < ShortestChange)
            {
                var solution = Moved(trial, next);
                var response = new ConditionsNear(conditions, solution, tolerance).ResponseTo(lu, 100 * move);
                if (response.IsNearSolution) return (solution, response.Reach);
                if (LargestChange(change, y, tolerance) < ShortestChange) throw Undecided();
            }

            y = trial;

            (Vector<double>[] Trial, Vector<double> Next) Try(double share)
            {
                var moved = Moved(y, share * change);
                return (moved, NewtonStep(lu, Equations(slope, conditions, times, moved)));
            }
        }

        throw NoSolution($"The steps from the guess did not settle after {MostNewtonSteps}");
    }

    /// <summary>What has to become 0: the conditions, and how far each cubic misses slope in its middle.</summary>
    private static Vector<double> Equations(
        Func<double, Vector<double>, Vector<double>> slope,
        Func<Vector<double>, Vector<double>, Vector<double>> conditions,
        double[] times,
        Vector<double>[] y)
    {
        var curve = new Cubics(slope, times, y);
        var blocks = new Vector<double>[y.Length];
        blocks[0] = ConditionsAt(conditions, y[0], y[^1]);
        for (var i = 0; i < curve.Intervals; i++)
        {
            blocks[1 + Folded(i, curve.Intervals)] = curve.Miss(i, 0.5);
        }

        var size = y[0].Length;
        return Vector<double>.Create(size * y.Length, i => blocks[i / size][i % size]);
    }

    /// <summary>
    /// The place of number i of count, if a strip of paper with 0, 1, 2, ... on it is folded in the middle: 0, last,
    /// 1, last - 1 and so on.
    /// </summary>
    private static int Folded(int i, int count)
    {
        // the equations of an interval only contain y at its ends, so in the order of time the matrix is a band. But
        // the conditions contain the first and the last y, at opposite sides of it
        // folding brings those two together, and keeps neighbours 2 places apart, so the band is only twice as wide
        return 2 * i < count ? 2 * i : 2 * (count - 1 - i) + 1;
    }

    /// <summary>The Jacobian of Equations, in blocks with a row and a column for each value of y.</summary>
    private static (BandedLu<double> Lu, double Move) FactorizeJacobian(
        Func<double, Vector<double>, Vector<double>> slope,
        Func<Vector<double>, Vector<double>, Vector<double>> conditions,
        double[] times,
        Vector<double>[] y,
        double tolerance)
    {
        var size = y[0].Length;
        var intervals = times.Length - 1;
        var matrix = new BandedMatrix<double>(size * times.Length, below: 2 * size - 1, above: 2 * size - 1);

        // Miss(k, 0.5) is 1.5 * (y1 - y0) - h / 4 * (s0 + s1) - h * slope(middle, y), for the slopes s0 and s1 at the
        // ends, and y = (y0 + y1) / 2 + h / 8 * (s0 - s1). The chain rule gives its derivatives by y0 and y1
        var curve = new Cubics(slope, times, y);
        var jacobians = times.Zip(y, (t, value) => JacobianAt(slope, value, t, tolerance)).ToArray();
        var identity = Matrix<double>.Identity(size);
        for (var k = 0; k < intervals; k++)
        {
            var h = times[k + 1] - times[k];
            var middle = (times[k] + times[k + 1]) / 2;
            var atMiddle = JacobianAt(slope, curve.At(k, middle), middle, tolerance);
            var (j0, j1) = (jacobians[k], jacobians[k + 1]);
            var byFirst = -1.5 * identity - h / 4 * j0 - h * atMiddle * (0.5 * identity + h / 8 * j0);
            var bySecond = 1.5 * identity - h / 4 * j1 - h * atMiddle * (0.5 * identity - h / 8 * j1);

            var row = 1 + Folded(k, intervals);
            FillBlock(matrix, size, row, Folded(k, times.Length), (i, j) => byFirst[i, j]);
            FillBlock(matrix, size, row, Folded(k + 1, times.Length), (i, j) => bySecond[i, j]);
        }

        return new ConditionsNear(conditions, y, tolerance).Factorize(matrix);
    }

    private static void FillBlock(
        BandedMatrix<double> matrix, int size, int row, int column, Func<int, int, double> entry)
    {
        for (var i = 0; i < size; i++)
        {
            for (var j = 0; j < size; j++) matrix[size * row + i, size * column + j] = entry(i, j);
        }
    }

    /// <summary>Solves J * step = -equations. Where that has no answer the step is NaN.</summary>
    private static Vector<double> NewtonStep(BandedLu<double> jacobian, Vector<double> equations)
    {
        if (!TensorPrimitives.IsFiniteAll(equations.AsSpan())) return NoValue(equations.Length);
        try
        {
            return jacobian.Solve((-equations).AsSpan());
        }
        catch (CalculationException)
        {
            return NoValue(equations.Length);
        }
    }

    /// <summary>The part of a Newton step that belongs to y at time i.</summary>
    private static Vector<double> ChangeOf(Vector<double> step, int i, Vector<double>[] y)
    {
        var size = y[i].Length;
        var place = Folded(i, y.Length);

        return step[(size * place)..(size * (place + 1))];
    }

    private static Vector<double>[] Moved(Vector<double>[] y, Vector<double> step) =>
        [.. y.Select((value, i) => value + ChangeOf(step, i, y))];

    /// <summary>The length of a Newton step, where 1 is what the tolerance allows. For NaN it is infinite.</summary>
    private static double LargestChange(Vector<double> step, Vector<double>[] y, double tolerance)
    {
        var largest = LargestValues(y);

        return Enumerable.Range(0, y.Length).Max(i => LargestScaledError(ChangeOf(step, i, y), largest, tolerance));
    }

    /// <summary>The largest size of each value of y over the whole range.</summary>
    private static Vector<double> LargestValues(Vector<double>[] y) =>
        Vector<double>.Create(y[0].Length, j => y.Max(value => Math.Abs(value[j])));

    private static Vector<double> ConditionsAt(
        Func<Vector<double>, Vector<double>, Vector<double>> conditions, Vector<double> start, Vector<double> end)
    {
        // copies, as in SlopeAt
        var result = conditions(start[..], end[..])[..];
        if (result.Length != start.Length)
            throw new ArgumentException(
                $"conditions must give as many numbers as y has, {start.Length}, but gave {result.Length}",
                nameof(conditions));

        return result;
    }

    private static Vector<double>[] ValuesOf(
        Func<double, Vector<double>> guess, Func<double, Vector<double>, Vector<double>> slope, double[] times)
    {
        var values = times.Select(t => guess(t)[..]).ToArray();
        for (var i = 0; i < values.Length; i++)
        {
            CheckValues(values[i].AsSpan(), nameof(guess));
            if (values[i].Length != values[0].Length)
                throw new ArgumentException(
                    $"guess gave {values[0].Length} values at t = {times[0]}, but {values[i].Length} at {times[i]}",
                    nameof(guess));
            if (!TensorPrimitives.IsFiniteAll(SlopeAt(slope, times[i], values[i]).AsSpan()))
                throw new CalculationException(
                    $"slope has no value at t = {times[i]} for the guess, {values[i]}. If it divides by something " +
                    "that is 0 there, give the limit of slope instead, or another guess");
        }

        return values;
    }

    private static CalculationException NoSolution(string reason, Exception? innerException = null) => new(
        $"{reason}. There may be no solution, or the guess is too far from it. Start from the path of an easier " +
        "problem, or from a guess that changes where y does",
        innerException);

    private static CalculationException Undecided(Exception? innerException = null) => NoSolution(
        "The conditions do not decide y, as if one of them repeats another, or has no value beside it", innerException);

    /// <summary>The conditions for y and for others near it, where 1 is a distance that the tolerance allows.</summary>
    private sealed class ConditionsNear(
        Func<Vector<double>, Vector<double>, Vector<double>> conditions, Vector<double>[] y, double tolerance)
    {
        private readonly int _size = y[0].Length;
        private readonly Vector<double> _missed = ConditionsAt(conditions, y[0], y[^1]);

        /// <summary>
        /// Fills in the rows of the conditions, the first ones of the Jacobian, and factorises it. Move is how far y
        /// went for their derivatives.
        /// </summary>
        public (BandedLu<double> Lu, double Move) Factorize(BandedMatrix<double> matrix)
        {
            if (!TensorPrimitives.IsFiniteAll(_missed.AsSpan()))
                throw new CalculationException(
                    $"conditions have no value for the guess, which is {y[0]} at the start and {y[^1]} at the end");

            // 1 + 1e-10 * (y - 3) stays the same if y moves by 1e-8, as 1e-18 rounds away beside 1. So start with a
            // short move, and take longer ones until the conditions respond as J says. Stop at the size of y, or 1e7
            // tolerances, and not before every condition has gone past 0. A constant one never does
            var size = Math.Min(1, TensorPrimitives.Max(LargestValues(y).AsSpan()));
            (BandedLu<double>, double)? useful = null;
            CalculationException? singular = null;
            var isPast = false;
            for (var move = ShortestChange; !isPast && move < 1e200; move *= 10)
            {
                (var isUsable, isPast) = FillDerivatives(matrix, move);
                isPast &= move >= Math.Max(1e7, size / tolerance);
                if (!isUsable) continue;

                try
                {
                    var lu = BandedLu<double>.Factorize(matrix);
                    var response = ResponseTo(lu, 100 * move);
                    if (response.Error <= 0.01) return (lu, move);

                    // y^3 = 8 is flat at 0, and log(y) = 2 almost upright, so no J is right for long there. Then take
                    // the first that gets some of the way, as the next step starts from a better place
                    if (response.GetsCloser) useful ??= (lu, move);
                }
                catch (CalculationException error)
                {
                    singular = error;
                }
            }

            return useful ?? throw Undecided(singular);
        }

        /// <summary>
        /// Fills in the derivatives by y at both ends. They are not usable if a condition has no value there, or if
        /// this move changes nothing where a longer one does. It is past 0 if each condition changes by what it misses.
        /// </summary>
        private (bool IsUsable, bool IsPast) FillDerivatives(BandedMatrix<double> matrix, double move)
        {
            Vector<double> ends = [.. y[0], .. y[^1]];
            var largest = LargestValues(y);
            var isUsable = true;
            var changes = new double[_size];
            for (var j = 0; j < ends.Length; j++)
            {
                // towards 0 unless that would pass it, as a value beyond the solution may not be allowed
                var length = move * tolerance * Math.Max(1, largest[j % _size]);
                var direction = Vector<double>.Create(
                    ends.Length, k => k != j ? 0 : Math.Abs(ends[j]) > length ? -Math.Sign(ends[j]) : 1);
                var derivatives = DerivativesAlong(direction, length);

                // y + 1e12 - 1e12 stays the same until y moves by 0.0001, so look further too
                var further = DerivativesAlong(direction, Math.Max(100 * length, 0.001 * largest[j % _size]));
                for (var i = 0; i < _size; i++)
                {
                    // the first and the last y are blocks 0 and 1
                    matrix[i, j] = derivatives[i] * direction[j];
                    var isHidden = derivatives[i] == 0 && double.IsFinite(further[i]) && further[i] != 0;
                    isUsable &= double.IsFinite(derivatives[i]) && !isHidden;
                    changes[i] = Math.Max(changes[i], Math.Abs(derivatives[i]) * length);
                }
            }

            return (isUsable, Enumerable.Range(0, _size).All(i => !(changes[i] < Math.Abs(_missed[i]))));
        }

        /// <summary>
        /// Moves y by length so that by J one condition alone changes, for each of them, and sees what the conditions
        /// do. Error is the share by which J is wrong, and reach is how far y goes for a change by 1.
        /// </summary>
        public (double Error, bool IsNearSolution, bool GetsCloser, double[] Reach) ResponseTo(
            BandedLu<double> lu, double length)
        {
            // column j of J^-1 is how y moves if condition j changes by 1 and every cubic still follows slope
            var columns = Enumerable.Range(0, _size)
                .Select(j => lu.SolveUnchecked(Vector<double>.Create(_size * y.Length, k => k == j ? 1 : 0)))
                .ToArray();
            var reachByJ = columns.Select(column => LargestChange(column, y, tolerance)).ToArray();
            var changes = columns.Select((column, j) =>
                DerivativesAlong(column, Math.CopySign(length / reachByJ[j], -_missed[j]))).ToArray();

            var (error, isNearSolution, getsCloser) = (0.0, true, true);
            var reach = new double[_size];
            for (var i = 0; i < _size; i++)
            {
                // how far y would have to move back for this condition, as a share of each move. If J is right that is
                // 1 for its own move and else 0, also if the condition is multiplied by a constant
                var shares = changes.Select((change, j) => change[i] * reachByJ[i] / reachByJ[j]).ToArray();
                var own = Math.Abs(shares[i]);
                var others = shares.Sum(Math.Abs) - own;
                var rowError = Math.Abs(shares[i] - 1) + others;
                error = Math.Max(error, rowError);

                // at half the change the solution is twice as far as J says. More is fine, as from y^2 near 0
                isNearSolution &= own - others >= 0.5;

                // a tenth of the way. Where log(y) is steep, the derivative over a tiny move leads only to a tiny step
                var distance = Math.Abs(_missed[i]) * reachByJ[i];
                getsCloser &= rowError <= 0.5 || (own * length >= 0.1 * distance && (own >= 0.5 || distance >= 0.1));
                reach[i] = reachByJ[i] / own;
            }

            // a longer move means that rounding hides a short one, and then more can be rounding too
            if (length > 100 * ShortestChange) isNearSolution = error <= 0.5;

            return (error, isNearSolution, getsCloser, reach);
        }

        /// <summary>
        /// How much the conditions change for each step, if y moves by this many. If they have no value there, it moves
        /// the other way.
        /// </summary>
        private Vector<double> DerivativesAlong(Vector<double> step, double count)
        {
            var derivatives = Over(count);
            return TensorPrimitives.IsFiniteAll(derivatives.AsSpan()) ? derivatives : Over(-count);

            Vector<double> Over(double steps)
            {
                var start = y[0] + steps * ChangeOf(step, 0, y);
                var end = y[^1] + steps * ChangeOf(step, y.Length - 1, y);
                return (ConditionsAt(conditions, start, end) - _missed) / steps;
            }
        }
    }

    /// <summary>A cubic for each interval, which has the values and the slopes of y at both of its ends.</summary>
    private sealed class Cubics(
        Func<double, Vector<double>, Vector<double>> slope, double[] times, Vector<double>[] values)
    {
        private readonly Vector<double>[] _slopes = [.. times.Zip(values, (t, y) => SlopeAt(slope, t, y))];

        public Vector<double>[] Values => values;
        public int Intervals => times.Length - 1;

        /// <summary>y at a time in interval i.</summary>
        public Vector<double> At(int i, double time)
        {
            if (time == times[i]) return values[i][..];

            // the straight line between both ends, and two bends that are 0 there. Each gives one end its slope
            var h = times[i + 1] - times[i];
            var share = (time - times[i]) / h;
            var line = (values[i + 1] - values[i]) / h;
            var bends = (1 - share) * (_slopes[i] - line) - share * (_slopes[i + 1] - line);

            return values[i] + share * h * line + share * (1 - share) * h * bends;
        }

        /// <summary>The slope of the cubic minus what the equation asks for there, times the interval.</summary>
        public Vector<double> Miss(int i, double share)
        {
            var h = times[i + 1] - times[i];
            var time = times[i] + share * h;

            // the derivative of At
            var line = (values[i + 1] - values[i]) / h;
            var slopeOfCubic = line
                + (1 - share) * (1 - 3 * share) * (_slopes[i] - line)
                + share * (3 * share - 2) * (_slopes[i + 1] - line);

            return h * (slopeOfCubic - SlopeAt(slope, time, At(i, time)));
        }

        /// <summary>The larger of two misses in interval i, where 1 is what the tolerance allows.</summary>
        public double LargestMiss(int i, Vector<double> largest, double tolerance)
        {
            // it is 0 at both ends and in the middle, so for a short interval about share * (share - 1/2) * (share - 1)
            // times a constant. That is largest at 1/2 - root(1/12) and at 1/2 + root(1/12)
            var first = LargestScaledError(Miss(i, 0.5 - Math.Sqrt(1 / 12.0)), largest, tolerance);
            var second = LargestScaledError(Miss(i, 0.5 + Math.Sqrt(1 / 12.0)), largest, tolerance);

            return Math.Max(first, second);
        }

        /// <summary>Cuts some of the intervals in half. In their middles y is that of the cubics.</summary>
        public (double[] Times, Vector<double>[] Values) Halve(Func<int, bool> isTooLong)
        {
            var (newTimes, newValues) = (new List<double>(), new List<Vector<double>>());
            for (var i = 0; i < times.Length; i++)
            {
                newTimes.Add(times[i]);
                newValues.Add(values[i]);
                if (i == Intervals || !isTooLong(i)) continue;

                if (Math.Abs(times[i + 1] - times[i]) < 2 * Rounding.ShortestStep(times[i]))
                    throw new CalculationException(
                        $"The intervals became too short at t = {times[i]}. The solution may grow without limit near " +
                        "there, or reach a point where slope jumps far or has no value");

                var middle = (times[i] + times[i + 1]) / 2;
                newTimes.Add(middle);
                newValues.Add(At(i, middle));
            }

            if (newTimes.Count > MostSteps + 1)
                throw new CalculationException(
                    $"The tolerance needs more than {MostSteps} intervals. Use a larger one, or a shorter range");

            return ([.. newTimes], [.. newValues]);
        }
    }
}
