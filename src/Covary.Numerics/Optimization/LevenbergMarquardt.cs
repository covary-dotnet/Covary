using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Optimization;

/// <summary>
/// The Levenberg-Marquardt method for nonlinear least squares: it finds the parameters that bring a curve closest to
/// the values y.
/// </summary>
internal static class LevenbergMarquardt
{
    // MGH17, the longest that it solves of NIST's test problems, takes about 900
    private const int MaximumSteps = 2000;

    private static readonly double SmallestDamping = Rounding.MachineEpsilon<double>();

    /// <summary>
    /// The curve gives one value for each value in y. The Qr is that of its Jacobian at the parameters found.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The curve is not finite at the initial parameters, or the search does not converge. Or the parameters cannot be
    /// told apart: one moves the curve by at most 1e-14 of the most that it did on the way, rounding hides what it
    /// does, or it can change by a tenth, and by 10 standard errors, while the others make up for it.
    /// </exception>
    public static (Vector<double> Parameters, Vector<double> Residuals, Qr<double> Jacobian) Fit(
        Func<Vector<Dual>, Vector<Dual>> curve, Vector<double> y, Vector<double> initial)
    {
        // Gauss-Newton: near the parameters p, the curve is close to linear in a step d, with J its Jacobian:
        // curve(p + d) = curve(p) + J * d, so the residuals r = y - curve(p) become r - J * d
        // the d that makes those smallest is linear least squares. Take that step, and repeat from there
        //
        // far from the answer the curve bends, and the step can go much too far. So Levenberg and Marquardt make
        // |r - J * d|^2 + damping * |D * d|^2 small instead, which is the same step for a damping of 0, and a short
        // one downhill for a large damping. Raise it when a step fails, and lower it when a step works
        var parameters = initial;
        var values = Jacobian.ValueAt(curve, parameters);
        CheckFiniteStart(values);
        var residuals = y - values;

        // D holds the length of each column of J, which is how far the curve moves for 1 unit of that parameter
        // this makes D * d the same in any units. The largest so far stops a parameter that loses its effect
        // from running away
        var largest = new Vector<double>(initial.Length);
        var damping = 0.01; // nearly the whole Gauss-Newton step at first. If that is too long, it grows

        for (var step = 0; step < MaximumSteps; step++)
        {
            var jacobian = Jacobian.At(curve, parameters);
            CheckFiniteDerivatives(jacobian, parameters);
            largest = Vector<double>.Create(largest.Length, j => Math.Max(largest[j], jacobian.Column(j).Norm));

            // for x in seconds since 1970, a + b * x hardly changes if b grows while a falls: over 4 seconds, by about
            // 1e-9 of what b does alone. Any damping above the square of that, 1e-18, leaves only tiny steps that way
            var next = damping == SmallestDamping ? WholeStep() ?? CloserCurve() : CloserCurve();
            if (next is null)
            {
                if (Finish(curve, y, parameters, residuals, jacobian, largest) is { } answer) return answer;

                // the rounding of the curve can also hide what a short step gains, and more damping makes that worse
                next = WholeStep() ?? throw NotConverged(parameters);
            }

            (parameters, residuals) = next.Value;

            // Transtrum and Sethna suggest these factors, 2 up and 3 down
            damping = Math.Max(damping / 3, SmallestDamping);

            // the Gauss-Newton step, without damping. It can be so long that only luck brings the curve closer, so the
            // curve has to go where J says, to within a tenth of the step. That of a line always does. In exp(-b), a
            // step that adds 1 to b misses by a third. Null if it does not work
            (Vector<double> Parameters, Vector<double> Residuals)? WholeStep()
            {
                if (Qr<double>.TryFactorize(jacobian, out _)?.SolveOnce(residuals) is not { } d) return null;

                var change = jacobian * d;
                var trial = parameters + d;
                var trialResiduals = y - Jacobian.ValueAt(curve, trial);
                var isStraight = (residuals - change - trialResiduals).Norm <= change.Norm / 10;

                return isStraight && trialResiduals.Norm < residuals.Norm ? (trial, trialResiduals) : null;
            }

            // raises the damping until a step brings the curve closer, or returns null if none does
            (Vector<double> Parameters, Vector<double> Residuals)? CloserCurve()
            {
                for (; ; damping *= 2)
                {
                    // the slope of (x + b)^0.05 at x = 0 is 1e299 for a b of 1e-316, and no step can be worked out if
                    // the damping makes that infinite
                    if (!double.IsFinite(Math.Sqrt(damping) * largest.ToArray().Max())) throw NotConverged(parameters);

                    var d = DampedStep(jacobian, residuals, largest, damping);

                    // on paper, d lowers |r| by at most (r / |r|) . (J * d). If that is lost in the rounding of |r|,
                    // so is what a shorter step does. The ! also gives up when r is 0, and r / |r| is NaN
                    var promised = (residuals / residuals.Norm).Dot(jacobian * d);
                    if (!(promised > Rounding.MachineEpsilon<double>() * residuals.Norm)) return null;

                    var trial = parameters + d;
                    var trialResiduals = y - Jacobian.ValueAt(curve, trial);

                    // where the curve is linear, every step keeps at least half of its promise. Ask for a quarter, or
                    // the steps can jump from side to side of the answer. False for NaN, where the step was too long
                    if (trialResiduals.Norm < residuals.Norm - promised / 4) return (trial, trialResiduals);
                }
            }
        }

        // out of steps. That is no failure if the curve misses the points by no more than rounding
        if (ExactCurve(curve, y, parameters, residuals, largest) is var (exact, atExact)
            && Finish(curve, y, exact, y - Jacobian.ValueAt(curve, exact), atExact, largest) is { } fit)
            return fit;

        throw NotConverged(parameters);
    }

    /// <summary>
    /// Steps to parameters where the curve goes through every point, from some where it misses them by no more than
    /// rounding. Null if it misses by more, or does not get there.
    /// </summary>
    private static (Vector<double> Parameters, Matrix<double> Jacobian)? ExactCurve(
        Func<Vector<Dual>, Vector<Dual>> curve,
        Vector<double> y,
        Vector<double> parameters,
        Vector<double> residuals,
        Vector<double> sizes)
    {
        // in a + b * x with b = 1, an a of 1e-20 is lost in the rounding of every point but x = 0. The others seem
        // exact, so least squares hardly moves the line for that one point. Each step leaves a share of a, such as 0.7
        // with 12 points, and a = 0 is more than 2000 steps away
        // so leave the exact points out, and move as little as the others need
        // each step makes a about 1e16 times smaller, so from 1 to below the smallest double, 5e-324, takes about 20.
        // The most seen is 24, so 100 is plenty
        for (var step = 0; step < 100; step++)
        {
            var jacobian = Jacobian.At(curve, parameters);
            CheckFiniteDerivatives(jacobian, parameters);
            var terms = Enumerable.Range(0, parameters.Length)
                .Sum(j => Math.Abs(parameters[j]) * jacobian.Column(j).Norm);
            if (!(residuals.Norm <= Rounding.MachineEpsilon<double>() * (y.Norm + terms))) return null;
            if (residuals.Norm == 0) return (parameters, jacobian);

            // there can be fewer points left than parameters, so a little damping picks the shortest step
            var others = Matrix<double>.Create(
                jacobian.Rows, jacobian.Columns, (i, j) => residuals[i] == 0 ? 0 : jacobian[i, j]);
            parameters += DampedStep(others, residuals, sizes, Rounding.MachineEpsilon<double>());
            residuals = y - Jacobian.ValueAt(curve, parameters);
        }

        return null;
    }

    private static Vector<double> DampedStep(
        Matrix<double> jacobian, Vector<double> residuals, Vector<double> sizes, double damping)
    {
        // |r - J * d|^2 + |root(damping) * D * d|^2 is the squared length of one longer vector, so this is still
        // linear least squares, with a row more for each parameter:
        // [        J         ] * d = [ r ]
        // [ root(damping) * D]       [ 0 ]
        var (points, parameters) = (jacobian.Rows, jacobian.Columns);
        var root = Math.Sqrt(damping);

        // a parameter without any effect has a size of 0. Any other number keeps it where it is
        double Damping(int j) => root * (sizes[j] == 0 ? 1 : sizes[j]);

        var rows = Matrix<double>.Create(
            points + parameters,
            parameters,
            (i, j) => i < points ? jacobian[i, j] : i - points == j ? Damping(j) : 0);
        var target = Vector<double>.Concat(residuals, new Vector<double>(parameters));

        return Qr<double>.Factorize(rows).SolveOnce(target);
    }

    /// <summary>
    /// Takes one last step if it helps, after checking that no other parameters nearby give the same curve, to within
    /// rounding. Null if |r| is not flat yet. A maximum is flat too, so a start exactly on one stays there.
    /// </summary>
    private static (Vector<double> Parameters, Vector<double> Residuals, Qr<double> Jacobian)? Finish(
        Func<Vector<Dual>, Vector<Dual>> curve,
        Vector<double> y,
        Vector<double> parameters,
        Vector<double> residuals,
        Matrix<double> jacobian,
        Vector<double> largest)
    {
        // a * b * x is the same curve for a = 2, b = 3 and for a = 3, b = 2. The columns b * x and a * x of J are
        // then multiples of each other
        var qr = Qr<double>.TryFactorize(jacobian, out var dependent) ?? throw NotDistinct(dependent, parameters);

        // Qr looks at the direction of a column and not at its length. In a * exp(-b * x) with a = 0, b does nothing,
        // but a is 1e-17 after rounding. So compare the length of its column with the largest it has been, and take
        // 1e-14 of that for rounding, about 50 times the error of one sum
        for (var j = 0; j < largest.Length; j++)
        {
            if (jacobian.Column(j).Norm <= 1e-14 * largest[j])
                throw NotDistinct(j, parameters);
        }

        // the curve is rounded to about 2e-16 of |y| or |r|. Both can be small where its terms are not, as in
        // (x - a)^2 + (y - b)^2 - c^2 = 0 for a circle. Rounding a parameter p_j moves the curve by up to
        // 2e-16 * |p_j| * |column j of J|
        var ofValues = Rounding.MachineEpsilon<double>() * Math.Max(y.Norm, residuals.Norm);
        var ofParameters = Rounding.MachineEpsilon<double>() * Enumerable.Range(0, parameters.Length)
            .Sum(j => Math.Abs(parameters[j]) * jacobian.Column(j).Norm);

        // the Gauss-Newton step d would still lower |r| by about |J * d|^2 / (2 * |r|). At a minimum that is lost in
        // the rounding. Allow 1000 times that of the values, as a curve can round many times, and 10 times the other
        var step = qr.SolveOnce(residuals);
        var rounding = 1000 * ofValues + 10 * ofParameters;
        if ((jacobian * step).SquaredNorm > rounding * residuals.Norm) return null;

        // rounding to the nearest double moves the curve by at most half of the gap between doubles
        CheckSettled(curve, parameters, jacobian, (ofValues + ofParameters) / 2);

        // |r| is flat at its minimum, so it only shows half of the digits of the parameters. This step finds the rest
        var answer = parameters + step;
        var answerResiduals = y - Jacobian.ValueAt(curve, answer);
        if (answerResiduals.Norm <= residuals.Norm + rounding)
        {
            // exp(-b) comes closer and closer to 0 as b grows. Each step adds 1 to b, and makes its column e times
            // shorter. Near an answer the last step hardly changes J
            var last = Jacobian.At(curve, answer);
            for (var j = 0; j < parameters.Length; j++)
            {
                if (ChangesByHalf(j, jacobian, last)) throw NotConverged(parameters);
            }

            CheckFiniteDerivatives(last, answer);

            // the standard errors need the derivatives at the answer, and not those of one step before it
            var atAnswer = Qr<double>.TryFactorize(last, out dependent) ?? throw NotDistinct(dependent, answer);
            CheckSettledTogether(curve, y, answer, answerResiduals, last, atAnswer, (ofValues + ofParameters) / 2);

            return (answer, answerResiduals, atAnswer);
        }

        // the step leaves out the second derivatives of the curve. They matter where the points are far from it, and
        // the step can then be too long and make the fit a little worse, so keep the parameters from before it
        // a hundredth of a standard error raises |r| by less than 1e-4 of itself. If it rises by more, rounding alone
        // moves the parameters far, so the points do not settle them. False for NaN, which is refused too
        if (answerResiduals.Norm <= residuals.Norm * (1 + 1e-4)) return (parameters, residuals, qr);

        throw NotConverged(parameters);
    }

    /// <summary>
    /// Refuses parameters that only rounding settles. In a * exp(-b * x) + 10000, an a of 1e-13 is lost when the sum
    /// is rounded, so b does nothing.
    /// </summary>
    private static void CheckSettled(
        Func<Vector<Dual>, Vector<Dual>> curve,
        Vector<double> parameters,
        Matrix<double> jacobian,
        double rounding)
    {
        // move each parameter as far as rounding hides. If a column of J changes by more than half of itself both ways,
        // it is only rounding too, and could just as well be 0
        for (var j = 0; j < parameters.Length; j++)
        {
            var distance = rounding / jacobian.Column(j).Norm;
            if (!double.IsFinite(Math.Abs(parameters[j]) + distance)) throw NotDistinct(j, parameters);

            var up = After(j, distance);

            for (var k = 0; k < parameters.Length; k++)
            {
                if (ChangesByHalf(k, jacobian, up) && ChangesByHalf(k, jacobian, After(j, -distance)))
                    throw NotDistinct(k, parameters);
            }
        }

        Matrix<double> After(int parameter, double change)
        {
            var moved = parameters[..];
            moved[parameter] += change;

            return Jacobian.At(curve, moved);
        }
    }

    /// <summary>
    /// Refuses parameters if clearly different ones fit the points as well, and the standard errors do not show it.
    /// When an S jumps between two points, a steeper one with its middle further along can go through the same points.
    /// </summary>
    private static void CheckSettledTogether(
        Func<Vector<Dual>, Vector<Dual>> curve,
        Vector<double> y,
        Vector<double> parameters,
        Vector<double> residuals,
        Matrix<double> jacobian,
        Qr<double> qr,
        double rounding)
    {
        var noise = residuals.Norm / Math.Sqrt(Math.Max(1, residuals.Length - parameters.Length));

        for (var j = 0; j < parameters.Length; j++)
        {
            var unit = Vector<double>.Create(parameters.Length, k => k == j ? 1 : 0);
            var spread = Math.Sqrt(qr.Leverage(unit));

            // a standard error of a tenth of the parameter says by itself that not even its first digit is settled
            var standardError = noise * spread;
            if (standardError > Math.Abs(parameters[j]) / 10) continue;

            // so look for a change of at least a tenth, and 10 standard errors, which the fit rules out. A parameter
            // near 0 has no such size, so it also has to change by 10 times what rounding hides when it moves alone
            var clear = Math.Max(Math.Abs(parameters[j]) / 10, 10 * standardError);
            clear = Math.Max(clear, 10 * rounding / jacobian.Column(j).Norm);

            // if rounding moves the curve by this much, and the other parameters make up for what they can, p_j moves
            // by up to rounding * spread. A curve that bends can hide more, so leave room for 10 times that.
            // Nearly every fit is settled far better than this, and stops here
            if (!(10 * rounding * spread >= clear)) continue;

            if ((Others(j, clear) ?? Others(j, -clear)) is { } others) throw NotSettled(j, parameters, others);
        }

        // the length above is only a guess, and other parameters that fit are a proof. So move p_j that far, and let
        // the rest bring the curve back
        Vector<double>? Others(int j, double change)
        {
            var start = parameters[..];
            start[j] += change;
            if (BringBack(curve, y, start, j, residuals.Norm) is not var (others, after)) return null;

            // in a + b * x, a b of 1e-17 is as good as one of 1e-16, but a line is always settled, and no column of J
            // changes. If one does, the other parameters mean another curve between the points. When an S gets a tenth
            // steeper, its columns change by about a tenth, so the 5% has to stay well below that. At 20%, this finds
            // almost none of them
            if (!Enumerable.Range(0, parameters.Length).Any(k => Changes(k, jacobian, after, 0.05))) return null;

            // b and -b give the same b^2 * x, but nothing between them does. That is no fault of the points
            return BringBack(curve, y, (parameters + others) / 2, j, residuals.Norm) is null ? null : others;
        }
    }

    /// <summary>
    /// Changes all parameters but one until the curve is at most this far from y. Null if that does not work.
    /// </summary>
    private static (Vector<double> Parameters, Matrix<double> Jacobian)? BringBack(
        Func<Vector<Dual>, Vector<Dual>> curve,
        Vector<double> y,
        Vector<double> parameters,
        int held,
        double distance)
    {
        try
        {
            // from a tenth away, 10 Gauss-Newton steps are plenty
            for (var step = 0; step <= 10; step++)
            {
                var residuals = y - Jacobian.ValueAt(curve, parameters);
                var jacobian = Jacobian.At(curve, parameters);
                if (residuals.Norm <= distance)
                {
                    var isFinite = Enumerable.Range(0, parameters.Length)
                        .All(k => double.IsFinite(jacobian.Column(k).Norm));
                    return isFinite ? (parameters, jacobian) : null;
                }

                // a column of 0 holds its parameter where it is. A little damping does the same for any others that the
                // points do not settle either
                var free = Matrix<double>.Create(
                    jacobian.Rows, jacobian.Columns, (i, k) => k == held ? 0 : jacobian[i, k]);
                var sizes = Vector<double>.Create(parameters.Length, k => free.Column(k).Norm);
                parameters += DampedStep(free, residuals, sizes, Rounding.MachineEpsilon<double>());
            }
        }
        catch (Exception error) when (error is not OperationCanceledException)
        {
            // the curve may refuse parameters that the search never asked for. Then they are no proof of anything
        }

        return null;
    }

    /// <summary>Whether every entry of a column changes by more than half of itself.</summary>
    private static bool ChangesByHalf(int column, Matrix<double> before, Matrix<double> after) =>
        Changes(column, before, after, 0.5);

    /// <summary>Whether every entry of a column changes by more than this share of itself.</summary>
    private static bool Changes(int column, Matrix<double> before, Matrix<double> after, double share)
    {
        // every entry, because max(0, b - x) has a corner. If b passes one of the points, the entry of that point jumps
        // between 0 and 1, but the others still settle b. True for NaN, which exp gives after a very long move
        return Enumerable.Range(0, before.Rows).All(i =>
            before[i, column] == 0 ||
            !(Math.Abs(after[i, column] - before[i, column]) <= Math.Abs(before[i, column]) * share));
    }

    private static void CheckFiniteStart(Vector<double> values)
    {
        for (var i = 0; i < values.Length; i++)
        {
            if (!double.IsFinite(values[i]))
                throw new CalculationException(
                    $"The curve is {values[i]} at point {i} with the initial parameters. Try others");
        }
    }

    private static void CheckFiniteDerivatives(Matrix<double> jacobian, Vector<double> parameters)
    {
        for (var i = 0; i < jacobian.Rows; i++)
        {
            for (var j = 0; j < jacobian.Columns; j++)
            {
                if (!double.IsFinite(jacobian[i, j]))
                    throw new CalculationException(
                        $"The derivative of the curve is {jacobian[i, j]} at point {i}, for parameter {j} near " +
                        $"{parameters}. Try other initial values");
            }
        }
    }

    private static CalculationException NotDistinct(int parameter, Vector<double> parameters) => new(
        $"Parameter {parameter} cannot be told apart from the others: near {parameters}, a change in it " +
        $"does nothing to the curve that the others cannot do. Use fewer parameters, or other initial values. {FarX}");

    private static CalculationException NotSettled(
        int parameter, Vector<double> parameters, Vector<double> others) => new(
        $"The points do not settle parameter {parameter}: {others} fits them as well as {parameters}. " +
        "Add points where the curve changes, or hold a parameter at a value that you know");

    private static CalculationException NotConverged(Vector<double> parameters) => new(
        $"The fit did not converge, and stopped near {parameters}. Try other initial values. {FarX}");

    private const string FarX = "If x is far from 0 beside its range, measure it from its first value instead";
}
