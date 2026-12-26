using System.Numerics.Tensors;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Numerics.Statistics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.TimeSeries;

/// <summary>
/// Exponential smoothing, or the Holt-Winters method: forecasts a series such as monthly sales, with a prediction
/// interval, and with a season and a trend if you ask for them. Recent values count for more than old ones. If the
/// season grows with the level, pass logarithms.
/// </summary>
/// <remarks>
/// The interval assumes that the future drifts as the past did, so it cannot foresee a trend that stops. Two years
/// ahead, with three years of months, 95% held 79% to 99% of the time with a trend, and least often if the trend
/// itself drifts. Without one it can miss nearly every time, if the series grows steadily.
/// <para>
/// Logarithms need every value above 0. After them, <c>Math.Exp(Predict(step))</c> is the median, and Math.Exp of both
/// ends is the interval. A sum of logarithms is no sum of sales, so PredictionIntervalForSum has no meaning then.
/// </para>
/// </remarks>
public sealed class ExponentialSmoothing
{
    // the time grows with the cube of the period
    private const int LongestPeriod = 60;

    // misses below this share of the range of the values are only rounding in the sums here
    private const double SmallestShare = 1e-12;

    // a double is stored to within 1.1e-16 of its size, and the caller may have rounded a few times
    private const double RoundingOfValues = 1e-15;

    // the values are measured from the first one, and then from a line and a season through all of them
    private readonly double _first;
    private readonly State<double> _line;
    private readonly Weights<double> _weights;
    private readonly Smoothed _smoothed;
    private readonly double _deviation;
    private readonly int _degreesOfFreedom;

    // what the line and the season missed, and whether a trend was asked for, as Aicc searches again
    private readonly Vector<double> _misses;
    private readonly bool _hasTrend;

    private ExponentialSmoothing(
        double first, Smoothed regression, Smoothed smoothed, Weights<double> weights, bool hasTrend)
    {
        _first = first;
        _line = regression.End;
        _smoothed = smoothed;
        _weights = weights;
        _misses = regression.Misses;
        _hasTrend = hasTrend;
        Residuals = smoothed.Misses;

        var weightsFitted = 1 + (hasTrend ? 1 : 0) + (smoothed.End.Period > 1 ? 1 : 0);
        _degreesOfFreedom = Residuals.Length - smoothed.UnitEnds.Length - weightsFitted;
        _deviation = Math.Sqrt(Residuals.SquaredNorm / _degreesOfFreedom);
    }

    /// <summary>How much the forecast rises with each step. It is 0 if no trend was asked for.</summary>
    public double Trend => _line.Trend + _smoothed.End.Trend;

    /// <summary>
    /// Akaike's information criterion, corrected for short series (AICc), to choose whether to ask for a season and a
    /// trend: of two fits to the same values, the lower one is better. It searches for its own weights of recent
    /// values, those that make it lowest, so it is no score of the forecasts of this fit.
    /// </summary>
    /// <remarks>
    /// To see whether a series has a trend, fit it with one and without, and compare. A difference below 2 says little.
    /// With two years of months, three of quarters, or fewer than 10 values without a season, it prefers no trend,
    /// unless the values rise very steeply. Decide from a chart then. The logarithms of a series are not the same
    /// values. Each call takes up to about as long as the fit, for a second search.
    /// </remarks>
    /// <exception cref="InvalidOperationException">There are too few values for all that was fitted.</exception>
    /// <exception cref="CalculationException">
    /// The search for the weights did not converge. Or its own weights let an error at the start grow, as for
    /// <see cref="Fit(ReadOnlySpan{double}, int, bool)"/>.
    /// </exception>
    public double Aicc()
    {
        // n - k - 1 is 2 less than the degrees of freedom, and AICc divides by it
        var fewest = Residuals.Length - _degreesOfFreedom + 3;
        if (Residuals.Length < fewest)
            throw new InvalidOperationException(
                $"Aicc needs at least {fewest} values for this fit, but there are {Residuals.Length}");

        // the restricted likelihood leaves out what a line can explain, so it cannot tell whether a line is needed.
        // The plain one can: -2 * its log is n * log(sum / n), apart from a constant
        var period = _smoothed.End.Period;
        var best = Smooth(_misses, period, _hasTrend, LowestCost(_misses, period, _hasTrend, isRestricted: false));

        // k counts what was fitted: the start, the weights and the variance. n * log(sum / n) falls with each of them,
        // also if it only follows noise, and the rest is the price for that
        double n = Residuals.Length;
        var k = n - _degreesOfFreedom + 1;

        // the search starts above weights of 0, which leave the misses as they are, and can end in another valley
        var sum = Math.Min(best.Misses.SquaredNorm, _misses.SquaredNorm);

        return n * Math.Log(sum / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1);
    }

    /// <summary>Each value minus its forecast from the ones before it.</summary>
    /// <remarks><see cref="HypothesisTest.LjungBox"/> of them shows whether something is left to forecast.</remarks>
    public Vector<double> Residuals { get; }

    /// <summary>
    /// Fits a series without a season, such as one value for each year. The forecast is flat unless you ask for a
    /// trend.
    /// </summary>
    /// <param name="values">
    /// The oldest first, at equal steps and without gaps. It needs at least 5, with a trend or without.
    /// </param>
    /// <param name="trend">True if the forecast should go on rising or falling as the values do.</param>
    /// <inheritdoc cref="Fit(ReadOnlySpan{double}, int, bool)" path="/exception" />
    public static ExponentialSmoothing Fit(ReadOnlySpan<double> values, bool trend = false) =>
        FitChecked(values, period: 1, trend);

    /// <summary>
    /// Fits a series with a season. The forecast repeats the last season, and does not grow with the values, unless you
    /// ask for a trend.
    /// </summary>
    /// <remarks>
    /// With the fewest values for a trend, the interval is very wide, because hardly any are left to judge the
    /// errors by.
    /// The search for the weights has several starting points, and the most likely result is kept.
    /// </remarks>
    /// <param name="values">
    /// The oldest first, at equal steps and without gaps. It needs two periods, and at least 5 values, or period + 5
    /// with a trend.
    /// </param>
    /// <param name="period">
    /// The number of values in a season, from 2 to 60: 12 for months, 4 for quarters, and 7 for days with a week.
    /// </param>
    /// <param name="trend">
    /// True if the forecast should go on rising or falling as the values do. <see cref="Aicc"/> compares a fit with a
    /// trend and one without, if there are at least three or four seasons.
    /// </param>
    /// <exception cref="CalculationException">
    /// The values follow a season exactly, or a line and a season if a trend was asked for: they miss it by at most
    /// 1e-12 of their range, or 1e-15 of their size. Or the search for the weights did not converge, which can happen
    /// for values above 1e150 or below 1e-150. Or, with a trend, a period above 4 and about 300 values or more, the
    /// most likely weights correct both so hard that what an error at the start does grows with every value.
    /// </exception>
    public static ExponentialSmoothing Fit(ReadOnlySpan<double> values, int period, bool trend = false)
    {
        if (period is < 2 or > LongestPeriod)
            throw new ArgumentOutOfRangeException(
                nameof(period), period, $"period must be from 2 to {LongestPeriod}. For days, use 7 for the week");

        return FitChecked(values, period, trend);
    }

    private static ExponentialSmoothing FitChecked(ReadOnlySpan<double> values, int period, bool trend)
    {
        // a season and a trend have period + 1 unknowns in the start and 3 weights, so with period + 4 values nothing
        // would be left to judge the errors by. A trend alone has 2 and 2
        var fewest = Math.Max(2 * period, trend && period > 1 ? period + 5 : 5);
        if (values.Length < fewest)
            throw new ArgumentException(
                $"At least {fewest} values are required{(trend ? " with a trend" : "")}, but there are {values.Length}",
                nameof(values));
        CheckNoGaps(values, period);

        // a constant added to every value only moves the level, so measure from the first value. Otherwise the misses
        // of a counter near 1e10 would be small differences of large numbers, with few digits left
        var first = values[0];
        var series = Vector<double>.From(values) - first;

        return FitWeights(series, first, period, trend);
    }

    private static void CheckNoGaps(ReadOnlySpan<double> values, int period)
    {
        for (var i = 0; i < values.Length; i++)
        {
            if (!double.IsFinite(values[i]))
                throw new ArgumentException(
                    $"values[{i}] is {values[i]}, but must be finite. Put an estimate in its place, such as the mean " +
                    $"of the values {period} before and after it. Leaving it out would move every later value in time",
                    nameof(values));
        }
    }

    private static ExponentialSmoothing FitWeights(Vector<double> values, double first, int period, bool hasTrend)
    {
        // with weights of 0 nothing is learned on the way: a regression with a line and a mean for each month
        var regression = Smooth(values, period, hasTrend, new Weights<double>(0, 0, 0));
        var rounding = SmallestShare * values.AsSpan().ToArray().Max(Math.Abs) + RoundingOfValues * Math.Abs(first);
        if (regression.Misses.Norm <= rounding * Math.Sqrt(values.Length))
            throw new CalculationException(
                "The values never change, or follow a line and a season exactly, so there are no errors to learn from");

        // a line and a season only change the start, as a constant does. So go on with what the regression missed, or
        // the tiny misses of a steep line would lose their digits
        var misses = regression.Misses;
        var weights = LowestCost(misses, period, hasTrend, isRestricted: true);
        var smoothed = Smooth(misses, period, hasTrend, weights);

        return new ExponentialSmoothing(first, regression, smoothed, weights, hasTrend);
    }

    /// <summary>Searches for the weights with the highest likelihood.</summary>
    private static Weights<double> LowestCost(Vector<double> misses, int period, bool hasTrend, bool isRestricted)
    {
        // the cost can have several valleys, and a search ends in the one where it starts. So work it out on a grid,
        // and search from each point that has no lower one next to it. No weight starts at 0 or 1: at a level weight
        // of 0 the slope can be 0 although the cost falls further on, and a search would stay there
        double[] shares = [0.05, 0.15, 0.3, 0.5, 0.75, 0.95];

        // the level of a long series can learn as slowly as a mean of all n values, with a weight of about 1 / n. So
        // go down to there. The 20 keeps it below 0.05 for few values
        var slowest = 1.0 / (misses.Length + 20);
        double[] levels = [slowest, .. shares];

        // the plain likelihood is often highest at a trend or season weight of 0, in a valley that is as narrow
        var others = isRestricted ? shares : levels;
        var trends = hasTrend ? others : [0];
        var seasons = period > 1 ? others : [0];
        var grid = (
            from i in Enumerable.Range(0, levels.Length)
            from j in Enumerable.Range(0, trends.Length)
            from k in Enumerable.Range(0, seasons.Length)
            let start = Vector<double>.From([levels[i], trends[j], seasons[k]])
            let smoothed = TrySmooth(misses, period, hasTrend, Weights<double>.From(start))
            let cost = smoothed is null
                ? CostInParts(misses, period, hasTrend, start, isRestricted)
                : Cost(smoothed, isRestricted)
            select (i, j, k, start, cost, isLost: smoothed is null)).ToArray();

        // in a long series with a season and a trend, some weights lose the start, and no search can begin there
        var usable = grid.Where(p => !p.isLost).ToArray();
        var starts = usable.Where(p => !usable.Any(q =>
            q.cost < p.cost && Math.Abs(p.i - q.i) + Math.Abs(p.j - q.j) + Math.Abs(p.k - q.k) == 1));

        // each weight is measured in units of its start, because a change of 0.001 is small for 0.5 and huge for 1 / n
        // one that is not needed starts at 0, and 0 times any number of units is still 0
        var search = new LimitedMemoryBfgs<double>(tolerance: 1e-5, maxIterations: 1000);
        var (found, unit) = starts.Select(p => SearchFrom(p.start)).MinBy(end => end.Result.Value);

        // a level weight of 1 is a trap too: the season learns nothing there, so the season weight has no slope and
        // stays where it is, although with another one the cost can fall as the level weight gets smaller. So if the
        // lowest one ended there, go on from a little further in, with the season weight at each of its limits
        if (period > 1 && found.Position[0] * unit[0] > 1 - slowest)
        {
            foreach (var season in (double[])[0, 1])
            {
                var inside = found.Position.ToArray();
                inside[0] = 0.95 / unit[0];
                inside[2] = season / unit[2];
                var again = Search(unit, inside);
                if (again.Reason == TerminationReason.Converged && again.Value < found.Value) found = again;
            }
        }

        // a trend weight b of 0 is a trap: the slope there is 0, also where the cost falls again further in, at first
        // only as b^2. A search from 0.05 can step over a low place near 0.01 and end there. So if the lowest one did,
        // or came close, go on from a little further in, and keep the lower of the two
        if (hasTrend && found.Position[1] * unit[1] < slowest)
        {
            var inside = found.Position.ToArray();
            inside[1] = slowest / unit[1];
            var again = Search(unit, inside);
            if (again.Reason == TerminationReason.Converged && again.Value < found.Value) found = again;
        }

        // the lost ones are nearly always far from the most likely ones. If one comes near, a valley beside it can be
        // lower, rarely by over 100 in -2 * the log likelihood, which is n times the cost. So go down from there, with
        // a cost that is slower and has no gradient. A valley that ends among usable weights can be searched as before
        foreach (var lost in grid.Where(p => p.isLost).OrderBy(p => p.cost))
        {
            if ((lost.cost - found.Value) * misses.Length > 100) break;

            var below = search.Minimize(
                weights => CostInParts(misses, period, hasTrend, weights, isRestricted),
                lost.start, lower: [0, 0, 0], upper: [1, 1, 1]);
            if (below.Value > found.Value - 1e-6) continue;

            if (TrySmooth(misses, period, hasTrend, Weights<double>.From(below.Position)) is not null)
                (found, unit) = SearchFrom(below.Position);
            if (found.Value > below.Value + 1e-6) throw LosesStart(misses.Length);
        }

        if (found.Reason != TerminationReason.Converged)
        {
            // a search that comes near lost weights ends on rounding, and then the two ways to the cost disagree
            // divide by the largest miss first, or they also do for values whose squares cannot be stored
            var scaled = misses / misses.ToArray().Max(Math.Abs);
            var weights = found.Position.PointwiseMultiply(unit);
            var inParts = CostInParts(scaled, period, hasTrend, weights, isRestricted);
            var atOnce = Cost(Smooth(scaled, period, hasTrend, Weights<double>.From(weights)), isRestricted);
            if (Math.Abs(inParts - atOnce) > 1e-11) throw LosesStart(misses.Length);

            throw new CalculationException(
                "The search for the weights did not converge, so there is no result to rely on. Values above 1e150 " +
                "or below 1e-150 can cause this: use other units");
        }

        // that tells the valleys apart, but leaves a forecast with about 7 digits, and one more step nearly doubles
        // them. Where the valley is no parabola it can go too far, so take it only if the cost is no higher. 1e-13
        // allows for the rounding of the cost
        var next = NewtonStep(units => CostIn(unit, units).Gradient, found.Position, found.Gradient!, Highest(unit));
        var exact = Weights<double>.From(next.PointwiseMultiply(unit));
        var isNoHigher = TrySmooth(misses, period, hasTrend, exact) is { } smooth
                         && Cost(smooth, isRestricted) <= found.Value + 1e-13;

        return isNoHigher ? exact : Weights<double>.From(found.Position.PointwiseMultiply(unit));

        (OptimizationResult<double> Result, Vector<double> Unit) SearchFrom(Vector<double> start) =>
            (Search(start, [1, 1, 1]), start);

        OptimizationResult<double> Search(Vector<double> unit, ReadOnlySpan<double> from) =>
            search.Minimize(units => CostIn(unit, units), from, lower: [0, 0, 0], upper: Highest(unit));

        static Vector<double> Highest(Vector<double> unit) => Vector<double>.Create(3, i => 1 / unit[i]);

        Evaluation<double> CostIn(Vector<double> unit, Vector<double> units)
        {
            var (value, gradient) =
                CostAndGradient(misses, period, hasTrend, units.PointwiseMultiply(unit), isRestricted);
            return new Evaluation<double>(value, gradient.PointwiseMultiply(unit));
        }
    }

    /// <summary>
    /// One step of Newton's method for a minimum from 0 to highest: to where the gradient is 0, if it changes evenly.
    /// </summary>
    private static Vector<double> NewtonStep(
        Func<Vector<double>, Vector<double>> gradientAt, Vector<double> x, Vector<double> gradient,
        Vector<double> highest)
    {
        // so close to the minimum, costs differ by less than their rounding, but the gradient still has its digits
        // a step s changes it by H * s, with the matrix H of second derivatives, so solve H * s = -gradient
        // leave out what is held by a limit, and what has a gradient of 0 apart from rounding: a season weight does
        // nothing beside a level weight of 1, and would make H singular
        int[] free =
        [
            .. Enumerable.Range(0, x.Length)
                .Where(i => Math.Abs(gradient[i]) > 1e-14 && x[i] > 0 && x[i] < highest[i])
        ];

        // a column of H is how fast the gradient changes with one input. A change of 1e-5 of that is small enough for
        // a straight line, and large beside rounding. Downwards it stays within the limits
        var columns = Array.ConvertAll(free, j =>
        {
            var change = 1e-5 * x[j];
            var below = gradientAt(Vector<double>.Create(x.Length, i => i == j ? x[i] - change : x[i]));
            return (gradient - below) / change;
        });

        // around a minimum H is positive definite. If it is not, this is a saddle or a flat place, and x stays
        var h = Matrix<double>.CreateSymmetric(free.Length, (i, j) => columns[j][free[i]]);
        if (!Cholesky<double>.TryFactorize(h, out var root)) return x;

        var step = root.Solve(Vector<double>.Create(free.Length, i => -gradient[free[i]]));
        var end = x.ToArray();
        for (var i = 0; i < free.Length; i++) end[free[i]] = Math.Clamp(x[free[i]] + step[i], 0, highest[free[i]]);

        return Vector<double>.From(end);
    }

    /// <summary>
    /// -2 * the log likelihood of normal errors, apart from a constant, as a mean over the values. If it is restricted,
    /// the determinant allows for the start, which is not known but fitted (REML).
    /// </summary>
    private static double Cost(Smoothed s, bool isRestricted)
    {
        if (!isRestricted) return Math.Log(s.Misses.SquaredNorm);

        var free = s.Misses.Length - s.UnitEnds.Length;

        return (free * Math.Log(s.Misses.SquaredNorm) + s.Root.LogDeterminant) / s.Misses.Length;
    }

    /// <summary>The cost and its exact derivative in each weight.</summary>
    internal static Evaluation<double> CostAndGradient(
        Vector<double> values, int period, bool hasTrend, Vector<double> weights, bool isRestricted)
    {
        // write ' for the derivative in one weight, m for the misses and A for U^T * U
        // log(m . m)' = 2 * m . m' / (m . m). The start x makes m . m least, so moving x a little changes nothing, and
        // m' may leave it where it is
        // log(det(A))' = trace(A^-1 * A') = 2 * trace(A^-1 * U^T * U'), as A' = U'^T * U + U^T * U'
        var s = Smooth(values, period, hasTrend, Weights<double>.From(weights));
        var solved = isRestricted ? s.Root.Solve(s.U.Transpose()) : null; // A^-1 * U^T
        var (n, unknowns) = (values.Length, s.UnitEnds.Length);

        var gradient = Vector<double>.Create(3, i =>
        {
            if ((i == 1 && !hasTrend) || (i == 2 && period == 1)) return 0; // this one stays at 0

            // m' and U' follow the same steps as m and U, with dual numbers: this weight changes at a rate of 1
            var dual = Weights<Dual>.From(
                [.. Enumerable.Range(0, 3).Select(j => new Dual(weights[j], i == j ? 1 : 0))]);
            double[] Changes(ReadOnlySpan<double> series, Vector<double> start) =>
                Array.ConvertAll(State<Dual>.From(start, period).Follow(series, dual), miss => miss.Derivative);

            var ofMisses = TensorPrimitives.Dot(s.Misses.AsSpan(), Changes(values.AsSpan(), s.Start));
            if (solved is null) return 2 * ofMisses / s.Misses.SquaredNorm;

            var trace = Enumerable.Range(0, unknowns).Sum(j =>
                TensorPrimitives.Dot(solved.Row(j), Changes(new double[n], Unit(j, unknowns))));

            return 2 * ((n - unknowns) * ofMisses / s.Misses.SquaredNorm + trace) / n;
        });

        return new Evaluation<double>(Cost(s, isRestricted), gradient);
    }

    /// <summary>Finds the start that suits the values best, and follows them from there.</summary>
    private static Smoothed Smooth(Vector<double> values, int period, bool hasTrend, Weights<double> weights) =>
        TrySmooth(values, period, hasTrend, weights) ?? throw LosesStart(values.Length);

    private static CalculationException LosesStart(int count) =>
        new($"The {count} values are too many for the weights that suit them best. With those, a small change at the " +
            "start grows with every value until nothing else can be seen. Fit only the latest seasons, or ask for no " +
            "trend");

    /// <summary>The same, or null if rounding hides the start.</summary>
    private static Smoothed? TrySmooth(Vector<double> values, int period, bool hasTrend, Weights<double> weights)
    {
        // the start x is a level, a season for each month but the first, and perhaps a trend
        // the first month needs none, as adding 1 to every month and taking it from the level changes nothing
        var unknowns = hasTrend ? period + 1 : period;
        var ends = Enumerable.Range(0, unknowns)
            .Select(j => State<double>.From(Unit(j, unknowns), period)).ToArray();

        // each miss is linear in the start x: misses = plain + U * x. So follow the values from a start of zeros for
        // plain, and zeros from a start of 1 in one unknown for each column of U. x is then plain least squares:
        // U^T * U * x = -U^T * plain, and following the values again from x gives the misses with all their digits
        var zeros = new double[values.Length];
        var u = Matrix<double>.FromColumns([.. ends.Select(end => end.Follow(zeros, weights))]);
        var plain = Vector<double>.From(new State<double>(period).Follow(values.AsSpan(), weights));
        var transpose = u.Transpose();

        // with large weights for the trend and the season, each correction overshoots the last one. Then what is left
        // of a start does not fade but grows, by up to 4% with each value for months. After 420 values one direction is
        // 1e7 times larger than the rest, which U^T * U squares, and all columns of U look the same
        if (!Cholesky<double>.TryFactorize(transpose * u, out var root)) return null;

        var x = root.Solve(-(transpose * plain));

        var state = State<double>.From(x, period);
        var misses = Vector<double>.From(state.Follow(values.AsSpan(), weights));

        return new Smoothed(misses, state, ends, root, x, u);
    }

    /// <summary>
    /// The cost for weights that <see cref="TrySmooth"/> gives null for, where a start grows until it hides the rest.
    /// </summary>
    internal static double CostInParts(
        Vector<double> values, int period, bool hasTrend, Vector<double> weights, bool isRestricted)
    {
        // take two seasons at a time, in which nothing grows much, and carry on from the state at their end. The values
        // so far say that this is state + ends * z, where |z|^2 is what z adds to the sum of squares
        var shares = Weights<double>.From(weights);
        var unknowns = hasTrend ? period + 1 : period;
        var state = new State<double>(period);
        var ends = Enumerable.Range(0, unknowns)
            .Select(j => State<double>.From(Unit(j, unknowns), period)).ToArray();
        var (sum, logDeterminant) = (0.0, 0.0);
        var length = 2 * period + 2;
        for (var from = 0; from < values.Length; from += length)
        {
            var part = values.AsSpan()[from..Math.Min(from + length, values.Length)];
            var zeros = new double[part.Length];
            var u = Matrix<double>.FromColumns([.. ends.Select(end => end.Follow(zeros, shares))]);
            var plain = Vector<double>.From(state.Follow(part, shares));

            // least squares again, with |z|^2 beside the misses of this part. Nothing is known of z in the first
            var known = from == 0 ? 0 : 1;
            var transpose = u.Transpose();
            var root = Cholesky<double>.Factorize(transpose * u + known * Matrix<double>.Identity(unknowns));
            var z = root.Solve(-(transpose * plain));
            sum += (plain + u * z).SquaredNorm + known * z.SquaredNorm;
            logDeterminant += root.LogDeterminant;

            // the sum now grows by |L^T * d|^2 if z moves by d. So measure the next z as L^T * d, from here
            var inverse = root.InverseLower();
            state = State<double>.Sum([state, .. ends], [1, .. z.AsSpan()]);
            ends = [.. Enumerable.Range(0, unknowns).Select(j => State<double>.Sum(ends, inverse.Row(j)))];
        }

        // as in Cost
        return isRestricted
            ? ((values.Length - unknowns) * Math.Log(sum) + logDeterminant) / values.Length
            : Math.Log(sum);
    }

    /// <summary>A start of 1 in one unknown, and 0 in the others.</summary>
    private static Vector<double> Unit(int unknown, int unknowns) =>
        Vector<double>.Create(unknowns, i => i == unknown ? 1 : 0);

    /// <summary>The forecast this many steps after the last value, where 1 is the next one.</summary>
    public double Predict(int step)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(step, 1);

        return _first + _line.Forecast(step) + _smoothed.End.Forecast(step);
    }

    /// <summary>The range where the value this many steps after the last one falls with this probability.</summary>
    /// <remarks>
    /// It is wider than the usual formula for this method, which takes the start as known. With three years, each month
    /// was seen only three times, so its own average is uncertain too.
    /// </remarks>
    public PredictionInterval PredictionIntervalAt(int step, double probability)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(step, 1);

        return IntervalForSum(step, step, probability);
    }

    /// <summary>
    /// The range where the sum of the next values falls with this probability, such as 12 for the sales of a year.
    /// </summary>
    /// <remarks>
    /// To add up the ends of 12 intervals gives too wide a range, because the errors partly cancel. This one is a
    /// little too narrow if the level drifts: for the next 12 months, 95% held 75% to 94% of the time.
    /// </remarks>
    public PredictionInterval PredictionIntervalForSum(int steps, double probability)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);

        return IntervalForSum(1, steps, probability);
    }

    private PredictionInterval IntervalForSum(int first, int last, double probability)
    {
        CheckInsideZeroToOne(probability, nameof(probability));
        var steps = Enumerable.Range(first, last - first + 1).ToArray();

        // the sum misses for two reasons that are independent, so their variances add. First, the start was fitted, and
        // the forecast is linear in it. This is the leverage of a regression, v^T * (U^T * U)^-1 * v
        var v = Array.ConvertAll(_smoothed.UnitEnds, end => steps.Sum(end.Forecast));
        var variance = _smoothed.Root.SolveLower(Vector<double>.From(v)).SquaredNorm;

        // second, the errors still to come. One of size 1 at step i counts once at i, and moves the state, and so every
        // later step as well
        var afterError = new State<double>(_smoothed.End.Period);
        afterError.Learn(1, _weights);
        for (var i = 1; i <= last; i++)
        {
            var effect = steps.Where(step => step >= i).Sum(step => step == i ? 1 : afterError.Forecast(step - i));
            variance += effect * effect;
        }

        var interval = ConfidenceInterval.Around(
            steps.Sum(Predict), _deviation * Math.Sqrt(variance), _degreesOfFreedom, probability);

        return new PredictionInterval(interval.Lower, interval.Upper, probability);
    }

    /// <summary>
    /// How much of each miss goes into the level, how much of that into the trend, and how much of the rest into the
    /// season. Each is from 0 to 1.
    /// </summary>
    private readonly record struct Weights<T>(T Level, T Trend, T Season)
    {
        public static Weights<T> From(ReadOnlySpan<T> weights) => new(weights[0], weights[1], weights[2]);
    }

    /// <summary>
    /// The misses on the way, the state at the end, where a start of 1 in each unknown ends, the root of U^T * U, the
    /// start, and U itself. Column j of U has the misses from a start of 1 in unknown j.
    /// </summary>
    private sealed record Smoothed(
        Vector<double> Misses,
        State<double> End,
        State<double>[] UnitEnds,
        Cholesky<double> Root,
        Vector<double> Start,
        Matrix<double> U);

    /// <summary>What is known at one time: a level, a trend for each step, and a season for each month.</summary>
    private sealed class State<T>(int period) where T : System.Numerics.INumberBase<T>
    {
        private readonly T[] _season = [.. Enumerable.Repeat(T.Zero, period)]; // how far each month is from the level
        private int _next; // the month of the next value

        public int Period => period;
        public T Level { get; private set; } = T.Zero;
        public T Trend { get; private set; } = T.Zero;

        /// <summary>From the level, the season of each month but the first, and the trend, if there is one.</summary>
        public static State<T> From(Vector<double> start, int period)
        {
            var state = new State<T>(period)
            {
                Level = T.CreateChecked(start[0]),
                Trend = T.CreateChecked(start.Length > period ? start[period] : 0)
            };
            for (var month = 1; month < period; month++) state._season[month] = T.CreateChecked(start[month]);

            return state;
        }

        /// <summary>A sum of states at the same time, each times its share.</summary>
        public static State<T> Sum(ReadOnlySpan<State<T>> states, ReadOnlySpan<T> shares)
        {
            var sum = new State<T>(states[0].Period) { _next = states[0]._next };
            for (var i = 0; i < states.Length; i++)
            {
                sum.Level += shares[i] * states[i].Level;
                sum.Trend += shares[i] * states[i].Trend;
                for (var m = 0; m < sum.Period; m++) sum._season[m] += shares[i] * states[i]._season[m];
            }

            return sum;
        }

        public T Forecast(int step) =>
            Level + T.CreateChecked(step) * Trend + _season[(_next + step - 1) % period];

        /// <summary>Forecasts each value, learns from it, and gives the misses.</summary>
        public T[] Follow(ReadOnlySpan<double> values, Weights<T> weights)
        {
            var misses = new T[values.Length];
            for (var i = 0; i < values.Length; i++)
            {
                misses[i] = T.CreateChecked(values[i]) - Forecast(1);
                Learn(misses[i], weights);
            }

            return misses;
        }

        /// <summary>One step on. The next value was this far above its forecast.</summary>
        public void Learn(T miss, Weights<T> weights)
        {
            // the textbook has weighted averages: level = w * (value - season) + (1 - w) * (level + trend)
            // with value = level + trend + season + miss, that is level + trend + w * miss, and the others are alike
            // for a level of 10, a trend of 1, a value of 15 and w = 1/2, the miss is 4 and the new level is 13
            Level += Trend + weights.Level * miss;
            Trend += weights.Level * weights.Trend * miss;
            _season[_next] += (T.One - weights.Level) * weights.Season * miss;
            _next = (_next + 1) % period;
        }
    }
}
