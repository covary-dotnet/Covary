using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.Regression.RegressionChecks;
using static Covary.Numerics.SpecialFunctions.Exponentials;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Regression;

/// <summary>
/// A straight line $y = b_0 + b_1 x_1 + b_2 x_2 + \dots$ through some points, where you say beforehand what you expect
/// of each slope, its prior: $b_1 \sim N(2, 1)$ is 2 marks for an hour of study, give or take 1. The points correct it,
/// and every answer is a distribution, the posterior.
/// </summary>
/// <remarks>
/// If you expect nothing, use <see cref="LinearRegression"/>: its 95% confidence interval for a slope then holds the
/// slope with a probability of 95%.
/// <para>
/// The noise is normal, with the same variance at every point. Its logarithm and the intercept have flat priors. If
/// <see cref="NoiseStandardDeviation"/> is far above that of <see cref="LinearRegression"/>, the data deny the prior.
/// Check its units first.
/// </para>
/// <para>Probabilities are right down to about $10^{-12}$. Further out, a LogDensity is too low.</para>
/// </remarks>
public sealed class BayesianLinearRegression
{
    // a size of the noise that is e^30, or 1e13, times less likely than the best does not count
    private const double Negligible = 30;

    private readonly Vector<double> _meanX;
    private readonly double _meanY;
    private readonly Normal[] _priors;

    // the inputs from their means, each times the standard deviation of its prior, are U * S * V^T
    private readonly Matrix<double> _u;
    private readonly Vector<double> _s;
    private readonly Matrix<double> _v;

    // how far the points are above the line of the prior: along the columns of U, and what is left
    private readonly Vector<double> _along;
    private readonly Vector<double> _rest;

    // sizes that the noise may have, and the probability of each
    private readonly double[] _noises;
    private readonly double[] _probabilities;

    private BayesianLinearRegression(
        Vector<double> meanX,
        double meanY,
        Normal[] priors,
        (Matrix<double> U, Vector<double> S, Matrix<double> V) svd,
        Vector<double> along,
        Vector<double> rest)
    {
        _meanX = meanX;
        _meanY = meanY;
        _priors = priors;
        (_u, _s, _v) = svd;
        _along = along;
        _rest = rest;

        // before the points, every log(noise) is equally likely. After them, each is as likely as it makes the points
        // the evidence is the integral of that over log(noise)
        var noises = Noises(rest.Length, rest.SquaredNorm, HighestNoise());
        var best = noises.Max(LogDensityOfPoints);
        _noises = [.. noises.Where(noise => LogDensityOfPoints(noise) > best - Negligible)];

        var logs = _noises.Select(LogDensityOfPoints).ToArray();
        var logTotal = logs.Aggregate(LogOfSum);
        _probabilities = [.. logs.Select(log => Math.Exp(log - logTotal))];
        LogEvidence = logTotal + Math.Log(StepOfLogNoise);

        NoiseStandardDeviation = Average(noise => noise);
        Residuals = rest + _u * Vector<double>.Create(along.Length, k => along[k] * Average(noise => Doubt(k, noise)));
    }

    /// <summary>How far each $y$ is above the mean of the line there, in the order they were given.</summary>
    public Vector<double> Residuals { get; }

    /// <summary>The mean of what is known about the standard deviation of the noise, in the units of $y$.</summary>
    public double NoiseStandardDeviation { get; }

    /// <summary>
    /// The log of the evidence, or marginal likelihood: how well the inputs and their priors predicted $y$. For two
    /// choices with the same $y$, <c>Math.Exp</c> of the difference is the Bayes factor.
    /// </summary>
    /// <remarks>
    /// Compare only priors that you mean: one that is ten times as wide can make the evidence ten times smaller, where
    /// the line hardly moves. <see cref="LeaveOneOut"/> depends much less on them.
    /// </remarks>
    public double LogEvidence { get; }

    // as a function of log(noise), the density of n points is a bell with a deviation of about 1 / root(2 * n)
    // in steps of half of that, the sum of a smooth bell is its integral, to within rounding
    private double StepOfLogNoise => 0.5 / Math.Sqrt(2 * _rest.Length);

    /// <summary>Fits a line to the points $(x_i, y_i)$. It needs at least four.</summary>
    /// <param name="x">Where each point was measured.</param>
    /// <param name="y">What was measured there, in the same order as $x$.</param>
    /// <param name="slope">What you expect of the slope: how much $y$ changes when $x$ goes up by 1.</param>
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{double}, ReadOnlySpan{Normal})" path="/exception" />
    public static BayesianLinearRegression Fit(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Normal slope)
    {
        CheckFinite(x, nameof(x));

        return Fit(Matrix<double>.FromColumns(x.ToArray()), y, [slope]);
    }

    /// <summary>
    /// Fits several inputs at once, with one row in $x$ for each point and one column for each input. Do not add a
    /// column of ones, because the intercept is fitted for you. It needs at least three more points than inputs.
    /// </summary>
    /// <param name="x">An input may be a linear combination of others, because the priors share the slope out.</param>
    /// <param name="y">What was measured at each point.</param>
    /// <param name="slopes">
    /// What you expect of each slope, independently of the others. For a price and the 11 columns of a month, write
    /// <c>[price, .. Enumerable.Repeat(month, 11)]</c>. The prior of a month is for its difference from the one left
    /// out.
    /// </param>
    /// <exception cref="CalculationException">
    /// The points lie exactly on a line, so nothing shows the size of the noise. Or one prior is so wide that rounding
    /// hides the other inputs.
    /// </exception>
    public static BayesianLinearRegression Fit(
        Matrix<double> x, ReadOnlySpan<double> y, ReadOnlySpan<Normal> slopes)
    {
        CheckSameCount(x, y);
        CheckPriors(slopes, x.Columns);
        if (x.Rows < x.Columns + 3)
            throw new ArgumentException(
                $"x has {x.Rows} points, but needs at least {x.Columns + 3}, three more than its inputs. With fewer, " +
                "a line can come so close to them that nothing shows the size of the noise. Leave out inputs",
                nameof(x));
        CheckFinite(x, nameof(x));
        CheckFinite(y, nameof(y));

        // measured from the means of x and y, the height of the line drops out, as in LinearRegression
        // write each slope as mean + deviation * w, where w is a standard normal before the points. Then
        //   abovePrior = y - x * mean = (x * deviation) * w + noise
        Normal[] priors = [.. slopes];
        var values = Vector<double>.From(y);
        var meanX = Vector<double>.Create(x.Columns, j => x.Column(j).AsSpan().Mean());
        var meanY = y.Mean();
        var centeredX = Matrix<double>.Create(x.Rows, x.Columns, (i, j) => x[i, j] - meanX[j]);
        var scaledX = Matrix<double>.Create(x.Rows, x.Columns, (i, j) => centeredX[i, j] * priors[j].StandardDeviation);
        var priorLine = centeredX * Vector<double>.Create(x.Columns, j => priors[j].Mean);
        var abovePrior = Vector<double>.Create(y.Length, i => values[i] - meanY - priorLine[i]);

        // with x * deviation = U * S * V^T, V^T * w is standard normal too. So each column of U asks about one number:
        //   along_k = S_k * (V^T * w)_k + noise
        // the eigenvalues of x^T * x are the squares of S, where a prior of 1 is lost beside one of 1e6
        var svd = Svd<double>.Factorize(scaledX);
        CheckWidths(svd, centeredX, scaledX);

        // a singular value of 0 is a direction where the inputs never go, and its column of U means nothing
        var u = Matrix<double>.Create(x.Rows, x.Columns, (i, k) => svd.Values[k] == 0 ? 0 : svd.LeftVectors[i, k]);
        var along = u.Transpose() * abovePrior;
        var rest = abovePrior - u * along;

        // rounding leaves a little of U in the rest, and on an exact line that would pass for noise. So take it out too
        rest -= u * (u.Transpose() * rest);

        // the rest comes from numbers of this size. If it is only their rounding, the points are on a line
        var size = Enumerable.Range(0, y.Length)
            .Max(i => Math.Abs(meanY) + Math.Abs(values[i]) + Math.Abs(priorLine[i]));
        if (Rounding.IsOnlyRounding(rest.Norm / Math.Sqrt(y.Length), size))
            throw new CalculationException(
                "A line passes through every point, to within rounding, so nothing shows the size of the noise");

        return new BayesianLinearRegression(meanX, meanY, priors, (u, svd.Values, svd.RightVectors), along, rest);
    }

    /// <summary>What is known about the slope of an input. Inputs are counted from 0.</summary>
    /// <remarks>
    /// Its <c>Quantile(0.025)</c> and <c>Quantile(0.975)</c> are the ends of a 95% credible interval. For a question
    /// about two slopes, use <see cref="Combination"/>, because they depend on each other.
    /// </remarks>
    public IContinuousDistribution Slope(int input)
    {
        CheckInput(input, _priors.Length);

        return Combination(Vector<double>.Create(_priors.Length, j => j == input ? 1 : 0));
    }

    /// <summary>
    /// What is known about a sum of slopes, each times its weight. With <c>[1, -1]</c>, it is slope 0 minus slope 1.
    /// </summary>
    public IContinuousDistribution Combination(ReadOnlySpan<double> weights)
    {
        if (weights.Length != _priors.Length)
            throw new ArgumentException(
                $"The number of slopes is {_priors.Length}, but there are {weights.Length} weights", nameof(weights));
        CheckFinite(weights, nameof(weights));

        return Posterior(Vector<double>.From(weights), height: 0, noiseShare: 0);
    }

    /// <summary>What is known about the height of the line at $x$.</summary>
    /// <remarks>Far from the points it is a guess, because nothing there shows that the line stays straight.</remarks>
    public IContinuousDistribution Predict(double x) => Predict([x]);

    /// <summary>What is known about the height of the line at one point, which has a value for each input.</summary>
    /// <inheritdoc cref="Predict(double)" path="/remarks" />
    public IContinuousDistribution Predict(ReadOnlySpan<double> x)
    {
        // where every x is at its mean, the height is the mean of n values, with 1 / n of their variance
        return Posterior(FromMean(x), _meanY, noiseShare: 1.0 / _rest.Length);
    }

    /// <summary>Where one new $y$ at $x$ may be. It has noise of its own, so this is wider than the line.</summary>
    public IContinuousDistribution PredictObservation(double x) => PredictObservation([x]);

    /// <inheritdoc cref="PredictObservation(double)" />
    public IContinuousDistribution PredictObservation(ReadOnlySpan<double> x) =>
        Posterior(FromMean(x), _meanY, noiseShare: 1 + 1.0 / _rest.Length);

    /// <summary>
    /// How well each $y$ is predicted by all the other points: the log of the density that they give to it. Of two fits
    /// to the same $y$, the one with the larger sum is likely to predict new points better.
    /// </summary>
    /// <remarks>A confidence interval for the mean of the differences, point by point, says how sure that is.</remarks>
    /// <exception cref="CalculationException">Without one of the points, the others lie on a line.</exception>
    public Vector<double> LeaveOneOut()
    {
        // for one size of the noise, the line without point i misses y_i by residual_i / free_i, with a variance of
        // noise^2 / free_i, where 1 - free_i is the leverage: how far the point pulls the line towards itself
        //   free_i = 1 - 1 / n - sum_k(U_ik^2 * (1 - doubt_k))
        var points = _rest.Length;
        var squares = _u.PointwiseMultiply(_u);
        var freeWithoutDoubt = Vector<double>.Create(points, i =>
        {
            var free = 1 - 1.0 / points - squares.Row(i).ToArray().Sum();

            // a point that alone decides a slope, such as the only one of its month, has 0 here, but for rounding
            return free < 1e-13 ? 0 : free;
        });

        // such a point has nothing left either
        var rest = Vector<double>.Create(points, i => freeWithoutDoubt[i] == 0 ? 0 : _rest[i]);

        // the closest line to the others leaves that much less
        var squaredRest = _rest.SquaredNorm;
        var smallestRest = Enumerable.Range(0, points).Min(i =>
            squaredRest - (freeWithoutDoubt[i] == 0 ? 0 : _rest[i] * _rest[i] / freeWithoutDoubt[i]));
        if (smallestRest < 1e-12 * squaredRest)
            throw new CalculationException(
                "Without one of the points, a line passes through all the others, to within rounding, so nothing " +
                "shows the size of their noise");

        // with a point less, a large noise fades more slowly, by one power of the noise
        var highest = _noises[^1] * Math.Exp(Negligible / (points - 1 - _s.Length));

        // the density of all points is that of the others, times that of y_i given the others. So divide, and
        // integrate over the noise
        var logOthers = Enumerable.Repeat(double.NegativeInfinity, points).ToArray();
        foreach (var noise in Noises(points - 1, smallestRest, highest))
        {
            var doubts = Vector<double>.Create(_s.Length, k => Doubt(k, noise));
            var residuals = rest + _u * _along.PointwiseMultiply(doubts);
            var free = freeWithoutDoubt + squares * doubts;
            var logAll = LogDensityOfPoints(noise);
            for (var i = 0; i < points; i++)
            {
                var miss = Normal.FromVariance(0, noise * noise / free[i]);
                logOthers[i] = LogOfSum(logOthers[i], logAll - miss.LogDensity(residuals[i] / free[i]));
            }
        }

        return Vector<double>.Create(points, i => LogEvidence - logOthers[i] - Math.Log(StepOfLogNoise));
    }

    /// <summary>
    /// The distribution of height + sum_j(weight_j * slope_j), plus an independent error with this share of the
    /// variance of the noise.
    /// </summary>
    private NormalMixture Posterior(Vector<double> weights, double height, double noiseShare)
    {
        // slope = mean + deviation * w and w = V * (V^T * w), so the sum is a combination of the independent V^T * w
        var scaled = Vector<double>.Create(_priors.Length, j => weights[j] * _priors[j].StandardDeviation);
        var combination = _v.Transpose() * scaled;
        var priorMean = height + Enumerable.Range(0, _priors.Length).Sum(j => weights[j] * _priors[j].Mean);

        // for one size of the noise each of them is normal, and so is the sum. The size is unknown, so mix them
        return new NormalMixture(_probabilities, [.. _noises.Select(noise =>
        {
            var (mean, variance) = (priorMean, noiseShare * noise * noise);
            for (var k = 0; k < combination.Length; k++)
            {
                // along_k = S_k * number + noise, where the number was 0 +- 1 before. Precisions add up, so now it has
                // the variance 1 / (1 + (S_k / noise)^2) and the mean S_k * along_k / (S_k^2 + noise^2)
                // for S_k = 2, a noise of 1 and along_k = 5 that is 2 +- root(1/5), where the points alone say 5/2
                var doubt = Doubt(k, noise);
                mean += combination[k] * _s[k] * _along[k] / (noise * noise) * doubt;
                variance += combination[k] * combination[k] * doubt;
            }

            return Normal.FromVariance(mean, variance);
        })]);
    }

    /// <summary>The variance that number k still has after the points, of the 1 it had before.</summary>
    private double Doubt(int k, double noise) => 1 / (1 + _s[k] / noise * (_s[k] / noise));

    /// <summary>The log of the density of all points, for one size of the noise.</summary>
    private double LogDensityOfPoints(double noise)
    {
        // along_k is normal with the variance S_k^2 + noise^2, and the rest is noise alone, in all n - 1 directions
        // from the mean. The height of the line has a flat prior, and integrating over it leaves the root(n)
        var variance = noise * noise;
        var sum = (_rest.Length - 1) * Math.Log(2 * Math.PI * variance) + _rest.SquaredNorm / variance;
        for (var k = 0; k < _s.Length; k++)
        {
            var doubt = Doubt(k, noise);
            sum += _along[k] * _along[k] / variance * doubt - Math.Log(doubt);
        }

        return -(sum + Math.Log(_rest.Length)) / 2;
    }

    /// <summary>Sizes of the noise in equal steps of its log, for this many points around a closest line.</summary>
    private double[] Noises(int points, double squaredRest, double highest)
    {
        // d numbers with a standard deviation of 1 make a noise of e^t less likely by d * (t + (e^(-2 * t) - 1) / 2)
        // downwards that is more than d * t^2, so it is 30 at root(30 / d) or closer
        var lowest = Math.Sqrt(squaredRest / (points - 1)) * Math.Exp(-Math.Sqrt(Negligible / (points - 1)));
        var count = (int)(Math.Log(highest / lowest) / StepOfLogNoise) + 2;

        return [.. Enumerable.Range(0, count).Select(i => lowest * Math.Exp(i * StepOfLogNoise))];
    }

    /// <summary>A size of the noise that is too large to count.</summary>
    private double HighestNoise()
    {
        // at most, the noise is all that the line of the prior leaves. Upwards the same formula is more than
        // d * (t - 1/2), and at root(30 / d) + 30 / d it has passed 30
        var free = _rest.Length - 1 - _s.Length;
        var all = Math.Sqrt((_rest.SquaredNorm + _along.SquaredNorm) / free);

        return all * Math.Exp(Math.Sqrt(Negligible / free) + Negligible / free);
    }

    private double Average(Func<double, double> value) =>
        _probabilities.Zip(_noises, (probability, noise) => probability * value(noise)).Sum();

    private Vector<double> FromMean(ReadOnlySpan<double> x)
    {
        CheckInputCount(x, _meanX.Length);
        CheckFinite(x, nameof(x));

        return Vector<double>.From(x) - _meanX;
    }

    private static void CheckPriors(ReadOnlySpan<Normal> slopes, int inputs)
    {
        if (slopes.Length != inputs)
            throw new ArgumentException(
                $"x has {inputs} inputs, but slopes has {slopes.Length} priors. Give one for each", nameof(slopes));

        for (var j = 0; j < slopes.Length; j++)
        {
            if (slopes[j].Variance == 0)
                throw new ArgumentException(
                    $"slopes[{j}] has a variance of 0. If you know that slope, subtract slope * x from y, and leave " +
                    "the input out", nameof(slopes));
        }
    }

    /// <summary>Checks that rounding has not taken an input away beside one with a far wider prior.</summary>
    private static void CheckWidths(Svd<double> svd, Matrix<double> centeredX, Matrix<double> scaledX)
    {
        if (svd.Rank == scaledX.Columns) return;

        // the units of an input change nothing here, so a direction that is lost now was never there
        var columns = centeredX.Transpose();
        Qr<double>.DivideByLargest(columns);
        if (Svd<double>.Factorize(columns).Rank == svd.Rank) return;

        var widest = Enumerable.Range(0, scaledX.Columns).MaxBy(j => scaledX.Column(j).Norm);
        throw new CalculationException(
            $"slopes[{widest}] is so much wider than the other priors that rounding hides their inputs. Give it a " +
            "standard deviation of about the largest slope that you can imagine");
    }
}
