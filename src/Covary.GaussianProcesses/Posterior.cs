using System.Numerics.Tensors;
using Covary.Numerics;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;

namespace Covary.GaussianProcesses;

/// <summary>
/// The posterior distribution of a Gaussian process, $p(f \mid X, y)$ for observations $y$ at the points $X$: it
/// predicts the curve, and how uncertain it is.
/// </summary>
public abstract class Posterior
{
    internal const string TooLittleNoise =
        "The noise variance is too small for these observations, as when two are very close together. Use a larger " +
        "one. If you wrote the kernel, check that it gives valid covariances";

    // on an even grid several observations are equally near, though rounding can make one of them seem nearer
    private const double EquallyNear = 1 + 1e-6;

    private readonly double[] _y;
    private readonly double[]? _standardErrors;

    private protected Posterior(
        GaussianProcess model, Matrix<double> x, ReadOnlySpan<double> y, double[]? standardErrors)
    {
        Model = model;
        X = x.Copy();
        _y = [.. y];
        _standardErrors = standardErrors;
        Noise = new ObservationNoise(Model, X, standardErrors);
    }

    private protected GaussianProcess Model { get; }
    private protected Matrix<double> X { get; }
    private protected ObservationNoise Noise { get; }

    /// <summary>Ky^-1 * (y - m(x)), where Ky is the covariance of the observations with their noise.</summary>
    internal abstract Vector<double> Alpha { get; }

    /// <summary>
    /// The log of the density that the prior, noise included, gives to these observations. Higher is better when
    /// comparing settings, or standard errors, for the same $x$ and $y$.
    /// </summary>
    public abstract double LogMarginalLikelihood { get; }

    /// <summary>
    /// The noise that Fit used for each observation, in the units of $y$ squared: NoiseVariance of the model plus the
    /// square of the standard error, or what rounding makes if that is more.
    /// </summary>
    public Vector<double> NoiseVariances => Vector<double>.Create(X.Rows, Noise.At);

    /// <summary>
    /// False if the curve misses a pattern in the observations, such as a wave, by more than its own band allows.
    /// </summary>
    /// <remarks>
    /// If it is false, the band is too narrow: use a shorter length scale, or start training from one. True does not
    /// prove that the curve is right. With fewer than about 10 observations it is nearly always true, and with fewer
    /// than about 50, or more than 4 inputs, it misses many bad curves. Even with many, it does not see a miss below a
    /// third of the noise. It is worked out each time, which can take longer than Fit.
    /// </remarks>
    public bool FollowsReadings
    {
        get
        {
            if (X.Rows == 1) return true; // there is no neighbour to compare with

            // Ky * alpha = y - m(x), and the curve is m(x) + K * alpha, so it leaves noise_i * alpha_i of y_i
            // r_i is that divided by the deviation of its noise
            var noise = NoiseVariances;
            var r = Vector<double>.Create(X.Rows, i => Alpha[i] * Math.Sqrt(noise[i]));

            // noise differs from one observation to the next, so neighbours only share what the curve missed. This is
            // about sum_i(miss_i^2 / noise_i). For r = 1, 1, -1, -1 in a row it is 1 + 0 + 0 + 1 = 2
            var shared = r.Dot(AtNearest(r));

            // shared / sum_i(r_i^2) is about Moran's I. Noise alone gives 0, give or take 1 / root(n), or 1.4 / root(n)
            // if the observations come in pairs. Allow 3 / root(n), and at least 0.1, a miss of a third of the noise
            var chance = Math.Max(0.1, 3 / Math.Sqrt(r.Length)) * r.SquaredNorm;

            // the band allows a miss_i^2 of about the variance of the curve, noise_i - noise_i^2 * (Ky^-1)_{i,i}
            // divided by noise_i, that adds up to the effective number of parameters: 3 * 1/2 for three observations
            // far apart, with as much noise as prior variance
            var inverse = InverseDiagonal();
            var effectiveParameters = Enumerable.Range(0, r.Length).Sum(i => 1 - noise[i] * inverse[i]);

            return shared <= Math.Max(chance, effectiveParameters);
        }
    }

    /// <summary>For each observation, the average value at the nearest other ones.</summary>
    private Vector<double> AtNearest(Vector<double> values)
    {
        if (X.Columns == 1) return AtNearestOnALine(values);

        // divide each input by its spread, so hours and metres can be compared
        var points = Matrix<double>.FromColumns(
        [
            .. Enumerable.Range(0, X.Columns)
                .Select(input => X.Column(input).ToArray())
                .Select(column => Scaling.Fit(column).Apply(column))
        ]);

        return Vector<double>.Create(values.Length, i =>
        {
            int[] others = [.. Enumerable.Range(0, values.Length).Where(j => j != i)];
            double[] distances = [.. others.Select(j => TensorPrimitives.Distance(points.Row(i), points.Row(j)))];

            var nearest = distances.Min() * EquallyNear;

            return others.Where((_, k) => distances[k] <= nearest).Average(j => values[j]);
        });
    }

    /// <summary>The same for one input. In the order of x, the nearest ones are just before and just after.</summary>
    private Vector<double> AtNearestOnALine(Vector<double> values)
    {
        double[] x = [.. X.Column(0)];
        int[] order = [.. Enumerable.Range(0, x.Length)];
        Array.Sort(x, order);

        var averages = new Vector<double>(x.Length);
        for (var i = 0; i < x.Length; i++)
        {
            var before = i > 0 ? x[i] - x[i - 1] : double.PositiveInfinity;
            var after = i < x.Length - 1 ? x[i + 1] - x[i] : double.PositiveInfinity;
            var nearest = Math.Min(before, after) * EquallyNear;

            // there can be several on each side, if they have the same x
            var (first, last) = (i, i);
            while (first > 0 && x[i] - x[first - 1] <= nearest) first--;
            while (last < x.Length - 1 && x[last + 1] - x[i] <= nearest) last++;

            averages[order[i]] = Enumerable.Range(first, last - first + 1)
                .Where(j => j != i)
                .Average(j => values[order[j]]);
        }

        return averages;
    }

    /// <summary>Predicts the function value at a point, not including observation noise.</summary>
    public Prediction Predict(double x) => Predict([x]);

    /// <summary>Predicts the function value at one point, which has a value for each input.</summary>
    /// <exception cref="CalculationException">
    /// The prediction is not finite. Or its variance is below 0 by over 0.1% of the prior variance, which happens if
    /// the kernel is not valid.
    /// </exception>
    public Prediction Predict(ReadOnlySpan<double> x)
    {
        CheckIsOnePoint(x);
        if (!TensorPrimitives.IsFiniteAll(x))
            throw new ArgumentException($"x is {GaussianProcess.Describe(x)}, but must be finite", nameof(x));

        var (shift, variance) = CurveAt(x);
        var mean = Model.Mean.At(x) + shift;
        CheckPredictionIsFinite(x, "mean", mean);
        CheckPredictionIsFinite(x, "variance", variance);

        // the true variance is never below 0, so a negative one is wrong by at least its own size
        // the noise in Fit keeps rounding far below 0.1% of the prior variance, so then the kernel is not valid
        if (variance < -1e-3 * Model.Kernel.Covariance(x, x))
            throw new CalculationException(TooLittleNoise);

        return new Prediction(mean, Math.Max(variance, 0));
    }

    /// <summary>Predicts a new observation at a point, so it includes observation noise.</summary>
    /// <inheritdoc cref="PredictObservation(ReadOnlySpan{double})" path="/exception" />
    public Prediction PredictObservation(double x) => PredictObservation([x]);

    /// <summary>Predicts a new observation at one point, which has a value for each input.</summary>
    /// <exception cref="CalculationException">
    /// The prediction is not finite. Or its variance is below 0 by over 0.1% of the prior variance, which happens if
    /// the kernel is not valid.
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// The observations have standard errors, so this one needs its own.
    /// </exception>
    public Prediction PredictObservation(ReadOnlySpan<double> x)
    {
        if (_standardErrors is not null)
            throw new InvalidOperationException(
                "The observations have standard errors of their own, so that of a new one is not known. Pass it, as " +
                "in PredictObservation(x, standardError: 0.1), or use Predict for the curve");

        return PredictWithNoise(x, Model.NoiseVariance);
    }

    /// <summary>
    /// Predicts a new observation at a point, with a standard error of its own. The noise variance of the model comes
    /// on top.
    /// </summary>
    /// <inheritdoc cref="PredictObservation(ReadOnlySpan{double}, double)" path="/param" />
    /// <inheritdoc cref="PredictObservation(ReadOnlySpan{double}, double)" path="/exception" />
    public Prediction PredictObservation(double x, double standardError) => PredictObservation([x], standardError);

    /// <summary>The same for a point with several inputs.</summary>
    /// <param name="x">The point, with a value for each input.</param>
    /// <param name="standardError">In the units of $y$ and above 0. It is not a probability, such as 0.95.</param>
    /// <exception cref="CalculationException">
    /// The prediction is not finite. Or its variance is below 0 by over 0.1% of the prior variance, which happens if
    /// the kernel is not valid.
    /// </exception>
    public Prediction PredictObservation(ReadOnlySpan<double> x, double standardError)
    {
        ObservationNoise.CheckStandardError(standardError, nameof(standardError));

        return PredictWithNoise(x, Model.NoiseVariance + standardError * standardError);
    }

    private Prediction PredictWithNoise(ReadOnlySpan<double> x, double noise)
    {
        // observation = function value + noise, where the noise has a mean of 0 and is independent of the function
        // so the mean stays the same, and the variances add
        var curve = Predict(x);
        var variance = curve.Variance + noise;
        CheckPredictionIsFinite(x, "variance", variance);

        return curve with { Variance = variance };
    }

    /// <summary>
    /// The distribution of the whole curve at many points, not including observation noise. Each sample is one curve
    /// that fits the observations, which must have one input.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The prediction is not finite. Or the curve would have a variance below 0 somewhere, by over $10^{-11}$ of the
    /// prior variance, which happens if the kernel is not valid.
    /// </exception>
    public MultivariateNormal PredictJoint(ReadOnlySpan<double> points) =>
        PredictJoint(Matrix<double>.FromColumns(points.ToArray()));

    /// <summary>
    /// The same for points with several inputs. Each row is one point, so a sample has a value for each row.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The prediction is not finite. Or the curve would have a variance below 0 somewhere, by over $10^{-11}$ of the
    /// prior variance, which happens if the kernel is not valid.
    /// </exception>
    public MultivariateNormal PredictJoint(Matrix<double> points)
    {
        if (points.Columns != X.Columns)
            throw new ArgumentException(
                $"The number of inputs is {X.Columns} in the observations, but {points.Columns} here", nameof(points));
        Model.CheckPoints(points, nameof(points));
        GaussianProcess.CheckRoomForPairs(points, nameof(points));

        var priorMean = Model.MeanAt(points);
        var (shift, covariance) = CurveAt(points);
        var mean = Vector<double>.Create(points.Rows, i => CheckPredictionIsFinite(priorMean[i] + shift[i], i));

        // with the Cholesky, the covariance came from a subtraction, so its rounding errors are about 1e-16 of the
        // prior variances. Near an observation the answer can be a million times smaller than those, and judging the
        // errors against that small answer would reject good models
        var priorVariances = Vector<double>.Create(
            points.Rows, i => Model.Kernel.Covariance(points.Row(i), points.Row(i)));

        // Predict can round one variance up to 0, but a curve needs the whole matrix to be a valid covariance
        try
        {
            return MultivariateNormal.FromSubtraction(mean, covariance, priorVariances);
        }
        catch (CalculationException exception)
        {
            throw new CalculationException(TooLittleNoise, exception);
        }
    }

    /// <summary>
    /// Predicts each observation from all the others, in their order and with the noise included. This is leave-one-out
    /// cross-validation: compare it with $y$ to see how good the model is at values it has not seen.
    /// </summary>
    /// <remarks>
    /// Training has used every observation, so a trained model looks better here than it is: with 15 observations, 96%
    /// of them were inside their 95% interval in a simulation, but only 88% of new ones.
    /// <para>
    /// It tests gaps between observations. To test a forecast, keep the last ones out of Fit and predict those.
    /// </para>
    /// </remarks>
    public Prediction[] PredictLeaveOneOut()
    {
        // the residuals r = y - m(x) have the density exp(-1/2 * r^T * Ky^-1 * r), times a constant
        // if only r_i can change, that is a normal density: the distribution of r_i given all the others
        //
        // the exponent of a normal is -1/2 * (r_i - mean)^2 / variance. Compare it with the one above:
        //   the terms in r_i^2:    1 / variance = (Ky^-1)_{i,i}
        //   the derivative in r_i: (r_i - mean) / variance = (Ky^-1 * r)_i = alpha_i
        // so observation i is alpha_i * variance above its prediction: m(x_i) is in both, and cancels
        // nothing has to be fitted again
        var inverse = InverseDiagonal();
        var predictions = new Prediction[_y.Length];
        for (var i = 0; i < predictions.Length; i++)
        {
            var variance = 1 / inverse[i];
            predictions[i] = new Prediction(_y[i] - Alpha[i] * variance, variance);
        }

        return predictions;
    }

    /// <summary>The derivative of the score for the log of each setting: the kernel's, then the noise.</summary>
    internal abstract Vector<double> ScoreGradient();

    /// <summary>The curve at a point: how far its mean is above the prior mean, and its variance.</summary>
    private protected abstract (double Shift, double Variance) CurveAt(ReadOnlySpan<double> x);

    /// <summary>The same at many points together.</summary>
    private protected abstract (Vector<double> Shift, Matrix<double> Covariance) CurveAt(Matrix<double> points);

    /// <summary>The diagonal of Ky^-1.</summary>
    private protected abstract Vector<double> InverseDiagonal();

    private void CheckIsOnePoint(ReadOnlySpan<double> x)
    {
        if (x.Length != X.Columns)
            throw new ArgumentException(
                $"This takes one point, and the number of inputs is {X.Columns}, but the length of x is {x.Length}. " +
                "Give a value for each input. For many points, use PredictJoint, or predict each of them", nameof(x));
    }

    private protected static void CheckPredictionIsFinite(ReadOnlySpan<double> x, string name, double value)
    {
        if (!double.IsFinite(value))
            throw new CalculationException(
                $"The {name} of the prediction at {GaussianProcess.Describe(x)} is {value}, but must be finite");
    }

    /// <summary>Returns the value, so an overflow is reported here and not taken for rounding later.</summary>
    private protected static double CheckPredictionIsFinite(double value, int i) => double.IsFinite(value)
        ? value
        : throw new CalculationException($"The prediction at points[{i}] is {value}, but must be finite");
}
