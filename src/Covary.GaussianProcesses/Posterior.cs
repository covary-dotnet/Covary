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
public sealed class Posterior
{
    internal const string TooLittleNoise =
        "The noise variance is too small for these observations, as when two are very close together. Use a larger " +
        "one. If you wrote the kernel, check that it gives valid covariances";

    private readonly GaussianProcess _model;
    private readonly Matrix<double> _x;
    private readonly double[] _y;
    private readonly double[]? _standardErrors;
    private readonly Cholesky<double> _cholesky;

    internal Posterior(
        GaussianProcess model,
        Matrix<double> x,
        ReadOnlySpan<double> y,
        double[]? standardErrors,
        Cholesky<double> cholesky,
        Vector<double> alpha,
        double logMarginalLikelihood)
    {
        _model = model;
        _x = x.Copy();
        _y = [.. y];
        _standardErrors = standardErrors;
        _cholesky = cholesky;
        Alpha = alpha;
        LogMarginalLikelihood = logMarginalLikelihood;
    }

    internal Vector<double> Alpha { get; }

    /// <summary>
    /// The log of the density that the prior, noise included, gives to these observations. Higher is better when
    /// comparing settings, or standard errors, for the same $x$ and $y$.
    /// </summary>
    public double LogMarginalLikelihood { get; }

    /// <summary>
    /// The noise that Fit used for each observation, in the units of $y$ squared: NoiseVariance of the model plus the
    /// square of the standard error, or what rounding makes if that is more.
    /// </summary>
    public Vector<double> NoiseVariances
    {
        get
        {
            var noise = new ObservationNoise(_model, _x, _standardErrors);

            return Vector<double>.Create(_x.Rows, noise.At);
        }
    }

    /// <summary>
    /// False if the curve misses a pattern in the observations, such as a wave, by more than its own band allows.
    /// </summary>
    /// <remarks>
    /// If it is false, the band is too narrow: use a shorter length scale, or start training from one. True does not
    /// prove that the curve is right. With fewer than about 10 observations it is nearly always true, and with fewer
    /// than about 50, or more than 4 inputs, it misses many bad curves. Even with many, it does not see a miss below a
    /// third of the noise. It is worked out each time, which takes longer than Fit.
    /// </remarks>
    public bool FollowsReadings
    {
        get
        {
            if (_x.Rows == 1) return true; // there is no neighbour to compare with

            // Ky * alpha = y - m(x), and the curve is m(x) + K * alpha, so it leaves noise_i * alpha_i of y_i
            // r_i is that divided by the deviation of its noise
            var noise = NoiseVariances;
            var r = Vector<double>.Create(_x.Rows, i => Alpha[i] * Math.Sqrt(noise[i]));

            // noise differs from one observation to the next, so neighbours only share what the curve missed. This is
            // about sum_i(miss_i^2 / noise_i). For r = 1, 1, -1, -1 in a row it is 1 + 0 + 0 + 1 = 2
            var shared = r.Dot(AtNearest(r));

            // shared / sum_i(r_i^2) is about Moran's I. Noise alone gives 0, give or take 1 / root(n), or 1.4 / root(n)
            // if the observations come in pairs. Allow 3 / root(n), and at least 0.1, a miss of a third of the noise
            var chance = Math.Max(0.1, 3 / Math.Sqrt(r.Length)) * r.SquaredNorm;

            // the band allows a miss_i^2 of about the variance of the curve, noise_i - noise_i^2 * (Ky^-1)_{i,i}
            // divided by noise_i, that adds up to the effective number of parameters: 3 * 1/2 for three observations
            // far apart, with as much noise as prior variance
            var inverse = _cholesky.Inverse();
            var effectiveParameters = Enumerable.Range(0, r.Length).Sum(i => 1 - noise[i] * inverse[i, i]);

            return shared <= Math.Max(chance, effectiveParameters);
        }
    }

    /// <summary>For each observation, the average value at the nearest other ones.</summary>
    private Vector<double> AtNearest(Vector<double> values)
    {
        // divide each input by its spread, so hours and metres can be compared
        var points = Matrix<double>.FromColumns(
        [
            .. Enumerable.Range(0, _x.Columns)
                .Select(input => _x.Column(input).ToArray())
                .Select(column => Scaling.Fit(column).Apply(column))
        ]);

        return Vector<double>.Create(values.Length, i =>
        {
            int[] others = [.. Enumerable.Range(0, values.Length).Where(j => j != i)];
            double[] distances = [.. others.Select(j => TensorPrimitives.Distance(points.Row(i), points.Row(j)))];

            // on an even grid several are equally near, though rounding can make one of them seem nearer
            var nearest = distances.Min() * (1 + 1e-6);

            return others.Where((_, k) => distances[k] <= nearest).Average(j => values[j]);
        });
    }

    /// <summary>Predicts the function value at a point, not including observation noise.</summary>
    public Prediction Predict(double x) => Predict([x]);

    /// <summary>Predicts the function value at one point, which has a value for each input.</summary>
    /// <exception cref="CalculationException">
    /// The prediction is not finite, or the noise variance is too small for the observations.
    /// </exception>
    public Prediction Predict(ReadOnlySpan<double> x)
    {
        CheckIsOnePoint(x);
        if (!TensorPrimitives.IsFiniteAll(x))
            throw new ArgumentException($"x is {GaussianProcess.Describe(x)}, but must be finite", nameof(x));

        // kStar_i = covariance between x and row i of _x, for each training point
        // mean = m(x) + sum_i(kStar_i * Alpha_i)
        // variance = covariance of x with itself - sum_i(v_i * v_i), where L * v = kStar

        var kStar = new Vector<double>(_x.Rows);
        for (var i = 0; i < kStar.Length; i++)
        {
            kStar[i] = _model.Kernel.Covariance(x, _x.Row(i));
        }

        var mean = _model.Mean.At(x) + kStar.Dot(Alpha);
        CheckPredictionIsFinite(x, "mean", mean);

        var v = _cholesky.SolveLower(kStar);
        var priorVariance = _model.Kernel.Covariance(x, x);
        var variance = priorVariance - v.SquaredNorm;
        CheckPredictionIsFinite(x, "variance", variance);

        // the true variance is never below 0, so a negative one is wrong by at least its own size
        // the noise in Fit keeps rounding far below 0.1% of the prior variance, so then the kernel is not valid
        if (variance < -1e-3 * priorVariance)
            throw new CalculationException(TooLittleNoise);

        return new Prediction(mean, Math.Max(variance, 0));
    }

    /// <summary>Predicts a new observation at a point, so it includes observation noise.</summary>
    /// <inheritdoc cref="PredictObservation(ReadOnlySpan{double})" path="/exception" />
    public Prediction PredictObservation(double x) => PredictObservation([x]);

    /// <summary>Predicts a new observation at one point, which has a value for each input.</summary>
    /// <exception cref="CalculationException">
    /// The prediction is not finite, or the noise variance is too small for the observations.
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

        return PredictWithNoise(x, _model.NoiseVariance);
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
    /// The prediction is not finite, or the noise variance is too small for the observations.
    /// </exception>
    public Prediction PredictObservation(ReadOnlySpan<double> x, double standardError)
    {
        ObservationNoise.CheckStandardError(standardError, nameof(standardError));

        return PredictWithNoise(x, _model.NoiseVariance + standardError * standardError);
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
    /// The prediction is not finite, or the noise variance is too small for the observations.
    /// </exception>
    public MultivariateNormal PredictJoint(ReadOnlySpan<double> points) =>
        PredictJoint(Matrix<double>.FromColumns(points.ToArray()));

    /// <summary>
    /// The same for points with several inputs. Each row is one point, so a sample has a value for each row.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The prediction is not finite, or the noise variance is too small for the observations.
    /// </exception>
    public MultivariateNormal PredictJoint(Matrix<double> points)
    {
        if (points.Columns != _x.Columns)
            throw new ArgumentException(
                $"The number of inputs is {_x.Columns} in the observations, but {points.Columns} here", nameof(points));
        _model.CheckPoints(points, nameof(points));

        // the same steps as Predict, with one column for each point:
        // B = K(x, points)
        // mean = m(points) + B^T * Alpha
        // solve L * V = B
        // covariance = K(points, points) - V^T * V
        var kernel = _model.Kernel;
        var b = Matrix<double>.Create(
            _x.Rows, points.Rows, (i, j) => kernel.Covariance(_x.Row(i), points.Row(j)));
        var shifted = _model.MeanAt(points) + b.Transpose() * Alpha;
        var mean = Vector<double>.Create(points.Rows, i => CheckPredictionIsFinite(shifted[i], i));
        var v = _cholesky.SolveLower(b);

        // Ky = L * L^T, so V^T * V = B^T * Ky^-1 * B
        // this is the part of the prior covariance that the observations explain
        var explained = v.Transpose() * v;
        var covariance = Matrix<double>.CreateSymmetric(
            points.Rows,
            (i, j) => CheckPredictionIsFinite(
                kernel.Covariance(points.Row(i), points.Row(j)) - explained[i, j], i));

        // the covariance came from a subtraction, so its rounding errors are about 1e-16 of the prior variances
        // near an observation the answer can be a million times smaller than those, and judging the errors against that
        // small answer would reject good models
        var priorVariances = Vector<double>.Create(
            points.Rows, i => kernel.Covariance(points.Row(i), points.Row(i)));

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
        var inverse = _cholesky.Inverse();
        var predictions = new Prediction[_y.Length];
        for (var i = 0; i < predictions.Length; i++)
        {
            var variance = 1 / inverse[i, i];
            predictions[i] = new Prediction(_y[i] - Alpha[i] * variance, variance);
        }

        return predictions;
    }

    /// <summary>The derivative of the score for the log of each setting: the kernel's, then the noise.</summary>
    internal Vector<double> ScoreGradient()
    {
        // d score / d theta = 1/2 * trace((alpha * alpha^T - Ky^-1) * dKy/dtheta), where theta is the log of a setting
        // for symmetric A and B, trace(A * B) = sum_{i,j}(A_{i,j} * B_{i,j}), so every pair of observations adds
        // its weight, 1/2 * (alpha_i * alpha_j - Ky^-1_{i,j}), times the derivative of its covariance
        var inverse = _cholesky.Inverse();
        var settingCount = _model.Kernel.SettingCount;
        var gradient = new Vector<double>(settingCount + 1); // +1 for noise
        var kernelGradient = new double[settingCount]; // reused for every pair
        var noise = new ObservationNoise(_model, _x, _standardErrors);

        for (var i = 0; i < _x.Rows; i++)
        {
            for (var j = 0; j <= i; j++)
            {
                var weight = 0.5 * (Alpha[i] * Alpha[j] - inverse[i, j]);

                // (i, j) and (j, i) give the same derivatives, so visit one and count it twice
                if (i != j) weight *= 2;

                if (i == j)
                {
                    // noise is only on the diagonal of Ky, and d noise / d log(noise) = noise, whatever the errors are
                    // that of rounding is a share of the covariance, so it adds to the derivatives of the kernel
                    if (noise.IsRounding(i))
                        weight *= 1 + noise.RoundingShare;
                    else
                        gradient[^1] += weight * _model.NoiseVariance;
                }

                _model.Kernel.WriteGradient(_x.Row(i), _x.Row(j), kernelGradient);

                for (var s = 0; s < kernelGradient.Length; s++)
                {
                    gradient[s] += weight * kernelGradient[s];
                }
            }
        }

        return gradient;
    }

    private void CheckIsOnePoint(ReadOnlySpan<double> x)
    {
        if (x.Length != _x.Columns)
            throw new ArgumentException(
                $"This takes one point, and the number of inputs is {_x.Columns}, but the length of x is {x.Length}. " +
                "Give a value for each input. For many points, use PredictJoint, or predict each of them", nameof(x));
    }

    private static void CheckPredictionIsFinite(ReadOnlySpan<double> x, string name, double value)
    {
        if (!double.IsFinite(value))
            throw new CalculationException(
                $"The {name} of the prediction at {GaussianProcess.Describe(x)} is {value}, but must be finite");
    }

    /// <summary>Returns the value, so an overflow is reported here and not taken for rounding later.</summary>
    private static double CheckPredictionIsFinite(double value, int i) => double.IsFinite(value)
        ? value
        : throw new CalculationException($"The prediction at points[{i}] is {value}, but must be finite");
}
