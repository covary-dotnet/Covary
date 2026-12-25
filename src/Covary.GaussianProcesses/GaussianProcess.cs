using System.Diagnostics.CodeAnalysis;
using System.Numerics.Tensors;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses;

/// <summary>
/// A Gaussian process $f \sim \mathcal{GP}(m, k)$, with a mean function $m$ and a covariance kernel $k$. The
/// observations are $y = f(x) + \varepsilon$, with normal noise $\varepsilon \sim N(0, \sigma^2)$. The mean is 0 if
/// none is given. Fit conditions the process on observations, which gives the Posterior.
/// </summary>
/// <param name="kernel">The covariance kernel $k$.</param>
/// <param name="noiseVariance">
/// The variance $\sigma^2$ of the noise in each observation, in the units of $y$ squared.
/// </param>
/// <param name="mean">
/// The prior mean $m$, or null for 0 everywhere. If the average of $y$ is more than about 5 standard deviations of $y$
/// away from 0, pass <c>new ConstantMean(y.Mean())</c>, or training can give a useless curve.
/// </param>
public sealed class GaussianProcess(
    Kernel kernel,
    double noiseVariance,
    IMeanFunction? mean = null)
{
    // the most rows of a square matrix, as an array can have 2^31 entries: 46,341^2 is just above that
    private const int MostRows = 46_340;

    /// <summary>The covariance kernel $k$.</summary>
    public Kernel Kernel { get; } = kernel ?? throw new ArgumentNullException(nameof(kernel));

    /// <summary>
    /// In the units of $y$ squared. Every observation has this much noise, independent of the others, or what rounding
    /// makes if that is more. 0 means that the observations are exact, or that their standard errors are all the noise.
    /// </summary>
    /// <remarks>
    /// This is what others call a white noise kernel. For scatter that observations at the same $x$ share, as when each
    /// $x$ is a batch measured several times, add an Rbf with a length scale far below the gaps between the $x$. It is
    /// added once for each $y$, so for averages it is scatter that averaging does not remove.
    /// <para>
    /// For 100 observations, rounding makes noise of $2 \times 10^{-12}$ of the prior variance. So the deviation at an
    /// exact observation is tiny, but not 0. NoiseVariances of the Posterior has the noise that Fit used.
    /// </para>
    /// </remarks>
    public double NoiseVariance { get; } = double.IsFinite(noiseVariance) && noiseVariance >= 0
        ? noiseVariance
        : throw new ArgumentOutOfRangeException(
            nameof(noiseVariance), noiseVariance, "noiseVariance must be finite and at least 0");

    /// <summary>
    /// True after training with standard errors. NoiseVariance is then only what comes on top of them, so Fit and Train
    /// throw if the observations have none.
    /// </summary>
    public bool RequiresStandardErrors { get; private init; }

    /// <summary>The prior mean stays fixed while training the kernel and noise variance.</summary>
    public IMeanFunction Mean { get; } = mean ?? new ZeroMean();

    /// <summary>
    /// The distribution of the curve before any observations, at points with one input. Each sample is one curve.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The mean or a covariance is not finite, or the kernel gives covariances that no function can have. Up to
    /// $10^{-11}$ of a variance counts as rounding.
    /// </exception>
    public MultivariateNormal Prior(ReadOnlySpan<double> points) =>
        Prior(Matrix<double>.FromColumns(points.ToArray()));

    /// <summary>
    /// The same for points with several inputs. Each row is one point, so a sample has a value for each row.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The mean or a covariance is not finite, or the kernel gives covariances that no function can have. Up to
    /// $10^{-11}$ of a variance counts as rounding.
    /// </exception>
    public MultivariateNormal Prior(Matrix<double> points)
    {
        CheckPoints(points, nameof(points));
        CheckRoomForPairs(points, nameof(points));

        // K_{i,j} is the covariance of the function values at points i and j
        // it is large for close points, so a sample gives them similar values. Drawn one at a time, from their
        // variances alone, neighbouring points could land anywhere and would look like noise
        var mean = MeanAt(points);
        var k = Matrix<double>.CreateSymmetric(
            points.Rows, (i, j) => Kernel.Covariance(points.Row(i), points.Row(j)));
        CheckCovariance(k.Rows, (i, j) => k[i, j], nameof(points));

        try
        {
            return new MultivariateNormal(mean, k);
        }
        catch (CalculationException exception)
        {
            throw new CalculationException(
                "The kernel gives covariances that no function can have at these points. Check its Covariance method",
                exception);
        }
    }

    /// <summary>Conditions the model on observations. A GaussianProcessTrainer chooses the settings too.</summary>
    /// <remarks>
    /// Two different observations at the same $x$ need a noise variance above 0. So do observations that the kernel
    /// cannot follow, such as a step with a very smooth kernel, where a shorter length scale can help too.
    /// <para>
    /// The time grows with the cube of the number of observations, and more than 46,340 are an error. A Matern12,
    /// Matern32 or Matern52 of one input, not combined with another kernel, is worked out another way, by a Kalman
    /// filter: the answer is the same, but the time grows only with the number, and no matrix is needed.
    /// </para>
    /// <para>
    /// If some observations are surer than others, pass the standard error of each as a third argument.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The mean or a covariance is not finite. The kernel is not symmetric, by more than $1.5 \cdot 10^{-8}$ of its
    /// variance. Rounding makes noise over a tenth of the size of $y$, counted from the prior mean, as it can be far
    /// from the center of a Linear kernel. Or the noise variance is too small for the observations: rounding moves the
    /// curve away from one by over 5 deviations of its noise, or from all $n$ by a root mean square of over
    /// $\sqrt{2 + 25 / n}$.
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// The model was trained with standard errors, and these observations have none.
    /// </exception>
    public Posterior Fit(ReadOnlySpan<double> x, ReadOnlySpan<double> y) =>
        Fit(Matrix<double>.FromColumns(x.ToArray()), y);

    /// <summary>
    /// Conditions the model on observations with several inputs. Each row of $x$ is one observation, and each column an
    /// input, such as an hour. The kernel needs a length scale for each, as in <c>new Rbf([6, 1000], 50)</c>, or On.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The mean or a covariance is not finite. The kernel is not symmetric, by more than $1.5 \cdot 10^{-8}$ of its
    /// variance. Rounding makes noise over a tenth of the size of $y$, counted from the prior mean, as it can be far
    /// from the center of a Linear kernel. Or the noise variance is too small for the observations: rounding moves the
    /// curve away from one by over 5 deviations of its noise, or from all $n$ by a root mean square of over
    /// $\sqrt{2 + 25 / n}$.
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// The model was trained with standard errors, and these observations have none.
    /// </exception>
    public Posterior Fit(Matrix<double> x, ReadOnlySpan<double> y) => Condition(x, y, standardErrors: null);

    /// <summary>
    /// Conditions the model on observations that are not equally sure, such as readings of two instruments.
    /// </summary>
    /// <param name="x">Where each observation was made.</param>
    /// <param name="y">What was measured there, in the same order as $x$.</param>
    /// <param name="standardErrors">
    /// The standard error of each $y$, in the units of $y$, and not its variance. NoiseVariance comes on top. Their
    /// size counts, and not only their ratios as in LinearRegression. For an exact $y$, use an error far below the
    /// others.
    /// </param>
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{double})" path="/exception" />
    public Posterior Fit(ReadOnlySpan<double> x, ReadOnlySpan<double> y, ReadOnlySpan<double> standardErrors) =>
        Fit(Matrix<double>.FromColumns(x.ToArray()), y, standardErrors);

    /// <summary>The same for several inputs. Each row of $x$ is one observation, and each column an input.</summary>
    /// <inheritdoc cref="Fit(ReadOnlySpan{double}, ReadOnlySpan{double}, ReadOnlySpan{double})" path="/param" />
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{double})" path="/exception" />
    public Posterior Fit(Matrix<double> x, ReadOnlySpan<double> y, ReadOnlySpan<double> standardErrors)
    {
        ObservationNoise.CheckStandardErrors(standardErrors, y);

        return Condition(x, y, standardErrors.ToArray());
    }

    /// <summary>Fits the model. The standard errors are null if the observations have none.</summary>
    internal Posterior Condition(Matrix<double> x, ReadOnlySpan<double> y, double[]? standardErrors)
    {
        CheckObservations(x, y, standardErrors);
        var residuals = Residuals(x, y);
        CheckKernelIsSymmetric(x);
        if (TryFit(x, y, residuals, standardErrors, out var posterior))
        {
            var refusal = posterior.Noise.WhyRefused(residuals, y, posterior.Alpha);
            return refusal is null ? posterior : throw new CalculationException(refusal);
        }

        // a covariance that is not finite fails too, so look for one before blaming the noise
        CheckCovariance(x.Rows, CovarianceOf(x, standardErrors), nameof(x));
        throw new CalculationException(Posterior.TooLittleNoise);
    }

    /// <summary>
    /// Fits the model, or returns false if a covariance is not finite or the noise is too small for the observations.
    /// </summary>
    internal bool TryFit(
        Matrix<double> x, ReadOnlySpan<double> y, Vector<double> residuals, double[]? standardErrors,
        [NotNullWhen(true)] out Posterior? posterior)
    {
        if (Kernel.StateSpace() is { } curve)
        {
            // a Matern curve of one input can be followed from left to right, with no covariance for every pair
            posterior = new StateSpacePosterior(this, curve, x, y, standardErrors, residuals);

            // a standard error of 1e200 is finite, but its square is not. Noise of 1e-310 is above 0, but 1 / noise is
            // infinite
            return double.IsFinite(posterior.LogMarginalLikelihood);
        }

        posterior = null;

        // Ky = K(x, x) + D, where D has the noise of each observation on its diagonal
        // the covariance of i with j is the covariance of j with i, so K is symmetric
        var ky = Matrix<double>.CreateSymmetric(x.Rows, CovarianceOf(x, standardErrors));
        if (!Cholesky<double>.TryFactorize(ky, out var cholesky)) return false;

        // Ky alpha = y - m(x)
        var alpha = cholesky.Solve(residuals);
        var score = Score(residuals, alpha, cholesky);

        posterior = new CholeskyPosterior(this, x, y, standardErrors, cholesky, alpha, score);
        return true;
    }

    /// <summary>The log settings of the kernel, then the log of the noise variance, which must be above 0.</summary>
    public Vector<double> LogSettings
    {
        get
        {
            if (NoiseVariance == 0)
                throw new InvalidOperationException("The noise variance is 0, which has no log. Training needs noise");

            return [.. Kernel.LogSettings, Math.Log(NoiseVariance)];
        }
    }

    /// <summary>Makes the same model with different settings, in the order of LogSettings.</summary>
    public GaussianProcess WithLogSettings(ReadOnlySpan<double> logSettings) =>
        WithLogSettings(logSettings, RequiresStandardErrors);

    /// <summary>The same, for a model that was trained with standard errors or without.</summary>
    internal GaussianProcess WithLogSettings(ReadOnlySpan<double> logSettings, bool requiresStandardErrors)
    {
        if (logSettings.Length != Kernel.SettingCount + 1)
            throw new ArgumentException(
                $"Expected {Kernel.SettingCount + 1} values, one for each kernel setting and one for the noise, but " +
                $"got {logSettings.Length}",
                nameof(logSettings));

        var kernelSettings = logSettings[..Kernel.SettingCount];
        var noise = Math.Exp(logSettings[^1]);
        if (!double.IsFinite(noise) || noise == 0)
            throw new ArgumentOutOfRangeException(
                nameof(logSettings), $"The noise variance is {noise}, but must be finite and above 0");

        return new GaussianProcess(Kernel.WithLogSettings(kernelSettings), noise, Mean)
        {
            RequiresStandardErrors = requiresStandardErrors
        };
    }

    /// <summary>Checks the observations first, as one NaN in y makes every predicted mean NaN.</summary>
    internal void CheckObservations(Matrix<double> x, ReadOnlySpan<double> y, double[]? standardErrors)
    {
        if (RequiresStandardErrors && standardErrors is null)
            throw new InvalidOperationException(
                "This model was trained with standard errors. Pass those of these observations too, as in " +
                "Fit(x, y, standardErrors), or make a new GaussianProcess with the noise variance that you expect");
        if (x.Rows != y.Length)
            throw new ArgumentException($"x has {x.Rows} observations, but y has {y.Length}", nameof(y));
        CheckPoints(x, nameof(x));
        if (x.Rows > MostRows && Kernel.StateSpace() is null)
            throw new ArgumentException(
                $"{x.Rows} observations need a covariance for every pair, and a matrix has room for {MostRows} " +
                "observations at most. With one input, use a Matern kernel alone, which needs no matrix. Otherwise " +
                "use fewer observations", nameof(x));

        for (var i = 0; i < y.Length; i++)
        {
            if (!double.IsFinite(y[i])) throw new ArgumentException($"y[{i}] is {y[i]}, but must be finite", nameof(y));
        }
    }

    /// <summary>y - m(x), what the prior mean leaves of y. Throws if one is not finite.</summary>
    internal Vector<double> Residuals(Matrix<double> x, ReadOnlySpan<double> y)
    {
        var residuals = Vector<double>.From(y);
        for (var i = 0; i < residuals.Length; i++)
        {
            residuals[i] -= Mean.At(x.Row(i));
            if (!double.IsFinite(residuals[i]))
                throw new CalculationException(
                    $"y[{i}] minus the mean at x[{i}] is {residuals[i]}, but must be finite");
        }

        return residuals;
    }

    /// <summary>Asks a kernel of the caller's own for each covariance both ways round.</summary>
    internal void CheckKernelIsSymmetric(Matrix<double> x)
    {
        if (Kernel.IsKnownSymmetric) return;

        for (var i = 0; i < x.Rows; i++)
        {
            for (var j = 0; j < i; j++)
            {
                var covariance = Kernel.Covariance(x.Row(i), x.Row(j));
                var swapped = Kernel.Covariance(x.Row(j), x.Row(i));
                if (swapped.Equals(covariance)) continue;

                // rounding can depend on the order, and large terms that cancel leave more of it. A mistake, such as a
                // forgotten Math.Abs, shows in the first digits, so ask for half of them: root(2.2e-16) = 1.5e-8
                // a covariance is at most root(variance_i * variance_j), which gives the scale
                var largest = Math.Sqrt(Kernel.Covariance(x.Row(i), x.Row(i))) *
                              Math.Sqrt(Kernel.Covariance(x.Row(j), x.Row(j)));
                if (Math.Abs(swapped - covariance) <= 1.5e-8 * largest) continue;

                throw new CalculationException(
                    $"The covariance of x[{i}] and x[{j}] is {covariance}, but the other way round it is " +
                    $"{swapped}. A kernel must give the same for both, so check its Covariance method");
            }
        }
    }

    /// <summary>Checks that the points are finite, and that the kernel and the mean read all of their inputs.</summary>
    internal void CheckPoints(Matrix<double> points, string name)
    {
        if (points.Rows == 0) throw new ArgumentException("At least one point is required", name);
        if (points.Columns == 0) throw new ArgumentException("At least one input is required", name);

        Kernel.CheckInputCount(points.Columns);
        if (Mean.InputCount is { } count && count != points.Columns)
            throw new ArgumentException(
                $"The number of inputs for {Mean.GetType().Name} is {count}, but the points have {points.Columns}. A " +
                "mean of your own that reads more says so in InputCount");

        for (var i = 0; i < points.Rows; i++)
        {
            if (!TensorPrimitives.IsFiniteAll(points.Row(i)))
                throw new ArgumentException($"{name}[{i}] is {Describe(points.Row(i))}, but must be finite", name);
        }
    }

    /// <summary>Checks that a matrix can hold the covariance of every pair of points.</summary>
    internal static void CheckRoomForPairs(Matrix<double> points, string name)
    {
        if (points.Rows > MostRows)
            throw new ArgumentException(
                $"{points.Rows} points need a covariance for every pair, and a matrix has room for {MostRows} points " +
                "at most. Use fewer points", name);
    }

    /// <summary>The prior mean at each point.</summary>
    internal Vector<double> MeanAt(Matrix<double> points) => Vector<double>.Create(points.Rows, i =>
    {
        var mean = Mean.At(points.Row(i));

        return double.IsFinite(mean)
            ? mean
            : throw new CalculationException($"The mean at points[{i}] is {mean}, but must be finite");
    });

    /// <summary>Writes a point for an error message, as 0.5 or as 51.5, -0.1.</summary>
    internal static string Describe(ReadOnlySpan<double> point) => string.Join(", ", point.ToArray());

    /// <summary>Checks that every covariance is finite. The name is that of the points.</summary>
    private static void CheckCovariance(int count, Func<int, int, double> covariance, string name)
    {
        for (var i = 0; i < count; i++)
        {
            for (var j = 0; j <= i; j++)
            {
                var value = covariance(i, j);
                if (!double.IsFinite(value))
                    throw new CalculationException(
                        $"The covariance of {name}[{i}] and {name}[{j}] is {value}, but must be finite");
            }
        }
    }

    /// <summary>The covariance of observations i and j, which is entry (i, j) of Ky.</summary>
    private Func<int, int, double> CovarianceOf(Matrix<double> x, double[]? standardErrors)
    {
        // the noise of one observation says nothing about another, so D is diagonal
        var noise = new ObservationNoise(this, x, standardErrors);

        return (i, j) => Kernel.Covariance(x.Row(i), x.Row(j)) + (i == j ? noise.At(i) : 0);
    }

    private static double Score(Vector<double> residuals, Vector<double> alpha, Cholesky<double> cholesky)
    {
        // log p(y) = -1/2 * (r^T * Ky^-1 * r + log(det(Ky)) + n * log(2 * pi))
        // where r = residuals and Ky^-1 * r = alpha

        // lowers the score of settings that make these observations surprising
        var fit = residuals.Dot(alpha);

        // lowers the score of settings that allow almost any observations, so being flexible is not enough to win
        var logDeterminant = cholesky.LogDeterminant;

        // the same for every setting. With the determinant, it makes the density of y integrate to 1
        var normalization = residuals.Length * Math.Log(2 * Math.PI);

        return -0.5 * (fit + logDeterminant + normalization);
    }
}
