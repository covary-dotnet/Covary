using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.Regression.PointErrors;
using static Covary.Numerics.Regression.RegressionChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Regression;

/// <summary>
/// The straight line closest to some points by least squares, which makes the sum of the squared residuals as small as
/// possible. With several inputs it is $y = b_0 + b_1 x_1 + b_2 x_2 + \dots$, where $b_0$ is the intercept and the
/// others are the slopes: $b_1$ is <c>Slopes[0]</c>, because inputs are counted from 0.
/// </summary>
/// <remarks>
/// To fit a curve such as $a + bx + cx^2$, use $x$ and $x^2$ as two inputs. For one such as $a e^{-bx}$, use
/// <see cref="NonlinearRegression"/>. For a line through the origin, use that with <c>(x, p) => p[0] * x</c>.
/// <para>
/// The standard errors and intervals assume that $x$ is exact, and that each $y$ is a point on a true line plus
/// independent normal noise, with the same variance everywhere unless you pass the errors of $y$. If a plot of the
/// residuals curves or fans out, or <see cref="HypothesisTest.LjungBox"/> finds that neighbours in time are related,
/// they are wrong.
/// </para>
/// <para>
/// For several readings of each person or school, use <see cref="MixedEffectsRegression"/>. If each error keeps part of
/// the one before, add $y$ and the inputs of the point before as inputs, but not time or months, and leave out the
/// first point. The slopes of the other inputs keep their meaning, with right intervals. Then test the residuals again.
/// </para>
/// </remarks>
public sealed class LinearRegression
{
    // the line passes through the mean of the points, so everything is measured from there
    private readonly Vector<double> _meanX;
    private readonly double _meanY;
    private readonly Vector<double> _slopes;

    // the inputs, measured from their means. Each point is divided by its error, which is 1 unless one was given
    private readonly Matrix<double> _centeredX;
    private readonly Qr<double> _qr;
    private readonly Vector<double> _errors;
    private readonly double _sumOfWeights;

    private LinearRegression(
        Vector<double> meanX,
        double meanY,
        Matrix<double> centeredX,
        Qr<double> qr,
        Vector<double> slopes,
        Vector<double> scaledResiduals,
        Vector<double> errors,
        double rSquared)
    {
        _meanX = meanX;
        _meanY = meanY;
        _centeredX = centeredX;
        _qr = qr;
        _errors = errors;
        _sumOfWeights = errors.AsSpan().ToArray().Sum(error => 1 / (error * error));
        Slopes = slopes;
        Residuals = scaledResiduals.PointwiseMultiply(errors);
        RSquared = rSquared;

        // use these from now on, because the caller may change Slopes and Residuals
        _slopes = slopes[..];
        Intercept = meanY - slopes.Dot(meanX);

        // variance = sum_i((residual_i / error_i)^2) / degrees of freedom
        // the line was chosen to be close to these points, so dividing by n would give too little on average
        // SampleVariance divides by n - 1 for the same reason, where only the mean was chosen
        ResidualStandardDeviation = Math.Sqrt(scaledResiduals.SquaredNorm / DegreesOfFreedom);
    }

    /// <summary>The value of the line where every input is 0, which may be far from the points.</summary>
    public double Intercept { get; }

    /// <summary>How much $y$ changes when one input goes up by 1 and the others stay the same.</summary>
    public Vector<double> Slopes { get; }

    /// <summary>How far each $y$ is above the line, in the order they were given.</summary>
    /// <remarks>
    /// They add up to 0. If you passed standardErrors they need not, and to look for a pattern, divide each by its
    /// error.
    /// </remarks>
    public Vector<double> Residuals { get; }

    /// <summary>The number of points, less one for each slope and one for the intercept.</summary>
    public int DegreesOfFreedom => Residuals.Length - Slopes.Length - 1;

    /// <summary>An estimate of the standard deviation of the noise, in the units of $y$.</summary>
    /// <remarks>
    /// If you passed standardErrors, it says how many times larger the noise is than they are, so it is near 1 if they
    /// are right. Far above 1, they are too small, or the points are not on a line.
    /// </remarks>
    public double ResidualStandardDeviation { get; }

    /// <summary>
    /// The coefficient of determination: the share of the variance of $y$ that the line accounts for, from 0 to 1.
    /// </summary>
    /// <remarks>
    /// It never falls when an input is added, so it cannot say which inputs to use. It is NaN if $y$ does not vary. A
    /// point with a large error counts less, as it does in the fit.
    /// </remarks>
    public double RSquared { get; }

    /// <summary>Fits a line to the points $(x_i, y_i)$. It needs at least three, and $x$ has to vary.</summary>
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{double})" path="/exception" />
    public static LinearRegression Fit(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        CheckFinite(x, nameof(x));

        return Fit(Matrix<double>.FromColumns(x.ToArray()), y);
    }

    /// <summary>
    /// Fits a line to points that were not all measured equally well, such as readings with error bars. A point with
    /// twice the error counts a quarter as much.
    /// </summary>
    /// <param name="x">Where each point was measured.</param>
    /// <param name="y">What was measured there, in the same order as $x$.</param>
    /// <param name="standardErrors">
    /// The standard error of each $y$, in the units of $y$, and not its variance or its weight. Only their ratios
    /// count, so if you are sure of their size, see <see cref="StandardErrorOfSlope"/>.
    /// </param>
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{double})" path="/exception" />
    public static LinearRegression Fit(
        ReadOnlySpan<double> x, ReadOnlySpan<double> y, ReadOnlySpan<double> standardErrors)
    {
        CheckFinite(x, nameof(x));

        return Fit(Matrix<double>.FromColumns(x.ToArray()), y, standardErrors);
    }

    /// <summary>
    /// Fits several inputs at once, with one row in $x$ for each point and one column for each input. Do not add a
    /// column of ones, because the intercept is fitted for you. It needs at least two more points than inputs.
    /// </summary>
    /// <exception cref="CalculationException">
    /// An input does not vary, or is a linear combination of the others, to within about 1e-14 of its size, so many
    /// answers are equally close.
    /// </exception>
    public static LinearRegression Fit(Matrix<double> x, ReadOnlySpan<double> y) => Fit(x, y, AllOne(y.Length));

    /// <summary>
    /// Fits several inputs at once to points that were not all measured equally well, with one row in $x$ for each
    /// point and one column for each input.
    /// </summary>
    /// <inheritdoc cref="Fit(ReadOnlySpan{double}, ReadOnlySpan{double}, ReadOnlySpan{double})" path="/param" />
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{double})" path="/exception" />
    public static LinearRegression Fit(Matrix<double> x, ReadOnlySpan<double> y, ReadOnlySpan<double> standardErrors)
    {
        CheckSameCount(x, y);
        if (x.Rows < x.Columns + 2)
            throw new ArgumentException(
                $"At least {x.Columns + 2} points are required, but there are {x.Rows}. With fewer, the line passes " +
                "through all of them, and nothing is left to estimate the noise from", nameof(x));
        CheckFinite(x, nameof(x));
        CheckFinite(y, nameof(y));
        CheckStandardErrors(standardErrors, y);
        CheckIndependent(x);

        // with twice the error, a miss of 2 is no worse than a miss of 1. So make sum_i((miss_i / error_i)^2) as small
        // as possible: divide each point by its error, and it is plain least squares
        // a point then counts 1 / error^2 times. Without errors of their own, they are all 1 and change nothing
        var errors = Vector<double>.From(standardErrors);

        // the closest line passes through the mean of the points: if it did not, the residuals would have a mean other
        // than 0, and moving the line by that mean would bring it closer
        // so measure x and y from their means, which leaves only the slopes to find. It also keeps the digits of a
        // large x, such as a timestamp
        var meanX = Vector<double>.Create(x.Columns, j => WeightedMean(x.Column(j), errors));
        var values = Vector<double>.From(y);
        var meanY = WeightedMean(values, errors);
        var centeredX = Matrix<double>.Create(x.Rows, x.Columns, (i, j) => (x[i, j] - meanX[j]) / errors[i]);
        var centeredY = Vector<double>.Create(y.Length, i => (values[i] - meanY) / errors[i]);

        // for (0, 1), (1, 2), (2, 6) the means are 1 and 3, so x becomes -1, 0, 1 and y becomes -2, -1, 3
        // the slope is (2 + 0 + 3) / (1 + 0 + 1) = 2.5, and the residuals are 0.5, -1, 0.5
        var qr = Qr<double>.TryFactorize(centeredX, out var dependent) ?? throw NotIndependent(dependent);
        var slopes = qr.SolveClosest(centeredY);
        var scaledResiduals = centeredY - centeredX * slopes;

        // the mean of a timestamp is rounded, which moves the whole line a little. The residuals then have a mean that
        // is not 0, and it says how far to move the line back
        var shift = WeightedMean(scaledResiduals.PointwiseMultiply(errors), errors);
        meanY += shift;
        scaledResiduals = Vector<double>.Create(y.Length, i => scaledResiduals[i] - shift / errors[i]);

        // R^2 = 1 - sum(residual^2) / sum((y - mean)^2). Here it is 1 - 1.5 / 14 = 0.89
        // a flat line through the mean gives 0, and the closest line is never worse than that, except by rounding
        var rSquared = Rounding.IsOnlyRounding(y.SampleStandardDeviation(), meanY)
            ? double.NaN
            : Math.Max(1 - scaledResiduals.SquaredNorm / centeredY.SquaredNorm, 0);

        return new LinearRegression(meanX, meanY, centeredX, qr, slopes, scaledResiduals, errors, rSquared);
    }

    /// <summary>The value of the line at $x$.</summary>
    /// <remarks>Far from the points it is a guess, because nothing there shows that the line stays straight.</remarks>
    public double Predict(double x) => Predict([x]);

    /// <summary>The value of the line at one point, which has a value for each input.</summary>
    /// <inheritdoc cref="Predict(double)" path="/remarks" />
    public double Predict(ReadOnlySpan<double> x) => _meanY + _slopes.Dot(FromMean(x));

    // ----- how sure we are of the line ------

    /// <summary>
    /// How far the slope of an input is likely to be from the true one: the standard deviation it would have if we
    /// could draw the noise again many times. Inputs are counted from 0.
    /// </summary>
    /// <remarks>
    /// The size of the noise comes from the scatter around the line, also if you passed standardErrors. With few points
    /// that says little. If you are sure of the size of your errors, divide this by ResidualStandardDeviation, and go
    /// 1.96 of those each way for a 95% interval.
    /// </remarks>
    public double StandardErrorOfSlope(int input)
    {
        CheckInput(input, Slopes.Length);

        // each slope is a weighted sum of the y values, so their noise reaches it, and Leverage says how much
        // with one input this is s / root(sum((x - mean)^2)), so more points and a wider spread of x both help
        var onlyThisSlope = Vector<double>.Create(Slopes.Length, j => j == input ? 1 : 0);

        return ResidualStandardDeviation * Math.Sqrt(_qr.Leverage(onlyThisSlope));
    }

    /// <summary>A confidence interval for the true slope of an input. Inputs are counted from 0.</summary>
    /// <inheritdoc cref="TestSlopes" path="/exception" />
    public ConfidenceInterval ConfidenceIntervalForSlope(int input, double confidence)
    {
        CheckInsideZeroToOne(confidence, nameof(confidence));

        var standardError = StandardErrorOfSlope(input);
        CheckNoise();

        return ConfidenceInterval.Around(_slopes[input], standardError, DegreesOfFreedom, confidence);
    }

    /// <summary>
    /// Student's t-test of whether an input matters while the others stay in: the null hypothesis is that its slope is
    /// 0. Inputs are counted from 0. For an input with several columns, use <see cref="TestSlopes"/>.
    /// </summary>
    /// <inheritdoc cref="TestSlopes" path="/exception" />
    public HypothesisTestResult<StudentT> TestSlope(int input)
    {
        var standardError = StandardErrorOfSlope(input);
        CheckNoise();

        return HypothesisTest.TwoSidedT(_slopes[input] / standardError, DegreesOfFreedom);
    }

    /// <summary>
    /// The $F$ test of whether several inputs matter, while the others stay in: the null hypothesis is that all their
    /// slopes are 0. Inputs are counted from 0.
    /// </summary>
    /// <param name="inputs">
    /// Which inputs, without the end: <c>1..4</c> is inputs 1, 2 and 3. If $x$ came from <see cref="Inputs{T}"/>, pass
    /// its <c>ColumnsOf("month")</c>.
    /// </param>
    /// <returns>$F$, which is near 1 if the inputs do not matter, and its p-value.</returns>
    /// <remarks>
    /// Use it for a category, such as a month with 11 columns. The 11 p-values of <see cref="TestSlope"/> do not answer
    /// that: each compares one month with the month left out, and when no month matters, at least one of them is 0.05
    /// or less in 30% of samples. To ask whether a longer model is better, test the inputs that it adds.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The line passes through every point, to within $10^{-15}$ of the terms that it adds up, so there is no noise to
    /// compare with.
    /// </exception>
    public HypothesisTestResult<FisherF> TestSlopes(Range inputs)
    {
        var (first, count) = CheckInputs(inputs, Slopes.Length);
        CheckNoise();

        // part is what these inputs add to the line at each point. Fitted without them, the other inputs can copy some
        // of it, by least squares, and lost is what they cannot
        var part = _centeredX * Vector<double>.Create(
            Slopes.Length, j => j >= first && j < first + count ? _slopes[j] : 0);
        var others = WithoutInputs(_centeredX, first, count);
        var lost = part - others * Qr<double>.Factorize(others).SolveOnce(part);

        // the residuals are orthogonal to every input, and so to what is lost. By Pythagoras, a fit without these
        // inputs has a sum of squared residuals that is larger by the square of its length
        // if the true slopes are 0, that is noise in count directions, so its mean is count * variance of the noise
        var f = (lost / ResidualStandardDeviation).SquaredNorm / count;

        return HypothesisTest.AboveF(f, new FisherF(count, DegreesOfFreedom));
    }

    /// <summary>
    /// The covariance matrix of the coefficients, for a question about more than one of them. Row and column 0 are the
    /// intercept, and $i + 1$ is the slope of input $i$.
    /// </summary>
    /// <remarks>
    /// For entries $c_{ij}$, the variance of <c>Slopes[0] + Slopes[1]</c> is $c_{11} + c_{22} + 2c_{12}$, and for their
    /// difference the last sign is a minus. Its root is the standard error, and a 95% interval goes $t$ of those each
    /// way, where $t$ is <c>new StudentT(DegreesOfFreedom).Quantile(0.975)</c>.
    /// </remarks>
    public Matrix<double> CoefficientCovariance()
    {
        // intercept = mean_y - slopes * mean_x, and the errors of mean_y and the slopes are independent
        var noise = Enumerable.Range(0, Slopes.Length + 1)
            .Select(i => i == 0 ? -_meanX : Vector<double>.Create(Slopes.Length, j => j == i - 1 ? 1 : 0))
            .Select(_qr.NoiseInAnswer)
            .ToArray();
        var variance = ResidualStandardDeviation * ResidualStandardDeviation;

        return Matrix<double>.CreateSymmetric(noise.Length, (i, j) =>
            variance * (noise[i].Dot(noise[j]) + (i == 0 && j == 0 ? 1 / _sumOfWeights : 0)));
    }

    /// <summary>
    /// How far the line at $x$ is likely to be from the true line there. At 0 this is the standard error of the
    /// intercept.
    /// </summary>
    public double StandardErrorAt(double x) => StandardErrorAt([x]);

    /// <inheritdoc cref="StandardErrorAt(double)" />
    public double StandardErrorAt(ReadOnlySpan<double> x) => ResidualStandardDeviation * Math.Sqrt(LeverageAt(x));

    /// <summary>
    /// A confidence interval for the true line at this $x$ alone. New points often fall outside it: for those, use
    /// <see cref="PredictionIntervalAt(double, double)"/>. At 0 this is an interval for the intercept.
    /// </summary>
    /// <inheritdoc cref="TestSlopes" path="/exception" />
    public ConfidenceInterval ConfidenceIntervalAt(double x, double confidence) =>
        ConfidenceIntervalAt([x], confidence);

    /// <inheritdoc cref="ConfidenceIntervalAt(double, double)" />
    public ConfidenceInterval ConfidenceIntervalAt(ReadOnlySpan<double> x, double confidence)
    {
        CheckInsideZeroToOne(confidence, nameof(confidence));

        var standardError = StandardErrorAt(x);
        CheckNoise();

        return ConfidenceInterval.Around(Predict(x), standardError, DegreesOfFreedom, confidence);
    }

    /// <summary>
    /// The range where one new $y$ at $x$ falls with this probability, such as 0.95. It stays wide however many points
    /// there are, because the new $y$ has noise of its own.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// The points have different errors, so that of the new one is not known.
    /// </exception>
    /// <inheritdoc cref="TestSlopes" path="/exception" />
    public PredictionInterval PredictionIntervalAt(double x, double probability) =>
        PredictionIntervalAt([x], probability);

    /// <inheritdoc cref="PredictionIntervalAt(double, double)" />
    public PredictionInterval PredictionIntervalAt(ReadOnlySpan<double> x, double probability)
    {
        CheckInsideZeroToOne(probability, nameof(probability));

        // the new y misses for two reasons that are independent, so their variances add:
        // its own noise, s^2 * error^2, and the error of the line, s^2 * leverage
        var error = OfNewPoint(_errors);
        var deviation = ResidualStandardDeviation * Math.Sqrt(error * error + LeverageAt(x));
        CheckNoise();

        var interval = ConfidenceInterval.Around(Predict(x), deviation, DegreesOfFreedom, probability);

        return new PredictionInterval(interval.Lower, interval.Upper, probability);
    }

    /// <summary>The variance of the line at x, where the variance of the noise is 1.</summary>
    private double LeverageAt(ReadOnlySpan<double> x)
    {
        // line at x = mean_y + slopes * (x - mean_x), and the errors of the two parts are independent
        // the mean of n values has 1 / n of their variance. An error in a slope grows with the distance from mean_x,
        // so the line is surest in the middle of the points, and the band around it widens to both sides
        // with errors, each point counts 1 / error^2 times, so n becomes the sum of those
        return 1 / _sumOfWeights + _qr.Leverage(FromMean(x));
    }

    /// <summary>Checks that the residuals are more than the rounding of y.</summary>
    private void CheckNoise()
    {
        // compare each point with its own noise: a line held at (0, 0) by a tiny error still misses the others
        // the line at a point adds up mean_y and a term for each input. Each brings the rounding of its own size, also
        // where they cancel: 1000.1 - 1000.1 is 0, but not without error
        var isExact = Enumerable.Range(0, _errors.Length).Any(i =>
        {
            var terms = Enumerable.Range(0, _slopes.Length).Sum(j => Math.Abs(_slopes[j] * _centeredX[i, j]));

            return Rounding.IsOnlyRounding(ResidualStandardDeviation, Math.Abs(_meanY) / _errors[i] + terms);
        });

        if (isExact)
            throw new CalculationException(
                "The line passes through every point, to within rounding, so there is no noise to compare with");
    }

    private Vector<double> FromMean(ReadOnlySpan<double> x)
    {
        CheckInputCount(x, _meanX.Length);
        CheckFinite(x, nameof(x));

        return Vector<double>.From(x) - _meanX;
    }
}
