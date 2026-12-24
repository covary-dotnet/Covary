using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.Regression.PointErrors;
using static Covary.Numerics.Regression.RegressionChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Regression;

/// <summary>
/// The mean count $\mu$ at each $x$, such as the accidents in a month. It is $\mu = e^z$ for a line
/// $z = b_0 + b_1 x_1 + b_2 x_2 + \dots$, fitted by maximum likelihood as if each count were a <see cref="Poisson"/>.
/// This is a generalised linear model with a log link: the line is the log of the mean, $z = \log \mu$.
/// </summary>
/// <remarks>
/// When an input goes up by 1, the mean is multiplied by $e^b$, where $b$ is its slope. The points must be independent.
/// If the counts come from different times, distances or numbers of people, pass those as exposures, and the curve is a
/// rate.
/// <para>
/// Most real counts vary more than a Poisson, and <see cref="Dispersion"/> says how much more. The standard errors
/// already allow for it, if the variance grows in proportion to the mean. They are as those of quasipoisson in R, but
/// never smaller than those of a Poisson.
/// </para>
/// </remarks>
public sealed class PoissonRegression
{
    private readonly MaximumLikelihoodLine _line;
    private readonly Matrix<double> _x;
    private readonly (int Count, double Exposure)[] _y;
    private readonly int _degreesOfFreedom;

    private PoissonRegression(
        MaximumLikelihoodLine line,
        Matrix<double> x,
        (int Count, double Exposure)[] y,
        double dispersion,
        int degreesOfFreedom)
    {
        _line = line;
        _x = x.Copy();
        _y = y;
        _degreesOfFreedom = degreesOfFreedom;
        Slopes = line.Slopes[..]; // a copy, because the caller may change it
        Dispersion = dispersion;
    }

    /// <summary>The log of the mean where every input is 0, which may be far from the points.</summary>
    public double Intercept => _line.Intercept;

    /// <summary>How much the log of the mean changes when one input goes up by 1 and the others stay.</summary>
    public Vector<double> Slopes { get; }

    /// <summary>
    /// The variance of the counts around the curve, divided by their mean. It is about 1 for a Poisson, and 4 for
    /// counts that vary four times as much.
    /// </summary>
    /// <remarks>
    /// Below 1 is mostly chance, so the standard errors take it as 1.
    /// </remarks>
    public double Dispersion { get; }

    /// <summary>Fits the curve to one input. It needs at least three points, and $x$ has to vary.</summary>
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{int})" path="/exception" />
    public static PoissonRegression Fit(ReadOnlySpan<double> x, ReadOnlySpan<int> y)
    {
        CheckFinite(x, nameof(x));

        return Fit(Matrix<double>.FromColumns(x.ToArray()), y);
    }

    /// <summary>
    /// Fits the curve to counts that come from different times, distances or numbers of people, such as the accidents
    /// of drivers who drove 500 and 4,000 km. The mean count is then the exposure times the curve.
    /// </summary>
    /// <param name="x">Where each count was made.</param>
    /// <param name="y">The counts themselves, and not rates, in the same order as $x$.</param>
    /// <param name="exposures">
    /// The time, the distance or the number of people behind each count, above 0. The curve is the mean for an exposure
    /// of 1, so with 0.5 and 4 for 500 and 4,000 km, it is the accidents in 1,000 km.
    /// </param>
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{int})" path="/exception" />
    public static PoissonRegression Fit(
        ReadOnlySpan<double> x, ReadOnlySpan<int> y, ReadOnlySpan<double> exposures)
    {
        CheckFinite(x, nameof(x));

        return Fit(Matrix<double>.FromColumns(x.ToArray()), y, exposures);
    }

    /// <summary>
    /// Fits several inputs at once, with one row in $x$ for each point and one column for each input. Do not add a
    /// column of ones, because the intercept is fitted for you. It needs at least two more points than inputs.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The inputs separate some counts of 0 from the rest, such as a group where nothing happened. A mean closer to 0
    /// is always more likely there, so no curve is the most likely. Or an input does not vary, or is a linear
    /// combination of the others.
    /// </exception>
    public static PoissonRegression Fit(Matrix<double> x, ReadOnlySpan<int> y) => Fit(x, y, AllOne(y.Length));

    /// <summary>
    /// Fits several inputs at once to counts that come from different times, distances or numbers of people, with one
    /// row in $x$ for each point and one column for each input.
    /// </summary>
    /// <inheritdoc cref="Fit(ReadOnlySpan{double}, ReadOnlySpan{int}, ReadOnlySpan{double})" path="/param" />
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{int})" path="/exception" />
    public static PoissonRegression Fit(Matrix<double> x, ReadOnlySpan<int> y, ReadOnlySpan<double> exposures)
    {
        CheckSameCount(x, y);
        if (x.Rows < x.Columns + 2)
            throw new ArgumentException(
                $"At least {x.Columns + 2} points are required, but there are {x.Rows}. With fewer, the curve passes " +
                "through all of them, and nothing is left to estimate the noise from", nameof(x));
        CheckFinite(x, nameof(x));
        CheckNotNegative(y, nameof(y));
        if (exposures.Length != y.Length)
            throw new ArgumentException(
                $"y has {y.Length} counts, but exposures has {exposures.Length}. Give one for each count",
                nameof(exposures));
        CheckFinite(exposures, nameof(exposures));
        CheckPositive(exposures, nameof(exposures));
        if (!y.ContainsAnyExcept(0))
            throw new ArgumentException("y is 0 at every point, but needs at least one count above 0", nameof(y));
        CheckIndependent(x);

        // start with the same rate at every point: all the counts over all the exposure
        var start = Math.Log(y.Mean() / exposures.Mean());
        (int Count, double Exposure)[] values = [.. y.ToArray().Zip(exposures.ToArray())];
        var line = MaximumLikelihoodLine.TryFit(x, values, start, LogLikelihood, Derivatives, out var separating)
            ?? throw new CalculationException(
                $"Input {separating} separates some zeros from the rest, alone or with others, so no slope is the " +
                "most likely. Leave it out, or merge a category of zeros, which may have no column");

        // a Poisson has a variance equal to its mean, so dispersion = sum_i((y_i - mean_i)^2 / mean_i) / degrees of
        // freedom. The floor avoids 0 / 0, where a count of 0 has a mean that rounds to 0
        var degreesOfFreedom = x.Rows - x.Columns - 1;
        var means = values.Select((value, i) => value.Exposure * Math.Exp(line.At(x.Row(i))));
        var sum = y.ToArray()
            .Zip(means, (count, mean) => (count - mean) * (count - mean) / Math.Max(mean, 1e-300))
            .Sum();

        return new PoissonRegression(line, x, values, sum / degreesOfFreedom, degreesOfFreedom);
    }

    /// <summary>
    /// The mean count at $x$. If you passed exposures, it is for an exposure of 1, so multiply it by another one.
    /// </summary>
    /// <remarks>Far from the points it is a guess, because nothing there shows how the curve goes on.</remarks>
    public double Predict(double x) => Predict([x]);

    /// <summary>
    /// The mean count at one point, which has a value for each input. If you passed exposures, it is for an exposure of
    /// 1, so multiply it by another one.
    /// </summary>
    /// <inheritdoc cref="Predict(double)" path="/remarks" />
    public double Predict(ReadOnlySpan<double> x) => Math.Exp(_line.At(x));

    // ----- how sure we are of the curve ------

    /// <summary>
    /// How far the slope of an input is likely to be from the true one: about the standard deviation it would have if
    /// we could draw $y$ again many times. Inputs are counted from 0.
    /// </summary>
    public double StandardErrorOfSlope(int input) => RootOfDispersion() * _line.StandardErrorOfSlope(input);

    /// <summary>
    /// A confidence interval for the true slope of an input. <c>Math.Exp</c> of both ends gives one for the number that
    /// multiplies the mean. Inputs are counted from 0.
    /// </summary>
    public ConfidenceInterval ConfidenceIntervalForSlope(int input, double confidence)
    {
        var standardError = StandardErrorOfSlope(input);

        return ConfidenceInterval.Around(_line.Slopes[input], standardError, _degreesOfFreedom, confidence);
    }

    /// <summary>
    /// Tests whether an input matters while the others stay in: the null hypothesis is that its slope is 0. Inputs are
    /// counted from 0. For an input with several columns, use <see cref="TestSlopes"/>.
    /// </summary>
    public HypothesisTestResult<StudentT> TestSlope(int input)
    {
        var standardError = StandardErrorOfSlope(input);

        return HypothesisTest.TwoSidedT(_line.Slopes[input] / standardError, _degreesOfFreedom);
    }

    /// <summary>
    /// Tests whether several inputs matter, while the others stay in: the null hypothesis is that all their slopes are
    /// 0. It is a likelihood ratio test that allows for <see cref="Dispersion"/>, which makes it an $F$ test. Inputs
    /// are counted from 0.
    /// </summary>
    /// <inheritdoc cref="LinearRegression.TestSlopes" path="/param" />
    /// <inheritdoc cref="LinearRegression.TestSlopes" path="/returns" />
    /// <remarks>
    /// Use it for a category, such as a month with 11 columns. The 11 p-values of <see cref="TestSlope"/> do not answer
    /// that. With small counts that vary much more than a Poisson, the p-value is a little too small.
    /// </remarks>
    public HypothesisTestResult<FisherF> TestSlopes(Range inputs)
    {
        var (first, count) = CheckInputs(inputs, Slopes.Length);

        // for a Poisson, twice what the log likelihood loses is about a chi-squared, with a mean of count
        // counts that vary 4 times as much make it 4 times as large, so divide by the dispersion. That is an estimate,
        // as the variance of the noise is for a line, and so this is an F too. Rounding could take it below 0
        // take the difference at each point, because the sums of large counts are large, and lose its digits
        var others = WithoutInputs(_x, first, count);
        var without = Fit(others, [.. _y.Select(y => y.Count)], [.. _y.Select(y => y.Exposure)]);
        var lost = 2 * _y.Select((value, i) =>
            LogLikelihood(_line.At(_x.Row(i)), value) - LogLikelihood(without._line.At(others.Row(i)), value)).Sum();
        var f = Math.Max(lost, 0) / count / Math.Max(Dispersion, 1);

        return HypothesisTest.AboveF(f, new FisherF(count, _degreesOfFreedom));
    }

    /// <summary>
    /// A confidence interval for the true mean at $x$, for an exposure of 1 if you passed exposures. It stays above 0.
    /// New counts often fall outside it, because they vary around the mean.
    /// </summary>
    public ConfidenceInterval ConfidenceIntervalAt(double x, double confidence) =>
        ConfidenceIntervalAt([x], confidence);

    /// <inheritdoc cref="ConfidenceIntervalAt(double, double)" />
    public ConfidenceInterval ConfidenceIntervalAt(ReadOnlySpan<double> x, double confidence)
    {
        // the errors of the line are about normal, and exp only rises, so it turns the ends for the line into the ends
        // for the mean
        var standardError = RootOfDispersion() * _line.StandardErrorAt(x);
        var line = ConfidenceInterval.Around(_line.At(x), standardError, _degreesOfFreedom, confidence);

        return new ConfidenceInterval(Math.Exp(line.Lower), Math.Exp(line.Upper), confidence);
    }

    private double RootOfDispersion()
    {
        // counts rarely vary less than a Poisson. If these do, that is mostly chance, and with few events it would make
        // the intervals too narrow. Four counts of 3 have a dispersion of 0, and do not settle the mean
        return Math.Sqrt(Math.Max(Dispersion, 1));
    }

    // ----- how likely a count is ------

    /// <summary>The log of the probability of a count, without the parts that the line does not change.</summary>
    private static double LogLikelihood(double line, (int Count, double Exposure) y)
    {
        // the probability is mean^count * exp(-mean) / count!, and mean = exposure * exp(line)
        // for a count of 0 and a line of minus infinity, count * line would be NaN
        var mean = y.Exposure * Math.Exp(line);

        return y.Count == 0 ? -mean : y.Count * line - mean;
    }

    /// <summary>The first derivative of that log for the line, and minus the second.</summary>
    private static (double Residual, double Weight) Derivatives(double line, (int Count, double Exposure) y)
    {
        var mean = y.Exposure * Math.Exp(line);

        return (y.Count - mean, mean);
    }
}
