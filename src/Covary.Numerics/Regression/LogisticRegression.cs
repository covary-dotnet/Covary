using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.Regression.RegressionChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Regression;

/// <summary>
/// The probability $p$ of a yes or no at each $x$, such as whether a patient recovers after a dose. It is the logistic
/// function $p = 1 / (1 + e^{-z})$ of a line $z = b_0 + b_1 x_1 + b_2 x_2 + \dots$, fitted by maximum likelihood. Here
/// $b_0$ is the intercept, and $b_1$ is <c>Slopes[0]</c>, because inputs are counted from 0. This is a generalised
/// linear model with a logit link: the line is the log of the odds, $z = \log(p / (1 - p))$.
/// </summary>
/// <remarks>
/// When an input goes up by 1, the odds $p / (1 - p)$ are multiplied by $e^b$, where $b$ is its slope. The points must
/// be independent.
/// <para>
/// If the inputs separate true from false, <see cref="Fit(Matrix{double}, ReadOnlySpan{bool})"/> throws. For one
/// number, such as a dose, compare the doses of the two groups with <see cref="HypothesisTest.MannWhitney"/>. For a
/// group where all say yes, use <see cref="ConfidenceInterval.ForProportion"/>, or leave the input out and say so.
/// </para>
/// </remarks>
public sealed class LogisticRegression
{
    private static readonly Logistic Curve = new(mean: 0, scale: 1);

    private readonly MaximumLikelihoodLine _line;
    private readonly Matrix<double> _x;
    private readonly bool[] _y;

    private LogisticRegression(MaximumLikelihoodLine line, Matrix<double> x, bool[] y, double logLikelihood)
    {
        _line = line;
        _x = x.Copy();
        _y = y;
        Slopes = line.Slopes[..]; // a copy, because the caller may change it
        LogLikelihood = logLikelihood;
    }

    /// <summary>The log of the odds where every input is 0, which may be far from the points.</summary>
    public double Intercept => _line.Intercept;

    /// <summary>How much the log of the odds changes when one input goes up by 1 and the others stay.</summary>
    public Vector<double> Slopes { get; }

    /// <summary>The log of the probability that the curve gives to all the answers in $y$ together.</summary>
    /// <remarks>It never falls when an input is added. <see cref="TestSlopes"/> says if it rose by enough.</remarks>
    public double LogLikelihood { get; }

    /// <summary>Fits the curve to one input. It needs at least three points, and $x$ has to vary.</summary>
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{bool})" path="/exception" />
    public static LogisticRegression Fit(ReadOnlySpan<double> x, ReadOnlySpan<bool> y)
    {
        CheckFinite(x, nameof(x));

        return Fit(Matrix<double>.FromColumns(x.ToArray()), y);
    }

    /// <summary>
    /// Fits several inputs at once, with one row in $x$ for each point and one column for each input. Do not add a
    /// column of ones, because the intercept is fitted for you. It needs at least two more points than inputs.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The inputs separate true from false, so a steeper curve is always more likely, and none is the most likely. An
    /// overlap of less than about 1e-12 of the spread of the inputs counts as none. Or an input does not vary, or is a
    /// linear combination of the others, to within about 1e-14 of its size. Or the search does not end, which can
    /// happen if two inputs are equal to within about 1e-12 of their spread, or one point is very far from the others.
    /// </exception>
    public static LogisticRegression Fit(Matrix<double> x, ReadOnlySpan<bool> y)
    {
        CheckSameCount(x, y);
        if (x.Rows < x.Columns + 2)
            throw new ArgumentException(
                $"At least {x.Columns + 2} points are required, but there are {x.Rows}. With fewer, some curve " +
                "separates true from false whatever y is", nameof(x));
        CheckFinite(x, nameof(x));

        var values = y.ToArray(); // because LINQ and lambdas cannot use a span
        if (values.All(value => value == values[0]))
            throw new ArgumentException(
                $"y is {values[0]} at every point, but needs at least one true and one false", nameof(y));
        CheckIndependent(x);

        // start with the same probability at every point
        var share = values.Count(value => value) / (double)values.Length;
        var line = MaximumLikelihoodLine.TryFit(
            x, values, Curve.Quantile(share), LogProbability, Derivatives, out var separating)
            ?? throw new CalculationException(
                $"Input {separating} separates true from false, alone or with others, so no slope is the most " +
                "likely. Leave it out, or merge a category where all agree, which may have no column");

        var logLikelihood = values.Select((value, i) => LogProbability(line.At(x.Row(i)), value)).Sum();

        return new LogisticRegression(line, x, values, logLikelihood);
    }

    /// <summary>The probability of true at $x$.</summary>
    /// <remarks>Far from the points it is a guess, because nothing there shows how the curve goes on.</remarks>
    public double Predict(double x) => Predict([x]);

    /// <summary>The probability of true at one point, which has a value for each input.</summary>
    /// <inheritdoc cref="Predict(double)" path="/remarks" />
    public double Predict(ReadOnlySpan<double> x) => Curve.CumulativeProbability(_line.At(x));

    // ----- how sure we are of the curve ------

    /// <summary>
    /// How far the slope of an input is likely to be from the true one: about the standard deviation it would have if
    /// we could draw $y$ again many times. Inputs are counted from 0.
    /// </summary>
    public double StandardErrorOfSlope(int input) => _line.StandardErrorOfSlope(input);

    /// <summary>
    /// A confidence interval for the true slope of an input. <c>Math.Exp</c> of both ends gives one for the number that
    /// multiplies the odds. Inputs are counted from 0.
    /// </summary>
    public ConfidenceInterval ConfidenceIntervalForSlope(int input, double confidence)
    {
        var standardError = StandardErrorOfSlope(input);

        return IntervalAround(_line.Slopes[input], standardError, confidence);
    }

    /// <summary>
    /// Wald's test of whether an input matters while the others stay in: the null hypothesis is that its slope is 0.
    /// Inputs are counted from 0.
    /// </summary>
    /// <remarks>
    /// It can miss even the steepest curves, because their standard errors are large too (the Hauck-Donner effect):
    /// with 20 points it misses half of them. Use <see cref="TestSlopes"/> then, with <c>2..3</c> for input 2.
    /// </remarks>
    public HypothesisTestResult<Normal> TestSlope(int input)
    {
        var standardError = StandardErrorOfSlope(input);
        var z = _line.Slopes[input] / standardError;

        return new(z, 2 * Normal.Standard.ProbabilityAbove(Math.Abs(z)), Normal.Standard);
    }

    /// <summary>
    /// The likelihood ratio test of whether one or more inputs matter, while the others stay in: the null hypothesis is
    /// that all their slopes are 0. Inputs are counted from 0.
    /// </summary>
    /// <inheritdoc cref="LinearRegression.TestSlopes" path="/param" />
    /// <returns>Twice what the log likelihood loses without the inputs, and its p-value.</returns>
    /// <remarks>
    /// Use it for a category, such as a month with 11 columns. The 11 p-values of <see cref="TestSlope"/> do not answer
    /// that. With few points the p-value is a little too small: for three inputs that do not matter, it is 0.05 or less
    /// in about 10% of samples of 20 points.
    /// </remarks>
    public HypothesisTestResult<ChiSquared> TestSlopes(Range inputs)
    {
        var (first, count) = CheckInputs(inputs, Slopes.Length);

        // Wilks (1938): if the true slopes are 0, each input adds about the square of a standard normal to
        // 2 * log likelihood, and a chi-squared is a sum of those. Rounding could take it below 0
        var without = Fit(WithoutInputs(_x, first, count), _y);
        var chiSquared = Math.Max(2 * (LogLikelihood - without.LogLikelihood), 0);

        return HypothesisTest.AboveChiSquared(chiSquared, count);
    }

    /// <summary>A confidence interval for the true probability at $x$. It stays between 0 and 1.</summary>
    public ConfidenceInterval ConfidenceIntervalAt(double x, double confidence) =>
        ConfidenceIntervalAt([x], confidence);

    /// <inheritdoc cref="ConfidenceIntervalAt(double, double)" />
    public ConfidenceInterval ConfidenceIntervalAt(ReadOnlySpan<double> x, double confidence)
    {
        // the errors of the line are about normal, and those of the probability are not. The curve only rises, so it
        // turns the ends for the line into the ends for the probability
        var line = IntervalAround(_line.At(x), _line.StandardErrorAt(x), confidence);

        return new ConfidenceInterval(
            Curve.CumulativeProbability(line.Lower), Curve.CumulativeProbability(line.Upper), confidence);
    }

    private static ConfidenceInterval IntervalAround(double estimate, double standardError, double confidence)
    {
        CheckInsideZeroToOne(confidence, nameof(confidence));

        // a line has to estimate the size of the noise, and needs StudentT for that. Here p alone gives the variance
        var margin = Normal.Standard.Quantile((1 + confidence) / 2) * standardError;

        return new ConfidenceInterval(estimate - margin, estimate + margin, confidence);
    }

    // ----- how likely an answer is ------

    /// <summary>The log of the probability of this y, log(p) for a true and log(1 - p) for a false.</summary>
    private static double LogProbability(double line, bool y) =>
        Math.Log(y ? Curve.CumulativeProbability(line) : Curve.ProbabilityAbove(line));

    /// <summary>The first derivative of that log for the line, and minus the second.</summary>
    private static (double Residual, double Weight) Derivatives(double line, bool y)
    {
        // the slope of the logistic function is p * (1 - p). So log(p) has the derivative 1 - p, and log(1 - p) has -p
        // both change by -p * (1 - p) once more
        var p = Curve.CumulativeProbability(line);
        var above = Curve.ProbabilityAbove(line); // 1 - p, with its digits

        return (y ? above : -p, p * above);
    }
}
