using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Regression.PointErrors;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Regression;

/// <summary>
/// Fits any curve to some points by least squares, such as $a e^{-bx} + c$ with the parameters $a$, $b$ and $c$. For a
/// line, or a sum of known functions of $x$, use <see cref="LinearRegression"/>, which needs no guess.
/// </summary>
/// <remarks>
/// The search goes downhill from the initial guess, so another can find another answer. Plot the curve, and try a few.
/// <para>
/// The standard errors and intervals assume what those of <see cref="LinearRegression"/> do. If a plot of the residuals
/// curves or fans out, they are wrong. They also treat the curve as linear in the parameters near the answer, so they
/// are approximate, and best with many points or little noise.
/// </para>
/// </remarks>
public sealed class NonlinearRegression
{
    private readonly Func<double, Vector<Dual>, Dual> _curve;
    private readonly Vector<double> _parameters;

    // how much each point of the curve moves with each parameter, at the answer. Each point is divided by its error,
    // which is 1 unless one was given
    private readonly Qr<double> _jacobian;
    private readonly Vector<double> _errors;
    private readonly bool _isExact;

    private NonlinearRegression(
        Func<double, Vector<Dual>, Dual> curve,
        Vector<double> parameters,
        Vector<double> scaledResiduals,
        Qr<double> jacobian,
        Vector<double> errors,
        double[] x)
    {
        _curve = curve;
        _parameters = parameters[..]; // use this from now on, because the caller may change Parameters
        _jacobian = jacobian;
        _errors = errors;
        Parameters = parameters;
        Residuals = scaledResiduals.PointwiseMultiply(errors);

        // variance = sum_i((residual_i / error_i)^2) / degrees of freedom, as in LinearRegression
        ResidualStandardDeviation = scaledResiduals.Norm / Math.Sqrt(DegreesOfFreedom);

        // rounding a parameter moves the curve by up to about 1e-16 * parameter * its derivative. So compare the noise
        // with those terms too, as in LinearRegression: a circle has the value 0 at every point, but large terms
        _isExact = Enumerable.Range(0, x.Length).Any(i =>
        {
            var curveAt = At(x[i]);
            var terms = curveAt.Gradient.PointwiseMultiply(_parameters).AsSpan().ToArray().Sum(Math.Abs);

            return Rounding.IsOnlyRounding(ResidualStandardDeviation, (Math.Abs(curveAt.Value) + terms) / errors[i]);
        });
    }

    /// <summary>The parameters of the closest curve, in the order of the initial ones.</summary>
    public Vector<double> Parameters { get; }

    /// <summary>How far each $y$ is above the curve, in the order they were given.</summary>
    /// <remarks>If you passed standardErrors, divide each by its error to look for a pattern.</remarks>
    public Vector<double> Residuals { get; }

    /// <summary>The number of points, less one for each parameter.</summary>
    public int DegreesOfFreedom => Residuals.Length - Parameters.Length;

    /// <summary>An estimate of the standard deviation of the noise, in the units of $y$.</summary>
    /// <remarks>
    /// If you passed standardErrors, it says how many times larger the noise is than they are, so it is near 1 if they
    /// are right. Far above 1, they are too small, or it is the wrong curve.
    /// </remarks>
    public double ResidualStandardDeviation { get; }

    /// <summary>
    /// Fits a curve to the points $(x_i, y_i)$, with a guess at each parameter to start from. For $ae^{-bx} + c$, pass
    /// <c>(x, p) => p[0] * Dual.Exp(-p[1] * x) + p[2]</c> and initial values such as <c>[1, 0.5, 0]</c>.
    /// </summary>
    /// <param name="x">Where each point was measured.</param>
    /// <param name="y">What was measured there, in the same order as $x$.</param>
    /// <param name="curve">The value of the curve at $x$, for the parameters $p$.</param>
    /// <param name="initial">
    /// A guess at each parameter, in the order of $p$ and in its units. The right size and sign are often enough, and a
    /// plot of the points shows them. A wave needs more: the right number of waves across the points, to within about
    /// half of one.
    /// </param>
    /// <remarks>
    /// It needs more points than parameters. Dual gives the exact derivatives of the curve. Work the curve out in
    /// double throughout, because the rounding of a float can look like an answer.
    /// <para>
    /// If the curve is tiny beside a constant, such as 1e-12 beside 1, leave the constant out of $y$ from the start.
    /// Adding it rounds the curve away, and subtracting it afterwards does not bring that back. Below
    /// $2 \times 10^{-14}$ of the constant, the parameters can be refused.
    /// </para>
    /// <para>
    /// Measure $x$ from near the points, such as seconds since the first. If it is $k$ times its range away from 0, the
    /// terms cancel: the rounding left is about $10^{-15} k$ of the height for a line, and $10^{-14} k^2$ for a
    /// parabola. From $k = 5 \times 10^{13}$ and $2 \times 10^6$ they can be refused, as their parameters do the same.
    /// A curve with $bx$ inside, such as $\sin(bx + c)$ or $e^{a - bx}$, can be refused from $k = 10^3$, even from a
    /// good guess.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The curve is not finite at the initial guess, the search does not converge, or the points do not settle the
    /// parameters, such as $a$ and $b$ in $abx$, or $b$ in $a e^{-bx} + c$ if every $y$ is the same. That is also so if
    /// a parameter can change by a tenth or more, and by 10 standard errors, while the others make up for it and the
    /// curve fits as well, such as how steep an S is that jumps between two points. The message then shows the others.
    /// </exception>
    public static NonlinearRegression Fit(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> y,
        Func<double, Vector<Dual>, Dual> curve,
        ReadOnlySpan<double> initial) =>
        Fit(x, y, AllOne(y.Length), curve, initial);

    /// <summary>
    /// Fits a curve to points that were not all measured equally well, such as readings with error bars. A point with
    /// twice the error counts a quarter as much.
    /// </summary>
    /// <param name="x">Where each point was measured.</param>
    /// <param name="y">What was measured there, in the same order as $x$.</param>
    /// <param name="standardErrors">
    /// The standard error of each $y$, in the units of $y$, and not its variance or its weight. Only their ratios
    /// count, so if you are sure of their size, see <see cref="StandardErrorOfParameter"/>.
    /// </param>
    /// <param name="curve">The value of the curve at $x$, for the parameters $p$.</param>
    /// <param name="initial">A guess at each parameter, in the order of $p$ and in its units.</param>
    /// <inheritdoc
    ///   cref="Fit(ReadOnlySpan{double}, ReadOnlySpan{double}, Func{double, Vector{Dual}, Dual}, ReadOnlySpan{double})"
    ///   path="/exception" />
    public static NonlinearRegression Fit(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> y,
        ReadOnlySpan<double> standardErrors,
        Func<double, Vector<Dual>, Dual> curve,
        ReadOnlySpan<double> initial)
    {
        ArgumentNullException.ThrowIfNull(curve);
        CheckValues(initial, nameof(initial));
        if (x.Length != y.Length)
            throw new ArgumentException($"x has {x.Length} points, but y has {y.Length} values", nameof(y));
        if (x.Length <= initial.Length)
            throw new ArgumentException(
                $"At least {initial.Length + 1} points are required, but there are {x.Length}. With fewer, nothing " +
                "is left to estimate the noise from", nameof(x));
        CheckFinite(x, nameof(x));
        CheckFinite(y, nameof(y));
        CheckStandardErrors(standardErrors, y);

        // because a lambda cannot use a span
        var places = x.ToArray();
        var values = y.ToArray();

        // divide each point by its error, and it is plain least squares, as in LinearRegression
        var errors = Vector<double>.From(standardErrors);

        // a copy of p for each point, because the curve may change the one it is given
        var (parameters, scaledResiduals, jacobian) = LevenbergMarquardt.Fit(
            p => Vector<Dual>.Create(places.Length, i => curve(places[i], p[..]) / errors[i]),
            Vector<double>.Create(values.Length, i => values[i] / errors[i]),
            Vector<double>.From(initial));

        return new NonlinearRegression(curve, parameters, scaledResiduals, jacobian, errors, places);
    }

    /// <summary>The value of the curve at $x$.</summary>
    /// <remarks>Far from the points it is a guess, because nothing there shows that the curve goes on so.</remarks>
    public double Predict(double x) => At(x).Value;

    // ----- how sure we are of the curve ------

    /// <summary>
    /// How far a parameter is likely to be from the true one: about the standard deviation it would have if we could
    /// draw the noise again many times. Parameters are counted from 0.
    /// </summary>
    /// <remarks>
    /// The size of the noise comes from the scatter around the curve, also if you passed standardErrors, and few points
    /// say little about it. If you are sure of the size of your errors, divide this by ResidualStandardDeviation, and
    /// go 1.96 of those each way for a 95% interval.
    /// <para>
    /// If the curve passes through every point, this is 0 or nearly 0, which says nothing about how well they settle
    /// the parameter. Fit from a few initial guesses, and compare the answers. It can also be far too small where the
    /// curve jumps between two points, and other guesses may not show that. Points on the way up do.
    /// </para>
    /// </remarks>
    public double StandardErrorOfParameter(int parameter)
    {
        if (parameter < 0 || parameter >= _parameters.Length)
            throw new ArgumentOutOfRangeException(
                nameof(parameter),
                parameter,
                $"The number of parameters is {_parameters.Length}, and the first is parameter 0");

        // near the answer the curve is about linear in the parameters, with the Jacobian in the place of the inputs
        // so this is the standard error of a slope in LinearRegression
        var onlyThisOne = Vector<double>.Create(_parameters.Length, j => j == parameter ? 1 : 0);

        return ResidualStandardDeviation * Math.Sqrt(_jacobian.Leverage(onlyThisOne));
    }

    /// <summary>A confidence interval for the true value of a parameter. Parameters are counted from 0.</summary>
    /// <exception cref="CalculationException">
    /// The curve passes through every point, to within $10^{-15}$ of its value and its terms, so there is no noise to
    /// compare with.
    /// </exception>
    public ConfidenceInterval ConfidenceIntervalForParameter(int parameter, double confidence)
    {
        CheckInsideZeroToOne(confidence, nameof(confidence));

        var standardError = StandardErrorOfParameter(parameter);
        CheckNoise();

        return ConfidenceInterval.Around(_parameters[parameter], standardError, DegreesOfFreedom, confidence);
    }

    /// <summary>How far the curve at $x$ is likely to be from the true curve there.</summary>
    public double StandardErrorAt(double x) =>
        ResidualStandardDeviation * Math.Sqrt(_jacobian.Leverage(At(x).Gradient));

    /// <summary>
    /// A confidence interval for the true curve at this $x$ alone. New points often fall outside it: for those, use
    /// <see cref="PredictionIntervalAt"/>.
    /// </summary>
    /// <inheritdoc cref="ConfidenceIntervalForParameter" path="/exception" />
    public ConfidenceInterval ConfidenceIntervalAt(double x, double confidence)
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
    /// <inheritdoc cref="ConfidenceIntervalForParameter" path="/exception" />
    public PredictionInterval PredictionIntervalAt(double x, double probability)
    {
        CheckInsideZeroToOne(probability, nameof(probability));

        // the noise of the new y and the error of the curve are independent, so their variances add
        var deviation = double.Hypot(ResidualStandardDeviation * OfNewPoint(_errors), StandardErrorAt(x));
        CheckNoise();

        var interval = ConfidenceInterval.Around(Predict(x), deviation, DegreesOfFreedom, probability);

        return new PredictionInterval(interval.Lower, interval.Upper, probability);
    }

    /// <summary>Checks that the residuals are more than the rounding of the curve.</summary>
    private void CheckNoise()
    {
        if (_isExact)
            throw new CalculationException(
                "The curve passes through every point, to within rounding, so there is no noise to compare with");
    }

    /// <summary>The curve at x, and how fast it moves with each parameter there.</summary>
    private Evaluation<double> At(double x)
    {
        CheckFinite(x, nameof(x));

        var evaluation = Gradient.At(p => _curve(x, p), _parameters);
        if (!double.IsFinite(evaluation.Value))
            throw new CalculationException($"The fitted curve is {evaluation.Value} at {x}");

        return evaluation;
    }
}
