using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.LinearAlgebra.MatrixOperations;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.TimeSeries;

/// <summary>
/// The Kalman filter: follows a state $x$ that moves, such as the position and speed of a car, from readings $z$ with
/// errors. Call Predict when time passes, $x \leftarrow Fx + w$, and Update when a reading comes in, $z = Hx + v$,
/// where $w$ and $v$ are normal noise.
/// </summary>
/// <remarks>
/// After each call, the state has a normal distribution with this Mean and Covariance, if the errors are normal and
/// independent, and the matrices are right. If a reading is missing, leave out its Update. If the times are not equal,
/// make the matrices of Predict from the time that has passed. For the best estimate of an earlier state, once all
/// readings are in, use <see cref="KalmanSmoother"/>.
/// <para>
/// Predict and Update also take functions, for rules that are not linear, such as a pendulum or a distance. This is the
/// extended Kalman filter, which is only approximate: it takes the tangent of the function at Mean. If Mean is far
/// off, it can lose the track while Covariance says that it is sure. NormalizedInnovationSquared often shows that.
/// </para>
/// <para>
/// The two halves of a covariance may differ by rounding, up to $6 \times 10^{-6}$ of the product of the two standard
/// deviations. The lower half decides whether values can vary like that, and is what Update reads of its noise. The
/// rest uses both.
/// </para>
/// </remarks>
public sealed class KalmanFilter
{
    // a start this much less sure than a reading loses digits: beside 1e12, a variance of 1 keeps only about 4 of its
    // 16 digits
    private const double LargestRatio = 1e12;

    private Vector<double> _mean;
    private Matrix<double> _covariance;
    private int _valuesRead;

    /// <param name="mean">The state that you expect before the first reading.</param>
    /// <param name="covariance">
    /// How sure you are of it, with the variances on the diagonal. If you know little, be generous: 10 times too large
    /// a standard deviation does little harm, and one that is too small makes the filter trust the start for long.
    /// </param>
    /// <exception cref="CalculationException">
    /// No values can have this covariance. Up to $10^{-11}$ of a variance counts as rounding.
    /// </exception>
    public KalmanFilter(ReadOnlySpan<double> mean, Matrix<double> covariance)
    {
        CheckValues(mean, nameof(mean));
        CheckCovariance(covariance, mean.Length, nameof(covariance));

        _mean = Vector<double>.From(mean);
        _covariance = covariance.Copy();
    }

    /// <summary>The expected state, as a copy.</summary>
    public Vector<double> Mean => _mean[..];

    /// <summary>
    /// How far the state may be from Mean, as a copy. The roots of the diagonal are the standard deviations.
    /// </summary>
    public Matrix<double> Covariance => _covariance.Copy();

    /// <summary>
    /// The log likelihood of all readings so far. To find a variance that you do not know, look for the one that makes
    /// this highest.
    /// </summary>
    public double LogLikelihood { get; private set; }

    /// <summary>
    /// How far the last reading was from what was expected: the square of its distance in standard deviations, added up
    /// for its independent values. On average it is the number of values. NaN before the first reading.
    /// </summary>
    /// <remarks>
    /// With 2 values, <c>new ChiSquared(2).ProbabilityAbove(it)</c> is the chance of one so high. If that is tiny, the
    /// reading is wild, the matrices are wrong, or the track is lost. But a lost track does not always show.
    /// </remarks>
    public double NormalizedInnovationSquared { get; private set; } = double.NaN;

    /// <summary>Time passes: the state moves to $Fx + w$, and we become less sure of it.</summary>
    /// <param name="transition">
    /// The matrix $F$. For a position and a speed, $\begin{pmatrix} 1 &amp; \Delta t \\ 0 &amp; 1 \end{pmatrix}$ moves
    /// the position by $\Delta t$ times the speed. If you know the rates $A$, where the state changes at $Ax$, it is
    /// $e^{A \Delta t}$, or <c>(A * dt).Exponential()</c>.
    /// </param>
    /// <param name="noise">
    /// The covariance of $w$, what the transition leaves out, such as a push. If the speed changes at random by a
    /// variance of $q$ each second, it is
    /// $q \begin{pmatrix} \Delta t^3 / 3 &amp; \Delta t^2 / 2 \\ \Delta t^2 / 2 &amp; \Delta t \end{pmatrix}$.
    /// </param>
    /// <exception cref="CalculationException">
    /// No values can have this covariance. Up to $10^{-11}$ of a variance counts as rounding.
    /// </exception>
    public void Predict(Matrix<double> transition, Matrix<double> noise)
    {
        ArgumentNullException.ThrowIfNull(transition);
        CheckSquare(transition, _mean.Length, nameof(transition));
        CheckFinite(transition, nameof(transition));
        CheckCovariance(noise, _mean.Length, nameof(noise));

        // Var(F * x + w) = F * Var(x) * F^T + Var(w)
        _mean = transition * _mean;
        _covariance = Symmetric(transition * _covariance * transition.Transpose() + noise);
    }

    /// <summary>Time passes, by a rule that is not linear: the state moves to $f(x) + w$.</summary>
    /// <param name="transition">
    /// The next state, written with <see cref="Dual"/>. For the angle and the speed of a pendulum, a short time
    /// <c>dt</c> later it is <c>s => [s[0] + dt * s[1], s[1] - dt * 9.81 / length * Dual.Sin(s[0])]</c>.
    /// </param>
    /// <param name="noise">The covariance of what the transition leaves out.</param>
    /// <exception cref="CalculationException">
    /// The function or its derivatives are not finite at Mean, or no values can have this covariance. Up to $10^{-11}$
    /// of a variance counts as rounding.
    /// </exception>
    public void Predict(Func<Vector<Dual>, Vector<Dual>> transition, Matrix<double> noise)
    {
        var (next, jacobian) = Linearize(transition, nameof(transition));
        if (next.Length != _mean.Length)
            throw new ArgumentException(
                $"transition gave {next.Length} values, but the state has {_mean.Length}", nameof(transition));

        // near the mean, f(x) is close to f(mean) + J * (x - mean), so its variance is that of J * x
        Predict(jacobian, noise);
        _mean = next;
    }

    /// <summary>A reading comes in: $z = Hx + v$. The state moves towards it.</summary>
    /// <param name="reading">One value, or several at the same time.</param>
    /// <param name="observation">
    /// The matrix $H$, with a row for each value of the reading, and a column for each of the state:
    /// $\begin{pmatrix} 1 &amp; 0 \end{pmatrix}$ reads the position alone.
    /// </param>
    /// <param name="noise">
    /// The covariance of $v$, the errors in the reading, with their variances on the diagonal. Each has to be above 0.
    /// For a reading without an error, take a variance far below all others, but not below $10^{-12}$ of those in the
    /// start.
    /// </param>
    /// <exception cref="CalculationException">
    /// The start is too unsure beside this reading: it expects a value with a variance of over $10^{12}$ times that of
    /// its error. Or a value has no error, or one that the others decide, to the limit of <see cref="Cholesky{T}"/>.
    /// </exception>
    public void Update(ReadOnlySpan<double> reading, Matrix<double> observation, Matrix<double> noise)
    {
        CheckValues(reading, nameof(reading));
        ArgumentNullException.ThrowIfNull(observation);
        if (observation.Rows != reading.Length || observation.Columns != _mean.Length)
            throw new ArgumentException(
                $"Expected {reading.Length} by {_mean.Length}, a row for each value of the reading and a column for " +
                $"each of the state, but got {observation.Rows} by {observation.Columns}", nameof(observation));
        CheckFinite(observation, nameof(observation));
        CheckCovariance(noise, reading.Length, nameof(noise));
        if (!Cholesky<double>.TryFactorize(noise, out var root))
            throw new CalculationException(
                "A value of this reading has no error, or one that the others decide. Give it a variance far below " +
                "all others, such as 1e-9 of those in the start");

        // take the values one at a time. After a day without a reading, two sensors of 1 cm are both expected with a
        // variance of 1e14. Solved together, their 1e-4 is rounded away beside that. One at a time, the first brings
        // the 1e14 down to 1e-4, and the second is compared with that

        // this needs independent errors. Two sensors may share one, such as the weather. With noise = L * L^T, the
        // errors are L * e, with e independent and of variance 1, and L^-1 * reading has just e. Times the diagonal
        // of L, that is each value minus what those before it say of its error, in its own units
        var deviations = root.Lower.Diagonal();
        Vector<double> Separate(Vector<double> v) => root.SolveLower(v).PointwiseMultiply(deviations);
        var values = Separate(Vector<double>.From(reading));
        var rows = Matrix<double>.FromColumns(
            [.. Enumerable.Range(0, _mean.Length).Select(j => Separate(observation.Column(j)).ToArray())]);

        var (mean, covariance, logLikelihood, innovation) = (_mean, _covariance, LogLikelihood, 0.0);
        for (var i = 0; i < values.Length; i++)
        {
            // with h the row and P the covariance, we expect the value h . mean, with a variance of h . (P * h) + noise
            var row = Vector<double>.From(rows.Row(i));
            var variance = deviations[i] * deviations[i];
            var shared = covariance * row;
            var expectedVariance = row.Dot(shared);
            CheckStart(expectedVariance, variance, i);
            var innovationVariance = expectedVariance + variance;
            var error = values[i] - row.Dot(mean);

            // the gain k = P * h / (h . (P * h) + noise) says how much of the error the state takes over. For one
            // number it is P / (P + noise): 1 if we knew nothing, near 0 if the reading is far less sure than we are
            // for 18 with a variance of 4, and a reading of 20.3 with 0.25, k = 4 / 4.25 = 0.94 and the mean is 20.16
            var gain = shared / innovationVariance;
            mean += error * gain;

            // on paper the new covariance is (I - k * h^T) * P. This is Joseph's form of the same. The best k makes it
            // smallest, so a rounding error e in k changes it only by about e^2
            var kept = Matrix<double>.Identity(mean.Length) - gain.OuterProduct(row);
            covariance = Symmetric(kept * covariance * kept.Transpose() + variance * gain.OuterProduct(gain));

            // the log density of the error, which is normal with a mean of 0. They add up, because each value is
            // compared with what all those before it say: log p(a, b) = log p(a) + log p(b given a). To subtract
            // values from each other, as above, does not change their density
            logLikelihood += Normal.FromVariance(0, innovationVariance).LogDensity(error);
            var z = error / Math.Sqrt(innovationVariance);
            innovation += z * z;
        }

        (_mean, _covariance, LogLikelihood) = (mean, covariance, logLikelihood);
        NormalizedInnovationSquared = innovation;
        _valuesRead += values.Length;
    }

    /// <summary>A reading comes in, by a rule that is not linear: $z = h(x) + v$.</summary>
    /// <param name="reading">
    /// One value, or several at the same time. An angle jumps by a whole turn somewhere, so bring it within half a turn
    /// of the expected one at Mean: <c>expected + Math.IEEERemainder(angle - expected, Math.Tau)</c>.
    /// </param>
    /// <param name="observation">
    /// What a state should read, written with <see cref="Dual"/>, with one value for each of the reading. The distance
    /// from a mast at $(3, 4)$ is <c>s => [Dual.Sqrt((s[0] - 3) * (s[0] - 3) + (s[1] - 4) * (s[1] - 4))]</c>.
    /// </param>
    /// <param name="noise">The covariance of the errors in the reading, as for a linear one.</param>
    /// <exception cref="CalculationException">
    /// The function or its derivatives are not finite at Mean, or a value of it has only derivatives of 0 there, or the
    /// reading is one that a matrix would not allow either.
    /// </exception>
    public void Update(
        ReadOnlySpan<double> reading, Func<Vector<Dual>, Vector<Dual>> observation, Matrix<double> noise)
    {
        CheckValues(reading, nameof(reading));
        var (expected, jacobian) = Linearize(observation, nameof(observation));
        if (expected.Length != reading.Length)
            throw new ArgumentException(
                $"observation gave {expected.Length} values, but the reading has {reading.Length}",
                nameof(observation));

        for (var i = 0; i < jacobian.Rows; i++)
        {
            if (!jacobian.Row(i).ContainsAnyExcept(0))
                throw new CalculationException(
                    $"Every derivative of observation value {i} is 0 at {_mean}, so reading[{i}] does not say which " +
                    "way to move. Start from another mean");
        }

        // near the mean, h(x) is close to h(mean) + J * (x - mean)
        // so reading - h(mean) + J * mean is a reading of J * x, with the same error
        Update(Vector<double>.From(reading) - expected + jacobian * _mean, jacobian, noise);
    }

    /// <summary>The value of a function at the mean, and its derivatives there.</summary>
    private (Vector<double> Value, Matrix<double> Jacobian) Linearize(
        Func<Vector<Dual>, Vector<Dual>> f, string name)
    {
        ArgumentNullException.ThrowIfNull(f, name);

        var value = Jacobian.ValueAt(f, _mean);
        var jacobian = Jacobian.At(f, _mean);
        if (!value.ToArray().All(double.IsFinite) || !double.IsFinite(jacobian.FrobeniusNorm))
            throw new CalculationException($"{name} or its derivatives are not finite at {_mean}");

        return (value, jacobian);
    }

    /// <summary>Checks the first readings, as many as the state has values: a vague start spoils only those.</summary>
    private void CheckStart(double expectedVariance, double variance, int i)
    {
        // later on, a variance can be large after a gap in the readings, and that loses nothing
        if (_valuesRead + i < _mean.Length && expectedVariance > LargestRatio * variance)
            throw new CalculationException(
                $"The start expects reading[{i}] with a variance of {expectedVariance}, so far above its own of " +
                $"{variance} that rounding would spoil the answer. Start at the first reading, with a smaller " +
                "covariance");
    }

    private static void CheckCovariance(Matrix<double> covariance, int size, string name)
    {
        ArgumentNullException.ThrowIfNull(covariance, name);
        CheckSquare(covariance, size, name);
        CheckFinite(covariance, name);
        CheckSymmetric(covariance, name);

        // this throws if no values can vary like that. The halves may differ by rounding, so judge the lower one
        _ = new MultivariateNormal(new double[size], Matrix<double>.CreateSymmetric(size, (i, j) => covariance[i, j]));
    }
}
