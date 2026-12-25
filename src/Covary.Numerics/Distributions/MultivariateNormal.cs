using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// Several normal values that vary together, $x \sim N(\mu, \Sigma)$, with the means $\mu$ and the covariance matrix
/// $\Sigma$. Some may be fixed, or fully determined by others. If the two halves of the covariance differ by rounding,
/// it takes their mean.
/// </summary>
/// <remarks>
/// Rounding is up to $1.5 \times 10^{-8}$ of the product of the two standard deviations, which is about what the
/// inverse of a matrix with a condition number of $10^8$ can lose. If they differ by more, it throws.
/// </remarks>
public sealed class MultivariateNormal
{
    // the share of a variance that may be ignored. Rounding errors are near 1e-16 of it, and many can add up
    // ignoring that much moves a draw by about root(1e-12), a millionth of a standard deviation
    private const double Tolerance = 1e-12;

    private readonly Vector<double> _mean;
    private readonly Matrix<double> _covariance;

    // value i is divided by _scales[i], and _root is the root of the covariance that this leaves
    private readonly Vector<double> _scales;
    private readonly PivotedCholesky<double> _root;

    // only LogDensity needs this, so it is not worked out until then. It compares each value with its own variance, so
    // units do not matter to it
    // null if rounding leaves some value no variance of its own
    private readonly Lazy<Cholesky<double>?> _cholesky;

    /// <param name="mean">The mean of each value.</param>
    /// <param name="covariance">
    /// A symmetric matrix with one row for each value. Their units may differ. If a subtraction left it, use
    /// <see cref="FromSubtraction"/>.
    /// </param>
    /// <exception cref="CalculationException">
    /// No values can vary like that, as when two variances are 1 and their covariance is 2. Up to $10^{-11}$
    /// of a variance counts as rounding.
    /// </exception>
    public MultivariateNormal(ReadOnlySpan<double> mean, Matrix<double> covariance)
        : this(mean, covariance, covariance.Diagonal())
    {
    }

    private MultivariateNormal(
        ReadOnlySpan<double> mean, Matrix<double> covariance, ReadOnlySpan<double> variancesBefore)
    {
        CheckFinite(mean, nameof(mean));
        CheckSquare(covariance, mean.Length, nameof(covariance));
        CheckFinite(covariance, nameof(covariance));

        if (variancesBefore.Length != mean.Length)
            throw new ArgumentException(
                $"Expected {mean.Length} variances, but got {variancesBefore.Length}", nameof(variancesBefore));
        CheckFinite(variancesBefore, nameof(variancesBefore));

        _mean = Vector<double>.From(mean);

        // a variance of 1e-3 beside one of 1e10 is not rounding error if the two have different units
        // dividing each value by its standard deviation removes the units, and leaves the correlations:
        // correlation_{i,j} = covariance_{i,j} / (deviation_i * deviation_j)
        // after a subtraction, the deviations from before it show how large the rounding errors are
        _scales = StandardDeviations(Vector<double>.From(variancesBefore), covariance);
        _covariance = MeanOfHalves(covariance, nameof(covariance), (i, j) => Tolerance * _scales[i] * _scales[j]);
        var scaled = Matrix<double>.Create(
            covariance.Rows, covariance.Columns, (i, j) => _covariance[i, j] / (_scales[i] * _scales[j]));

        _root = PivotedCholesky<double>.Factorize(scaled, Tolerance, nameof(covariance));
        _cholesky = new(() => Cholesky<double>.TryFactorize(_covariance, out var cholesky) ? cholesky : null);
    }

    /// <summary>
    /// For a covariance that a subtraction left, such as a prior minus what some observations explain. Its rounding
    /// errors can be larger than what is left, so they are judged by the variances from before.
    /// </summary>
    /// <param name="mean">The mean of each value.</param>
    /// <param name="covariance">What the subtraction left: a symmetric matrix with one row for each value.</param>
    /// <param name="variancesBefore">
    /// The variance of each value before the subtraction, such as the 1 if $1 - 0.999999$ left $10^{-6}$. For $x - y$,
    /// pass the larger of $\mathrm{Var}(x)$ and $\mathrm{Var}(y)$. Up to $10^{-12}$ of it counts as rounding, so one
    /// that is far too large can fix a value at its mean.
    /// </param>
    /// <exception cref="CalculationException">
    /// No values can vary like that, as when two variances are 1 and their covariance is 2. Up to $10^{-11}$
    /// of a variance counts as rounding.
    /// </exception>
    public static MultivariateNormal FromSubtraction(
        ReadOnlySpan<double> mean, Matrix<double> covariance, ReadOnlySpan<double> variancesBefore) =>
        new(mean, covariance, variancesBefore);

    /// <summary>
    /// Fits by maximum likelihood, so the covariance divides by $n$: for $n - 1$, multiply it by <c>n / (n - 1.0)</c>.
    /// </summary>
    /// <param name="points">
    /// Independent points, a row for each. With no more rows than columns, or columns with a fixed total such as 100%,
    /// the covariance is singular: you can draw from the fit, but it has no density.
    /// </param>
    /// <exception cref="CalculationException">
    /// The points do not vary by more than rounding, about $10^{-15}$ of their size.
    /// </exception>
    public static MultivariateNormal Fit(Matrix<double> points)
    {
        var n = points.Rows;
        if (n < 2) throw new ArgumentException($"At least two points are required, but got {n}", nameof(points));
        CheckFinite(points, nameof(points));

        var columns = Enumerable.Range(0, points.Columns).Select(j => points.Column(j).ToArray()).ToArray();
        var isFixed = columns
            .Select(column => Rounding.IsOnlyRounding(column.PopulationStandardDeviation(), column.Mean()))
            .ToArray();
        if (!isFixed.Contains(false))
            throw new CalculationException("points do not vary enough to fit a normal distribution");

        // let S be the average of (x - mean) * (x - mean)^T. The log of the product of the densities is
        // -n / 2 * (log(det(covariance)) + trace(covariance^-1 * S)) + a constant, as in Normal.Fit for one column
        // any other mean than the average only adds to S, so the average is the most likely, whatever the covariance
        // a determinant is the product of the eigenvalues, and a trace their sum. So for the eigenvalues l of
        // covariance^-1 * S, the log is n / 2 * sum(log(l) - l) + a constant
        // log(l) - l is largest at l = 1, and if every eigenvalue is 1, the covariance is S
        var covariance = Matrix<double>.CreateSymmetric(columns.Length, (i, j) =>
            isFixed[i] || isFixed[j] ? 0 : columns[i].SampleCovariance(columns[j]) * (n - 1) / n);

        return new MultivariateNormal(Vector<double>.Create(columns.Length, j => columns[j].Mean()), covariance);
    }

    /// <summary>A copy of the mean, so changing it does not change the draws.</summary>
    public Vector<double> Mean => Vector<double>.From(_mean);

    /// <summary>A copy of the whole covariance each time, so read it once before a loop.</summary>
    public Matrix<double> Covariance => _covariance.Copy();

    /// <summary>
    /// The log of the density at $x$, which has one value for each entry of the mean. For a nearly singular covariance
    /// it may only be right to about $10^{-4}$, because the covariance itself is rounded. For many points, write
    /// <c>points.Sum(p => normal.LogDensity(p))</c>.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The covariance is singular: some values are fixed or determined by others, to within $10^{-12}$ of their
    /// variance.
    /// </exception>
    public double LogDensity(ReadOnlySpan<double> x)
    {
        var n = _mean.Length;
        if (x.Length != n)
            throw new ArgumentException($"Expected {n} values, but got {x.Length}", nameof(x));
        CheckFinite(x, nameof(x));

        // two values that are always equal only land on a line, which has no area to spread the probability over
        // the rank says so. After a subtraction, _cholesky cannot tell a variance of 1e-17 that is only rounding from a
        // real one
        if (_root.Rank < n || _cholesky.Value is not { } cholesky)
            throw new CalculationException(
                "The covariance is singular: some values are fixed or determined by others");

        // x = mean + L * z, where L * L^T = covariance and, as in Sample, z holds independent standard normals
        // the log densities of independent values add up, so for z it is -(z^T * z + n * log(2 * pi)) / 2
        // where z^T * z is the squared Mahalanobis distance of x from the mean
        // L stretches every area by det(L) = root(det(covariance)), and spreading out divides the density by that
        var z = cholesky.SolveLower(Vector<double>.From(x) - _mean);

        return -0.5 * (z.SquaredNorm + n * Math.Log(2 * Math.PI) + cholesky.LogDeterminant);
    }

    /// <summary>Draws one value for each entry of the mean, in the same order.</summary>
    public Vector<double> Sample(Random random)
    {
        // sample = mean + scales * (R * z), where R * R^T = scaled and z holds independent standard normal draws
        // z has covariance I, because its values are independent with a variance of 1
        // the covariance of R * z is the average of (R * z) * (R * z)^T, which is R * I * R^T = scaled
        // multiplying value i by scale_i multiplies entry (i, j) by scale_i * scale_j, which gives the covariance back
        var z = Vector<double>.Create(_root.Rank, _ => Normal.Standard.Sample(random));

        return _mean + _scales.PointwiseMultiply(_root.Multiply(z));
    }

    /// <summary>The root of each variance, or 1 for a value that is fixed.</summary>
    private static Vector<double> StandardDeviations(Vector<double> variances, Matrix<double> covariance)
    {
        for (var i = 0; i < variances.Length; i++)
        {
            // |covariance_{i,j}| <= deviation_i * deviation_j, so a value with no variance has only zeros in its row
            if (variances[i] < 0 || (variances[i] == 0 && covariance.Row(i).ContainsAnyExcept(0)))
                throw new CalculationException(
                    $"Matrix is not a covariance: value {i} has a variance of {variances[i]}, but a variance must be " +
                    "above 0, or 0 in a row of zeros. If this is only rounding from a subtraction, pass the " +
                    "variances from before it to MultivariateNormal.FromSubtraction");
        }

        return Vector<double>.Create(variances.Length, i => variances[i] == 0 ? 1 : Math.Sqrt(variances[i]));
    }
}
