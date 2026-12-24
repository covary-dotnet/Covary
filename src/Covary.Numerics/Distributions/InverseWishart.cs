using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A covariance matrix $\Sigma$ that is not known exactly, such as that of a <see cref="MultivariateNormal"/> after
/// seeing some points. Its inverse $\Sigma^{-1}$ is a <see cref="Wishart"/> with the inverse of the scale. If the two
/// halves of a matrix differ by rounding, it takes their mean, as MultivariateNormal does.
/// </summary>
/// <remarks>
/// From a prior with $\nu$ degrees of freedom and the scale $\Psi$, $n$ points $x_i$ with a known mean $\mu$ give the
/// posterior with $\nu + n$ and $\Psi + \sum_i (x_i - \mu)(x_i - \mu)^T$. If nothing is known about the mean, use the
/// average of the points, and $\nu + n - 1$. The parameters are those of SciPy. Books differ, so compare the mean: here
/// it is $\Psi / (\nu - p - 1)$, for $p$ rows.
/// </remarks>
public sealed class InverseWishart
{
    private readonly double _degreesOfFreedom;
    private readonly Matrix<double> _scale;
    private readonly Cholesky<double> _root;

    /// <param name="degreesOfFreedom">
    /// Above $p - 1$, for a scale with $p$ rows. A larger one keeps the draws closer to the mean.
    /// </param>
    /// <param name="scale">Symmetric and positive definite.</param>
    /// <exception cref="CalculationException">
    /// The scale is not positive definite, or so close to singular that rounding can change an answer by a tenth or
    /// more, as in <see cref="Cholesky{T}"/>.
    /// </exception>
    public InverseWishart(double degreesOfFreedom, Matrix<double> scale)
    {
        _scale = MeanOfHalves(scale, nameof(scale));
        _root = Cholesky<double>.Factorize(_scale, nameof(scale));
        Wishart.CheckDegrees(degreesOfFreedom, scale.Rows, nameof(degreesOfFreedom));

        _degreesOfFreedom = degreesOfFreedom;
    }

    /// <summary>
    /// Up to $p + 1$ degrees of freedom, for $p$ rows, the variances have an infinite mean and the covariances have
    /// none, which is NaN.
    /// </summary>
    public Matrix<double> Mean
    {
        get
        {
            var size = _scale.Rows;
            if (_degreesOfFreedom > size + 1) return _scale / (_degreesOfFreedom - size - 1);

            return Matrix<double>.Create(size, size, (i, j) => i == j ? double.PositiveInfinity : double.NaN);
        }
    }

    /// <summary>The log of the density at $x$, spread over the entries on and below its diagonal.</summary>
    /// <param name="x">Symmetric and positive definite, with the size of the scale.</param>
    /// <exception cref="CalculationException">
    /// $x$ is not positive definite, or too close to singular, as for the scale.
    /// </exception>
    public double LogDensity(Matrix<double> x)
    {
        CheckSquare(x, _scale.Rows, nameof(x));

        // for v degrees of freedom and p rows, both densities have the same constant c:
        // wishart(x; scale) = c * det(x)^((v - p - 1) / 2) / det(scale)^(v / 2) * exp(-trace(scale^-1 * x) / 2)
        // inverse(x; scale) = c * det(scale)^(v / 2) / det(x)^((v + p + 1) / 2) * exp(-trace(x^-1 * scale) / 2)
        // so inverse(x; scale) = wishart(scale; x) * (det(scale) / det(x))^((p + 1) / 2)
        var root = Cholesky<double>.Factorize(MeanOfHalves(x, nameof(x)), nameof(x));

        return Wishart.LogDensity(_degreesOfFreedom, scale: root, x: _root)
            + (x.Rows + 1) / 2.0 * (_root.LogDeterminant - root.LogDeterminant);
    }

    /// <summary>Draws a covariance matrix.</summary>
    public Matrix<double> Sample(Random random)
    {
        // with scale = L * L^T, its inverse has the root L^-T, so X^-1 = L^-T * A * A^T * L^-1, with the A of a Wishart
        // and X = L * A^-T * A^-1 * L^T = Y^T * Y, where A * Y = L^T
        // A is lower triangular, so solve from the top: y_i = (row i of L^T - sum_{k<i}(a_{i,k} * y_k)) / a_{i,i}
        var a = Wishart.SampleRoot(random, _degreesOfFreedom, _scale.Rows);
        var rows = new Vector<double>[a.Rows];
        for (var i = 0; i < rows.Length; i++)
        {
            var row = _root.Lower.Column(i);
            for (var k = 0; k < i; k++) row -= a[i, k] * rows[k];

            rows[i] = row / a[i, i];
        }

        var y = Matrix<double>.Create(rows.Length, rows.Length, (i, j) => rows[i][j]);

        return y.Transpose() * y;
    }
}
