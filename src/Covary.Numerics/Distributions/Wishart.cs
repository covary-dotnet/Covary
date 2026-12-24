using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// How the covariance of a sample varies from one sample to the next. For $n$ points from a
/// <see cref="MultivariateNormal"/> with the covariance $\Sigma$, and a sample covariance $S$, $(n - 1) S$ is a Wishart
/// with $n - 1$ degrees of freedom and the scale $\Sigma$. If the two halves of a matrix differ by rounding, it takes
/// their mean, as MultivariateNormal does.
/// </summary>
/// <remarks>
/// With one row, it is a <see cref="ChiSquared"/> times the variance. The parameters are those of SciPy. Some books,
/// and the programs BUGS and JAGS, ask for the inverse of this scale, so compare the mean: here it is $\nu V$, for
/// $\nu$ degrees of freedom and a scale $V$. For the posterior of an unknown covariance, use an
/// <see cref="InverseWishart"/>.
/// </remarks>
public sealed class Wishart
{
    private readonly double _degreesOfFreedom;
    private readonly Matrix<double> _scale;
    private readonly Cholesky<double> _root;

    /// <param name="degreesOfFreedom">
    /// Above $p - 1$, for a scale with $p$ rows. With fewer points, every draw would be singular, and close to $p - 1$
    /// many are, apart from rounding. It need not be whole.
    /// </param>
    /// <param name="scale">The covariance of the points, symmetric and positive definite.</param>
    /// <exception cref="CalculationException">
    /// The scale is not positive definite, or so close to singular that rounding can change an answer by a tenth or
    /// more, as in <see cref="Cholesky{T}"/>.
    /// </exception>
    public Wishart(double degreesOfFreedom, Matrix<double> scale)
    {
        _scale = MeanOfHalves(scale, nameof(scale));
        _root = Cholesky<double>.Factorize(_scale, nameof(scale));
        CheckDegrees(degreesOfFreedom, scale.Rows, nameof(degreesOfFreedom));

        _degreesOfFreedom = degreesOfFreedom;
    }

    /// <summary>The mean, $\nu V$.</summary>
    public Matrix<double> Mean => _degreesOfFreedom * _scale;

    /// <summary>The log of the density at $x$, spread over the entries on and below its diagonal.</summary>
    /// <param name="x">Symmetric and positive definite, with the size of the scale.</param>
    /// <exception cref="CalculationException">
    /// $x$ is not positive definite, or too close to singular, as for the scale.
    /// </exception>
    public double LogDensity(Matrix<double> x)
    {
        CheckSquare(x, _scale.Rows, nameof(x));

        return LogDensity(_degreesOfFreedom, _root, Cholesky<double>.Factorize(MeanOfHalves(x, nameof(x)), nameof(x)));
    }

    /// <summary>Draws a symmetric matrix.</summary>
    public Matrix<double> Sample(Random random)
    {
        var root = _root.Lower * SampleRoot(random, _degreesOfFreedom, _scale.Rows);

        return root * root.Transpose();
    }

    /// <summary>Draws a lower triangular A, where L * A * A^T * L^T is a Wishart with the scale L * L^T.</summary>
    internal static Matrix<double> SampleRoot(Random random, double degreesOfFreedom, int size)
    {
        // for v points, the columns of L * Z, where scale = L * L^T and Z is standard normal, it is L * Z * Z^T * L^T
        // rotating the rows of Z leaves Z * Z^T as it is, so turn Z into a lower triangular A
        // the first row turns onto one axis, and its squared length is a ChiSquared(v). Along that axis the second row
        // is still a standard normal, and the rest of its squared length is a ChiSquared(v - 1), and so on
        // this is the Bartlett decomposition, L * A * A^T * L^T. It does not need a whole v
        var a = new Matrix<double>(size, size);
        for (var i = 0; i < size; i++)
        {
            a[i, i] = Math.Sqrt(new ChiSquared(degreesOfFreedom - i).Sample(random));
            for (var j = 0; j < i; j++) a[i, j] = Normal.Standard.Sample(random);
        }

        return a;
    }

    /// <summary>The log of the density at x, from the factors of the scale and of x.</summary>
    internal static double LogDensity(double degreesOfFreedom, Cholesky<double> scale, Cholesky<double> x)
    {
        // Sample makes x = (L * A) * (L * A)^T, so L * A is the factor of x, and A = L^-1 * that factor
        // the entries of A are independent, so their densities multiply. Those of a_{i,i} are in terms of its square
        var a = scale.SolveLower(x.Lower);
        var size = a.Rows;

        // from A to A * A^T, volumes grow by the product of 2 * a_{i,i}^(size - i), and one 2 * a_{i,i} of that is
        // the step to the square. Then L stretches them by det(L)^(size + 1) = det(scale)^((size + 1) / 2)
        var logDensity = -(size + 1) / 2.0 * scale.LogDeterminant;
        for (var i = 0; i < size; i++)
        {
            logDensity += new ChiSquared(degreesOfFreedom - i).LogDensity(a[i, i] * a[i, i]);
            logDensity -= (size - 1 - i) * Math.Log(a[i, i]);
            for (var j = 0; j < i; j++) logDensity += Normal.Standard.LogDensity(a[i, j]);
        }

        return logDensity;
    }

    internal static void CheckDegrees(double degreesOfFreedom, int size, string name)
    {
        if (!(degreesOfFreedom > size - 1 && double.IsFinite(degreesOfFreedom)))
            throw new ArgumentOutOfRangeException(
                name, degreesOfFreedom, $"{name} must be finite and above {size - 1}, for a scale with {size} rows");
    }
}
