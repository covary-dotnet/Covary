using Covary.Numerics.LinearAlgebra;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>
/// How far the two halves of a symmetric matrix may differ. The matrices are [1, 0.5 + d; 0.5, 1], with the values 1.5
/// and 0.5 for the lower half, and [0, 1 + d; 1, 0] with 1 and -1.
/// </summary>
public class SymmetryLimitTests
{
    private static readonly double[] Units = [1.0 / (1 << 20), 1, 1 << 20];

    [Fact]
    public void Factorize_WhenTheHalvesOfACovarianceDiffer_AllowsAThirdOfTheDigits()
    {
        // the cube root of epsilon is 6.06e-6 for a double and 4.9e-3 for a float, as a share of the standard
        // deviations, which are 1 here
        foreach (var unit in Units)
        {
            AssertLimit<double>(unit, 5.9e-6, 6.2e-6);
            AssertLimit<float>(unit, 4.8e-3, 5.0e-3);
        }

        static void AssertLimit<T>(double unit, double inside, double outside)
            where T : System.Numerics.IFloatingPointIeee754<T>
        {
            var (close, far) = (Covariance<T>(unit, inside), Covariance<T>(unit, outside));
            var identity = Matrix<T>.Identity(2);
            var b = Vector<T>.From([T.CreateChecked(1.5 * unit), T.CreateChecked(1.5 * unit)]);

            // the values and x = [1, 1] are those of the lower half, and SparseCholesky puts x back into both halves,
            // which moves it by 4 / 3 of the difference. The generalized values of I and a are 1 over those of a
            AssertNear(1.5 * unit, SymmetricEigen<T>.Factorize(close).Values[0], 1e-6);
            AssertNear(0.5 * unit, SymmetricEigen<T>.Factorize(close).Values[1], 1e-6);
            AssertNear(1.5 * unit, GeneralizedSymmetricEigen<T>.Factorize(close, identity).Values[0], 1e-6);
            AssertNear(2 / unit, GeneralizedSymmetricEigen<T>.Factorize(identity, close).Values[0], 1e-6);
            AssertNear(1, Cholesky<T>.Factorize(close).Solve(b)[0], 1e-6);
            AssertNear(1, SparseCholesky<T>.Factorize(Sparse(close)).Solve(b)[0], 1.5 * inside);

            AssertNotSymmetric(() => SymmetricEigen<T>.Factorize(far));
            AssertNotSymmetric(() => GeneralizedSymmetricEigen<T>.Factorize(far, identity));
            AssertNotSymmetric(() => GeneralizedSymmetricEigen<T>.Factorize(identity, far));
            AssertNotSymmetric(() => Cholesky<T>.Factorize(far));
            AssertNotSymmetric(() => SparseCholesky<T>.Factorize(Sparse(far)));
        }
    }

    [Fact]
    public void Factorize_WhenTheDiagonalIsZero_ComparesTheHalvesWithTheLargestEntry()
    {
        // 5000 * epsilon is 1.11e-12 for a double and 6.0e-4 for a float
        foreach (var unit in Units)
        {
            AssertLimit<double>(unit, 1.0e-12, 1.2e-12);
            AssertLimit<float>(unit, 5.8e-4, 6.1e-4);

            AssertNear(unit, HermitianEigen.Factorize(ToComplex(Swap<double>(unit, 0.9e-12))).Values[0], 1e-14);
            AssertNotSymmetric(() => HermitianEigen.Factorize(ToComplex(Swap<double>(unit, 1.1e-12))));
        }

        static void AssertLimit<T>(double unit, double inside, double outside)
            where T : System.Numerics.IFloatingPointIeee754<T>
        {
            var (close, far) = (Swap<T>(unit, inside), Swap<T>(unit, outside));
            var identity = Matrix<T>.Identity(2);

            AssertNear(unit, SymmetricEigen<T>.Factorize(close).Values[0], 1e-6);
            AssertNear(-unit, GeneralizedSymmetricEigen<T>.Factorize(close, identity).Values[1], 1e-6);

            AssertNotSymmetric(() => SymmetricEigen<T>.Factorize(far));
            AssertNotSymmetric(() => GeneralizedSymmetricEigen<T>.Factorize(far, identity));
        }

        static Matrix<Complex> ToComplex(Matrix<double> a) => Matrix<Complex>.Create(2, 2, (i, j) => a[i, j]);
    }

    [Fact]
    public void Factorize_WhenAHermitianMatrixIsACovariance_AllowsAThirdOfTheDigits()
    {
        // [1, -i / 2; i / 2, 1] has the values 1.5 and 0.5 too, and here the error is in the real part
        foreach (var unit in Units)
        {
            AssertNear(1.5 * unit, HermitianEigen.Factorize(WithError(5.9e-6)).Values[0], 1e-14);
            AssertNotSymmetric(() => HermitianEigen.Factorize(WithError(6.2e-6)));

            Matrix<Complex> WithError(double d) => Matrix<Complex>.From(
                [[unit, new Complex(d * unit, -0.5 * unit)], [new Complex(0, 0.5 * unit), unit]]);
        }
    }

    [Fact]
    public void Factorize_WhenAnEntryIsLittleMoreThanRounding_StillUsesIt()
    {
        // [1, t; t, 1] has the values 1 + t and 1 - t, along [1, 1] and [1, -1], however small t is. Here t is 32
        // epsilon. Taken for 0, it would leave two equal values
        var t = Math.Pow(2, -47);
        foreach (var unit in Units)
        {
            var a = Matrix<double>.From([[unit, t * unit], [t * unit, unit]]);
            var real = SymmetricEigen<double>.Factorize(a);
            var complex = HermitianEigen.Factorize(Matrix<Complex>.Create(2, 2, (i, j) => a[i, j]));

            foreach (var values in new[] { real.Values, complex.Values })
            {
                AssertNear(2 * t * unit, values[0] - values[1], 0.1);
            }

            AssertNear(Math.Sqrt(0.5), real.Vectors[0, 0], 0.1);
            AssertNear(Math.Sqrt(0.5), complex.Vectors[0, 0].Real, 0.1);
        }
    }

    [Fact]
    public void PivotedCholesky_WhenTheToleranceIsZero_AllowsTenEpsilonOfTheLargestEntry()
    {
        // 10 * epsilon is 2.2e-15, or 20 of the gaps between doubles near 0.5
        foreach (var unit in Units)
        {
            Assert.Equal(2, PivotedCholesky<double>.Factorize(Covariance<double>(unit, 2.0e-15), 0).Rank);
            AssertNotSymmetric(() => PivotedCholesky<double>.Factorize(Covariance<double>(unit, 2.5e-15), 0));

            // and otherwise the tolerance itself
            Assert.Equal(2, PivotedCholesky<double>.Factorize(Covariance<double>(unit, 0.9e-9), 1e-9 * unit).Rank);
            AssertNotSymmetric(
                () => PivotedCholesky<double>.Factorize(Covariance<double>(unit, 1.1e-9), 1e-9 * unit));
        }
    }

    [Fact]
    public void MeanOfHalves_WhenTheyDiffer_AllowsHalfOfTheDigits()
    {
        // root(epsilon) is 1.49e-8 of the standard deviations. MultivariateNormal and the Wishart types use the mean
        foreach (var unit in Units)
        {
            var mean = MatrixChecks.MeanOfHalves(Covariance<double>(unit, 1.4e-8), "a");
            AssertNear((0.5 + 0.7e-8) * unit, mean[0, 1], 1e-15);
            Assert.Equal(mean[0, 1], mean[1, 0]);

            AssertNotSymmetric(() => MatrixChecks.MeanOfHalves(Covariance<double>(unit, 1.6e-8), "a"));
        }
    }

    private static Matrix<T> Covariance<T>(double unit, double d) where T : System.Numerics.IFloatingPointIeee754<T> =>
        Matrix<T>.Create(2, 2, (i, j) => T.CreateChecked(unit * (i == j ? 1 : i < j ? 0.5 + d : 0.5)));

    private static Matrix<T> Swap<T>(double unit, double d) where T : System.Numerics.IFloatingPointIeee754<T> =>
        Matrix<T>.Create(2, 2, (i, j) => T.CreateChecked(unit * (i == j ? 0 : i < j ? 1 + d : 1)));

    private static SparseMatrix<T> Sparse<T>(Matrix<T> a) where T : System.Numerics.IFloatingPointIeee754<T> =>
        SparseMatrix<T>.Create(2, 2, [(0, 0, a[0, 0]), (0, 1, a[0, 1]), (1, 0, a[1, 0]), (1, 1, a[1, 1])]);

    private static void AssertNear<T>(double expected, T actual, double share)
        where T : System.Numerics.IFloatingPointIeee754<T>
    {
        var value = double.CreateChecked(actual);
        Assert.True(Math.Abs(value - expected) <= share * Math.Abs(expected), $"{value:R}, and not {expected:R}");
    }

    private static void AssertNotSymmetric(Action action)
    {
        // the message names both entries, so that the reader can compare them
        var error = Assert.Throws<ArgumentException>(action);
        Assert.Matches(@"not (symmetric|Hermitian): entry \(\d, \d\) is .*, but \(\d, \d\) is ", error.Message);
    }
}
