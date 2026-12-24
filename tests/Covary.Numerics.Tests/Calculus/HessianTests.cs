using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Tests.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class HessianTests
{
    [Fact]
    public void At_WhenFunctionHasTwoInputs_MatchesHandWorking()
    {
        // f = x^2 * y + y has the gradient (2 * x * y, x^2 + 1), so its Hessian is [2 * y, 2 * x; 2 * x, 0]
        var hessian = Hessian.At(p => p[0] * p[0] * p[1] + p[1], Vector<double>.From([3, 4]), largestStep: 1);

        MatrixAssertions.AssertClose(Matrix<double>.From([[8, 6], [6, 0]]), hessian, 1e-12);
    }

    [Fact]
    public void At_WhenFunctionIsNotAPolynomial_AgreesWithReferenceValues()
    {
        // expected values are from Python's mpmath, which worked out the derivatives of f with 40 digits
        static Dual F(Vector<Dual> p) =>
            Dual.Exp(p[0] * p[1]) * Dual.Sin(p[2]) + Dual.Log(p[0] + p[2] * p[2]) / p[1];

        var hessian = Hessian.At(F, Vector<double>.From([0.5, 2, 1.5]), largestStep: 0.5);

        MatrixAssertions.AssertClose(Matrix<double>.From([
            [10.7797742817798608, 5.33203590122050891, 0.186220192340702852],
            [5.33203590122050891, 0.930768351935819959, -0.176585447782592882],
            [0.186220192340702852, -0.176585447782592882, -2.94287745474248586]]), hessian, 1e-10);
    }

    [Fact]
    public void At_WhenTheGradientIsWrittenByHand_AgreesWithItsJacobian()
    {
        // Rosenbrock's function, 100 * (y - x^2)^2 + (1 - x)^2. The Jacobian of its gradient has no estimate in it
        static Dual F(Vector<Dual> p) => 100 * Dual.Pow(p[1] - p[0] * p[0], 2) + Dual.Pow(1 - p[0], 2);
        static Vector<Dual> GradientOfF(Vector<Dual> p) => Vector<Dual>.From([
            -400 * p[0] * (p[1] - p[0] * p[0]) - 2 * (1 - p[0]),
            200 * (p[1] - p[0] * p[0])]);

        var point = Vector<double>.From([-1.2, 1]);

        MatrixAssertions.AssertClose(Jacobian.At(GradientOfF, point), Hessian.At(F, point, largestStep: 1), 1e-9);
    }

    [Theory]
    [InlineData(1e3, 1e-3)] // moves x by a millionth, and y by 1
    [InlineData(1e6, 1e6)] // moves x by 1, and y by 1e12. That is only safe because f is a parabola along y
    public void At_WhenInputsAreInVeryDifferentUnits_KeepsItsDigits(double unit, double largestStep)
    {
        // e^x * y + y^2 at x = y = 1, with the first input unit times x and the second y / unit
        var hessian = Hessian.At(p =>
        {
            var (x, y) = (p[0] / unit, p[1] * unit);
            return Dual.Exp(x) * y + y * y;
        }, Vector<double>.From([unit, 1 / unit]), largestStep);

        // d2/dx2 = e * y / unit^2, d2/dxdy = e, d2/dy2 = 2 * unit^2
        Assert.Equal(1, hessian[0, 0] / (Math.E / (unit * unit)), 1e-6);
        Assert.Equal(1, hessian[1, 0] / Math.E, 1e-6);
        Assert.Equal(1, hessian[1, 1] / (2 * unit * unit), 1e-6);
    }

    [Fact]
    public void At_WhenFIsTiny_KeepsItsDigits()
    {
        // an error of 1e-10 would be small beside most functions, but here it is larger than the answer
        var hessian = Hessian.At(
            p => 1e-12 * Dual.Exp(p[0]) * Dual.Sin(3 * p[1]), Vector<double>.From([1, 1]), largestStep: 1);

        // d2/dxdy = 1e-12 * e^x * 3 * cos(3y)
        Assert.Equal(1, hessian[1, 0] / (3e-12 * Math.E * Math.Cos(3)), 1e-6);
    }

    [Fact]
    public void At_WhenALineIsFittedToCentredInputs_FindsTheZero()
    {
        // the squared error of y = a + b * x has the Hessian [2 * n, 2 * sum(x); 2 * sum(x), 2 * sum(x^2)]
        // at the best a and b its gradient is 0, so only rounding error is left where sum(x) = 0
        double[] x = [-0.3, -0.2, -0.1, 0.1, 0.2, 0.3];
        double[] y = [1.13, 1.21, 1.42, 1.57, 1.83, 1.91];
        var fit = LinearRegression.Fit(x, y);

        Dual SquaredError(Vector<Dual> p)
        {
            Dual sum = 0;
            for (var i = 0; i < x.Length; i++) sum += Dual.Pow(y[i] - p[0] - p[1] * x[i], 2);
            return sum;
        }

        var hessian = Hessian.At(SquaredError, Vector<double>.From([fit.Intercept, fit.Slopes[0]]), largestStep: 1);

        // 2 * 6 = 12, and 2 * 2 * (0.09 + 0.04 + 0.01) = 0.56
        MatrixAssertions.AssertClose(Matrix<double>.From([[12, 0], [0, 0.56]]), hessian, 1e-12);
    }

    [Fact]
    public void At_WhenTheDiagonalIsZero_FindsTheOtherEntries()
    {
        var hessian = Hessian.At(p => p[0] * p[1], new Vector<double>(2), largestStep: 1);

        MatrixAssertions.AssertClose(Matrix<double>.From([[0, 1], [1, 0]]), hessian, 1e-12);
    }

    [Fact]
    public void At_WhenTheGradientHasACorner_ThrowsCalculationException()
    {
        // y * |y| has the derivative 2 * |y|, which has a corner at 0
        var error = Assert.Throws<CalculationException>(
            () => Hessian.At(p => p[0] + p[1] * Dual.Abs(p[1]), new Vector<double>(2), largestStep: 1));

        Assert.Contains("Entry (1, 1)", error.Message);

        // |x| * y has the derivative |x| along y, which has a corner as x changes
        var mixed = Assert.Throws<CalculationException>(
            () => Hessian.At(p => Dual.Abs(p[0]) * p[1], new Vector<double>(2), largestStep: 1));

        Assert.Contains("Entry (1, 0)", mixed.Message);
        Assert.Contains("f is the derivative along input 1, and x is input 0", mixed.Message);
    }

    [Fact]
    public void At_WhenRoundingHidesTheCurvature_ThrowsCalculationException()
    {
        // the derivative is 1e9 + 2e-7 * x, and doubles near 1e9 are 1.2e-7 apart
        var error = Assert.Throws<CalculationException>(
            () => Hessian.At(p => 1e9 * p[0] + 1e-7 * p[0] * p[0], Vector<double>.From([0]), largestStep: 2));

        Assert.Contains("Entry (0, 0)", error.Message);
        Assert.Contains("could hide a slope as large as", error.Message);

        // for a plane it does not move at all, and 1 + 2e-7 * x is far enough from rounding
        Assert.Equal(0, Hessian.At(p => 1e9 * p[0], Vector<double>.From([0]), largestStep: 2)[0, 0]);
        Assert.Equal(2e-7, Hessian.At(p => p[0] + 1e-7 * p[0] * p[0], Vector<double>.From([0]), 2)[0, 0], 1e-14);
    }

    [Fact]
    public void At_WhenAnArgumentIsWrong_ThrowsArgumentException()
    {
        var point = Vector<double>.From([1]);

        Assert.Throws<ArgumentNullException>("f", () => Hessian.At(null!, point, 1));
        Assert.Throws<ArgumentException>("point", () => Hessian.At(p => 1, new Vector<double>(0), 1));
        Assert.Throws<ArgumentException>("point", () => Hessian.At(p => p[0], Vector<double>.From([double.NaN]), 1));
        Assert.Throws<ArgumentOutOfRangeException>("largestStep", () => Hessian.At(p => p[0], point, 0));
    }
}
