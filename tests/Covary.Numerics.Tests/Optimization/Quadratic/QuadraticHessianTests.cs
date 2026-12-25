using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>Which hessians are taken, and which bend down.</summary>
public class QuadraticHessianTests
{
    private const double Infinity = double.PositiveInfinity;

    [Theory]
    [InlineData(2, 1e-6)]
    [InlineData(2, 1)]
    [InlineData(2, 1e6)]
    [InlineData(10, 1)]
    [InlineData(30, 1e-6)]
    [InlineData(30, 1e6)]
    [InlineData(100, 1)]
    public void Minimize_WhenTheHessianBendsDown_IsRefusedFromTheRoundingOn(int inputs, double size)
    {
        // I - (1 + e) * u * u^T for a direction u of length 1 has the eigenvalue -e along u, and 1 across it. Down to
        // -1e-14 of the diagonal that is what adding up squares can leave. -1e-11 is not, or -1e-10 beyond 30 inputs
        foreach (var bend in new[] { 0, 1e-16, 1e-14 })
            QuadraticAssert.Solves(With(bend), bendRoom: 1e-14 * (inputs + 10));
        foreach (var bend in new[] { inputs <= 30 ? 1e-11 : 1e-10, 1e-6, 0.5 })
        {
            var error = Assert.Throws<CalculationException>(() => With(bend).Minimize());
            Assert.StartsWith("The value bends down in some direction", error.Message);
        }

        QuadraticCase With(double bend)
        {
            // all entries of u are the same, but for their signs. A unit for each input changes no sign of a bend
            double Beside(int i, int j) => -(1 + bend) / inputs * ((i + j) % 2 == 0 ? 1 : -1);
            double Unit(int i) => Math.ScaleB(1, i % 7 - 3);
            var diagonal = 1 - ((1 + bend) / inputs);
            return new(
                [.. Enumerable.Range(0, inputs).Select(i => Enumerable.Range(0, inputs).Select(j =>
                    size * (i == j ? 1 : Beside(i, j) / diagonal) * Unit(i) * Unit(j)).ToArray())],
                [.. Enumerable.Range(0, inputs).Select(i => size * Unit(i) * (1 - i % 3))], [], new double[inputs],
                [.. Enumerable.Range(0, inputs).Select(i => 2 / Unit(i))]);
        }
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(1, 40)]
    [InlineData(5, 40)]
    [InlineData(39, 40)]
    [InlineData(60, 40)]
    public void Minimize_ForSquaresOfAnyRank_IsNeverRefused(int rows, int inputs)
    {
        // F^T F worked out in doubles, where F has a unit for each column. It bends down nowhere, but for its rounding
        for (var seed = 0; seed < 4; seed++)
        {
            var random = new Random(seed);
            double[] units = [.. Enumerable.Range(0, inputs).Select(_ => Math.Pow(10, random.Next(-3, 4)))];
            var f = Matrix<double>.Create(rows, inputs, (_, j) => (random.NextDouble() - 0.5) / units[j]);
            var hessian = f.Transpose() * f;
            double[][] entries = [.. Enumerable.Range(0, inputs).Select(i => hessian.Row(i).ToArray())];

            QuadraticAssert.Solves(new(
                entries, new double[inputs],
                [new Row([.. units.Select(unit => 1 / unit)], 1, 1)], new double[inputs], units),
                bendRoom: 1e-14 * (inputs + 10));
        }
    }

    [Fact]
    public void Minimize_WhenABendIsSmallerThanRoundingButExact_StillFollowsIt()
    {
        // (x + y)^2 / 2 + d * (y - 1)^2 / 2 is lowest at (-1, 1). For d = 2^-48 the entries 1 and 1 + d are exact, and
        // the difference is all that says where the lowest point is
        var d = Math.ScaleB(1, -48);
        var program = new QuadraticCase([[1, 1], [1, 1 + d]], [0, -d], [], [-9, -9], [9, 9]);

        Assert.Equal([-1, 1], program.Minimize().Position.ToArray(), (a, b) => Math.Abs(a - b) < 1e-12);
    }

    [Fact]
    public void Minimize_WhenItBendsDownByMoreThanRounding_SaysSo()
    {
        // along x = -y the value of x^2 / 2 + (1 + 3e-12) * xy + y^2 / 2 is -3e-12 x^2
        var program = new QuadraticCase([[1, 1 + 3e-12], [1 + 3e-12, 1]], [0, 0], [], [-9, -9], [9, 9]);

        var error = Assert.Throws<CalculationException>(program.Minimize);
        Assert.StartsWith("The value bends down in some direction", error.Message);
    }

    [Fact]
    public void Minimize_WhenADiagonalEntryIsNegativeOrZero_NamesIt()
    {
        AssertBendsDown("hessian[1, 1] is -2", [[1, 0], [0, -2]]);
        AssertBendsDown("hessian[0, 0] is -1E-300", [[-1e-300, 0], [0, 1]]);
        AssertBendsDown("hessian[1, 1] is 0, and the rest of its row is not", [[1, 1e-9], [1e-9, 0]]);

        // a row of zeros is a straight line, and that is allowed
        QuadraticAssert.Solves(new([[1, 0], [0, 0]], [-1, 1], [], [0, 0], [9, 9]));

        static void AssertBendsDown(string message, double[][] hessian)
        {
            var error = Assert.Throws<CalculationException>(
                () => new QuadraticCase(hessian, [0, 0], [], [0, 0], [1, 1]).Minimize());
            Assert.StartsWith("The value bends down in some direction", error.Message);
            Assert.Contains(message, error.Message);
        }
    }

    [Fact]
    public void Minimize_WhenTheHalvesDiffer_AnswersForTheirMean()
    {
        // up to 6e-6 of the diagonal apart. (x - y)^2 / 2 + (x + y) * e, where the mean of the halves is -1 to the last
        // digit, is flat along (1, 1) only for the mean
        foreach (var half in new[] { 1e-9, 1e-6, 2.9e-6 })
        {
            var mean = new QuadraticCase(
                [[1, -1], [-1, 1]], [-3, 1], [new Row([1, 1], -Infinity, 4)], [0, 0], [9, 9]);
            var program = mean with { Hessian = [[1, -1 + half], [-1 - half, 1]] };

            var answer = QuadraticAssert.Solves(program);
            Assert.Equal(QuadraticAssert.Solves(mean).Value, answer.Value, 1e-10);
        }
    }

    [Fact]
    public void Minimize_WhenTheValueHardlyBends_GoesAllTheWay()
    {
        // e * x^2 / 2 - e * x is lowest at 1, however small e is, and only the other input shows how small
        foreach (var e in new[] { 1e-6, 1e-12, 1e-20, 1e-30 })
        {
            var answer = QuadraticAssert.Solves(new([[1, 0], [0, e]], [-1, -e], [], [0, 0], [Infinity, Infinity]));
            Assert.Equal([1, 1], answer.Position.ToArray());
        }
    }
}
