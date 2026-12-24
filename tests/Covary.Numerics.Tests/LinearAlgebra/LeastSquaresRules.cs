using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>
/// The x that brings X * x closest to b leaves a residual at right angles to every column of X. When the columns are
/// almost dependent, rounding can move x a long way, but not this.
/// </summary>
/// <remarks>
/// Neither may refuse here. Both do from a condition number of 4.5e14, where a tenth of the answer can be rounding,
/// and these stay below 2e14.
/// </remarks>
public class LeastSquaresRules
{
    [Fact]
    public void Qr_WhenColumnsAreAlmostDependent_LeavesAResidualAtRightAngles() =>
        Property.ForAll(DependentColumns.Draw(halvings: 42), problem =>
        {
            Property.Cover(problem.Own < 1e-6, 30, "almost singular");
            Property.Cover(problem.Answer.Length >= 20, 10, "20 variables or more");
            var x = Matrix<double>.From(problem.X);

            AssertResidualIsAtRightAngles(problem, Qr<double>.Factorize(x).SolveClosest(problem.B));
        }).CheckOn(200);

    // the normal equations, X^T * X * x = X^T * b. They square the condition number, so half as many halvings
    [Fact]
    public void Cholesky_WhenColumnsAreAlmostDependent_LeavesAResidualAtRightAngles() =>
        Property.ForAll(DependentColumns.Draw(halvings: 21), Generate.Boolean(), (problem, halvesDiffer) =>
        {
            Property.Cover(problem.Own * problem.Own < 1e-6, 30, "almost singular");
            var x = Matrix<double>.From(problem.X);
            var a = x.Transpose() * x;

            // only the lower half is used, and this difference is too small beside Own^2 to be a reason to refuse
            if (halvesDiffer) MoveUpperHalf(a, 1e-6 * Math.Min(1, problem.Own * problem.Own));

            var right = x.Transpose() * Vector<double>.From(problem.B);
            AssertResidualIsAtRightAngles(problem, Cholesky<double>.Factorize(a).Solve(right));
        }).CheckOn(200);

    private static void MoveUpperHalf(Matrix<double> a, double share)
    {
        for (var i = 0; i < a.Rows; i++)
        {
            for (var j = i + 1; j < a.Columns; j++) a[i, j] *= 1 + share;
        }
    }

    private static void AssertResidualIsAtRightAngles(DependentColumns problem, Vector<double> answer)
    {
        var (x, b) = (Matrix<double>.From(problem.X), Vector<double>.From(problem.B));
        var residual = b - x * answer;

        // rounding is a share of the terms of b - X * x. Measure those with the known answer: a wrong one can be huge
        var lengths = Vector<double>.Create(x.Columns, j => x.Column(j).Norm);
        var size = b.Norm + problem.Answer.Select((known, j) => lengths[j] * Math.Abs(known)).Sum();
        var room = 1e-15 * x.Columns * size;

        for (var j = 0; j < x.Columns; j++)
        {
            Assert.InRange(x.Column(j).Dot(residual) / lengths[j], -room, room);
        }
    }
}
