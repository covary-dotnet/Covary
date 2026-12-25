using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization;

public class LinearConstraintTests
{
    [Fact]
    public void Constraints_HaveTheLimitsThatTheirNamesSay()
    {
        Assert.Equal((double.NegativeInfinity, 18), Limits(LinearConstraint.AtMost([3, 2], 18)));
        Assert.Equal((18, double.PositiveInfinity), Limits(LinearConstraint.AtLeast([3, 2], 18)));
        Assert.Equal((18, 18), Limits(LinearConstraint.Exactly([3, 2], 18)));
        Assert.Equal((5, 18), Limits(LinearConstraint.Between([3, 2], 5, 18)));
        Assert.Equal(
            (5, double.PositiveInfinity), Limits(LinearConstraint.Between([3, 2], 5, double.PositiveInfinity)));

        static (double, double) Limits(LinearConstraint constraint) => (constraint.Lower, constraint.Upper);
    }

    [Fact]
    public void Factors_WhenTheCallersArrayChanges_StayTheSame()
    {
        double[] row = [3, 2];
        var constraint = LinearConstraint.AtMost(row, 18);
        row[0] = 100;

        Assert.Equal([3, 2], constraint.Factors.ToArray());
    }

    [Fact]
    public void Constraints_WhenANumberIsNotValid_Throw()
    {
        AssertThrows("At least one value is required", () => LinearConstraint.AtMost([], 1));
        AssertThrows("factors[1] is NaN", () => LinearConstraint.AtMost([1, double.NaN], 1));
        AssertThrows("upper must be finite", () => LinearConstraint.AtMost([1], double.PositiveInfinity));
        AssertThrows("lower must be finite", () => LinearConstraint.AtLeast([1], double.NaN));
        AssertThrows("value must be finite", () => LinearConstraint.Exactly([1], double.NaN));
        AssertThrows("lower is 5, but upper is 3", () => LinearConstraint.Between([1], 5, 3));
        AssertThrows("lower is NaN", () => LinearConstraint.Between([1], double.NaN, 3));
        AssertThrows(
            "lower is ", () => LinearConstraint.Between([1], double.PositiveInfinity, double.PositiveInfinity));
        AssertThrows(
            "lower is ", () => LinearConstraint.Between([1], double.NegativeInfinity, double.NegativeInfinity));

        static void AssertThrows(string message, Func<LinearConstraint> create) =>
            Assert.StartsWith(message, Assert.ThrowsAny<ArgumentException>(create).Message);
    }
}
