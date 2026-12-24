using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization;

public class SimplexTableTests
{
    [Theory]
    [InlineData(1e-16, true)]
    [InlineData(1e-14, false)]
    public void Refine_WhenAnInputShouldBe0_AllowsTheRoundingOfTheLargest(double y, bool isKept)
    {
        // x is 1, and the only constraint is that y is at most 0. Rounding beside 1 is about 1e-16
        var rows = Matrix<double>.From([[0, 1], [1, 1]]);
        var table = new SimplexTable(rows, low: [1, -1, -1], high: [1, 1, 0], bends: []);
        table.Values[1] = y;

        Assert.Equal(isKept, table.Refine());
    }
}
