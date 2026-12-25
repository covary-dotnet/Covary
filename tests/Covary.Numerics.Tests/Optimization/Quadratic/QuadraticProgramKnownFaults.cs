using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Tests;
using QuickCheck;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

public class QuadraticProgramKnownFaults
{
    // #144: all in cash is the least risk, and the search goes round over shares of 1e-20 of the money
    [Fact]
    public void Minimize_WhenCashHasNoRiskAndJustPaysTheReturnAskedFor_FindsTheLeastRisk() =>
        Property.ForAll(RealProgram.CashThatJustPays, program =>
            QuadraticAssert.IsLowestToElevenDigits(program, reach: program.Upper.Max())).CountAtNight(usual: 0.025);

    // #175: (a . x)^2 / 2 is 0 wherever the terms cancel, and only the cost of the last input says where to go
    [Fact]
    public void Minimize_WhenACostIsSmallBesideTermsThatCancel_StillLowersIt() =>
        Property.ForAll(
            Generate.Between(1, 9).Array(2, 2), Generate.Between(1, 9), Generate.Between(7, 10),
            (factors, cost, power) =>
            {
                // the least (px + qy - z)^2 / 2 - cost / 1000 * z, where x + z is at most size. With x = 0 and
                // y = size / q, z is size, and it cannot be more
                var size = Math.Pow(10, power);
                double[] a = [factors[0], factors[1], -1];
                var program = QuadraticProgram.Minimize(
                    Matrix<double>.CreateSymmetric(3, (i, j) => a[i] * a[j]), [0, 0, -cost / 1000.0],
                    [AtMost([1, 0, 1], size)], lower: [0, 0, 0], upper: [size, size, size]);

                Assert.Equal(-cost / 1000.0 * size, program.Value, 1e-6 * cost / 1000.0 * size);
            }).CountAtNight(usual: 0.5);
}
