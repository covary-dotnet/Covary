using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class LinearSystemKnownFaults
{
    // L * D * L^T in small whole numbers, with one 0 in D. Nothing in A is rounded, but the factors grow from row to
    // row, and Solve estimates the error too low. With fewer than 45 rows, all of these are refused
    [Fact]
    public void Lu_WhenFactorsGrowAndAIsSingular_Refuses() =>
        Property.ForAll(Generate.Between(45, 60), Generate.Between(0, 44), (size, zeroAt) =>
        {
            int[] below = [0, -1, -3];
            var a = new KnownFactors(
                size, IsSymmetric: true, PairsSwapped: false, LowerPower: 0, below, Below: 2, below, Above: 2,
                Pivots: [2, 3, 3, 2], zeroAt, Weak: 0, Units: [0]).A();
            double[] b = [.. Enumerable.Range(0, size).Select(i => new[] { 2.0, 1, -8, 5, -8, -4 }[i % 6])];

            Assert.Throws<CalculationException>(() => Lu<double>.Factorize(a).Solve(b));
        }).CountAtNight(usual: 0.13);
}
