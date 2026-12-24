using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;

namespace Covary.Numerics.Tests.Sampling;

public class LimitsTests
{
    [Theory]
    [InlineData(2, 5, 3)]
    [InlineData(0, double.MaxValue, 1e-5)]
    [InlineData(-1e16, 0, -1e-5)] // measured from -1e16, it would be rounded to 0
    public void FromFree_AfterToFree_GivesTheSameValue(double lower, double upper, double x)
    {
        var limits = Limits.Checked([x], [lower], [upper]);

        // e^-|y| is 6e-314 in the second case, and so small a double has only 10 digits
        Assert.Equal(1, limits.FromFree(limits.ToFree([x]))[0] / x, 1e-9);
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(2, 5)]
    [InlineData(-3, 4)]
    [InlineData(-1e6, 1e-3)]
    public void FromFree_WhenThereAreTwoLimits_IsTheLogisticFunctionBetweenThem(double lower, double upper)
    {
        var limits = Limits.Checked([(lower + upper) / 2], [lower], [upper]);
        var mirrored = Limits.Checked([-(lower + upper) / 2], [-upper], [-lower]);
        var tolerance = 1e-15 * (upper - lower);

        for (var y = -30.0; y <= 30; y += 0.25)
        {
            var x = limits.FromFree([y])[0];

            Assert.Equal(lower + (upper - lower) / (1 + Math.Exp(-y)), x, tolerance);
            Assert.Equal(-x, mirrored.FromFree([-y])[0], tolerance);
        }
    }

    [Theory]
    [InlineData(-1.9e12, 1.9e12, 1, true)]
    [InlineData(-2.1e12, 2.1e12, 1, false)]
    [InlineData(-1.9e9, double.PositiveInfinity, 1e-3, true)]
    [InlineData(-2.1e9, double.PositiveInfinity, 1e-3, false)]
    [InlineData(double.NegativeInfinity, 2.1e9, 1e-3, false)]
    [InlineData(-1e300, 5, 1, true)] // the nearer limit counts
    [InlineData(-5, 1e300, 1, true)]
    [InlineData(double.NegativeInfinity, double.PositiveInfinity, 1e-300, true)]
    public void CheckDistance_WhenASpreadIsBelow5E13OfTheDistance_Throws(
        double lower, double upper, double spread, bool isFine)
    {
        // the first unknown is fine in every case, so an error must name the second
        var limits = Limits.Checked([1, 0], [0, lower], [2, upper]);
        var error = Record.Exception(() => limits.CheckDistance([1, 0], [1, spread]));

        if (isFine) Assert.Null(error);
        else Assert.Contains("initialSpread[1] is ", Assert.IsType<ArgumentException>(error).Message);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(-1)]
    public void EvaluateAt_ForEveryKindOfLimit_HasTheGradientOfItsValue(double side)
    {
        // none, above 2, below 5, and from 2 to 5. A wrong gradient still gives the right draws, but far more slowly
        const double none = double.PositiveInfinity;
        var limits = Limits.Checked([3, 3, 3, 3], lower: [-none, 2, -none, 2], upper: [none, none, 5, 5]);
        static Evaluation<double> LogDensity(Vector<double> x) => new(-x.Dot(x) / 2, -x);

        // the last is nearer to 5, and then to 2
        Vector<double> y = [0.3, -0.4, 0.5, side * 0.6];
        var gradient = limits.EvaluateAt(LogDensity, y).Gradient;

        for (var i = 0; i < y.Length; i++)
        {
            const double distance = 1e-5;
            var (above, below) = (y[..], y[..]);
            above[i] += distance;
            below[i] -= distance;
            var change = limits.EvaluateAt(LogDensity, above).Value - limits.EvaluateAt(LogDensity, below).Value;

            Assert.Equal(change / (2 * distance), gradient[i], 1e-8);
        }
    }
}
