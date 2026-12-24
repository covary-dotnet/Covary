using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using static Covary.Numerics.Tests.Regression.NistRegression;

namespace Covary.Numerics.Tests.Regression;

/// <summary>
/// The 11 linear regressions that NIST certifies, worked out with 500 digits:
/// https://www.itl.nist.gov/div898/strd/lls/lls.shtml
/// </summary>
public class NistLinearTests
{
    // the degree of the curve in x, and how many digits have to agree with NIST's: those of the coefficients, and those
    // of their standard errors, the residuals, R^2 and F
    // the points in another order round differently, and so does another computer. Each number is what the worst of 200
    // orders reached, rounded down
    public static TheoryData<string, int, int, int> WithIntercept => new()
    {
        // two ways to measure ozone, and the reading of a load cell
        { "Norris", 1, 12, 13 },
        { "Pontius", 2, 11, 12 },

        // employment in the US, with six inputs that nearly determine each other
        { "Longley", 1, 13, 14 },

        // x goes from -9 to -3, so its ten powers nearly determine each other. Rounding each power to a double leaves 7
        // or 8 digits, even if everything after that is exact
        { "Filip", 10, 7, 7 },

        // 1 + x + x^2 + x^3 + x^4 + x^5 for x from 0 to 20, plus errors, 100 times as large in each set as in the one
        // before. They are orthogonal to the powers, so every coefficient stays 1. The fit measures each power from its
        // mean, and rounding that leaves about 10, 8 and 6 digits, even if everything after it is exact
        { "Wampler3", 5, 9, 13 },
        { "Wampler4", 5, 7, 13 },
        { "Wampler5", 5, 5, 12 }
    };

    [Theory]
    [MemberData(nameof(WithIntercept), DisableDiscoveryEnumeration = true)]
    public void Fit_ForEachCertifiedRegression_AgreesWithNist(
        string name, int degree, int digits, int digitsOfErrors)
    {
        var nist = Read(name);

        var fit = LinearRegression.Fit(Inputs(nist, degree), nist.Y);

        AssertDigits($"{name}, intercept", nist.Coefficients[0], fit.Intercept, digits);
        AssertDigits(
            $"{name}, error of the intercept",
            nist.StandardErrors[0],
            fit.StandardErrorAt(new double[fit.Slopes.Length]),
            digitsOfErrors);

        for (var j = 0; j < fit.Slopes.Length; j++)
        {
            AssertDigits($"{name}, slope {j}", nist.Coefficients[j + 1], fit.Slopes[j], digits);
            AssertDigits(
                $"{name}, error of slope {j}",
                nist.StandardErrors[j + 1],
                fit.StandardErrorOfSlope(j),
                digitsOfErrors);
        }

        AssertDigits(
            $"{name}, residuals", nist.ResidualStandardDeviation, fit.ResidualStandardDeviation, digitsOfErrors);
        AssertDigits($"{name}, R^2", nist.RSquared, fit.RSquared, digitsOfErrors);
        AssertDigits($"{name}, F", nist.F, fit.TestSlopes(..).Statistic, digitsOfErrors);
    }

    [Theory]
    [InlineData("Wampler1", 9)] // 1 + x + x^2 + x^3 + x^4 + x^5
    [InlineData("Wampler2", 12)] // 1 + 0.1x + 0.01x^2 + 0.001x^3 + 0.0001x^4 + 0.00001x^5
    public void Fit_WhenTheCurveGoesThroughEveryPoint_LeavesOnlyRounding(string name, int digits)
    {
        var nist = Read(name);

        var fit = LinearRegression.Fit(Inputs(nist, 5), nist.Y);

        // NIST has 0 for every standard error, so compare them with the coefficients
        var rounding = Math.Pow(10, -digits);
        AssertDigits($"{name}, intercept", nist.Coefficients[0], fit.Intercept, digits);
        Assert.InRange(fit.StandardErrorAt(new double[5]), 0, rounding * nist.Coefficients[0]);
        for (var j = 0; j < 5; j++)
        {
            AssertDigits($"{name}, slope {j}", nist.Coefficients[j + 1], fit.Slopes[j], digits);
            Assert.InRange(fit.StandardErrorOfSlope(j), 0, rounding * nist.Coefficients[j + 1]);
        }

        // a double keeps a y to 1e-16 of its size
        Assert.InRange(fit.ResidualStandardDeviation, 0, 1e-15 * nist.Y.Max());
        Assert.Equal(1, fit.RSquared, 1e-15);

        // NIST has F = infinity, and the remarks of TestSlopes promise an error, as there is no noise to compare with
        Assert.Equal(double.PositiveInfinity, nist.F);
        Assert.Throws<CalculationException>(() => fit.TestSlopes(..));
    }

    [Theory]
    [InlineData("NoInt1")]
    [InlineData("NoInt2")]
    public void Fit_WhenTheLineGoesThroughTheOrigin_AgreesWithNist(string name)
    {
        // LinearRegression always fits an intercept, and its remarks say to use this instead. It has no R^2 and no F,
        // which NIST certifies too
        var nist = Read(name);

        var fit = NonlinearRegression.Fit(nist.X[0], nist.Y, (x, p) => p[0] * x, [1]);

        // NIST prints 15 digits, and the last one is rounded
        AssertDigits($"{name}, slope", nist.Coefficients[0], fit.Parameters[0], 14);
        AssertDigits($"{name}, error of the slope", nist.StandardErrors[0], fit.StandardErrorOfParameter(0), 14);
        AssertDigits($"{name}, residuals", nist.ResidualStandardDeviation, fit.ResidualStandardDeviation, 14);
    }

    /// <summary>The inputs as they are, or the powers of the only one: x, x^2 and so on.</summary>
    private static Matrix<double> Inputs(NistRegression nist, int degree) =>
        degree == 1
            ? Matrix<double>.FromColumns(nist.X)
            : Matrix<double>.Create(nist.Y.Length, degree, (i, j) => Math.Pow(nist.X[0][i], j + 1));
}
