using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using static Covary.Numerics.Tests.Regression.NistRegression;

namespace Covary.Numerics.Tests.Regression;

/// <summary>
/// The 27 nonlinear regressions that NIST certifies, worked out with 128 bits, about 38 digits:
/// https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml. It gives two starts for each, the first far away.
/// </summary>
public class NistNonlinearTests
{
    // the curve, and how many digits have to agree with NIST's from both starts: those of the parameters, and those of
    // their standard errors. NIST prints 11, and the last one is rounded, so 10 is the most
    // the search stops where rounding hides that another step is better, so the points in another order, or another
    // computer, give a few digits more or less. Each number is what the worst of 200 orders reached, rounded down
    // the standard errors come from the derivatives one step before the answer, so most have a digit or two less
    public static TheoryData<string, Func<double, Vector<Dual>, Dual>, int, int> Curves => new()
    {
        // a gas that settles on a surface, by pressure: the same points with four curves
        { "Misra1a", (x, p) => p[0] * (1 - Dual.Exp(-p[1] * x)), 10, 9 },
        { "Misra1b", (x, p) => p[0] * (1 - Dual.Pow(1 + p[1] * x / 2, -2)), 10, 7 },
        { "Misra1c", (x, p) => p[0] * (1 - Dual.Pow(1 + 2 * p[1] * x, -0.5)), 10, 9 },
        { "Misra1d", (x, p) => p[0] * p[1] * x / (1 + p[1] * x), 10, 9 },

        // ultrasound through metal, by distance
        { "Chwirut1", (x, p) => Dual.Exp(-p[0] * x) / (p[1] + p[2] * x), 8, 8 },
        { "Chwirut2", (x, p) => Dual.Exp(-p[0] * x) / (p[1] + p[2] * x), 8, 7 },

        // three exponentials without noise, where y has 6 digits and then 5. Lanczos1 has a test of its own
        { "Lanczos2", ThreeExponentials, 10, 7 },
        { "Lanczos3", ThreeExponentials, 7, 6 },

        // two peaks on a decaying exponential: apart, touching, and one half over the other
        { "Gauss1", TwoPeaks, 10, 8 },
        { "Gauss2", TwoPeaks, 10, 8 },
        { "Gauss3", TwoPeaks, 10, 7 },

        // the energy from the filament of a lamp, by temperature
        { "DanWood", (x, p) => p[0] * Dual.Pow(x, p[1]), 10, 10 },

        // four parameters that nearly do the same
        { "MGH09", (x, p) => p[0] * (x * x + x * p[1]) / (x * x + x * p[2] + p[3]), 7, 6 },

        // two exponentials that decay almost equally fast
        { "MGH17", (x, p) => p[0] + p[1] * Dual.Exp(-x * p[3]) + p[2] * Dual.Exp(-x * p[4]), 8, 6 },

        // how much copper expands, by temperature, and how fast electrons move in a semiconductor, by density
        { "Hahn1", RatioOfCubics, 9, 8 },
        { "Thurber", RatioOfCubics, 7, 6 },

        // the width of a line under an electron microscope
        { "Kirby2", (x, p) => (p[0] + p[1] * x + p[2] * x * x) / (1 + p[3] * x + p[4] * x * x), 8, 7 },

        // how a pasture and onions grow: slowly, then fast, then slowly again
        { "Rat42", (x, p) => p[0] / (1 + Dual.Exp(p[1] - p[2] * x)), 10, 9 },
        { "Rat43", (x, p) => p[0] / Dual.Pow(1 + Dual.Exp(p[1] - p[2] * x), 1 / p[3]), 7, 7 },

        // the air pressure at Easter Island less that at Darwin, each month: a year, and two cycles of unknown length
        { "ENSO", ThreeCycles, 6, 7 },

        // how much light a filter lets through, by wavelength
        { "Eckerle4", (x, p) => p[0] / p[1] * Dual.Exp(-0.5 * Square((x - p[2]) / p[1])), 10, 9 },

        // the oxygen that bacteria use up in polluted water, after some days
        { "BoxBOD", (x, p) => p[0] * (1 - Dual.Exp(-p[1] * x)), 9, 8 },

        // how the magnetism of a superconductor fades, by the logarithm of time
        { "Bennett5", (x, p) => p[0] * Dual.Pow(p[1] + x, -1 / p[2]), 9, 6 },

        // quantum defects of an atom, by energy
        { "Roszman1", (x, p) => p[0] - p[1] * x - Arctangent(p[2] / (x - p[3])) / Math.PI, 8, 7 }
    };

    [Theory]
    [MemberData(nameof(Curves), DisableDiscoveryEnumeration = true)]
    public void Fit_FromBothStarts_AgreesWithNist(
        string name, Func<double, Vector<Dual>, Dual> curve, int digits, int digitsOfErrors)
    {
        var nist = Read(name);

        Assert.Equal(2, nist.Starts.Length);
        foreach (var start in nist.Starts)
        {
            var fit = NonlinearRegression.Fit(nist.X[0], nist.Y, curve, start);

            AssertCertified(name, nist, fit, digits, digitsOfErrors, digitsOfResiduals: 10);
        }
    }

    [Fact]
    public void Fit_WhenTheResidualsAreOnlyRounding_FindsTheParametersButNotTheNoise()
    {
        // Lanczos1 has no noise. The file has y to 13 digits, and the residuals are what that rounded away, about 9e-14
        // reading y into a double rounds it again, by up to 2e-16. That leaves 3 digits of the residuals and of the
        // standard errors, even if everything after it is exact
        var nist = Read("Lanczos1");

        foreach (var start in nist.Starts)
        {
            var fit = NonlinearRegression.Fit(nist.X[0], nist.Y, ThreeExponentials, start);

            AssertCertified("Lanczos1", nist, fit, digits: 10, digitsOfErrors: 2, digitsOfResiduals: 2);
        }
    }

    [Fact]
    public void Fit_WhenThereAreTwoInputs_AgreesWithNist()
    {
        // Nelson: how well an insulator holds after some weeks at some temperature
        // the curve takes a single x, so give it the number of the point, and look up both inputs there
        var nist = Read("Nelson");
        var (weeks, temperature) = (nist.X[0], nist.X[1]);
        double[] point = [.. Enumerable.Range(0, nist.Y.Length)];

        // log(y) = b1 - b2 * x1 * exp(-b3 * x2)
        double[] logY = [.. nist.Y.Select(y => Math.Log(y))];

        foreach (var start in nist.Starts)
        {
            var fit = NonlinearRegression.Fit(
                point,
                logY,
                (i, p) => p[0] - p[1] * weeks[(int)i] * Dual.Exp(-p[2] * temperature[(int)i]),
                start);

            AssertCertified("Nelson", nist, fit, digits: 8, digitsOfErrors: 6, digitsOfResiduals: 10);
        }
    }

    [Fact]
    public void Fit_WhenGivenMgh10_AgreesWithNistFromTheNearStartAndThrowsFromTheFarOne()
    {
        // the resistance of a thermistor, by temperature
        var nist = Read("MGH10");

        var fit = NonlinearRegression.Fit(nist.X[0], nist.Y, Thermistor, nist.Starts[1]);

        AssertCertified("MGH10", nist, fit, digits: 10, digitsOfErrors: 7, digitsOfResiduals: 10);

        // from [2, 400000, 25000] MINPACK finds the same answer. Covary does not in its 2000 steps, and says so
        // the first parameter falls to 1e-53 on the way, and has to come back to 0.0056 through a long bent valley. The
        // damping of a parameter grows with its largest derivative so far, which is 1e57 there, so the way back is slow
        var error = Assert.Throws<CalculationException>(
            () => NonlinearRegression.Fit(nist.X[0], nist.Y, Thermistor, nist.Starts[0]));
        Assert.Contains("did not converge", error.Message);

        static Dual Thermistor(double x, Vector<Dual> p) => p[0] * Dual.Exp(p[1] / (x + p[2]));
    }

    private static void AssertCertified(
        string name,
        NistRegression nist,
        NonlinearRegression fit,
        int digits,
        int digitsOfErrors,
        int digitsOfResiduals)
    {
        for (var j = 0; j < nist.Coefficients.Length; j++)
        {
            AssertDigits($"{name}, parameter {j}", nist.Coefficients[j], fit.Parameters[j], digits);
            AssertDigits(
                $"{name}, error of parameter {j}",
                nist.StandardErrors[j],
                fit.StandardErrorOfParameter(j),
                digitsOfErrors);
        }

        AssertDigits(
            $"{name}, residuals", nist.ResidualStandardDeviation, fit.ResidualStandardDeviation, digitsOfResiduals);
    }

    // ----- the curves that several sets share, or that need more than one line ------

    private static Dual ThreeExponentials(double x, Vector<Dual> p) =>
        p[0] * Dual.Exp(-p[1] * x) + p[2] * Dual.Exp(-p[3] * x) + p[4] * Dual.Exp(-p[5] * x);

    private static Dual TwoPeaks(double x, Vector<Dual> p) =>
        p[0] * Dual.Exp(-p[1] * x)
        + p[2] * Dual.Exp(-Square((x - p[3]) / p[4]))
        + p[5] * Dual.Exp(-Square((x - p[6]) / p[7]));

    private static Dual RatioOfCubics(double x, Vector<Dual> p) =>
        (p[0] + p[1] * x + p[2] * x * x + p[3] * x * x * x) / (1 + p[4] * x + p[5] * x * x + p[6] * x * x * x);

    private static Dual ThreeCycles(double x, Vector<Dual> p)
    {
        var turns = Math.Tau * x;

        return p[0]
            + p[1] * Math.Cos(turns / 12) + p[2] * Math.Sin(turns / 12)
            + p[4] * Dual.Cos(turns / p[3]) + p[5] * Dual.Sin(turns / p[3])
            + p[7] * Dual.Cos(turns / p[6]) + p[8] * Dual.Sin(turns / p[6]);
    }

    private static Dual Square(Dual x) => x * x;

    // Dual has no arctangent, and its remarks say how to write one: the derivative is x' / (1 + x^2)
    private static Dual Arctangent(Dual x) => new(Math.Atan(x.Value), x.Derivative / (1 + x.Value * x.Value));
}
