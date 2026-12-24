using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using static Covary.Numerics.Tests.Regression.NistRegression;

namespace Covary.Numerics.Tests.Regression;

/// <summary>
/// The 27 nonlinear regressions that NIST certifies, worked out with 128-bit precision:
/// https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml. It gives two starts for each, the first far away.
/// </summary>
public class NistNonlinearTests
{
    // the curve, and how many digits have to agree with NIST's from both starts: those of the parameters, and those of
    // their standard errors. NIST prints 11 digits, and 9 is the most that is asked here
    // another computer rounds differently, and the search then stops elsewhere. So each number is at least half a digit
    // below the worst of 1,200 trials, with the points in other orders, the last bit of the curve and its derivatives
    // changed, or both
    // the standard errors come from the derivatives one step before the answer, so most have a digit or two less
    public static TheoryData<string, Func<double, Vector<Dual>, Dual>, int, int> Curves => new()
    {
        // a gas that settles on a surface, by pressure: the same points with four curves
        { "Misra1a", (x, p) => p[0] * (1 - Dual.Exp(-p[1] * x)), 9, 7 },
        { "Misra1b", (x, p) => p[0] * (1 - Dual.Pow(1 + p[1] * x / 2, -2)), 9, 7 },
        { "Misra1c", (x, p) => p[0] * (1 - Dual.Pow(1 + 2 * p[1] * x, -0.5)), 9, 7 },
        { "Misra1d", (x, p) => p[0] * p[1] * x / (1 + p[1] * x), 9, 8 },

        // ultrasound through metal, by distance
        { "Chwirut1", (x, p) => Dual.Exp(-p[0] * x) / (p[1] + p[2] * x), 8, 7 },
        { "Chwirut2", (x, p) => Dual.Exp(-p[0] * x) / (p[1] + p[2] * x), 8, 7 },

        // three exponentials without noise, where y has 6 digits and then 5. Lanczos1 has a test of its own
        { "Lanczos2", ThreeExponentials, 9, 6 },
        { "Lanczos3", ThreeExponentials, 7, 5 },

        // two peaks on a decaying exponential: apart, touching, and one half over the other
        { "Gauss1", TwoPeaks, 9, 8 },
        { "Gauss2", TwoPeaks, 9, 7 },
        { "Gauss3", TwoPeaks, 9, 7 },

        // the energy from the filament of a lamp, by temperature
        { "DanWood", (x, p) => p[0] * Dual.Pow(x, p[1]), 9, 8 },

        // four parameters that nearly do the same
        { "MGH09", (x, p) => p[0] * (x * x + x * p[1]) / (x * x + x * p[2] + p[3]), 6, 6 },

        // two exponentials that decay almost equally fast
        { "MGH17", (x, p) => p[0] + p[1] * Dual.Exp(-x * p[3]) + p[2] * Dual.Exp(-x * p[4]), 7, 5 },

        // how much copper expands, by temperature, and how fast electrons move in a semiconductor, by density
        { "Hahn1", RatioOfCubics, 7, 6 },
        { "Thurber", RatioOfCubics, 6, 5 },

        // the width of a line under an electron microscope
        { "Kirby2", (x, p) => (p[0] + p[1] * x + p[2] * x * x) / (1 + p[3] * x + p[4] * x * x), 7, 7 },

        // how a pasture and onions grow: slowly, then fast, then slowly again
        { "Rat42", (x, p) => p[0] / (1 + Dual.Exp(p[1] - p[2] * x)), 9, 7 },
        { "Rat43", (x, p) => p[0] / Dual.Pow(1 + Dual.Exp(p[1] - p[2] * x), 1 / p[3]), 7, 7 },

        // the air pressure at Easter Island less that at Darwin, each month: a year, and two cycles of unknown length
        { "ENSO", ThreeCycles, 5, 6 },

        // how much light a filter lets through, by wavelength
        { "Eckerle4", (x, p) => p[0] / p[1] * Dual.Exp(-0.5 * Square((x - p[2]) / p[1])), 9, 8 },

        // the oxygen that bacteria use up in polluted water, after some days
        { "BoxBOD", (x, p) => p[0] * (1 - Dual.Exp(-p[1] * x)), 8, 7 },

        // how the magnetism of a superconductor fades, by the logarithm of time
        { "Bennett5", (x, p) => p[0] * Dual.Pow(p[1] + x, -1 / p[2]), 9, 6 },

        // quantum defects of an atom, by energy
        { "Roszman1", (x, p) => p[0] - p[1] * x - Arctangent(p[2] / (x - p[3])) / Math.PI, 7, 6 }
    };

    // MGH17 takes 900 steps from its first start, and Bennett5 400 from its second, for 154 points. Both can pass 0.3
    // seconds on a busy computer, and most of that is .NET compiling the search the first time
    [Theory]
    [MemberData(nameof(Curves), DisableDiscoveryEnumeration = true)]
    public void Fit_FromBothStarts_AgreesWithNist(
        string name, Func<double, Vector<Dual>, Dual> curve, int digits, int digitsOfErrors)
    {
        var nist = Read(name);

        foreach (var start in nist.Starts)
        {
            var fit = NonlinearRegression.Fit(nist.X[0], nist.Y, curve, start);

            nist.AssertCertified(fit, digits, digitsOfErrors, digitsOfResiduals: 9);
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

            nist.AssertCertified(fit, digits: 9, digitsOfErrors: 2, digitsOfResiduals: 2);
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

            nist.AssertCertified(fit, digits: 7, digitsOfErrors: 6, digitsOfResiduals: 9);
        }
    }

    [Fact]
    public void Fit_WhenGivenMgh10FromTheNearStart_AgreesWithNist()
    {
        // the resistance of a thermistor, by temperature
        var nist = Read("MGH10");

        var fit = NonlinearRegression.Fit(nist.X[0], nist.Y, Thermistor, nist.Starts[1]);

        nist.AssertCertified(fit, digits: 9, digitsOfErrors: 6, digitsOfResiduals: 9);
    }

    [Fact]
    public void Fit_WhenGivenMgh10FromTheFarStart_ThrowsThoughThereIsAnAnswer()
    {
        // a known weakness: from [2, 400000, 25000] MINPACK finds the certified answer, and Covary does not
        var nist = Read("MGH10");

        var error = Assert.Throws<CalculationException>(
            () => NonlinearRegression.Fit(nist.X[0], nist.Y, Thermistor, nist.Starts[0]));

        // more than the 2000 steps do not cure it, as it fails after 100,000 too. The first parameter falls to 1e-53,
        // and has to come back to 0.0056 through a long bent valley. The damping of a parameter grows with its largest
        // derivative so far, 1e57 there, which holds it back. Without that rule it arrives after about 7,500 steps
        Assert.Contains("did not converge", error.Message);
    }

    // ----- the curves that several sets share, or that need more than one line ------

    private static Dual Thermistor(double x, Vector<Dual> p) => p[0] * Dual.Exp(p[1] / (x + p[2]));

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
