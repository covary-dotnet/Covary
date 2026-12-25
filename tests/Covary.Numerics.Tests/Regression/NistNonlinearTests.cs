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
    // how many digits have to agree with NIST's from both starts: those of the parameters, and those of their standard
    // errors. NIST prints 11 digits, and 9 is the most that is asked here. Lanczos1 has a test of its own
    // another computer rounds differently, and the search then stops elsewhere. So each number is at least half a digit
    // below the worst of 2,100 trials, with the points in other orders, the last bit of the curve and its derivatives
    // changed, or both
    public static TheoryData<string, int, int> Digits => new()
    {
        { "Misra1a", 9, 9 },
        { "Misra1b", 9, 9 },
        { "Misra1c", 9, 9 },
        { "Misra1d", 9, 9 },
        { "Chwirut1", 8, 8 },
        { "Chwirut2", 8, 8 },
        { "Lanczos2", 9, 9 },
        { "Lanczos3", 7, 7 },
        { "Gauss1", 9, 9 },
        { "Gauss2", 9, 9 },
        { "Gauss3", 9, 9 },
        { "DanWood", 9, 9 },
        { "MGH09", 6, 6 },
        { "MGH17", 7, 7 },
        { "Hahn1", 7, 8 },
        { "Thurber", 6, 5 },
        { "Kirby2", 7, 8 },
        { "Rat42", 9, 8 },
        { "Rat43", 7, 7 },
        { "ENSO", 5, 6 },
        { "Eckerle4", 9, 9 },
        { "BoxBOD", 8, 8 },
        { "Bennett5", 9, 9 },
        { "Roszman1", 7, 8 }
    };

    // MGH17 takes 900 steps from its first start, and Bennett5 400 from its second, for 154 points. Both can pass 0.3
    // seconds on a busy computer, and most of that is .NET compiling the search the first time
    [Theory]
    [MemberData(nameof(Digits))]
    public void Fit_FromBothStarts_AgreesWithNist(string name, int digits, int digitsOfErrors)
    {
        var nist = Read(name);

        foreach (var start in nist.Starts)
        {
            var fit = NonlinearRegression.Fit(nist.X[0], nist.Y, NistCurves.ByName[name], start);

            nist.AssertCertified(fit, digits, digitsOfErrors, digitsOfResiduals: 9);
        }
    }

    [Fact]
    public void Fit_WhenTheResidualsAreOnlyRounding_FindsTheParametersButNotTheNoise()
    {
        const string name = "Lanczos1";

        // it has no noise. The file has y to 13 digits, and the residuals are what that rounded away, about 9e-14
        // reading y into a double rounds it again, by up to 2e-16. That leaves 3 digits of the residuals and of the
        // standard errors, even if everything after it is exact
        var nist = Read(name);

        foreach (var start in nist.Starts)
        {
            var fit = NonlinearRegression.Fit(nist.X[0], nist.Y, NistCurves.ByName[name], start);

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

            nist.AssertCertified(fit, digits: 7, digitsOfErrors: 7, digitsOfResiduals: 9);
        }
    }

    [Fact]
    public void Fit_WhenGivenMgh10FromTheNearStart_AgreesWithNist()
    {
        // the resistance of a thermistor, by temperature
        var nist = Read("MGH10");

        var fit = NonlinearRegression.Fit(nist.X[0], nist.Y, NistCurves.ByName["MGH10"], nist.Starts[1]);

        nist.AssertCertified(fit, digits: 9, digitsOfErrors: 9, digitsOfResiduals: 9);
    }

    [Fact]
    public void Fit_WhenGivenMgh10FromTheFarStart_ThrowsThoughThereIsAnAnswer()
    {
        // a known weakness: from [2, 400000, 25000] MINPACK finds the certified answer, and Covary does not
        var nist = Read("MGH10");

        var error = Assert.Throws<CalculationException>(
            () => NonlinearRegression.Fit(nist.X[0], nist.Y, NistCurves.ByName["MGH10"], nist.Starts[0]));

        // more than the 2000 steps do not cure it, as it fails after 100,000 too. The first parameter falls to 1e-53,
        // and has to come back to 0.0056 through a long bent valley. The damping of a parameter grows with its largest
        // derivative so far, 1e57 there, which holds it back. Without that rule it arrives after about 7,500 steps
        Assert.Contains("did not converge", error.Message);
    }
}
