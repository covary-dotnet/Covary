using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Regression;

/// <summary>
/// The curves of NIST's nonlinear regressions, by the name of their file. Nelson is not here, as it has two inputs. The
/// accuracy page of the site fits them too, and compiles this file.
/// </summary>
internal static class NistCurves
{
    public static readonly Dictionary<string, Func<double, Vector<Dual>, Dual>> ByName = new()
    {
        // a gas that settles on a surface, by pressure: the same points with four curves
        ["Misra1a"] = (x, p) => p[0] * (1 - Dual.Exp(-p[1] * x)),
        ["Misra1b"] = (x, p) => p[0] * (1 - Dual.Pow(1 + p[1] * x / 2, -2)),
        ["Misra1c"] = (x, p) => p[0] * (1 - Dual.Pow(1 + 2 * p[1] * x, -0.5)),
        ["Misra1d"] = (x, p) => p[0] * p[1] * x / (1 + p[1] * x),

        // ultrasound through metal, by distance
        ["Chwirut1"] = (x, p) => Dual.Exp(-p[0] * x) / (p[1] + p[2] * x),
        ["Chwirut2"] = (x, p) => Dual.Exp(-p[0] * x) / (p[1] + p[2] * x),

        // three exponentials without noise, where y has 13 digits, then 6 and then 5
        ["Lanczos1"] = ThreeExponentials,
        ["Lanczos2"] = ThreeExponentials,
        ["Lanczos3"] = ThreeExponentials,

        // two peaks on a decaying exponential: apart, touching, and one half over the other
        ["Gauss1"] = TwoPeaks,
        ["Gauss2"] = TwoPeaks,
        ["Gauss3"] = TwoPeaks,

        // the energy from the filament of a lamp, by temperature
        ["DanWood"] = (x, p) => p[0] * Dual.Pow(x, p[1]),

        // four parameters that nearly do the same
        ["MGH09"] = (x, p) => p[0] * (x * x + x * p[1]) / (x * x + x * p[2] + p[3]),

        // the resistance of a thermistor, by temperature
        ["MGH10"] = (x, p) => p[0] * Dual.Exp(p[1] / (x + p[2])),

        // two exponentials that decay almost equally fast
        ["MGH17"] = (x, p) => p[0] + p[1] * Dual.Exp(-x * p[3]) + p[2] * Dual.Exp(-x * p[4]),

        // how much copper expands, by temperature, and how fast electrons move in a semiconductor, by density
        ["Hahn1"] = RatioOfCubics,
        ["Thurber"] = RatioOfCubics,

        // the width of a line under an electron microscope
        ["Kirby2"] = (x, p) => (p[0] + p[1] * x + p[2] * x * x) / (1 + p[3] * x + p[4] * x * x),

        // how a pasture and onions grow: slowly, then fast, then slowly again
        ["Rat42"] = (x, p) => p[0] / (1 + Dual.Exp(p[1] - p[2] * x)),
        ["Rat43"] = (x, p) => p[0] / Dual.Pow(1 + Dual.Exp(p[1] - p[2] * x), 1 / p[3]),

        // the air pressure at Easter Island less that at Darwin, each month: a year, and two cycles of unknown length
        ["ENSO"] = ThreeCycles,

        // how much light a filter lets through, by wavelength
        ["Eckerle4"] = (x, p) => p[0] / p[1] * Dual.Exp(-0.5 * Square((x - p[2]) / p[1])),

        // the oxygen that bacteria use up in polluted water, after some days
        ["BoxBOD"] = (x, p) => p[0] * (1 - Dual.Exp(-p[1] * x)),

        // how the magnetism of a superconductor fades, by the logarithm of time
        ["Bennett5"] = (x, p) => p[0] * Dual.Pow(p[1] + x, -1 / p[2]),

        // quantum defects of an atom, by energy
        ["Roszman1"] = (x, p) => p[0] - p[1] * x - Arctangent(p[2] / (x - p[3])) / Math.PI,
    };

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
