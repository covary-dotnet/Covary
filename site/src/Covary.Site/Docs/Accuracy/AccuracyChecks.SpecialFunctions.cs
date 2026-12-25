using Covary.Numerics.SpecialFunctions;

namespace Covary.Site.Docs.Accuracy;

public sealed partial class AccuracyChecks
{
    private IEnumerable<AccuracyCheck> CheckSpecialFunctions()
    {
        yield return CompareWithArb(
            "Special functions",
            "Log of the gamma function, and its first two derivatives",
            "x up to 1,000,000, from 0.001 for the log and from 0.01 for the others. A quarter of the cases are the " +
            "log close to 1 or 2, where it is close to 0.",
            [
                .. Check("GammaFunction.Log", a => GammaFunction.Log(a[0])),
                .. Check("GammaFunction.Log-near-1-and-2", a => GammaFunction.Log(a[0])),
                .. Check("GammaFunction.Digamma", a => GammaFunction.Digamma(a[0])),
                .. Check("GammaFunction.Trigamma", a => GammaFunction.Trigamma(a[0])),
            ]);
        yield return CompareWithArb(
            "Special functions",
            "Incomplete gamma and beta functions",
            "For gamma, shapes a from 0.1 to 100,000, and x from a / 2 to 2a. For beta, shapes from 0.1 to 10,000, " +
            "and x within 3 standard deviations of the mean. 141 cases with an answer below 1e-300 are left out.",
            [
                .. Check("GammaFunction.RegularizedLower", a => GammaFunction.RegularizedLower(a[0], a[1]), cases: 958),
                .. Check("GammaFunction.RegularizedUpper", a => GammaFunction.RegularizedUpper(a[0], a[1]), cases: 901),
                .. Check("BetaFunction.Regularized", a => BetaFunction.Regularized(a[0], a[1], a[2])),
            ]);
        yield return CompareWithArb(
            "Special functions",
            "Error functions, erf and erfc",
            "x up to 5 for erf, and from -3 to 26 for erfc.",
            [
                .. Check("ErrorFunction.Erf", a => ErrorFunction.Erf(a[0])),
                .. Check("ErrorFunction.Erfc", a => ErrorFunction.Erfc(a[0])),
            ]);
        yield return CompareWithArb(
            "Special functions",
            "Bessel functions J, Y, I and K, and the logs of I and K",
            "Orders 0, 1, 2.5, 7 and 20, and x up to 1,000 for J and Y, 500 for I and K, and 10,000 for the logs.",
            [
                .. Check("BesselFunction.J", a => BesselFunction.J(a[0], a[1])),
                .. Check("BesselFunction.Y", a => BesselFunction.Y(a[0], a[1])),
                .. Check("BesselFunction.I", a => BesselFunction.I(a[0], a[1])),
                .. Check("BesselFunction.K", a => BesselFunction.K(a[0], a[1])),
                .. Check("BesselFunction.LogI", a => BesselFunction.LogI(a[0], a[1])),
                .. Check("BesselFunction.LogK", a => BesselFunction.LogK(a[0], a[1])),
            ]);
        yield return CompareWithArb(
            "Special functions",
            "Elliptic integrals, complete and up to an angle",
            "m from 0 to 1 for the complete ones. Up to an angle, m from 0 to 0.999, and angles from 0.01 to 1.57, " +
            "just below pi / 2. Larger angles are not measured.",
            [
                .. Check("EllipticIntegral.K", a => EllipticIntegral.K(a[0])),
                .. Check("EllipticIntegral.E", a => EllipticIntegral.E(a[0])),
                .. Check("EllipticIntegral.F", a => EllipticIntegral.F(a[0], a[1])),
                .. Check("EllipticIntegral.E-up-to-an-angle", a => EllipticIntegral.E(a[0], a[1])),
            ]);
        yield return CompareWithArb(
            "Special functions",
            "Exponential, logarithmic, sine and cosine integrals",
            "x up to 500 for E1 and Ei, 1,000 for sine and cosine, and 1,000,000,000 for the logarithmic one.",
            [
                .. Check("ExponentialIntegral.E1", a => ExponentialIntegral.E1(a[0])),
                .. Check("ExponentialIntegral.Ei", a => ExponentialIntegral.Ei(a[0])),
                .. Check("ExponentialIntegral.LogarithmicIntegral", a => ExponentialIntegral.LogarithmicIntegral(a[0])),
                .. Check("TrigonometricIntegral.Si", a => TrigonometricIntegral.Si(a[0])),
                .. Check("TrigonometricIntegral.Ci", a => TrigonometricIntegral.Ci(a[0])),
            ]);
        yield return CompareWithArb(
            "Special functions",
            "Legendre, Chebyshev, Hermite and Laguerre polynomials",
            "Degrees up to 100 for Legendre and Chebyshev, and to 60 for the others.",
            [
                .. Check("OrthogonalPolynomial.Legendre", a => OrthogonalPolynomial.Legendre((int)a[0], a[1])),
                .. Check("OrthogonalPolynomial.Chebyshev", a => OrthogonalPolynomial.Chebyshev((int)a[0], a[1])),
                .. Check("OrthogonalPolynomial.Hermite", a => OrthogonalPolynomial.Hermite((int)a[0], a[1])),
                .. Check("OrthogonalPolynomial.Laguerre", a => OrthogonalPolynomial.Laguerre((int)a[0], a[1])),
            ]);
    }
}
