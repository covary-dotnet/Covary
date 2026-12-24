module Covary.FromFSharp.Tests.SpecialFunctions

open System
open Xunit
open Covary.Numerics.SpecialFunctions

// known values, or two functions that are tied to each other

[<Fact>]
let GammaBetaAndErrorFunctions_AtSimplePoints_HaveTheirKnownValues () =
    Assert.Equal(log 24.0, GammaFunction.Log 5.0, 1e-12)
    Assert.Equal(1.0, GammaFunction.Digamma 2.0 - GammaFunction.Digamma 1.0, 1e-12)
    Assert.Equal(Math.PI ** 2.0 / 6.0, GammaFunction.Trigamma 1.0, 1e-12)
    Assert.Equal(1.0 - exp -2.0, GammaFunction.RegularizedLower(1.0, 2.0), 1e-12)
    Assert.Equal(exp -2.0, GammaFunction.RegularizedUpper(shape = 1.0, x = 2.0), 1e-12)
    Assert.Equal(0.5, BetaFunction.Regularized(a = 3.0, b = 3.0, x = 0.5), 1e-12)
    Assert.Equal(1.0, ErrorFunction.Erf 0.7 + ErrorFunction.Erfc 0.7, 1e-12)
    Assert.Equal(0.0, ErrorFunction.Dawson 0.0)
    Assert.Equal(Math.PI ** 2.0 / 6.0, ZetaFunction.Riemann 2.0, 1e-12)

[<Fact>]
let BesselAndAiryFunctions_SatisfyTheirWronskians () =
    // J1 Y0 - J0 Y1 = 2 / (pi x), I0 K1 + I1 K0 = 1 / x, and Ai Bi' - Ai' Bi = 1 / pi
    let x = 1.5

    Assert.Equal(
        2.0 / (Math.PI * x),
        BesselFunction.J(1.0, x) * BesselFunction.Y(0.0, x) - BesselFunction.J(0.0, x) * BesselFunction.Y(1.0, x),
        1e-12)
    Assert.Equal(
        1.0 / x,
        BesselFunction.I(0.0, x) * BesselFunction.K(1.0, x) + BesselFunction.I(1.0, x) * BesselFunction.K(0.0, x),
        1e-10)
    Assert.Equal(BesselFunction.I(0.0, x), exp (BesselFunction.LogI(0.0, x)), 1e-12)
    Assert.Equal(BesselFunction.K(0.0, x), exp (BesselFunction.LogK(0.0, x)), 1e-12)
    Assert.Equal(
        1.0 / Math.PI,
        AiryFunction.Ai x * AiryFunction.BiDerivative x - AiryFunction.AiDerivative x * AiryFunction.Bi x,
        1e-12)

[<Fact>]
let EllipticFunctions_WithoutAModulus_AreSinesAndCosines () =
    let struct (sn, cn, dn) = EllipticFunction.Jacobi(u = 0.5, squaredModulus = 0.0)

    Assert.Equal(sin 0.5, sn, 1e-12)
    Assert.Equal(cos 0.5, cn, 1e-12)
    Assert.Equal(1.0, dn, 1e-12)
    Assert.Equal(Math.PI / 2.0, EllipticIntegral.K 0.0, 1e-12)
    Assert.Equal(Math.PI / 2.0, EllipticIntegral.E 0.0, 1e-12)
    Assert.Equal(0.3, EllipticIntegral.F(angle = 0.3, squaredModulus = 0.0), 1e-12)
    Assert.Equal(0.3, EllipticIntegral.E(0.3, 0.0), 1e-12)

[<Fact>]
let Integrals_AtSimplePoints_AgreeWithEachOther () =
    Assert.Equal(-(ExponentialIntegral.E1 1.0), ExponentialIntegral.Ei -1.0, 1e-12)
    Assert.Equal(ExponentialIntegral.Ei(log 2.0), ExponentialIntegral.LogarithmicIntegral 2.0, 1e-12)
    Assert.Equal(Math.PI / 2.0, TrigonometricIntegral.Si infinity, 1e-12)
    Assert.Equal(0.0, TrigonometricIntegral.Ci infinity, 1e-12)
    Assert.Equal(0.5, TrigonometricIntegral.FresnelS infinity, 1e-12)
    Assert.Equal(0.5, TrigonometricIntegral.FresnelC infinity, 1e-12)

[<Fact>]
let OrthogonalPolynomials_OfDegree2_MatchTheirFormulas () =
    let x = 0.5

    Assert.Equal((3.0 * x * x - 1.0) / 2.0, OrthogonalPolynomial.Legendre(degree = 2, x = x), 1e-12)
    Assert.Equal(2.0 * x * x - 1.0, OrthogonalPolynomial.Chebyshev(2, x), 1e-12)
    Assert.Equal(4.0 * x * x - 2.0, OrthogonalPolynomial.Hermite(2, x), 1e-12)
    Assert.Equal((x * x - 4.0 * x + 2.0) / 2.0, OrthogonalPolynomial.Laguerre(2, x), 1e-12)
