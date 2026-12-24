module Covary.FromFSharp.Tests.Interpolation

open System
open Xunit
open Covary.Numerics.Interpolation
open Covary.Numerics.LinearAlgebra

// points on y = 2x, where every curve is that line
let x = [| 0.0; 1.0; 2.0; 3.0 |]
let y = [| 0.0; 2.0; 4.0; 6.0 |]

[<Fact>]
let Curves_ThroughPointsOnALine_AreThatLine () =
    let splines = [ CubicSpline.Through(x, y); CubicSpline.Natural(x, y); CubicSpline.Clamped(x, y, 2.0, 2.0) ]
    for spline in splines do
        Assert.Equal(3.0, spline.At 1.5, 1e-9)
        Assert.Equal(2.0, spline.DerivativeAt 1.5, 1e-9)
        Assert.Equal(9.0, spline.Integral(0.0, 3.0), 1e-9)

    let monotone = MonotoneSpline.Through(x, y)
    Assert.Equal(3.0, monotone.At 1.5, 1e-9)
    Assert.Equal(2.0, monotone.DerivativeAt 1.5, 1e-9)
    Assert.Equal(9.0, monotone.Integral(0.0, 3.0), 1e-9)

    let linear = LinearInterpolation.Through(x, y)
    Assert.Equal(3.0, linear.At 1.5, 1e-9)
    Assert.Equal(9.0, linear.Integral(0.0, 3.0), 1e-9)

    Assert.Equal(3.0, PolynomialInterpolation.Through(x, y).At 1.5, 1e-9)

[<Fact>]
let Surfaces_ThroughAGridOnAPlane_AreThatPlane () =
    // z = x + 10y, with the integral over the unit square 0.5 + 5
    let grid = Matrix<float>.Create(4, 4, fun i j -> x[i] + 10.0 * x[j])
    let cubic = BicubicSpline.Through(x, x, grid)
    let linear = BilinearInterpolation.Through(x, x, grid)
    let struct (byX, byY) = cubic.GradientAt(1.5, 0.5)

    Assert.Equal(6.5, cubic.At(1.5, 0.5), 1e-9)
    Assert.Equal(1.0, byX, 1e-9)
    Assert.Equal(10.0, byY, 1e-9)
    Assert.Equal(5.5, cubic.Integral((0.0, 1.0), (0.0, 1.0)), 1e-9)
    Assert.Equal(6.5, linear.At(1.5, 0.5), 1e-9)
    Assert.Equal(5.5, linear.Integral((0.0, 1.0), (0.0, 1.0)), 1e-9)

[<Fact>]
let ThinPlateSpline_ThroughScatteredPointsOnAPlane_IsThatPlane () =
    let corners = [| [| 0.0; 0.0 |]; [| 1.0; 0.0 |]; [| 0.0; 1.0 |]; [| 1.0; 1.0 |] |]
    let heights = [| 0.0; 1.0; 10.0; 11.0 |]
    let spline = ThinPlateSpline.Through(Matrix<float>.From corners, heights)

    Assert.Equal(5.5, spline.At(ReadOnlySpan [| 0.5; 0.5 |]), 1e-9)
