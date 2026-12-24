module Covary.FromFSharp.Tests.Arithmetic

open Xunit
open Covary.Numerics.Arithmetic

[<Fact>]
let Fraction_InAlgebra_StaysExact () =
    let half, third = Fraction(1, 2), Fraction(1, 3)

    Assert.Equal(Fraction(5, 6), half + third)
    Assert.Equal(Fraction(1, 6), half - third)
    Assert.Equal(Fraction(1, 6), half * third)
    Assert.Equal(Fraction(3, 2), half / third)
    Assert.Equal(Fraction(-1, 2), -half)
    Assert.True((Fraction(2, 4) = half))
    Assert.Equal(1I, half.Numerator)
    Assert.Equal(2I, half.Denominator)

[<Fact>]
let Fraction_FromAndToOtherNumbers_KeepsItsValue () =
    // a conversion with several results needs its type beside it
    let fromFloat: Fraction = Fraction.op_Explicit 0.25
    let fromDecimal: Fraction = Fraction.op_Explicit 0.1m

    Assert.Equal(Fraction(3, 1), Fraction.op_Implicit 3L)
    Assert.Equal(Fraction(1, 4), fromFloat)
    Assert.Equal(Fraction(1, 10), fromDecimal)
    Assert.Equal(0.25, fromFloat.ToDouble())

[<Fact>]
let Fraction_Compared_IsInOrder () =
    // F# has its own <, which needs System.IComparable. These are the ones of C#
    let half, third = Fraction(1, 2), Fraction(1, 3)

    Assert.True(Fraction.op_LessThan(third, half))
    Assert.True(Fraction.op_LessThanOrEqual(half, half))
    Assert.True(Fraction.op_GreaterThan(half, third))
    Assert.True(Fraction.op_GreaterThanOrEqual(half, half))
    Assert.Equal(1, half.CompareTo third)

[<Fact>]
let WholeNumbers_ForSmallNumbers_MatchCountingByHand () =
    Assert.Equal(6I, WholeNumbers.GreatestCommonDivisor(12, 18))
    Assert.Equal(36I, WholeNumbers.LeastCommonMultiple(12, 18))
    Assert.True(WholeNumbers.IsPrime 97L)
    Assert.Equal<int64[]>([| 2L; 2L; 3L |], WholeNumbers.PrimeFactors 12L)
    Assert.Equal<int[]>([| 2; 3; 5; 7 |], WholeNumbers.PrimesUpTo 10)
    Assert.Equal(120I, WholeNumbers.Factorial 5)
    Assert.Equal(20I, WholeNumbers.Permutations(5, 2))
    Assert.Equal(10I, WholeNumbers.Combinations(items = 5, chosen = 2))
