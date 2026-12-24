module Covary.FromFSharp.Tests.Sampling

open System
open Xunit
open Covary.Numerics.Calculus
open Covary.Numerics.Sampling

[<Fact>]
let PhiloxRandom_WithTheSameSeed_GivesTheSameNumbers () =
    let first, second = PhiloxRandom(seed = 1L), PhiloxRandom(1L, stream = 0L)
    let bytes, others = Array.zeroCreate<byte> 8, Array.zeroCreate<byte> 8
    first.NextBytes bytes
    second.NextBytes(Span others)

    Assert.Equal<byte[]>(bytes, others)
    Assert.Equal(first.NextDouble(), second.NextDouble())
    Assert.InRange(first.NextSingle(), 0.0f, 1.0f)
    Assert.InRange(first.Next(), 0, Int32.MaxValue)
    Assert.InRange(first.Next 10, 0, 9)
    Assert.InRange(first.Next(5, 10), 5, 9)
    Assert.InRange(first.NextInt64(), 0L, Int64.MaxValue)
    Assert.InRange(first.NextInt64 10L, 0L, 9L)
    Assert.InRange(first.NextInt64(5L, 10L), 5L, 9L)

[<Fact>]
let HaltonSequence_InTwoDimensions_AveragesAHalf () =
    let points = HaltonSequence.Sample(Random 1, count = 200, dimensions = 2)

    Assert.Equal(0.5, Seq.average (seq { for row in points -> row[1] }), 0.02)

[<Fact>]
let Nuts_ForAStandardNormal_FindsItsMeanAndSpread () =
    // the log density is -x^2 / 2
    let half, start, spread = Variable.op_Implicit 0.5, [| 0.5 |], [| 1.0 |]
    let draws =
        Nuts.Sample(
            (fun p -> Gradient.ByReverseMode((fun q -> -(q.Dot q * half)), p)),
            start,
            spread,
            PhiloxRandom 1L,
            drawsPerChain = 1000,
            warmUpPerChain = 500)

    Assert.Equal(0.0, draws.Mean(fun p -> p[0]), 0.15)
    Assert.Equal(1.0, draws.StandardDeviation(fun p -> p[0]), 0.15)
    Assert.Equal(0.0, draws.Quantile((fun p -> p[0]), probability = 0.5), 0.2)
    Assert.Equal(0.5, draws.Probability(fun p -> p[0] > 0.0), 0.1)
    Assert.True(draws.EffectiveDraws(fun p -> p[0]) > 400.0)
    Assert.True(draws.Values(fun p -> p[0]).Length >= 1000)
    Assert.Equal(0, draws.PathsCutShort)

[<Fact>]
let Metropolis_WithALowerLimit_StaysAboveIt () =
    // exp(-x) for x above 0 has the mean 1
    let draws =
        Metropolis.Sample(
            (fun p -> -p[0]),
            initial = ReadOnlySpan [| 1.0 |],
            initialSpread = ReadOnlySpan [| 1.0 |],
            random = Random 1,
            drawsPerChain = 10_000,
            lower = ReadOnlySpan [| 0.0 |],
            warmUpPerChain = 5_000)

    Assert.Equal(1.0, draws.Mean(fun p -> p[0]), 0.1)
    Assert.True(draws.Values(fun p -> p[0]) |> Array.forall (fun value -> value >= 0.0))
