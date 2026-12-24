module Covary.FromFSharp.Tests.Signals

open System
open System.Numerics
open Xunit
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Signals

// 100 samples in a second, of a wave of 5 Hz with an amplitude of 2
let sampleRate = 100.0
let wave = Array.init 100 (fun i -> 2.0 * sin (2.0 * Math.PI * 5.0 * float i / sampleRate))

[<Fact>]
let AmplitudeSpectrum_OfAWave_HasOnePeak () =
    let spectrum = FourierTransform.AmplitudeSpectrum(wave, sampleRate)
    let windowed = FourierTransform.AmplitudeSpectrum(wave, sampleRate, window = Window.Hann)
    let struct (frequency, amplitude) = spectrum.Peaks(count = 1)[0]

    Assert.Equal(5.0, frequency, 1e-9)
    Assert.Equal(2.0, amplitude, 1e-9)
    Assert.Equal(2.0, windowed.Amplitudes[5], 1e-9)
    Assert.Equal(5.0, spectrum.Frequencies[5], 1e-9)

[<Fact>]
let FourierTransform_ThereAndBack_IsTheSignal () =
    let signal = Vector<Complex>.Create(4, fun i -> Complex(float i, 0.0))
    let grid = Matrix<Complex>.Create(2, 2, fun i j -> Complex(float (i + 2 * j), 0.0))

    let waves, wavesOfGrid = FourierTransform.Forward signal, FourierTransform.Forward grid
    let back, gridBack = FourierTransform.Inverse waves, FourierTransform.Inverse wavesOfGrid

    Assert.Equal(6.0, waves[0].Real, 1e-12) // 0 + 1 + 2 + 3
    Assert.Equal(3.0, back[3].Real, 1e-12)
    Assert.Equal(6.0, wavesOfGrid[0, 0].Real, 1e-12)
    Assert.Equal(3.0, gridBack[1, 1].Real, 1e-12)

[<Fact>]
let CosineAndSineTransforms_ThereAndBack_AreTheSignal () =
    let signal = [| 1.0; 2.0; 4.0 |]
    let grid = Matrix<float>.Create(2, 2, fun i j -> float (i + 2 * j))

    Assert.Equal(7.0, CosineTransform.Forward(signal)[0], 1e-12)
    Assert.Equal(4.0, CosineTransform.Inverse(CosineTransform.Forward signal)[2], 1e-12)
    Assert.Equal(4.0, SineTransform.Inverse(SineTransform.Forward signal)[2], 1e-12)
    Assert.Equal(3.0, CosineTransform.Inverse(CosineTransform.Forward grid)[1, 1], 1e-12)
    Assert.Equal(3.0, SineTransform.Inverse(SineTransform.Forward grid)[1, 1], 1e-12)

[<Fact>]
let Butterworth_OfAConstant_KeepsItOrRemovesIt () =
    let constant = Array.create 50 3.0
    let low = Butterworth.LowPass(order = 2, sampleRate = sampleRate, cutoff = 10.0)
    let high = Butterworth.HighPass(2, sampleRate, 10.0)
    let band = Butterworth.BandPass(2, sampleRate, low = 5.0, high = 10.0)

    Assert.Equal(3.0, low.Next 3.0, 1e-9)
    Assert.Equal(3.0, low.FilterBothWays(constant)[25], 1e-9)
    Assert.Equal(0.0, high.FilterBothWays(constant)[25], 1e-9)
    Assert.Equal(0.0, band.FilterBothWays(constant)[25], 1e-9)

[<Fact>]
let Filter_AroundAWave_KeepsItOrRemovesIt () =
    // the optional width is a Nullable, and takes a plain number
    // sample 45 is on a crest, and far from the ends
    Assert.Equal(2.0, abs wave[45], 1e-9)
    Assert.Equal(wave[45], Filter.LowPass(wave, sampleRate, cutoff = 20.0)[45], 0.05)
    Assert.Equal(0.0, Filter.HighPass(wave, sampleRate, 20.0, width = 10.0)[45], 0.05)

[<Fact>]
let SavitzkyGolay_OnALine_KeepsItAndItsSlope () =
    let line = Array.init 9 (fun i -> 3.0 * float i)

    Assert.Equal(12.0, SavitzkyGolay.Smooth(line, window = 5)[4], 1e-9)
    Assert.Equal(30.0, SavitzkyGolay.Derivative(line, 10.0, 5, degree = 1)[4], 1e-9)

[<Fact>]
let Convolution_OfTwoShortLists_MatchesByHand () =
    let a, b = [| 1.0; 2.0 |], [| 1.0; 1.0 |]

    Assert.Equal<float[]>([| 1.0; 3.0; 2.0 |], Convolution.Of(a, b))
    Assert.Equal(3.0, Convolution.ByFourierTransform(a, b)[1], 1e-12)

[<Fact>]
let CrossCorrelation_WithALatePulse_FindsTheDelay () =
    let pulse at = Array.init 20 (fun i -> if i = at then 1.0 else 0.0)
    let correlation = CrossCorrelation.Between(pulse 8, reference = pulse 5)

    Assert.Equal(3, correlation.Delay)
    Assert.Equal(correlation.Lags.Length, correlation.Values.Length)
