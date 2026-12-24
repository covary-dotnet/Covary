using Covary.Numerics.Calculus;
using Covary.Numerics.Regression;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Regression;

public class NonlinearRegressionKnownFaults
{
    // with points exactly on the curve, it stops near 1e-90 and says that it did not converge
    [Fact]
    public void Fit_WhenAParameterIsExactlyZero_FindsTheCurve() =>
        Property.ForAll(
            HardCurve.Draw(mostNoise: 0),
            curve => NonlinearRegressionRules.AssertFindsTheCurve(curve.Shape == "wave"
                ? curve with { Constant = 0, Inner = [curve.Inner[0], 0], IsConstantKnown = true }
                : curve with { Constant = 0, IsConstantKnown = false }))
            .CountAtNight();

    // the height is 0, so any rate will do. It gets through most often from a start that is far away
    [Fact]
    public void Fit_WhenPointsAreFlatAndTheStartIsFar_Refuses() =>
        Property.ForAll(LargeConstant.Where(curve => curve.Shape == "decay"), curve =>
        {
            int[] nineTimesAsFar = [.. curve.GuessPercent.Select(percent => 9 * percent)];
            var far = curve with { IsConstantKnown = false, GuessPercent = nineTimesAsFar };
            double[] flat = [.. curve.Points.Select(_ => curve.Constant * curve.UnitY)];

            Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(far.X(), flat, far.At, far.Start()));
        }).CountAtNight();

    // y = curve written as curve - y = 0, where both have a constant that is large beside the height
    [Fact]
    public void Fit_WhenALargeConstantCancelsInsideTheCurve_FindsTheCurve() =>
        Property.ForAll(LargeConstant, curve =>
        {
            var (x, y, rate) = (curve.X(), curve.Y(), curve.Truth()[1]);
            double[] numbers = [.. y.Select((_, i) => (double)i)];

            var fit = NonlinearRegression.Fit(
                numbers, new double[y.Length], (i, p) => curve.At(x[(int)i], p) - y[(int)i], curve.Start());

            Assert.Equal(rate, fit.Parameters[1], 0.01 * rate);
        }).CountAtNight();

    [Fact]
    public void Fit_WhenALargeConstantCancelsAndPointsAreFlat_Refuses() =>
        Property.ForAll(LargeConstant, curve => Assert.Throws<CalculationException>(() =>
            NonlinearRegression.Fit(
                curve.X(), new double[curve.Points.Length], (x, p) => curve.At(x, p) - curve.Constant * curve.UnitY,
                curve.Start()))).CountAtNight();

    // y jumps from one height to another between two points. The steeper the S is, the closer, wherever its middle is
    [Fact]
    public void Fit_WhenAnSJumpsBetweenTwoPoints_Refuses() =>
        Property.ForAll(
            Generate.Tuple(Generate.Between(8, 15), Generate.Between(1, 5), Generate.Elements(1.0, 100)),
            Generate.Between(20, 40),
            Generate.Between(3, 7),
            (jump, steepness, middle) =>
            {
                var (count, before, constant) = jump;
                double[] x = [.. Enumerable.Range(0, count).Select(i => (double)i)];
                double[] y = [.. x.Select(x => constant + (x <= before ? 0 : 2))];

                Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
                    x, y, (x, p) => p[0] / (1 + Dual.Exp(-p[1] * (x - p[2]))) + constant,
                    [2.1, steepness, before + middle / 10.0]));
            }).CountAtNight();

    private static Generator<HardCurve> LargeConstant { get; } = HardCurve.Draw(mostNoise: 0)
        .Where(curve => Math.Abs(curve.Constant) >= 1e4).Select(curve => curve with { IsConstantKnown = true });
}
