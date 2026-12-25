using Covary.Numerics.Arithmetic;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Regression;

public class NonlinearRegressionRules
{
    [Fact]
    public void Fit_WhenPointsAreOnACurve_FindsItFromAStartNearby() =>
        Property.ForAll(HardCurve.Draw(mostNoise: 0), AssertFindsTheCurve).CheckOn(400);

    internal static void AssertFindsTheCurve(HardCurve curve)
    {
        CoverHardCurves(curve);

        var fit = NonlinearRegression.Fit(curve.X(), curve.Y(), curve.Errors(), curve.At, curve.Start());

        // y is rounded to about 1e-16 of itself, and with these shapes that can move a parameter by 200 times as much
        var room = 3e-14 * (Math.Abs(curve.Height) + Math.Abs(curve.Constant));
        var (truth, units) = (curve.Truth(), curve.Units());
        if (curve.Shape == "wave")
        {
            // half a turn further on, with the height the other way up, it is the same wave
            var halfTurns = Math.Round((fit.Parameters[2] - truth[2]) / Math.PI);
            truth[2] += halfTurns * Math.PI;
            if (halfTurns % 2 != 0) truth[0] = -truth[0];
        }

        for (var j = 0; j < truth.Length; j++) Assert.Equal(truth[j], fit.Parameters[j], room * units[j]);
    }

    /// <summary>
    /// Two parameters that are only multiplied, fewer different x than parameters, or no height, so that a rate or a
    /// width does nothing. Then many curves are as close as the closest. Or a decay that is over before the second
    /// point, where a faster one is always closer.
    /// </summary>
    [Fact]
    public void Fit_WhenPointsDoNotSettleTheParameters_Refuses() =>
        Property.ForAll(
            HardCurve.Draw(0, 10),
            Generate.Elements("height is a * b", "too few places", "flat", "too fast"),
            (curve, why) =>
            {
                Property.Assume(why != "too fast" || curve.Shape == "decay");
                CoverHardCurves(curve);
                Property.Cover(why == "flat", 15, "flat");
                var (x, y, start) = (curve.X(), curve.Y(), curve.Start());
                Func<double, Vector<Dual>, Dual> at = curve.At;

                switch (why)
                {
                    case "height is a * b":
                        at = (x, p) => curve.At(x, Vector<Dual>.Concat(p[..1] * p[^1], p[1..^1]));
                        start = [start[0] / 2, .. start[1..], 2];
                        break;
                    case "too few places":
                        var places = start.Length - 1;
                        (x, y) = ([.. x.Select((_, i) => x[i % places])], [.. y.Select((_, i) => y[i % places])]);
                        break;
                    default:
                        // flat points are most often taken for a curve from a start that is far away
                        if (why == "flat")
                            start = (curve with { GuessPercent = [.. curve.GuessPercent.Select(p => 9 * p)] }).Start();
                        var height = why == "flat" ? 0 : curve.Height;
                        y = [.. x.Select(x => curve.UnitY * (curve.Constant + (x == 0 ? height : 0)))];
                        break;
                }

                Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(x, y, curve.Errors(), at, start));
            }).CheckOn(100);

    /// <summary>
    /// For one rate, the closest height and constant are linear least squares. So try all rates, and no curve is
    /// closer than the best of those.
    /// </summary>
    [Fact]
    public void Fit_WhenPointsAreFarFromTheCurve_IsAsCloseAsTheBestOfAllRates() =>
        Property.ForAll(
            // beside a constant of 1e8 or more, the fit can still refuse the closest curve
            FarFromTheCurve.Where(curve => Math.Abs(curve.Constant) < 1e8), AssertIsAsCloseAsTheBestOfAllRates)
            .CheckOn(300, turns: 2);

    /// <summary>Decays, saturations and waves, with noise of up to three times their height.</summary>
    internal static Generator<HardCurve> FarFromTheCurve { get; } =
        from curve in HardCurve.Draw(1, 10, 100, 300)
        where curve.Shape is "decay" or "saturation" or "wave"
        select curve with { IsConstantKnown = curve.Shape == "wave" }; // it has its phase in place of the constant

    internal static void AssertIsAsCloseAsTheBestOfAllRates(HardCurve curve)
    {
        Property.Cover(Math.Abs(curve.Constant) >= 1000, 15, "a constant of 1000 or more");
        Property.Cover(curve.Points.Length >= 40, 20, "40 points or more");
        var closest = ClosestOfAllRates(curve);
        Property.Assume(closest is not null);
        var (x, y, errors) = (curve.X(), curve.Y(), curve.Errors());

        var fit = NonlinearRegression.Fit(x, y, errors, curve.At, closest!.Value.Start);

        var residuals = Vector<double>.Create(
            x.Length, i => (y[i] - fit.Predict(x[i])) / curve.UnitY / errors[i]);

        // the search may end where a step still promises a little: 1e-9 of the distance, which is less than a
        // thousandth of a standard error, or up to 1000 roundings of y, about 2e-13 of it. An error of 1/2 makes those
        // twice as large
        var size = Math.Abs(curve.Constant) + 4 * Math.Abs(curve.Height);
        var rounding = 5e-13 * size * Math.Sqrt(x.Length);
        Assert.InRange(residuals.Norm, 0, closest.Value.Distance * (1 + 1e-9) + rounding);
    }

    /// <summary>
    /// The root of the lowest sum of squares, in heights, and a start with a rate up to 4% from it. Null if the lowest
    /// or the highest rate that is tried does best, as there may be no closest curve then, if it meets every point, or
    /// if the start may lead elsewhere.
    /// </summary>
    private static (double Distance, double[] Start)? ClosestOfAllRates(HardCurve curve)
    {
        // each curve is a * f(x) + b * g(x) for one rate, as height * sin(rate * x + phase) is
        // height * cos(phase) * sin(rate * x) + height * sin(phase) * cos(rate * x)
        var isWave = curve.Shape == "wave";
        Func<double, double, (double F, double G)> parts = curve.Shape switch
        {
            "decay" => (rate, x) => (Math.Exp(-rate * x), 1),
            "saturation" => (half, x) => (x / (half + x), 1),
            _ => (rate, x) => (Math.Sin(rate * x), Math.Cos(rate * x))
        };
        var (lowest, highest) = curve.Shape switch
        {
            "decay" => (0.03, 4.0),
            "saturation" => (0.1, 20.0),
            _ => (0.15, 1.5)
        };

        var (places, errors) = (curve.Places(), curve.Errors());

        // the points without the constant and the units, which only bring rounding
        var (sin, cos) = isWave ? Math.SinCos(curve.Inner[1]) : (0, 1);
        double[] y = [.. places.Zip(curve.Points, (x, point) =>
        {
            var (f, g) = parts(curve.Inner[0], x);
            return curve.Height * (cos * f + sin * g + point.NoisePercent / 100.0);
        })];

        double[] rates = [.. Enumerable.Range(0, 151).Select(i => lowest * Math.Pow(highest / lowest, i / 150.0))];
        var best = Enumerable.Range(0, rates.Length).MinBy(i => For(rates[i]).Sum);
        if (best == 0 || best == rates.Length - 1) return null;

        // between its neighbours there is one lowest sum, so leave out the worse third again and again
        var (low, high) = (rates[best - 1], rates[best + 1]);
        for (var i = 0; i < 60; i++)
        {
            var (left, right) = (low + (high - low) / 3, high - (high - low) / 3);
            if (For(left).Sum < For(right).Sum) high = right;
            else low = left;
        }

        var sum = For(low).Sum;
        if (sum < 1e-20) return null;

        // a wave with much noise can have a second lowest sum near the first, and the fit may end at either from a
        // start between them. So the sum has to rise from the best rate to the start, and as far again
        var start = low * (1 + 0.002 * curve.GuessPercent[1]);
        double[] sums = [.. Enumerable.Range(0, 11).Select(i => For(low + i / 5.0 * (start - low)).Sum)];
        if (sums.Zip(sums[1..]).Any(pair => pair.Second < pair.First)) return null;

        var (_, a, b) = For(start);
        double[] plain = isWave ? [double.Hypot(a, b), start, Math.Atan2(b, a)] : [a, start, b + curve.Constant];

        return (Math.Sqrt(sum), [.. plain.Zip(curve.Units(), (value, unit) => value * unit)]);

        // the sum of squares for a rate, with the a and b that make it smallest: two linear equations, by Cramer's rule
        (double Sum, double A, double B) For(double rate)
        {
            double ff = 0, fg = 0, gg = 0, fy = 0, gy = 0, sum = 0;
            for (var i = 0; i < y.Length; i++)
            {
                var (f, g) = parts(rate, places[i]);
                var weight = 1 / (errors[i] * errors[i]);
                (ff, fg, gg) = (ff + weight * f * f, fg + weight * f * g, gg + weight * g * g);
                (fy, gy) = (fy + weight * f * y[i], gy + weight * g * y[i]);
            }

            var determinant = ff * gg - fg * fg;
            var (a, b) = ((fy * gg - gy * fg) / determinant, (gy * ff - fy * fg) / determinant);
            for (var i = 0; i < y.Length; i++)
            {
                var (f, g) = parts(rate, places[i]);
                var residual = (y[i] - a * f - b * g) / errors[i];
                sum += residual * residual;
            }

            return (sum, a, b);
        }
    }

    /// <summary>
    /// A line is a curve too, and for a line there are formulas. It does not matter how it is written: with a slope,
    /// with the heights at both ends, or with y inside the curve, as "line - y = 0".
    /// </summary>
    [Fact]
    public void Fit_WhenTheCurveIsALine_AgreesWithTheFormulasInFractions() =>
        Property.ForAll(
            HardSeries.Draw(shortest: 4),
            Generate.Tuple(HardNumbers.Unit, Generate.Elements(0, 1, 100, 1e4), Generate.Elements(1, 0.5, 2, 5)),
            Generate.Elements("slope", "heights", "line - y = 0"),
            (series, inputs, form) =>
            {
                var (unit, from, lastError) = inputs;
                var y = series.Values();
                double[] x = [.. y.Select((_, i) => unit * (from + i))];
                double[] errors = [.. y.Select((_, i) => i == y.Length - 1 ? lastError : 1.0)];
                var line = LineInFractions(x, y, errors);
                Property.Assume(line.Deviation > 1e-9 * series.Unit); // points on a line are for the first rule
                Property.Cover(Math.Abs(series.Level) >= 1e6, 20, "small beside large");
                Property.Cover(series.Noise.Length >= 50, 10, "50 values or more");

                var (first, last) = (x[0], x[^1]);
                double[] numbers = [.. y.Select((_, i) => (double)i)];
                var fit = form switch
                {
                    "slope" => NonlinearRegression.Fit(x, y, errors, (x, p) => p[0] + p[1] * x, [0, 0]),
                    "heights" => NonlinearRegression.Fit(
                        x, y, errors, (x, p) => p[0] + (p[1] - p[0]) * ((x - first) / (last - first)), [0, 0]),
                    _ => NonlinearRegression.Fit(
                        numbers, new double[y.Length], errors, (i, p) => p[0] + p[1] * x[(int)i] - y[(int)i], [0, 0])
                };

                // slope * x can be far larger than y, and its rounding stays in the height
                var steepness = Math.Abs(line.Slope.ToDouble()) + line.StandardErrorOfSlope;
                var room = 1e-14 * (y.Max(Math.Abs) + steepness * last);
                foreach (var i in new[] { 0, y.Length - 1 })
                {
                    var (at, inside) = form == "line - y = 0" ? (i, y[i]) : (x[i], 0.0);
                    Assert.Equal(line.HeightAt(x[i]) - inside, fit.Predict(at), room);
                    Assert.Equal(line.StandardErrorAt(x[i]), fit.StandardErrorAt(at), room);
                }

                var (error, scale) = form == "heights"
                    ? (line.StandardErrorAt(last), 1)
                    : (line.StandardErrorOfSlope, last - first);
                Assert.Equal(error * scale, fit.StandardErrorOfParameter(1) * scale, room);
                Assert.Equal(line.Deviation, fit.ResidualStandardDeviation, room);
            }).CheckOn(100);

    /// <summary>The closest line to points with these errors, where a point counts 1 / error^2.</summary>
    private sealed record Line(
        Fraction MeanX, Fraction MeanY, Fraction Slope, Fraction XX, Fraction Weight, double Deviation)
    {
        public double StandardErrorOfSlope => Deviation / Math.Sqrt(XX.ToDouble());

        public double HeightAt(double x) => (MeanY + Slope * ((Fraction)x - MeanX)).ToDouble();

        // the errors of the mean and of the slope are independent, so their variances add
        public double StandardErrorAt(double x)
        {
            var distance = (Fraction)x - MeanX;

            return Deviation * Math.Sqrt((1 / Weight + distance * distance / XX).ToDouble());
        }
    }

    private static Line LineInFractions(double[] x, double[] y, double[] errors)
    {
        var points = x.Select((_, i) =>
            (X: (Fraction)x[i], Y: (Fraction)y[i], Weight: 1 / ((Fraction)errors[i] * (Fraction)errors[i]))).ToArray();
        Fraction Sum(Func<(Fraction X, Fraction Y, Fraction Weight), Fraction> term) =>
            points.Aggregate((Fraction)0, (sum, point) => sum + point.Weight * term(point));

        var weight = Sum(_ => 1);
        var (meanX, meanY) = (Sum(p => p.X) / weight, Sum(p => p.Y) / weight);
        var xx = Sum(p => (p.X - meanX) * (p.X - meanX));
        var slope = Sum(p => (p.X - meanX) * (p.Y - meanY)) / xx;
        var squares = Sum(p => (p.Y - meanY) * (p.Y - meanY)) - slope * slope * xx;

        return new Line(meanX, meanY, slope, xx, weight, Math.Sqrt((squares / (x.Length - 2L)).ToDouble()));
    }

    private static void CoverHardCurves(HardCurve curve)
    {
        Property.Cover(Math.Abs(curve.Constant) >= 1e6, 15, "a constant of 1e6 or more");
        Property.Cover(curve.Points.Length >= 40, 20, "40 points or more");
    }
}
