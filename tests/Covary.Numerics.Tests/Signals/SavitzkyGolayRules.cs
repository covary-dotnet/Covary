using Covary.Numerics.Signals;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Signals;

public class SavitzkyGolayRules
{
    [Fact]
    public void SmoothAndDerivative_ForAnyWindow_AreThoseOfTheCurveMadeOfOrthogonalPolynomials() =>
        Property.ForAll(
            HardSeries.Draw(shortest: 3),
            Generate.Tuple(Generate.Between(1, 8), Generate.Between(0, 12)),
            HardNumbers.Unit,
            (series, settings, rate) =>
            {
                var (drawnDegree, wider) = settings;
                var samples = series.Values();
                var degree = Math.Min(drawnDegree, samples.Length - 1 - (samples.Length + 1) % 2);
                var most = samples.Length - (samples.Length + 1) % 2;
                var window = Math.Min(most, degree + 1 + degree % 2 + 2 * wider);
                Property.Cover(window == samples.Length, 5, "one window for all");
                Property.Cover(window == degree + 1, 5, "a curve through every sample of the window");
                Property.Cover(Math.Abs(series.Level) >= 1e6, 15, "small beside large");

                var smooth = SavitzkyGolay.Smooth(samples, window, degree);
                var derivative = SavitzkyGolay.Derivative(samples, rate, window, degree);

                // a value is a weighted sum of the samples, so rounding can move it by a share of the weights
                var norm = Math.Sqrt(window) * samples.Max(Math.Abs);
                for (var t = 0; t < samples.Length; t++)
                {
                    var start = Math.Clamp(t - window / 2, 0, samples.Length - window);
                    var (heightWeights, slopeWeights) = Weights(window, degree, t - start - window / 2);

                    AssertSum(heightWeights, smooth[t]);
                    AssertSum(slopeWeights, derivative[t] / rate);

                    void AssertSum(double[] weights, double actual) => Assert.Equal(
                        weights.Zip(samples[start..(start + window)], (weight, sample) => weight * sample).Sum(),
                        actual,
                        1e-12 * norm * Math.Sqrt(weights.Sum(weight => weight * weight)));
                }
            }).CheckOn(100);

    /// <summary>
    /// The weights that turn a window of samples into the height and the slope of its least-squares curve at one place,
    /// counted from the middle. The polynomials are orthogonal over the window (Gram's), so each has its own share of
    /// the samples, and there are no equations to solve.
    /// </summary>
    private static (double[] Height, double[] Slope) Weights(int window, int degree, int place)
    {
        double[] places = [.. Enumerable.Range(0, window).Select(i => (double)(i - window / 2))];
        var (heightWeights, slopeWeights) = (new double[window], new double[window]);

        // p_{j+1}(x) = x * p_j(x) - ratio * p_{j-1}(x), where ratio = |p_j|^2 / |p_{j-1}|^2
        var (before, now) = (new double[window], places.Select(_ => 1.0).ToArray());
        var (heightBefore, height) = (0.0, 1.0);
        var (slopeBefore, slope) = (0.0, 0.0);
        var squaresBefore = double.PositiveInfinity;
        for (var j = 0; j <= degree; j++)
        {
            // the curve has the share (p_j . samples) / |p_j|^2 of p_j
            var squares = now.Sum(value => value * value);
            for (var i = 0; i < window; i++)
            {
                heightWeights[i] += height * now[i] / squares;
                slopeWeights[i] += slope * now[i] / squares;
            }

            var ratio = squares / squaresBefore;
            double[] next = [.. now.Select((value, i) => places[i] * value - ratio * before[i])];
            (before, now, squaresBefore) = (now, next, squares);
            (slopeBefore, slope) = (slope, height + place * slope - ratio * slopeBefore);
            (heightBefore, height) = (height, place * height - ratio * heightBefore);
        }

        return (heightWeights, slopeWeights);
    }
}
