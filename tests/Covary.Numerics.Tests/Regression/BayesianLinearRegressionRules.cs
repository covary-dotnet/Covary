using Covary.Numerics.Arithmetic;
using Covary.Numerics.Distributions;
using Covary.Numerics.Regression;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Regression;

public class BayesianLinearRegressionRules
{
    /// <summary>
    /// The fit averages over the size of the noise. That can be done by hand, which leaves one integral over the slope.
    /// The density that the others give to y_i is the integral with point i, divided by the one without it.
    /// </summary>
    [Fact]
    public void Fit_ForAnyPrior_AgreesWithAnIntegralOverTheSlope() =>
        Property.ForAll(HardSeries.Draw(shortest: 4), Inputs, Prior, (series, inputs, prior) =>
        {
            var (unit, from, last) = inputs;
            var y = series.Values();
            double[] x = [.. y.Select((_, i) => unit * (from + (i < y.Length - 1 ? i : i + last)))];
            var unitOfSlope = series.Unit / unit;
            var slope = Normal.FromStandardDeviation(prior.Mean * unitOfSlope, prior.Deviation * unitOfSlope);
            var expected = new Posterior(x, y, slope);

            // y and slope * x are rounded, for the closest slope and for that of the prior, and this passes for noise.
            // If it is not far below the noise, the points are on a line, which does not show the size of the noise
            double Rounding(Posterior of)
            {
                var terms = y.Max(Math.Abs) + (of.Steepness + Math.Abs(slope.Mean)) * x.Max(Math.Abs);
                return 1e-15 * terms / of.Rest;
            }

            var room = 1e-5 + 10 * Rounding(expected);
            Property.Assume(room < 1e-3);

            Property.Cover(prior.Deviation >= 1000, 20, "a wide prior");
            Property.Cover(last > 0, 20, "a last point that is far away");
            Property.Cover(y.Length <= 6, 10, "at most 6 points");
            Property.Cover(Math.Abs(series.Level) >= 1e6 || Math.Abs(from) >= 1e6, 20, "small beside large");

            var fit = BayesianLinearRegression.Fit(x, y, slope);

            var actual = fit.Slope(0);
            Assert.Equal(expected.Mean, actual.Mean, room * expected.StandardDeviation);
            Assert.Equal(expected.StandardDeviation, actual.StandardDeviation, room * expected.StandardDeviation);
            Assert.Equal(expected.LogMarginalLikelihood, fit.LogMarginalLikelihood, room * y.Length);
            foreach (var (value, below) in expected.Quantiles)
                Assert.Equal(below, actual.CumulativeProbability(value), room);

            var farAbove = expected.Mean + 1e6 * expected.StandardDeviation;
            Assert.InRange(actual.CumulativeProbability(farAbove), 0, 1);

            // each point takes an integral of its own, so not for long series. Without one, the others can be on a line
            if (y.Length > 8) return;
            Posterior[] others = [.. y.Select((_, i) => new Posterior(Without(i, x), Without(i, y), slope))];
            if (others.Any(posterior => !(Rounding(posterior) < 1e-6))) return;

            var leftOut = fit.LeaveOneOutLogDensities();
            for (var i = 0; i < y.Length; i++)
            {
                var logDensity = expected.LogMarginalLikelihood - others[i].LogMarginalLikelihood;
                Assert.Equal(logDensity, leftOut[i], room * y.Length * (1 + Math.Abs(logDensity)));
            }
        }).CheckOn(100);

    /// <summary>The unit of x, where it starts, and how many steps the last point is further away.</summary>
    private static Generator<(double Unit, double From, double Last)> Inputs { get; } = Generate.Tuple(
        HardNumbers.Unit, HardNumbers.Offset, Generate.Frequency(
            (2, Generate.Constant(0.0)), (1, HardNumbers.Positive(1, 8))));

    private static Generator<(double Mean, double Deviation)> Prior { get; } =
        Generate.Tuple(Generate.Between(-99, 99).Select(mean => (double)mean), HardNumbers.Positive(-3, 6));

    private static double[] Without(int i, double[] values) => [.. values[..i], .. values[(i + 1)..]];

    /// <summary>What the points and the prior say about the slope, integrated over all slopes.</summary>
    /// <remarks>
    /// For a slope b, the closest line leaves the squares S(b) = rest^2 + sxx * (b - closest)^2. With flat priors, the
    /// integral over the height and over log(noise) is, for k = n - 1,
    /// <code>gamma(k / 2) / (2 * root(n) * (pi * S(b))^(k / 2))</code>
    /// The density of b is the prior times that.
    /// </remarks>
    private sealed class Posterior
    {
        public Posterior(double[] x, double[] y, Normal prior)
        {
            var (n, k) = (x.Length, x.Length - 1);
            var (meanX, meanY) = (Sum(x, _ => 1) / n, Sum(y, _ => 1) / n);
            var sxx = Sum(x, i => (Fraction)x[i] - meanX);
            var sxy = Sum(x, i => (Fraction)y[i] - meanY);
            var syy = Sum(y, i => (Fraction)y[i] - meanY);
            if (sxx == 0) return;
            var closest = (sxy / sxx).ToDouble();
            var (squares, spread) = ((syy - sxy * sxy / sxx).ToDouble(), sxx.ToDouble());
            Rest = Math.Sqrt(squares);
            Steepness = Math.Abs(closest);
            if (squares == 0) return;

            double LogDensity(double b) =>
                prior.LogDensity(b) - k / 2.0 * Math.Log(Math.PI * (squares + spread * (b - closest) * (b - closest)));

            // slopes that are close together near the closest line and near the mean of the prior, and further apart
            // away from both, as either can be a million times as narrow as the other. Nothing counts that is further
            // from the prior than 40 deviations, unless the closest line is
            var width = Rest / Math.Sqrt(spread * n);
            var (centre, deviation) = (prior.Mean, prior.StandardDeviation);
            double[] slopes = [.. Enumerable.Range(-800, 1601).Select(i => Math.Sinh(i / 20.0))
                .SelectMany(t => new[] { closest + width * t, centre + deviation * t })
                .Where(b => Math.Abs(b - centre) <= 40 * deviation + Math.Abs(closest - centre)).Distinct().Order()];

            // Simpson's rule between each two of them: a sixth of the distance for both ends, and four for the middle
            (double Slope, double Share)[] parts = [.. slopes.Zip(slopes[1..]).SelectMany(pair =>
            {
                var (left, right) = pair;
                var sixth = (right - left) / 6;
                return new[] { (left, sixth), ((left + right) / 2, 4 * sixth), (right, sixth) };
            })];

            // the largest density is taken out, as exp would round it to 0
            double[] logs = [.. parts.Select(part => LogDensity(part.Slope))];
            var largest = logs.Max();
            double[] masses = [.. parts.Select((part, i) => part.Share * Math.Exp(logs[i] - largest))];
            var total = masses.Sum();
            double Average(Func<double, double> value) =>
                masses.Zip(parts, (mass, part) => mass * value(part.Slope)).Sum() / total;

            var fromClosest = Average(b => b - closest);
            Mean = closest + fromClosest;
            StandardDeviation = Math.Sqrt(Average(b => (b - closest - fromClosest) * (b - closest - fromClosest)));
            LogMarginalLikelihood = largest + Math.Log(total) + LogGammaOfHalf(k) - Math.Log(2) - Math.Log(n) / 2;

            var (below, wanted) = (0.0, new Queue<double>([0.001, 0.1, 0.5, 0.9, 0.999]));
            for (var i = 2; i < masses.Length && wanted.Count > 0; i += 3)
            {
                below += (masses[i - 2] + masses[i - 1] + masses[i]) / total;
                if (below < wanted.Peek()) continue;
                Quantiles.Add((parts[i].Slope, below));
                wanted.Dequeue();
            }

            // sum(a_i * b_i), without rounding
            Fraction Sum(double[] a, Func<int, Fraction> b) =>
                a.Select((value, i) => (Fraction)value * b(i)).Aggregate((Fraction)0, (sum, term) => sum + term);
        }

        /// <summary>The root of the squares that the closest line leaves.</summary>
        public double Rest { get; }

        /// <summary>The slope of the closest line, without its sign.</summary>
        public double Steepness { get; }
        public double Mean { get; }
        public double StandardDeviation { get; }
        public double LogMarginalLikelihood { get; }

        /// <summary>A few slopes, and the probability that the true one is below each.</summary>
        public List<(double Slope, double Below)> Quantiles { get; } = [];

        // gamma(1/2) = root(pi), gamma(1) = 1 and gamma(z + 1) = z * gamma(z)
        private static double LogGammaOfHalf(int k) =>
            k switch { 1 => Math.Log(Math.PI) / 2, 2 => 0, _ => Math.Log(k / 2.0 - 1) + LogGammaOfHalf(k - 2) };
    }
}
