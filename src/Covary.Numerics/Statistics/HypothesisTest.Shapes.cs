using Covary.Numerics.Algebra;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

// the tests of a whole distribution, and not only of its mean or its variance
public static partial class HypothesisTest
{
    // an exact two-sample Kolmogorov-Smirnov test takes a step for each pair of values: up to the first limit without
    // being asked, and up to the second if the caller asks for exact
    private const long QuickSteps = 100_000_000;
    private const long LargestExactSteps = 1_000_000_000;

    // the same for one sample, where the time grows with about the square of the values
    private const int LargestExactValues = 5_000;

    // what Royston (1992) adds to the two outer weights of the Shapiro-Wilk test, as a polynomial in 1 / root(n)
    // he fitted them to weights that were worked out from the covariances of sorted normal values
    private static readonly Polynomial OutermostCorrection =
        new(0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056);

    private static readonly Polynomial SecondCorrection =
        new(0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633);

    /// <summary>
    /// The Kolmogorov-Smirnov test of whether values come from a continuous distribution that you knew before you saw
    /// them. If you fitted it to these values, the p-value is far too large. The form that takes the Fit itself, such
    /// as <c>Gamma.Fit</c>, does that right.
    /// </summary>
    /// <param name="values">Not the values that the distribution was fitted to.</param>
    /// <param name="cumulativeProbability">
    /// Such as <c>Normal.FromStandardDeviation(170, 10).CumulativeProbability</c>.
    /// </param>
    /// <param name="method">If you pass nothing, Exact up to 1,000 values, and Asymptotic beyond.</param>
    /// <returns>
    /// $D$, the largest distance between the cumulative probability and the share of the values up to there, and its
    /// p-value.
    /// </returns>
    /// <remarks>
    /// For more than 1,000 values, an asymptotic p-value is within about 3% down to 0.00001. You can ask for an
    /// exact one up to 5,000. For whole numbers, or values rounded coarsely, use <see cref="ChiSquaredGoodnessOfFit"/>.
    /// </remarks>
    public static NonparametricTestResult KolmogorovSmirnov(
        ReadOnlySpan<double> values, Func<double, double> cumulativeProbability, PValueMethod? method = null)
    {
        CheckValues(values, nameof(values));
        ArgumentNullException.ThrowIfNull(cumulativeProbability);

        var chosen = ExactOrAsymptotic(
            method,
            isQuick: values.Length <= KolmogorovDistribution.QuickCount,
            canCount: values.Length <= LargestExactValues,
            $"An exact p-value for {values.Length} values would take too long");

        var distance = LargestDistance(values, cumulativeProbability);
        var distribution = new KolmogorovDistribution(values.Length);
        var pValue = chosen == PValueMethod.Exact
            ? distribution.ExactProbabilityAbove(distance)
            : distribution.AsymptoticProbabilityAbove(distance);

        return new NonparametricTestResult(distance, pValue, chosen);
    }

    /// <summary>
    /// The two-sample Kolmogorov-Smirnov test of whether two groups come from the same distribution. It notices a
    /// difference in centre, in spread or in shape, but needs more values than a test of only one of those.
    /// </summary>
    /// <returns>
    /// $D$, the largest distance between the shares of the two groups up to any value, and its p-value.
    /// </returns>
    /// <remarks>
    /// The p-value is exact, with ties too, if the sizes of the groups multiply to at most 100 million, or to 1 billion
    /// if you ask for that. Otherwise it is asymptotic, which is close if there are few ties, and too large if there
    /// are many: 0.0059 instead of 0.0010 for two groups of 10,000 answers from 1 to 5. For small groups
    /// it can be far off either way, and is 0 if they do not overlap.
    /// </remarks>
    public static NonparametricTestResult KolmogorovSmirnov(
        ReadOnlySpan<double> first, ReadOnlySpan<double> second, PValueMethod? method = null)
    {
        CheckValues(first, nameof(first));
        CheckValues(second, nameof(second));

        double[] sortedFirst = [.. first];
        double[] sortedSecond = [.. second];
        double[] pooled = [.. first, .. second];
        Array.Sort(sortedFirst);
        Array.Sort(sortedSecond);
        Array.Sort(pooled);

        // the distance |i / n - j / m| after i values of the first and j of the second, times n * m to keep it whole
        var (n, m) = (first.Length, (long)second.Length);
        var furthest = 0L;
        var (i, j) = (0, 0);
        while (i < n && j < m)
        {
            // equal values come together, because no value lies between them
            var value = Math.Min(sortedFirst[i], sortedSecond[j]);
            while (i < n && sortedFirst[i] == value) i++;
            while (j < m && sortedSecond[j] == value) j++;

            furthest = Math.Max(furthest, Math.Abs(i * m - j * (long)n));
        }

        var distance = furthest / ((double)n * m);
        var chosen = ExactOrAsymptotic(
            method,
            isQuick: n * m <= QuickSteps,
            canCount: n * m <= LargestExactSteps,
            $"Counting every split of {n} and {m} values would take too long");
        if (chosen == PValueMethod.Exact)
            return new NonparametricTestResult(
                distance, ShareOfPathsAsFar(pooled, n, second.Length, furthest), chosen);

        // two large groups are as far apart as one of n * m / (n + m) values is from its distribution
        // if the second is far larger than the first, it is as good as the distribution, and this is n
        var count = Math.Max(1, (int)Math.Round((double)n * m / (n + m)));

        return new NonparametricTestResult(
            distance, new KolmogorovDistribution(count).ProbabilityAbove(distance), chosen);
    }

    /// <summary>
    /// The Kolmogorov-Smirnov test of whether values come from some distribution of one kind, such as a gamma with any
    /// parameters. It fits the distribution itself, so pass the Fit, and not what it returned.
    /// </summary>
    /// <param name="values">At least three.</param>
    /// <param name="fit">Such as <c>Gamma.Fit</c>. Every random draw is fitted with it too.</param>
    /// <param name="random">The same seed gives the same p-value.</param>
    /// <param name="draws">
    /// More of them give a steadier p-value. The time grows with draws times the number of values.
    /// </param>
    /// <returns>
    /// $D$, the largest distance from the fitted distribution, and its p-value, at least $1 / (n + 1)$ for $n$ draws.
    /// </returns>
    /// <remarks>
    /// A large p-value does not show that the kind is right, because few values can hide a different shape. A small one
    /// can come from rounding alone: for 100 waits with a mean of 10 minutes, rounded to whole minutes, it is 0.05 or
    /// less in about a quarter of samples.
    /// <para>
    /// The p-value is approximate, because the draws come from the fitted parameters and not from the true ones (a
    /// parametric bootstrap). For a normal distribution, <see cref="ShapiroWilk"/> has more power: it notices most
    /// wrong shapes more often. With <c>Normal.Fit</c> this is the Lilliefors test, apart from a variance that divides
    /// by $n$, and not by $n - 1$.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">The values or a random draw cannot be fitted.</exception>
    public static HypothesisTestResult KolmogorovSmirnov(
        ReadOnlySpan<double> values,
        Func<ReadOnlySpan<double>, IContinuousDistribution> fit,
        Random random,
        int draws = 9_999)
    {
        CheckSample(values, draws);
        ArgumentNullException.ThrowIfNull(fit);

        var count = values.Length;
        var fitted = fit(values);
        var distance = LargestDistance(values, fitted.CumulativeProbability);

        // a fitted distribution is closer to the values than the true one, so fit one to every draw too
        var pValue = ShareAsExtreme(draws, () =>
        {
            var draw = fitted.Sample(random, count);

            return LargestDistance(draw, FitToDraw(draw, fit).CumulativeProbability) >= distance;
        });

        return new HypothesisTestResult(distance, pValue);
    }

    /// <summary>
    /// The Shapiro-Wilk test of whether values come from any normal distribution, whatever its mean and variance. It
    /// measures how straight their normal Q-Q plot is. Needs at least three.
    /// </summary>
    /// <inheritdoc
    /// cref="KolmogorovSmirnov(ReadOnlySpan{double}, Func{ReadOnlySpan{double}, IContinuousDistribution}, Random, int)"
    /// path="/param" />
    /// <returns>
    /// $W$, close to the squared correlation of the points in a normal Q-Q plot, so nearly 1 for a straight line. And
    /// its p-value, at least $1 / (n + 1)$ for $n$ draws.
    /// </returns>
    /// <remarks>
    /// A large p-value does not show that the values are normal, because few values can hide a different shape: of
    /// samples of 10 from an exponential distribution, it notices fewer than half. With thousands of values it notices
    /// differences that do no harm, such as heights rounded to whole cm, so look at a histogram as well.
    /// <para>
    /// $W$ is that of R and SciPy. The p-value differs a little, because theirs is an approximation, and this one comes
    /// from random draws.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The values do not vary: their standard deviation is at most 1e-15 of their mean.
    /// </exception>
    public static HypothesisTestResult ShapiroWilk(ReadOnlySpan<double> values, Random random, int draws = 9_999)
    {
        CheckSample(values, draws);
        if (Rounding.IsOnlyRounding(values.SampleStandardDeviation(), values.Mean()))
            throw new CalculationException("values do not vary enough to test their shape");

        var count = values.Length;
        var weights = ShapiroWilkWeights(count);
        double SquaredCorrelation(double[] sample)
        {
            Array.Sort(sample);
            var correlation = sample.Correlation(weights.AsSpan());

            return correlation * correlation;
        }

        // a correlation does not change with the mean or the deviation, so draws from the standard normal stand for
        // every normal. Only a line that is less straight is extreme
        var w = SquaredCorrelation(values.ToArray());
        var pValue = ShareAsExtreme(draws, () => SquaredCorrelation(Normal.Standard.Sample(random, count)) <= w);

        return new HypothesisTestResult(w, pValue);
    }

    /// <summary>The checks for a test that compares the values with random draws.</summary>
    private static void CheckSample(ReadOnlySpan<double> values, int draws)
    {
        CheckValues(values, nameof(values));
        if (values.Length < 3) throw new ArgumentException("At least three values are required", nameof(values));
        ArgumentOutOfRangeException.ThrowIfLessThan(draws, 1);
    }

    /// <summary>Where to expect n sorted normal values, from the lowest up, with more weight on the ends.</summary>
    private static Vector<double> ShapiroWilkWeights(int n)
    {
        // the expected values of n sorted draws from a standard normal (Blom's approximation), as a unit vector
        var scores = Vector<double>.Create(n, i => Normal.Standard.Quantile((i + 0.625) / (n + 0.25)));
        scores /= scores.Norm;

        // by symmetry these are -root(1/2), 0 and root(1/2), and the 0 leaves no middle to scale
        if (n == 3) return scores;

        // sorted values vary together, so the best line through them (generalised least squares) has the weights
        // V^-1 * scores, where V is their covariance. In the middle that is nearly a multiple of the scores, and one or
        // two at each end need a correction
        Polynomial[] corrections = n <= 5 ? [OutermostCorrection] : [OutermostCorrection, SecondCorrection];
        var ends = new double[corrections.Length];
        var (squaresBefore, squaresAfter) = (0.0, 0.0);
        for (var k = 0; k < ends.Length; k++)
        {
            var score = scores[n - 1 - k];
            ends[k] = score + corrections[k].At(1 / Math.Sqrt(n));
            squaresBefore += 2 * score * score;
            squaresAfter += 2 * ends[k] * ends[k];
        }

        // scale the middle, so that all the weights are still a unit vector
        var middle = Math.Sqrt((1 - squaresAfter) / (1 - squaresBefore));

        return Vector<double>.Create(n, i =>
        {
            var fromEnd = Math.Min(i, n - 1 - i);
            if (fromEnd >= ends.Length) return middle * scores[i];

            return i == fromEnd ? -ends[fromEnd] : ends[fromEnd];
        });
    }

    private static IContinuousDistribution FitToDraw(
        double[] draw, Func<ReadOnlySpan<double>, IContinuousDistribution> fit)
    {
        try
        {
            return fit(draw);
        }
        catch (Exception error) when (error is CalculationException or ArgumentException)
        {
            throw new CalculationException(
                "A random draw from the fitted distribution cannot be fitted. Use more values, which makes that rare",
                error);
        }
    }

    private static double LargestDistance(
        ReadOnlySpan<double> values, Func<double, double> cumulativeProbability)
    {
        // rounding can make a probability 1.0000000000000002, or let it fall by as little
        const double Slack = 1e-9;

        var sorted = values.ToArray();
        Array.Sort(sorted);

        var distance = 0.0;
        var previous = 0.0;
        for (var i = 0; i < sorted.Length; i++)
        {
            var probability = cumulativeProbability(sorted[i]);
            if (probability is not (>= -Slack and <= 1 + Slack))
                throw new ArgumentException(
                    $"The cumulative probability of {sorted[i]} is {probability}, but must be from 0 to 1",
                    nameof(cumulativeProbability));

            // a density falls again
            if (probability < previous - Slack)
                throw new ArgumentException(
                    $"The cumulative probability must not fall, but does before {sorted[i]}. It may be a density",
                    nameof(cumulativeProbability));

            // the share of the values jumps from i / n to (i + 1) / n here, so look on both sides of the jump
            var before = probability - (double)i / sorted.Length;
            var after = (i + 1.0) / sorted.Length - probability;
            distance = Math.Max(distance, Math.Max(before, after));
            previous = probability;
        }

        return distance;
    }

    /// <summary>
    /// The share of all ways to split the pooled values into groups of n and m that are this far apart at some point.
    /// </summary>
    private static double ShareOfPathsAsFar(double[] pooled, int n, int m, long furthest)
    {
        // share[j] is the share of the ways to have i values of the first and j of the second that were this far apart
        // by then. The last of those i + j values came from the first in i / (i + j) of the ways
        // so share(i, j) = (i * share(i - 1, j) + j * share(i, j - 1)) / (i + j)
        var share = new double[m + 1];
        for (var i = 0; i <= n; i++)
        {
            for (var j = 0; j <= m; j++)
            {
                var count = i + j;
                if (count == 0) continue;

                // between equal values there is no point at which to compare
                var isBetweenTies = count < pooled.Length && pooled[count - 1] == pooled[count];
                var isAsFar = !isBetweenTies && Math.Abs((long)i * m - (long)j * n) >= furthest;

                var fromFirst = i > 0 ? i * share[j] : 0;
                var fromSecond = j > 0 ? j * share[j - 1] : 0;
                share[j] = isAsFar ? 1 : (fromFirst + fromSecond) / count;
            }
        }

        return share[m];
    }
}
