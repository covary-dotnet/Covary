using System.Numerics;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

public static partial class HypothesisTest
{
    /// <summary>
    /// The chi-squared goodness-of-fit test of whether counts agree with the expected ones, such as 60 rolls of a
    /// die against 10 of each number.
    /// </summary>
    /// <param name="observed">How often each outcome happened. These are counts, not shares or percentages.</param>
    /// <param name="expected">
    /// The probability of each outcome times the total of observed. They must add up to it, to within 1e-8 of it.
    /// </param>
    /// <param name="estimatedParameters">
    /// How many parameters of the distribution you estimated from the same counts, such as 1 for the rate of a Poisson.
    /// Without this the p-value is too large.
    /// </param>
    /// <returns>$\chi^2$, which is 0 if every count is as expected, and its p-value.</returns>
    /// <remarks>
    /// The p-value is approximate. It is close if every expected count is at least 5, so merge rare outcomes first.
    /// </remarks>
    public static HypothesisTestResult<ChiSquared> ChiSquaredGoodnessOfFit(
        ReadOnlySpan<int> observed, ReadOnlySpan<double> expected, int estimatedParameters = 0)
    {
        if (observed.Length != expected.Length)
            throw new ArgumentException(
                $"observed has {observed.Length} counts, but expected has {expected.Length}", nameof(expected));
        ArgumentOutOfRangeException.ThrowIfNegative(estimatedParameters);
        if (observed.Length < estimatedParameters + 2)
            throw new ArgumentException(
                $"At least {estimatedParameters + 2} counts are required, 2 more than the estimated parameters",
                nameof(observed));
        CheckNotNegative(observed, nameof(observed));

        var totalObserved = 0.0;
        var totalExpected = 0.0;
        var chiSquared = 0.0;
        for (var i = 0; i < observed.Length; i++)
        {
            CheckPositive(expected[i], $"expected[{i}]");

            totalObserved += observed[i];
            totalExpected += expected[i];
            chiSquared += SquaredDistance(observed[i], expected[i]);
        }

        // probabilities are rounded, so allow 1e-8 of the total, which is one count in 100 million
        if (Math.Abs(totalObserved - totalExpected) > 1e-8 * totalObserved)
            throw new ArgumentException(
                $"expected adds up to {totalExpected}, but observed to {totalObserved}. Multiply each probability by " +
                "the total of observed", nameof(expected));

        // the total is fixed, so all counts but one decide the last
        // an estimated parameter pulls the expected counts towards the observed ones, which takes away one more each
        return AboveChiSquared(chiSquared, observed.Length - 1 - estimatedParameters);
    }

    /// <summary>
    /// McNemar's test of whether a share changed, from yes or no answers of the same people before and after. It is
    /// <see cref="Sign"/> for two answers, and only the people who changed count.
    /// </summary>
    /// <param name="yesThenNo">How many people went from yes to no.</param>
    /// <param name="noThenYes">How many people went from no to yes.</param>
    /// <returns>The number who went from yes to no, and an exact two-sided p-value.</returns>
    /// <remarks>
    /// In a 2 by 2 table of before against after, these are the two counts where the answers differ, not the totals.
    /// For different people before and after, use <see cref="ChiSquaredIndependence"/>. R's mcnemar.test gives a
    /// chi-squared p-value, which is close to this one if many people changed.
    /// <para>
    /// For a one-sided p-value, if you predicted more from yes to no, use
    /// <c>NullDistribution.ProbabilityAbove(yesThenNo - 1)</c>. The 1 keeps the count itself in.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">Nobody changed.</exception>
    public static HypothesisTestResult<Binomial> McNemar(int yesThenNo, int noThenYes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(yesThenNo);
        ArgumentOutOfRangeException.ThrowIfNegative(noThenYes);
        if (yesThenNo + noThenYes == 0)
            throw new CalculationException("Nobody changed, so there is nothing to compare");

        // if the share stayed the same, a person who changed was as likely to go one way as the other
        return AgainstFairCoin(yesThenNo, yesThenNo + noThenYes);
    }

    /// <summary>
    /// The chi-squared test of whether the row and the column of a table are independent, such as whether the party
    /// that people vote for depends on their age group.
    /// </summary>
    /// <param name="table">
    /// How many fell in each row and column, as counts and not percentages. Each person or thing is counted once. For
    /// the same people twice, use <see cref="McNemar"/>. At least 2 by 2.
    /// </param>
    /// <returns>$\chi^2$, which is 0 if every row has the same proportions, and its p-value.</returns>
    /// <remarks>
    /// The p-value is approximate. It is close if every expected count, the row total times the column total over the
    /// whole total, is at least 5, so merge rare rows or columns first, or use <see cref="FisherExact"/> for a 2 by 2
    /// table. Yates's correction, which R and SciPy apply to a 2 by 2 table by default, is not applied.
    /// </remarks>
    public static HypothesisTestResult<ChiSquared> ChiSquaredIndependence(Matrix<int> table)
    {
        if (table.Rows < 2 || table.Columns < 2)
            throw new ArgumentException(
                $"At least 2 rows and 2 columns are required, but table is {table.Rows} by {table.Columns}",
                nameof(table));
        CheckCounts(table);

        var rowTotals = new double[table.Rows];
        var columnTotals = new double[table.Columns];
        for (var i = 0; i < table.Rows; i++)
        {
            for (var j = 0; j < table.Columns; j++)
            {
                rowTotals[i] += table[i, j];
                columnTotals[j] += table[i, j];
            }
        }

        if (rowTotals.Contains(0) || columnTotals.Contains(0))
            throw new ArgumentException("A row or column of table has only zeros. Leave it out", nameof(table));

        // if they are independent, P(row and column) = P(row) * P(column), and the totals estimate both
        // for a row of 40 and a column of 30 out of 100, expect 100 * 0.4 * 0.3 = 12
        var total = rowTotals.Sum();
        var chiSquared = 0.0;
        for (var i = 0; i < table.Rows; i++)
        {
            for (var j = 0; j < table.Columns; j++)
            {
                chiSquared += SquaredDistance(table[i, j], rowTotals[i] * columnTotals[j] / total);
            }
        }

        // once the totals are fixed, the counts outside the last row and column decide the rest
        return AboveChiSquared(chiSquared, (table.Rows - 1) * (table.Columns - 1));
    }

    /// <summary>
    /// Fisher's exact test of whether the row and the column of a 2 by 2 table are independent, such as whether people
    /// recover as often with a drug as without. It is right for small counts too.
    /// </summary>
    /// <param name="table">
    /// How many fell in each row and column, as counts. Each person or thing is counted once. For the same people
    /// twice, use <see cref="McNemar"/>.
    /// </param>
    /// <returns>The count <c>table[0, 0]</c>, and an exact two-sided p-value.</returns>
    /// <remarks>
    /// The p-value adds up all tables with the same totals that are no more likely than this one, as SciPy does. R also
    /// counts one that is up to 1e-7 more likely, so its p-value can be larger. SciPy's statistic is the odds ratio,
    /// $ad / (bc)$ if the rows are $a$, $b$ and $c$, $d$. The time grows with the counts, so if all four are in the
    /// millions, use <see cref="ChiSquaredIndependence"/>.
    /// <para>
    /// For a one-sided p-value, if you predicted a large <c>table[0, 0]</c>, use
    /// <c>NullDistribution.ProbabilityAbove(table[0, 0] - 1)</c>. The 1 keeps the count itself in. For a small one, use
    /// <c>NullDistribution.CumulativeProbability(table[0, 0])</c>.
    /// </para>
    /// </remarks>
    public static HypothesisTestResult<Hypergeometric> FisherExact(Matrix<int> table)
    {
        if (table.Rows != 2 || table.Columns != 2)
            throw new ArgumentException(
                $"table must be 2 by 2, but is {table.Rows} by {table.Columns}. For a larger one, use " +
                nameof(ChiSquaredIndependence), nameof(table));
        CheckCounts(table);

        var total = (long)table[0, 0] + table[0, 1] + table[1, 0] + table[1, 1];
        if (total is 0 or > int.MaxValue)
            throw new ArgumentException(
                $"The counts in table add up to {total}, but must add up to 1 to {int.MaxValue}", nameof(table));

        // in Fisher's example a lady tastes 8 cups of tea, and says which 4 of them had the milk in first
        // if she only guesses, her 4 are drawn from the 8 without replacement, so her hits are hypergeometric
        var (hits, misses) = (table[0, 0], table[0, 1]);
        var distribution = new Hypergeometric((int)total, hits + misses, sampleSize: hits + table[1, 0]);

        // the totals are fixed, so one more hit is one less in both table[0, 1] and table[1, 0]
        // 0, 1, 2, 3, 4 hits have probabilities of 1, 16, 36, 16, 1 in 70, so for 3 hits p = (1 + 16 + 16 + 1) / 70
        var fewest = hits - Math.Min(hits, table[1, 1]);
        var most = hits + Math.Min(misses, table[1, 0]);

        // 1 and 3 hits are equally likely, but can round differently. A log is right to 1e-9 or better, so if two are
        // within 1e-7, count the ways in whole numbers
        var observed = distribution.LogProbability(hits);
        var pValue = 0.0;
        foreach (var other in Enumerable.Range(fewest, most - fewest + 1))
        {
            var logProbability = distribution.LogProbability(other);
            var probability = Math.Exp(logProbability);
            if (probability == 0) continue;

            var isTooClose = Math.Abs(logProbability - observed) < 1e-7;
            if (isTooClose ? HasNoMoreWays(table, other) : logProbability < observed) pValue += probability;
        }

        return new(hits, Math.Min(1, pValue), distribution);
    }

    /// <summary>
    /// Whether at most as many samples give this number of hits as give <c>table[0, 0]</c>, for the same totals.
    /// </summary>
    private static bool HasNoMoreWays(Matrix<int> table, int other)
    {
        // K successes among N items and a sample of n give (K choose k) * ((N - K) choose (n - k)) ways to get k
        // most factors cancel in ways(k + 1) / ways(k) = (K - k) * (n - k) / ((k + 1) * (N - K - n + k + 1))
        var hits = table[0, 0];
        var (successes, sampleSize) = ((long)hits + table[0, 1], (long)hits + table[1, 0]);
        var neither = (long)table[1, 1] - hits;

        // from the smaller count to the larger one, multiply those above the line and those below
        var (from, to) = (Math.Min(hits, other), Math.Max(hits, other));
        var above = Product(from, to, k => (successes - k) * (sampleSize - k));
        var below = Product(from, to, k => (k + 1) * (neither + k + 1));

        return other > hits ? above <= below : below <= above;
    }

    /// <summary>The product of factor(k) for k from one number up to, but not including, another.</summary>
    private static BigInteger Product(long from, long to, Func<long, long> factor)
    {
        // each half on its own, so that the long multiplications are few
        if (to - from > 1)
        {
            var middle = (from + to) / 2;

            return Product(from, middle, factor) * Product(middle, to, factor);
        }

        return from == to ? 1 : factor(from);
    }

    private static void CheckCounts(Matrix<int> table)
    {
        for (var i = 0; i < table.Rows; i++)
        {
            for (var j = 0; j < table.Columns; j++)
            {
                if (table[i, j] < 0)
                    throw new ArgumentException(
                        $"table[{i}, {j}] is {table[i, j]}, but must be at least 0", nameof(table));
            }
        }
    }

    /// <summary>The square of how far a count is from the expected one, in standard deviations.</summary>
    private static double SquaredDistance(int observed, double expected)
    {
        // a count of independent events is close to a Poisson, which has a variance equal to its mean
        var distance = observed - expected;

        return distance * distance / expected;
    }
}
