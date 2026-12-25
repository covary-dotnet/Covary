using System.Numerics;
using System.Runtime.CompilerServices;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

/// <summary>
/// Hypothesis tests, confidence intervals and sample statistics, also of values far from 0. Those are in steps that a
/// double holds exactly there, so the right answer is worked out from the steps alone.
/// </summary>
internal sealed class Statistics : IArea
{
    // the last three are seconds, milliseconds and microseconds since 1970. In microseconds, doubles are 0.25 apart,
    // and 1e-13 of a mean is 170, more than all of the spread. In milliseconds it is 0.17, so an error shows there
    private static readonly (double Start, double Unit)[] Places =
        [(0, 1), (0, 1e-6), (0, 1e6), (1.7e9, 0.25), (1.7e12, 0.25), (1.7e15, 0.25)];

    public string Name => "Statistics";

    public IEnumerable<Question> Questions() =>
        [.. new[] { Means(), Ranks(), Shuffles(), Tables() }.SelectMany(calls => calls).SelectMany(call => call),
            .. Samples()];

    private static IEnumerable<Question[]> Means()
    {
        var random = new Random(1);
        for (var i = 0; i < 180; i++)
        {
            var (start, unit) = Places[i % Places.Length];
            double[] At(double[] steps) => [.. steps.Select(step => start + step * unit)];

            // steps of 1, with and without a difference between the groups
            double[] Steps(int n, int more) => [.. Enumerable.Range(0, n).Select(_ => (double)random.Next(200) + more)];
            var shift = i / Places.Length % 2 * 100;
            double[] a = Steps(random.Next(4, 12), 0);
            double[] b = Steps(random.Next(4, 12), shift);
            double[] c = Steps(random.Next(4, 12), 0);
            double[] later = [.. a.Select(step => step + shift / 2 + random.Next(60))];
            var (first, second, groups) = (At(a), At(b), new[] { At(a), At(b), At(c) });

            var difference = a.Average() - b.Average();
            var pooled = (Squares(a) + Squares(b)) / (a.Length + b.Length - 2);
            double[] changes = [.. a.Zip(later, (x, y) => x - y)];
            yield return Test(
                new { first, mean = start + 100 * unit }, q => HypothesisTest.OneSampleT(q.first, q.mean),
                [(a.Average() - 100) / StandardError(a)]);
            yield return Test(
                new { first, later = At(later) }, q => HypothesisTest.PairedT(q.first, q.later),
                [changes.Average() / StandardError(changes)]);
            yield return Test(
                new { first, second }, q => HypothesisTest.WelchT(q.first, q.second),
                [difference / Math.Sqrt(Math.Pow(StandardError(a), 2) + Math.Pow(StandardError(b), 2))]);
            yield return Test(
                new { first, second }, q => HypothesisTest.PooledT(q.first, q.second),
                [difference / Math.Sqrt(pooled / a.Length + pooled / b.Length)]);
            yield return Test(new { groups }, q => HypothesisTest.OneWayAnova(q.groups), [F([a, b, c])]);
            yield return Test(new { groups }, q => HypothesisTest.WelchAnova(q.groups));
            yield return Test(
                new { groups }, q => HypothesisTest.Levene(q.groups),
                [F([.. new[] { a, b, c }.Select(x => x.Select(v => Math.Abs(v - QuantileOf(x, 0.5))).ToArray())])]);
            yield return Test(
                new { first }, q => HypothesisTest.Grubbs(q.first),
                [a.Max(v => Math.Abs(v - a.Average())) / Math.Sqrt(Squares(a) / (a.Length - 1))]);
            yield return Test(
                new { first, variance = 2500 * unit * unit },
                q => HypothesisTest.OneSampleVariance(q.first, q.variance), [Squares(a) / 2500]);
            yield return Test(new { first }, q => HypothesisTest.LjungBox(q.first, 2));

            // these are slow, so ask them of a third
            if (i < 60)
            {
                yield return Compare(new { groups }, q => HypothesisTest.Tukey(q.groups, 0.95));
                yield return Compare(new { groups }, q => HypothesisTest.GamesHowell(q.groups, 0.95));
            }

            foreach (var confidence in new[] { 0.5, 0.95, 0.999 })
            {
                // far from 0 both ends are large, and 1e-9 of them would hide the whole width
                yield return Interval(
                    new { first, confidence }, q => ConfidenceInterval.ForMean(q.first, q.confidence),
                    within: start == 0 ? 1e-9 : 1e-13);
                yield return Interval(
                    new { first, second, confidence },
                    q => ConfidenceInterval.ForDifferenceOfMeans(q.first, q.second, q.confidence));
            }
        }

        foreach (var trials in new[] { 1, 10, 1000, 1_000_000 })
            foreach (var share in new[] { 0, 0.1, 0.5, 1 })
                foreach (var confidence in new[] { 0.5, 0.95, 0.999 })
                {
                    yield return Interval(
                        new { successes = (int)(share * trials), trials, confidence },
                        q => ConfidenceInterval.ForProportion(q.successes, q.trials, q.confidence));
                }
    }

    private static IEnumerable<Question[]> Ranks()
    {
        var random = new Random(2);
        for (var i = 0; i < 150; i++)
        {
            // many ties, a few, or almost none
            var highest = new[] { 5, 20, 100_000 }[i % 3];
            double[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => random.Next(highest) / 10.0)];
            var (first, second, third) = (Values(random.Next(3, 7)), Values(random.Next(3, 7)), Values(5));
            var (x, y) = (Values(12), Values(12));

            // the pairs where first is larger, with ties as half. As twice a rank is whole, all splits can be counted
            var u = first.Sum(a => second.Sum(b => a > b ? 1 : a == b ? 0.5 : 0));
            double[] pooled = [.. first, .. second];
            int[] twiceRanks = [.. pooled.Select(a => pooled.Count(b => b < a) + pooled.Count(b => b <= a) + 1)];
            yield return Test(
                new { first, second }, q => HypothesisTest.MannWhitney(q.first, q.second),
                [u, ShareOfSplits(twiceRanks, first.Length)]);
            yield return Test(
                new { first, second },
                q => HypothesisTest.MannWhitney(q.first, q.second, PValueMethod.Asymptotic), [u]);

            yield return Test(new { x, y }, q => HypothesisTest.WilcoxonSignedRank(q.x, q.y));
            yield return Test(
                new { x, y }, q => HypothesisTest.WilcoxonSignedRank(q.x, q.y, PValueMethod.Asymptotic));
            yield return Test(new { x, y }, q => HypothesisTest.Sign(q.x, q.y));
            yield return Test(new { first, second }, q => HypothesisTest.KolmogorovSmirnov(q.first, q.second));
            yield return Test(
                new { x, y }, q => HypothesisTest.KolmogorovSmirnov(q.x, q.y, PValueMethod.Asymptotic));
            yield return Test(
                new { x, mean = highest / 20.0 },
                q => HypothesisTest.KolmogorovSmirnov(q.x, new Exponential(1 / q.mean).CumulativeProbability));

            // these p-values come from random draws, so another way to draw changes them too
            yield return Test(
                new { groups = new[] { first, second, third } },
                q => HypothesisTest.KruskalWallis(q.groups, new Random(1), 999));
            yield return Test(new { x, y }, q => HypothesisTest.Kendall(q.x, q.y, new Random(1), 999));
            yield return Test(new { x }, q => HypothesisTest.ShapiroWilk(q.x, new Random(1), 999));
        }
    }

    private static IEnumerable<Question[]> Shuffles()
    {
        var random = new Random(3);
        for (var i = 0; i < 210; i++)
        {
            var split = random.Next(3, 6);
            var highest = i % 2 == 0 ? 8 : 60;
            int[] steps = [.. Enumerable.Range(0, split + random.Next(3, 6)).Select(_ => random.Next(1, highest))];

            // ordinary values, microseconds since 1970, and changes such as 72.3 - 70.1, which is not quite 2.2
            var stepsPerUnit = new[] { 1, 10, 1e6, 10, 1, 1, 10 }[i % 7];
            var start = new[] { 0, 0, 0, 1000, 1.7e15, 1.7e15, 0 }[i % 7];
            double Value(int step)
            {
                var before = random.Next(600, 750) / 10.0;
                return i % 7 == 6 ? before + step / 10.0 - before : start + step / stepsPerUnit;
            }

            double[] values = [.. steps.Select(Value)];
            var difference = (steps[..split].Average() - steps[split..].Average()) / stepsPerUnit;
            var share = ShareOfSplits(steps, split);

            // 99,999 shuffles find the share with a standard error of root(share * (1 - share) / 99,999), and count one
            // more. Chance hardly ever reaches 5 of these errors. For the difference, the values round far below 1e-9
            var error = 5 * Math.Sqrt(share * (1 - share) / 99_999) + 1e-5;
            yield return Test(
                new { first = values[..split], second = values[split..] },
                q => HypothesisTest.Permutation(q.first, q.second, new Random(1), 99_999),
                [difference, share],
                found => Math.Abs(found[0] - difference) <= 1e-9 * highest / stepsPerUnit
                    && Math.Abs(found[1] - share) <= error);
        }
    }

    private static IEnumerable<Question[]> Tables()
    {
        // in the first five, another table with the same totals is more or less likely by only 8e-9 to 8e-8 of itself
        int[][] tables =
        [
            [54, 35, 184, 99], [60, 29, 178, 105], [20, 38, 40, 106], [279, 862, 441, 1285], [294, 847, 426, 1300],
            [2, 65, 67, 59], [0, 4, 4, 7], [10, 20, 45, 74], [5, 0, 0, 5], [500, 0, 0, 500],
        ];
        var random = new Random(4);
        for (var i = 0; i < 240; i++)
        {
            var highest = new[] { 10, 60, 400 }[i % 3];
            int[] Counts(int n) => [.. Enumerable.Range(0, n).Select(_ => random.Next(1, highest))];
            var counts = i < tables.Length ? tables[i] : Counts(4);
            var (a, b, c, d) = (counts[0], counts[1], counts[2], counts[3]);
            yield return Test(
                new { a, b, c, d }, q => HypothesisTest.FisherExact(Matrix<int>.From([[q.a, q.b], [q.c, q.d]])),
                [a, ShareOfTables(a, b, c, d)]);
            yield return Test(new { a, d }, q => HypothesisTest.McNemar(q.a, q.d), [a]);

            int[][] table = [Counts(3), Counts(3)];
            double[] shares = [.. table[0].Zip(table[1], (m, n) => (m + n) / (double)table.Sum(row => row.Sum()))];
            yield return Test(
                new { table }, q => HypothesisTest.ChiSquaredIndependence(Matrix<int>.From(q.table)),
                [table.Sum(row => ChiSquaredOf(row, [.. shares.Select(share => share * row.Sum())]))]);

            var observed = Counts(5);
            double[] expected = [.. new[] { 0.1, 0.2, 0.4, 0.2, 0.1 }.Select(share => share * observed.Sum())];
            yield return Test(
                new { observed, expected }, q => HypothesisTest.ChiSquaredGoodnessOfFit(q.observed, q.expected),
                [ChiSquaredOf(observed, expected)]);
        }
    }

    private static IEnumerable<Question> Samples()
    {
        var random = new Random(5);
        for (var i = 0; i < 120; i++)
        {
            // y rises with x, so that no covariance is close to 0
            var n = random.Next(3, 12);
            int[] x = [.. Enumerable.Range(0, n).Select(_ => random.Next(1, 100))];
            int[] y = [.. x.Select(step => step + random.Next(50))];

            var (start, unit) = Places[i % Places.Length];
            foreach (var question in SamplesOf("double", x, y, start, unit, step => start + step * unit))
                yield return question;

            // DateTime.Ticks, which a double holds to 128, and amounts of money with more digits than a double
            var ticks = i % 2 * 639_000_000_000_000_000;
            var money = new[] { 0, 1e9m, 1e18m }[i % 3];
            foreach (var question in SamplesOf("long", x, y, ticks, 1, step => ticks + step)) yield return question;
            foreach (var question in SamplesOf("decimal", x, y, (double)money, 0.01, step => money + step / 100m))
                yield return question;
        }
    }

    private static IEnumerable<Question> SamplesOf<T>(
        string type, int[] stepsX, int[] stepsY, double start, double unit, Func<int, T> at) where T : INumber<T>
    {
        // the lambdas below cannot name the type, so write it into their code
        static Question Of<TInputs>(
            string type, TInputs inputs, Func<TInputs, object> call, double? known = null, double within = 1e-9,
            [CallerArgumentExpression(nameof(call))] string code = "") =>
            Ask(inputs, call, known, within,
                code: code.Replace("<T>", $"<{type}>").Replace("<T, T>", $"<{type}, {type}>"));

        T[] x = [.. stepsX.Select(at)];
        T[] y = [.. stepsY.Select(at)];
        double[] a = [.. stepsX.Select(step => step * unit)];
        double[] b = [.. stepsY.Select(step => step * unit)];
        var (n, squares) = (a.Length, Squares(a));
        var products = a.Zip(b, (v, w) => (v - a.Average()) * (w - b.Average())).Sum();

        // these are next to the values, so far from 0 a share of 1e-9 would be more than all of the spread
        yield return Of(type, new { x }, q => SampleStatistics.Mean<T>(q.x), start + a.Average(), 1e-13);
        yield return Of(type, new { x }, q => SampleStatistics.Median<T>(q.x), start + QuantileOf(a, 0.5), 1e-13);
        foreach (var p in new[] { 0, 0.1, 0.77, 1 })
        {
            yield return Of(
                type, new { x, p }, q => SampleStatistics.Quantile<T>(q.x, q.p), start + QuantileOf(a, p), 1e-13);
        }

        yield return Of(type, new { x }, q => SampleStatistics.PopulationVariance<T>(q.x), squares / n);
        yield return Of(type, new { x }, q => SampleStatistics.SampleVariance<T>(q.x), squares / (n - 1));
        yield return Of(type, new { x, y }, q => SampleStatistics.SampleCovariance<T, T>(q.x, q.y), products / (n - 1));
        yield return Of(
            type, new { x, y }, q => SampleStatistics.Correlation<T, T>(q.x, q.y),
            products / Math.Sqrt(squares * Squares(b)));
        yield return Of(type, new { x, y }, q => SampleStatistics.SpearmanCorrelation<T, T>(q.x, q.y));
        yield return Of(type, new { x, y }, q => SampleStatistics.KendallCorrelation<T, T>(q.x, q.y));
    }

    /// <summary>
    /// The statistic and the p-value of a test. If only the statistic is known, they are two questions, so that a wrong
    /// p-value is not called right.
    /// </summary>
    private static Question[] Test<T>(
        T inputs, Func<T, HypothesisTestResult> test, double[]? known = null, Func<double[], bool>? isRight = null,
        [CallerArgumentExpression(nameof(test))] string code = "")
    {
        // a statistic counts standard errors or pairs. So below 1, 1e-9 itself is close enough, also next to 0
        if (known is not null)
            isRight ??= found => Math.Abs(found[0] - known[0]) <= 1e-9 * Math.Max(1, Math.Abs(known[0]))
                && Close(found[1..], known[1..], 1e-9);

        double[] Both(HypothesisTestResult result) => [result.Statistic, result.PValue];
        return known?.Length == 1
            ?
            [
                Ask(inputs, q => test(q).Statistic, known, isRight: isRight, code: code + ".Statistic"),
                Ask(inputs, q => test(q).PValue, code: code + ".PValue"),
            ]
            : [Ask(inputs, q => Both(test(q)), known, isRight: isRight, code: code)];
    }

    private static Question[] Interval<T>(
        T inputs, Func<T, ConfidenceInterval> make, double within = 1e-9,
        [CallerArgumentExpression(nameof(make))] string code = "") =>
        [Ask(inputs, q => EndsOf(make(q)), within: within, code: code)];

    private static double[] EndsOf(ConfidenceInterval interval) => [interval.Lower, interval.Upper];

    private static Question[] Compare<T>(
        T inputs, Func<T, GroupComparison[]> compare,
        [CallerArgumentExpression(nameof(compare))] string code = "") =>
        [
            Ask(
                inputs, q => compare(q).SelectMany(
                    pair => (double[])[pair.Difference, pair.PValue, .. EndsOf(pair.Interval)]).ToArray(),
                code: code),
        ];

    private static double Squares(double[] x) => x.Sum(v => Math.Pow(v - x.Average(), 2));

    private static double StandardError(double[] x) => Math.Sqrt(Squares(x) / (x.Length - 1) / x.Length);

    private static double QuantileOf(double[] x, double p)
    {
        double[] sorted = [.. x.Order()];
        var place = p * (x.Length - 1);
        var (below, above) = (sorted[(int)place], sorted[(int)Math.Ceiling(place)]);
        return below + (place - (int)place) * (above - below);
    }

    /// <summary>The variance between the groups over the variance within them.</summary>
    private static double F(double[][] groups)
    {
        double[] all = [.. groups.SelectMany(group => group)];
        var within = groups.Sum(Squares);
        return (Squares(all) - within) / (groups.Length - 1) / (within / (all.Length - groups.Length));
    }

    private static double ChiSquaredOf(int[] observed, double[] expected) =>
        observed.Zip(expected, (o, e) => (o - e) * (o - e) / e).Sum();

    /// <summary>The share of all splits whose means are at least as far apart as those of the first values.</summary>
    private static double ShareOfSplits(int[] steps, int split)
    {
        // mean1 - mean2 = (n * sum1 - n1 * total) / (n1 * n2), and the first split has the lowest bits
        int[] distances = [.. Enumerable.Range(0, 1 << steps.Length)
            .Where(chosen => BitOperations.PopCount((uint)chosen) == split)
            .Select(chosen => steps.Where((_, i) => (chosen >> i & 1) == 1).Sum())
            .Select(sum => Math.Abs(steps.Length * sum - split * steps.Sum()))];
        return distances.Count(distance => distance >= distances[0]) / (double)distances.Length;
    }

    /// <summary>Fisher's p-value: the share of the tables that are at most as likely, in whole numbers.</summary>
    private static double ShareOfTables(int a, int b, int c, int d)
    {
        // the ways to get k are (a + b choose k) * (c + d choose a + c - k). In the step to k + 1 most factors cancel
        var fewest = Math.Max(0, a - d);
        var ways = Choose(a + b, fewest) * Choose(c + d, a + c - fewest);
        var all = new List<BigInteger>();
        for (var k = fewest; k <= a + Math.Min(b, c); k++)
        {
            all.Add(ways);
            ways = ways * (a + b - k) * (a + c - k) / (k + 1) / (d - a + k + 1);
        }

        BigInteger total = 0, asExtreme = 0;
        foreach (var count in all)
        {
            total += count;
            if (count <= all[a - fewest]) asExtreme += count;
        }

        return Math.Exp(BigInteger.Log(asExtreme) - BigInteger.Log(total));
    }

    private static BigInteger Choose(int n, int k)
    {
        BigInteger ways = 1;
        for (var i = 1; i <= k; i++) ways = ways * (n - k + i) / i;
        return ways;
    }
}
