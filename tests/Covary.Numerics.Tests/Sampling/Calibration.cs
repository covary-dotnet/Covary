using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// Simulation-based calibration (Talts, Betancourt, Simpson, Vehtari and Gelman, 2018). It checks a sampler together
/// with the model that it is given, and needs no known answer.
/// </summary>
/// <remarks>
/// Draw the unknowns from the prior, and data from them. Among all the unknowns that could have led to these data, the
/// true ones are then just another draw from the posterior. So among 100 draws of a right sampler, the rank of the true
/// value is equally likely to be any of the 101 places, and over many data sets the ranks are uniform.
/// <para>
/// A sampler that ignores the data and draws from the prior passes that. So the log likelihood is ranked too (Modrak
/// and others, 2023): the true unknowns fit their own data better than draws from the prior do.
/// </para>
/// <para>
/// With 1,000 data sets, 19 of 20 runs find draws that are all off by a fifth of a standard deviation, or 20% too close
/// together. An error of half that size mostly stays hidden, and so does one that is only in the tails, or that comes
/// with a few data sets.
/// </para>
/// </remarks>
internal sealed class Calibration
{
    /// <summary>How often <see cref="AssertRight"/> fails for a sampler that is right: once in 10,000 seeds.</summary>
    public const double ChanceOfFalseAlarm = 1e-4;

    // ranks need draws that hardly depend on each other. Draws refuses fewer than 400 effective ones, so 100 that lie
    // evenly among them are at least 4 effective draws apart
    private const int Kept = 100;

    private readonly string _model;
    private readonly long _seed;
    private readonly DataSet[] _dataSets;

    private Calibration(string model, string[] unknowns, long seed, DataSet[] dataSets)
    {
        _model = model;
        _seed = seed;
        _dataSets = dataSets;
        Checks =
        [
            .. unknowns.Append("log likelihood")
                .SelectMany((quantity, i) => ChecksOf(quantity, [.. dataSets.Select(data => data.Ranks[i])]))
        ];
    }

    /// <summary>Three for each unknown, and three for the log likelihood.</summary>
    public Check[] Checks { get; }

    /// <summary>
    /// The probability that the worst check of a right sampler is as bad as here. With m checks, one of them has a
    /// p-value below p with a probability of at most m * p (Bonferroni), also where the checks depend on each other.
    /// </summary>
    public double PValue => Math.Min(1, Checks.Length * Worst.PValue);

    public Check Worst => Checks.MinBy(check => check.PValue)!;

    /// <summary>For how many data sets Covary gives no answer, as a step diverged or the draws are too few.</summary>
    public int Refused => _dataSets.Count(data => data.Refusal is not null);

    /// <param name="sample">Draws from the posterior for these data. It is called from several threads at once.</param>
    /// <param name="seed">Data set i takes all its random numbers from stream i of this seed, from 1 on.</param>
    public static Calibration Run<TData>(
        Simulation<TData> model, Func<TData, Random, Draws> sample, int dataSets, long seed)
    {
        // without a limit .NET adds a thread every second, as each step is long, and they get in each other's way
        var results = new DataSet[dataSets];
        var limit = new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount };
        Parallel.For(0, dataSets, limit, i =>
        {
            try
            {
                results[i] = Rank(model, sample, new PhiloxRandom(seed, stream: i + 1));
            }
            catch (CalculationException error)
            {
                // without draws there is no rank, and leaving the data set out would hide it
                throw new InvalidOperationException(
                    $"{model.Name}: no draws for data set {i + 1} of seed {seed}. {error.Message}", error);
            }
        });

        return new Calibration(model.Name, model.Unknowns, seed, results);
    }

    private static DataSet Rank<TData>(Simulation<TData> model, Func<TData, Random, Draws> sample, Random random)
    {
        var truth = model.DrawUnknowns(random);
        var data = model.DrawData(truth, random);
        var draws = sample(data, random);

        var unknowns = Enumerable.Range(0, truth.Length);
        var values = unknowns.Select(i => draws.Values(p => p[i])).ToArray();
        var gap = values[0].Length / Kept;
        var kept = Enumerable.Range(0, Kept)
            .Select(k => Vector<double>.Create(truth.Length, i => values[i][k * gap]))
            .ToArray();

        double[] ranks =
        [
            .. unknowns.Select(i => RankOf(truth[i], kept.Select(p => p[i]), random)),
            RankOf(model.LogLikelihood(truth, data), kept.Select(p => model.LogLikelihood(p, data)), random)
        ];

        return new DataSet(ranks, RefusalOf(draws, truth.Length));
    }

    /// <summary>
    /// The rank of the true value among the draws, from 0 to 1. It is one of the 101 places at random where some are
    /// equal, and a random point within its place. So for a right sampler it is exactly uniform.
    /// </summary>
    private static double RankOf(double truth, IEnumerable<double> draws, Random random)
    {
        var (below, equal) = (0, 0);
        foreach (var draw in draws)
        {
            if (draw < truth) below++;
            if (draw == truth) equal++;
        }

        return (below + random.NextDouble() * (equal + 1)) / (Kept + 1);
    }

    /// <summary>What Covary says if it refuses the mean of an unknown, and null if it gives them all.</summary>
    /// <remarks>
    /// A refused data set still counts, with the draws that <see cref="Draws.Values"/> gives. Whether a chain diverges
    /// depends on where it went, so leaving out those that did would take away draws from the hard part of the
    /// posterior, and nothing would promise uniform ranks any more. Running it again until it passes does the same.
    /// </remarks>
    private static string? RefusalOf(Draws draws, int unknowns)
    {
        try
        {
            for (var i = 0; i < unknowns; i++) draws.Mean(p => p[i]);
            return null;
        }
        catch (CalculationException error)
        {
            return error.Message;
        }
    }

    private static IEnumerable<Check> ChecksOf(string quantity, double[] ranks)
    {
        var (middle, width, shape) = PValues(ranks);
        var average = ranks.Average();
        yield return new Check(
            quantity, middle, $"their mean is {average:F3} and not 0.5, so the draws are too " +
                (average > 0.5 ? "low" : "high"));

        var distance = ranks.Average(rank => Math.Abs(rank - 0.5));
        yield return new Check(
            quantity, width, $"they are {distance:F3} from the middle on average and not 0.25, so the draws are too " +
                (distance > 0.25 ? "close together" : "far apart"));

        yield return new Check(quantity, shape, $"in ten equal parts there are {string.Join(", ", Tenths(ranks))}");
    }

    /// <summary>
    /// How surprising the ranks are if they are uniform: their mean, how far they are from the middle, and how many are
    /// in each tenth. The first two find a small error soonest, and the last finds any shape.
    /// </summary>
    internal static (double Middle, double Width, double Shape) PValues(double[] ranks)
    {
        // a uniform u has a mean of 1/2 and a variance of 1/12
        // (u - 1/2)^2 has a mean of 1/12, and a variance of 1/80 - 1/144 = 1/180
        double n = ranks.Length;
        var middle = (ranks.Average() - 0.5) * Math.Sqrt(12 * n);
        var width = (ranks.Average(u => (u - 0.5) * (u - 0.5)) - 1 / 12.0) * Math.Sqrt(180 * n);

        return (
            2 * Normal.Standard.ProbabilityAbove(Math.Abs(middle)),
            2 * Normal.Standard.ProbabilityAbove(Math.Abs(width)),
            HypothesisTest.ChiSquaredGoodnessOfFit(Tenths(ranks), [.. Enumerable.Repeat(n / 10, 10)]).PValue);
    }

    private static int[] Tenths(double[] ranks)
    {
        var counts = new int[10];
        foreach (var rank in ranks) counts[(int)(10 * rank)]++;
        return counts;
    }

    /// <param name="mostRefused">How many data sets may be refused. Their number is always in the message.</param>
    public void AssertRight(int mostRefused)
    {
        Assert.True(PValue > ChanceOfFalseAlarm, $"The ranks are not uniform. {this}");
        Assert.True(Refused <= mostRefused, $"More than {mostRefused} data sets were refused. {this}");
    }

    public override string ToString()
    {
        var first = Array.FindIndex(_dataSets, data => data.Refusal is not null);
        var refusal = first < 0 ? "" : $", the first of them data set {first + 1}: {_dataSets[first].Refusal}";

        // a few data sets with a stuck chain show here. If every one is a little off, this one is as good as any
        var quantity = Array.IndexOf(Checks, Worst) / 3;
        var furthest = _dataSets.Index().MaxBy(data => Math.Abs(data.Item.Ranks[quantity] - 0.5));

        return $"{_model}, seed {_seed}, {_dataSets.Length} data sets: p = {PValue:G2} for {Checks.Length} checks. " +
            $"The worst is the {Worst.Quantity}, with p = {Worst.PValue:G2}: of its ranks, {Worst.Finding}. The one " +
            $"furthest out is {furthest.Item.Ranks[quantity]:F3}, of data set {furthest.Index + 1}. " +
            $"{Refused} refused{refusal}";
    }

    /// <summary>One way in which the ranks of a quantity could fail to be uniform.</summary>
    internal sealed record Check(string Quantity, double PValue, string Finding);

    private sealed record DataSet(double[] Ranks, string? Refusal);
}
