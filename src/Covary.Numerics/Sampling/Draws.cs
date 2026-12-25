using System.Globalization;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Sampling;

/// <summary>
/// Draws from a distribution of several unknowns, made by a sampler: <see cref="Nuts"/> or <see cref="Metropolis"/>.
/// Ask about them with a function of one draw, such as <c>p => p[0] - p[1]</c>.
/// </summary>
/// <remarks>
/// An answer that the draws are too few for is an error, except for a Probability near 0 or 1. An answer that is given
/// can still be wrong: nothing here can show a peak of the density that no chain has found, or that a prior leaves no
/// posterior at all.
/// <para>
/// If more draws do not help, look at the slow unknowns. Where two of them move together, or a standard deviation comes
/// close to 0, write the model in another way.
/// </para>
/// </remarks>
public sealed class Draws
{
    // enough for a mean that is off by about 1/20 of a standard deviation, and to trust the count itself
    private const double DrawsForMean = 400;

    // with 400 draws only 10 lie beyond the 2.5% end of an interval, and 5 or 16 would not be rare
    private const double DrawsBeyondQuantile = 50;

    // below this the count is too rough to work out how many more are needed
    private const double RoughCount = 50;

    private readonly Matrix<double>[] _chains;
    private readonly bool[] _diverged;
    private readonly Lazy<Convergence[]> _unknowns;

    /// <param name="chains">A row for each draw, and a column for each unknown.</param>
    /// <param name="diverged">Whether the path to each draw left the density, for a sampler that follows one.</param>
    /// <param name="pathsCutShort">How many of these paths ended before they turned back.</param>
    internal Draws(Matrix<double>[] chains, bool[][]? diverged = null, int pathsCutShort = 0)
    {
        _chains = chains;
        PathsCutShort = pathsCutShort;
        _diverged = [.. diverged?.SelectMany(chain => chain) ?? []];
        _unknowns = new Lazy<Convergence[]>(
            () => [.. Enumerable.Range(0, chains[0].Columns).Select(i => Convergence.Of(InChains(p => p[i])))]);
    }

    /// <summary>
    /// How many paths of Nuts were cut short after 1,023 steps. The draws are still right, but resemble each other
    /// more, so more of them are needed. It is 0 for Metropolis, which follows no path.
    /// </summary>
    public int PathsCutShort { get; }

    private int Count => _chains.Length * _chains[0].Rows;

    /// <summary>The mean of a value, such as <c>draws.Mean(p => p[0])</c>.</summary>
    /// <remarks>
    /// Some distributions have no mean, and this may still give a number. The usual case is a standard deviation with a
    /// flat prior and only a few readings. The median, <c>Quantile(value, 0.5)</c>, always exists.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The chains have not settled, or the draws are worth fewer than 400 independent ones, or a step of Nuts diverged.
    /// </exception>
    public double Mean(Func<Vector<double>, double> value) => ValuesForMean(value).Mean();

    /// <summary>How uncertain a value is: its standard deviation.</summary>
    /// <inheritdoc cref="Mean" path="/exception" />
    public double StandardDeviation(Func<Vector<double>, double> value) =>
        ValuesForMean(value).SampleStandardDeviation();

    /// <summary>
    /// The value with this probability below it. Those for 0.025 and 0.975 are the ends of a 95% credible interval.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The chains have not settled, or the draws are worth fewer than 400 independent ones, or fewer than 50 of those
    /// lie beyond it, or a step of Nuts diverged. So 0.025 needs 2000 independent draws.
    /// </exception>
    public double Quantile(Func<Vector<double>, double> value, double probability)
    {
        ArgumentNullException.ThrowIfNull(value);
        CheckInsideZeroToOne(probability, nameof(probability));
        CheckUnknowns();

        var quantile = Values(value).Quantile(probability);
        Check($"Quantile {probability}", EffectiveDrawsBelow(value, quantile), DrawsForQuantile(probability));

        return quantile;
    }

    /// <summary>
    /// How likely a condition is: the share of the draws that meet it, such as
    /// <c>draws.Probability(p => p[0] > p[1])</c>. So 0 means that no draw did, and not that it is impossible, and 1
    /// means that every draw did.
    /// </summary>
    /// <remarks>If none of $n$ independent draws met it, it is probably rarer than 3 in $n$.</remarks>
    /// <inheritdoc cref="Mean" path="/exception" />
    public double Probability(Func<Vector<double>, bool> condition)
    {
        ArgumentNullException.ThrowIfNull(condition);
        CheckUnknowns();

        var isTrue = InChains(p => condition(p) ? 1 : 0);
        Check("This probability", Convergence.Of(isTrue).EffectiveDraws, DrawsForMean);

        return isTrue.Average(chain => chain.Mean());
    }

    /// <summary>
    /// How many independent draws would tell as much about a value. The draws of a chain resemble each other, so it is
    /// far below their number, and about 2 if the chains sit in two places. This does not throw.
    /// </summary>
    public double EffectiveDraws(Func<Vector<double>, double> value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return Convergence.Of(InChains(value)).EffectiveDraws;
    }

    /// <summary>
    /// The value in every draw, one chain after the other, for a histogram. Never throws, even after a divergence.
    /// </summary>
    public double[] Values(Func<Vector<double>, double> value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return [.. InChains(value).SelectMany(chain => chain)];
    }

    /// <summary>
    /// A table with a row for each unknown: its median, a 95% credible interval, R-hat, which is close to 1 where the
    /// chains agree, and the effective draws. A ? marks an end that Quantile refuses. It is for people to read, and can
    /// change, so do not parse it.
    /// </summary>
    public override string ToString()
    {
        string[] header = ["", "median", "2.5%", "97.5%", "R-hat", "effective draws"];
        var rows = _unknowns.Value.Select((unknown, i) => RowOf(i, unknown)).Prepend(header).ToArray();

        var widths = header.Select((_, column) => rows.Max(row => row[column].Length)).ToArray();
        var lines = rows.Select(row => string.Join("  ", row.Select((cell, column) => cell.PadLeft(widths[column]))));
        var note = rows.Any(row => row[2].EndsWith('?') || row[3].EndsWith('?'))
            ? "\n? too few draws lie beyond this end, so Quantile refuses it"
            : "";

        var divergences = _diverged.Contains(true) ? $"\n{Divergences()}" : "";
        var cutShort = PathsCutShort > 0
            ? $"\n{PathsCutShort} of {Count} paths were cut short after {HamiltonianPath.MostSteps} steps, which is " +
                "slow, but not wrong"
            : "";
        return string.Join("\n", lines) + note + divergences + cutShort;
    }

    private string[] RowOf(int unknown, Convergence convergence)
    {
        double Unknown(Vector<double> p) => p[unknown];
        var values = Values(Unknown);

        string End(double probability)
        {
            var end = values.Quantile(probability);
            return Text(end) + (EffectiveDrawsBelow(Unknown, end) >= DrawsForQuantile(probability) ? " " : "?");
        }

        var settled = convergence.EffectiveDraws >= DrawsForMean ? "" : ", not settled";
        return
        [
            $"p[{unknown}]", Text(values.Median()), End(0.025), End(0.975), Text(convergence.RHat, "F3"),
            Text(convergence.EffectiveDraws, "F0") + settled
        ];
    }

    private static string Text(double value, string format = "G4") =>
        value.ToString(format, CultureInfo.InvariantCulture);

    private double[] ValuesForMean(Func<Vector<double>, double> value)
    {
        ArgumentNullException.ThrowIfNull(value);
        CheckUnknowns();

        var values = InChains(value);
        var effective = Math.Min(Convergence.Of(values).EffectiveDraws, Convergence.EffectiveDrawsForMean(values));
        Check("This value", effective, DrawsForMean);

        return [.. values.SelectMany(chain => chain)];
    }

    private static double DrawsForQuantile(double probability) =>
        Math.Max(DrawsForMean, DrawsBeyondQuantile / Math.Min(probability, 1 - probability));

    /// <summary>
    /// The effective draws for the share of values up to a limit. A chain can be slow to reach the ends of a
    /// distribution, and quick in its middle.
    /// </summary>
    private double EffectiveDrawsBelow(Func<Vector<double>, double> value, double limit) =>
        Convergence.Of(InChains(p => value(p) <= limit ? 1 : 0)).EffectiveDraws;

    /// <summary>
    /// How many draws had a step that diverged, and in which unknown they are most unusual. That is usually the
    /// standard deviation that comes close to 0.
    /// </summary>
    private string Divergences()
    {
        // among the ranks of all draws, those of an unknown that has nothing to do with it are in the middle on average
        double Unusual(int unknown)
        {
            var ranks = SampleStatistics.Ranks<double>(Values(p => p[unknown]), "values");
            return Math.Abs(ranks.Where((_, i) => _diverged[i]).Average() - (Count + 1) / 2.0);
        }

        var worst = Enumerable.Range(0, _chains[0].Columns).MaxBy(Unusual);
        var values = Values(p => p[worst]);
        var there = values.Where((_, i) => _diverged[i]).ToArray();

        return $"The draws can miss a part of the density: {there.Length} of {Count} draws had a step that diverged. " +
            $"Among them p[{worst}] is most unusual: near {Text(there.Median())}, while its median over all draws is " +
            Text(values.Median());
    }

    /// <summary>
    /// No part of the density may be missing, and a chain that is stuck in one unknown may be in the wrong place in all
    /// of them.
    /// </summary>
    private void CheckUnknowns()
    {
        if (_diverged.Contains(true))
            throw new CalculationException(
                $"{Divergences()}. Try a higher targetAcceptance, such as 0.99. If a value cannot go past a point, " +
                "give it a lower or an upper limit. If a standard deviation is close to 0, write each value as " +
                "mean + deviation * z, with z as the unknown");

        var worst = Enumerable.Range(0, _unknowns.Value.Length).MinBy(i => _unknowns.Value[i].EffectiveDraws);
        Check($"No answer can be trusted yet, because p[{worst}]", _unknowns.Value[worst].EffectiveDraws, DrawsForMean);
    }

    private void Check(string name, double effective, double needed)
    {
        if (effective >= needed) return;

        var times = effective < RoughCount ? 5 : Math.Ceiling(1.5 * needed / effective);
        throw new CalculationException(
            $"{name} has not settled: {Count} draws are worth only {effective:F0} independent ones, and {needed:F0} " +
            $"are needed. Try drawsPerChain: {times * _chains[0].Rows}, and then a longer warmUpPerChain");
    }

    // each call gets a copy of the draw, so it can change it
    private double[][] InChains(Func<Vector<double>, double> value) =>
    [
        .. _chains.Select(chain => Enumerable.Range(0, chain.Rows)
            .Select(i => value(Vector<double>.From(chain.Row(i))))
            .ToArray())
    ];
}
