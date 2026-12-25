using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// Metropolis, on densities where the share of draws up to any value has a formula: its draws, and each of its steps.
/// <see cref="Bias"/> says how a small fault shows, and how often chance looks like one.
/// </summary>
/// <remarks>
/// A pull request sees only large faults: a limit without its correction, a refused step that is not counted, chains
/// that are copies of each other, or an acceptance that is a tenth too high. It cannot see biased draws, as the sum of
/// n errors is never above root(n) of its standard errors, which is 4.5 for 20 problems, and 7 are allowed.
/// <para>
/// The night also sees an acceptance that is 3% too high, steps that lean to one side, and lengths that depend on the
/// place or on earlier steps. No run sees a warm-up that is one step short, or a peak far away that is missed, as each
/// chain begins in a draw of the target.
/// </para>
/// </remarks>
public class MetropolisRules
{
    private const int WarmUp = 1000;
    private const int Kept = 500;

    [Fact]
    public void Sample_FromAKnownDensity_HasItsMiddleWidthAndTails()
    {
        // F(x) is uniform for a right draw x: it has a mean of 1/2, (F(x) - 1/2)^2 has one of 1/12, and a tenth of all
        // F(x) are within 0.05 of an end. Their variances are 1/12, 1/180 and 0.1 * 0.9, so divide by the deviations
        var bias = new Bias();
        var (sum, count) = (0.0, 0);
        Property.ForAll(KnownTarget.WithUnknowns(most: 8), Bias.Seed, (target, seed) =>
        {
            Property.Cover(target.Unknowns.Any(x => x.Slope != 0), 20, "unknowns that depend on each other");
            Property.Cover(target.Unknowns.Any(x => !x.Shape.IsFree), 50, "a limit");
            Property.Cover(target.Unknowns.Any(x => x.HasFarLimits), 50, "a limit that is far away");

            var draws = Sample(target, target.LogDensity, new PhiloxRandom(seed));

            var n = target.Unknowns.Length;
            var uniforms = draws.Select(target.Uniforms).ToArray();
            var errors = Enumerable.Range(0, n).Select(i => (
                Shape: target.Unknowns[i].Shape.Name,
                Middle: uniforms.Average(u => u[i] - 0.5),
                Width: uniforms.Average(u => (u[i] - 0.5) * (u[i] - 0.5) - 1 / 12.0),
                Tails: uniforms.Average(u => (Math.Abs(u[i] - 0.5) > 0.45 ? 1 : 0) - 0.1))).ToArray();

            // two unknowns of one chain can be off together, so they count as one error
            foreach (var part in errors.GroupBy(x => x.Shape).Append(errors.GroupBy(_ => $"{n} unknowns").Single()))
            {
                bias.Add($"{part.Key}, middle", part.Sum(x => x.Middle) * Math.Sqrt(12));
                bias.Add($"{part.Key}, width", part.Sum(x => x.Width) * Math.Sqrt(180));
                bias.Add($"{part.Key}, tails", part.Sum(x => x.Tails) / 0.3);
            }

            (sum, count) = (sum + errors.Sum(x => x.Middle * x.Middle), count + n);
        }).CheckOn(20, turns: 2);

        // a chain is only right in the end. With so short a warm-up, one shape, whose log goes far down, still has too
        // few draws in its tails, by 0.013 deviations. So allow 0.02 there
        bias.AssertNone(mostLeft: part => part.StartsWith("e^-root(t)", StringComparison.Ordinal) ? 0.02 : 0);

        // chains that hardly move have no bias either. One F(x) has a deviation of root(1 / 12). For a normal with n
        // unknowns, a step is worth about 0.3 / n draws (Gelman, Roberts and Gilks, 1996), and only 0.8 of the steps
        // are of that kind. So 4 * 500 steps are worth 480 / n draws, and the average of n is 5.7 over all unknowns:
        // root(1 / 12 * 5.7 / 480) = 0.031. These shapes are harder, and give 0.037. Twice the 0.031 means that three
        // quarters of the draws are lost
        var spread = Math.Sqrt(sum / count);
        TestContext.Current.TestOutputHelper?.WriteLine($"Spread of the averages: {spread:F4}");
        Assert.InRange(spread, 0, 0.06);
    }

    [Fact]
    public void Steps_BetweenTwoPlaces_FollowTheLawOfMetropolis()
    {
        var bias = new Bias();
        Property.ForAll(KnownTarget.WithUnknowns(most: 8), Bias.Seed, (target, seed) =>
        {
            var chains = new List<List<(Vector<double> X, double LogDensity)>>();
            double LogDensity(Vector<double> x)
            {
                var value = target.LogDensity(x);
                chains[^1].Add((x, value));
                return value;
            }

            var draws = Sample(target, LogDensity, new RandomForChains(seed, () => chains.Add([])));
            for (var c = 0; c < chains.Count; c++)
            {
                var steps = StepsOf(target, chains[c], draws[(c * Kept)..((c + 1) * Kept)]);
                AddAcceptance(bias, steps);
                AddDirections(bias, steps);
                AddLengths(bias, steps);
            }
        }).CheckOn(25, turns: 3);

        bias.AssertNone();
    }

    /// <summary>The steps of a chain after its warm-up, from the places that it tried and the draws it kept.</summary>
    private static Step[] StepsOf(
        KnownTarget target, List<(Vector<double> X, double LogDensity)> tried, Vector<double>[] draws)
    {
        // the first draw can be from the warm-up, so begin where the chain moves to another
        var begin = Array.FindIndex(draws, x => !Same(x, draws[0]));
        if (begin < 0) return [];

        var moves = draws.Where((x, k) => k == 0 || !Same(x, draws[k - 1])).ToArray();
        var steps = new List<Step>();

        // each draw is one step, also a refused one, and LogDensity never sees a step onto a limit. So there are no
        // more places left than draws. An earlier place can be the same, as doubles next to a limit are few
        var earliest = Math.Max(0, tried.Count - (draws.Length - begin));
        var first = tried.FindIndex(earliest, place => Same(place.X, draws[begin]));
        Assert.True(first >= 0, "The draws are not the places of the last steps, one for each");
        var (here, next) = (new Place(target, tried[first].X, tried[first].LogDensity), 2);
        foreach (var (x, logDensity) in tried.Skip(first + 1))
        {
            if (Same(x, here.X)) continue; // next to a limit, a short step can round to nothing

            var there = new Place(target, x, logDensity);
            var isAccepted = next < moves.Length && Same(x, moves[next]);
            steps.Add(new Step(here, there, isAccepted));
            if (isAccepted) (here, next) = (there, next + 1);
        }

        Assert.Equal(moves.Length, next);
        return [.. steps];
    }

    // a step is accepted with the probability density(there) / density(here), at most 1. For an unknown with limits
    // that is the density of y, such as log(x), which is the one of x times dx / dy
    private static void AddAcceptance(Bias bias, Step[] steps)
    {
        foreach (var step in steps)
        {
            var probability = Math.Exp(Math.Min(0, step.There.LogFreeDensity - step.Here.LogFreeDensity));
            var (error, variance) = ((step.IsAccepted ? 1 : 0) - probability, probability * (1 - probability));

            var direction = step.There.LogWidth.CompareTo(step.Here.LogWidth) switch
            {
                < 0 => "towards a limit",
                0 => "without limits",
                > 0 => "away from a limit"
            };
            bias.Add($"{(probability > 0.5 ? "likely" : "unlikely")} steps {direction}", error, variance);
        }
    }

    // up is as likely as down, whatever came before
    private static void AddDirections(Bias bias, Step[] steps)
    {
        for (var k = 0; k < steps.Length; k++)
        {
            var change = steps[k].Change(k % steps[k].Here.X.Length);
            if (change != 0 && steps[k].CouldGoBothWays) bias.Add("steps up", Math.Sign(change), 1);
        }
    }

    // compare two steps far apart. Whatever the place of the first and the steps before it, each is as likely to be the
    // longer one, as nothing is learned after the warm-up
    private static void AddLengths(Bias bias, Step[] steps)
    {
        const int apart = 150;
        const int recent = 50;
        int[] both = [.. Enumerable.Range(recent, Math.Max(0, steps.Length - recent))
            .Where(k => steps[k].CouldGoBothWays)];
        if (both.Length < 2 * apart) return;

        for (var j = 0; j < apart; j++)
        {
            var (k, step, other) = (both[j], steps[both[j]], steps[both[j + apart]]);

            // each unknown says from -1 to 1 how much longer the step is, as their units differ
            var n = step.Here.X.Length;
            var longer = Math.Sign(Enumerable.Range(0, n).Sum(i =>
            {
                var (a, b) = (Math.Abs(step.Change(i)), Math.Abs(other.Change(i)));
                return a == b ? 0 : (a - b) / (a + b);
            }));
            if (longer == 0) continue;

            void Add(string part, double weight) => bias.Add(part, longer * weight, weight * weight);
            var place = step.Here.Uniforms[j % n] - 0.5;
            Add("longer steps from a high place", place);
            Add("longer steps from a place far out", Math.Abs(place) - 0.25);

            // three in ten are accepted, or a few less
            var accepted = steps[(k - recent)..k].Average(before => before.IsAccepted ? 1 : 0);
            Add("longer steps after many were accepted", accepted - 0.3);
        }
    }

    private static bool Same(Vector<double> a, Vector<double> b) => a.AsSpan().SequenceEqual(b.AsSpan());

    private static Vector<double>[] Sample(KnownTarget target, Func<Vector<double>, double> logDensity, Random random)
    {
        // begin in a draw of the target, and near it: with a spread that is small beside the distance to a limit
        var start = target.Draw(random);
        double[] spread = [.. target.Unknowns.Select((x, i) =>
            0.1 * Math.Min(x.Unit, Math.Min(start[i] - target.Lower[i], target.Upper[i] - start[i])))];
        var draws = Metropolis.Sample(
            logDensity, start.AsSpan(), spread, random, target.Lower, target.Upper, Kept, WarmUp);

        var all = new List<Vector<double>>();
        draws.Values(x =>
        {
            all.Add(x);
            return 0;
        });
        return [.. all];
    }

    private sealed record Step(Place Here, Place There, bool IsAccepted)
    {
        /// <summary>
        /// Whether the step back from here can be seen too. A long one can round onto a limit on one side only, and the
        /// density is never asked there.
        /// </summary>
        public bool CouldGoBothWays { get; } = !Here.IsFarOut && Enumerable.Range(0, Here.X.Length)
            .All(i => !Here.Target.HasLimit(i) || Math.Abs(There.Free[i] - Here.Free[i]) < 5);

        public double Change(int unknown) => There.Free[unknown] - Here.Free[unknown];
    }

    /// <summary>
    /// A place x that a chain tried. Free is y, which has no limits: the log of the distance to a limit, or the
    /// log-odds between two.
    /// </summary>
    private sealed class Place
    {
        private readonly Lazy<double[]> _uniforms;

        public Place(KnownTarget target, Vector<double> x, double logDensity)
        {
            (Target, X) = (target, x);
            _uniforms = new Lazy<double[]>(() => target.Uniforms(x));
            Free = new double[x.Length];
            for (var i = 0; i < x.Length; i++)
            {
                var below = double.IsFinite(target.Lower[i]) ? Math.Log(x[i] - target.Lower[i]) : 0;
                var above = double.IsFinite(target.Upper[i]) ? Math.Log(target.Upper[i] - x[i]) : 0;
                Free[i] = target.HasLimit(i) ? below - above : x[i];
                LogWidth += below + above;
            }

            LogFreeDensity = logDensity + LogWidth;
        }

        public KnownTarget Target { get; }
        public Vector<double> X { get; }
        public double[] Free { get; }

        /// <summary>The log of dx / dy, up to a constant.</summary>
        public double LogWidth { get; }

        /// <summary>The log density of y.</summary>
        public double LogFreeDensity { get; }

        public double[] Uniforms => _uniforms.Value;
        public bool IsFarOut => Uniforms.Any(u => Math.Abs(u - 0.5) > 0.499);
    }

    /// <summary>Metropolis asks for one whole number for each chain, before its first step.</summary>
    private sealed class RandomForChains(long seed, Action chainBegins) : Random
    {
        private readonly PhiloxRandom _random = new(seed);

        public override long NextInt64()
        {
            chainBegins();
            return _random.NextInt64();
        }

        public override double NextDouble() => _random.NextDouble();
    }
}
