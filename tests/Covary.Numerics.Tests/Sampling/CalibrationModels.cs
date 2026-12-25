using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// The models that the samplers are calibrated on. Each has a simulation, the log posterior that belongs to it, and a
/// way to sample from that, or from another one with a mistake in it.
/// </summary>
/// <remarks>
/// The simulation draws with Sample of a distribution, and the posterior uses its LogDensity, so a mistake in one of
/// them shows as well. The samplers start from the prior, as they may not know the true values.
/// </remarks>
internal static class CalibrationModels
{
    private const double None = double.NegativeInfinity;

    // enough for over 400 effective draws of every unknown, which Draws asks for
    private const int NutsDraws = 750;
    private const int NutsWarmUp = 500;
    private const int MetropolisDraws = 2_500;
    private const int MetropolisWarmUp = 1_500;

    private static Func<Vector<double>, Evaluation<double>> WithGradient(Func<VariableVector, Variable> logDensity) =>
        p => Gradient.ByReverseMode(logDensity, p);

    private static Func<Vector<double>, double> Value(Func<VariableVector, Variable> logDensity) =>
        p => logDensity(p).Value;

    /// <summary>Eight readings of one thing. Neither its value nor the spread of the readings is known.</summary>
    public static class Readings
    {
        private static readonly Normal MeanPrior = Normal.FromStandardDeviation(20, 3);
        private static readonly Gamma SpreadPrior = new(2, rate: 2);

        public static readonly Simulation<Vector<double>> Simulation = new(
            "readings",
            ["mean", "spread"],
            random => [MeanPrior.Sample(random), SpreadPrior.Sample(random)],
            (p, random) => Vector<double>.From(Normal.FromStandardDeviation(p[0], p[1]).Sample(random, 8)),
            (p, readings) => LogLikelihood(p, readings).Value);

        public static Variable LogPosterior(VariableVector p, Vector<double> readings) =>
            LogPrior(p) + LogLikelihood(p, readings);

        public static Variable LogPrior(VariableVector p) =>
            p[0].Map(MeanPrior.LogDensity) + p[1].Map(SpreadPrior.LogDensity);

        private static Variable LogLikelihood(VariableVector p, Vector<double> readings)
        {
            var errors = (readings - p[0]) / p[1];
            return -errors.Dot(errors) / 2 - readings.Length * Variable.Log(p[1]);
        }

        public static Draws SampleWithNuts(Func<VariableVector, Variable> logDensity, Random random) => Nuts.Sample(
            WithGradient(logDensity), [20, 1], [3, 1], random,
            lower: [None, 0], drawsPerChain: NutsDraws, warmUpPerChain: NutsWarmUp);

        public static Draws SampleWithMetropolis(Func<VariableVector, Variable> logDensity, Random random) =>
            Metropolis.Sample(
                Value(logDensity), [20, 1], [3, 1], random, lower: [None, 0], drawsPerChain: MetropolisDraws,
                warmUpPerChain: MetropolisWarmUp);
    }

    /// <summary>
    /// How often something happened on each of 12 days. On some days nothing can happen, and on the others the count is
    /// a Poisson. So the share of quiet days has a limit on both sides, and the rate one at 0.
    /// </summary>
    public static class Counts
    {
        private static readonly Beta SharePrior = new(2, 2);
        private static readonly Gamma RatePrior = new(3, rate: 1);

        public static readonly Simulation<int[]> Simulation = new(
            "counts",
            ["share", "rate"],
            random => [SharePrior.Sample(random), RatePrior.Sample(random)],
            (p, random) =>
            [
                .. Enumerable.Range(0, 12).Select(
                    _ => random.NextDouble() < p[0] ? 0 : new Poisson(p[1]).Sample(random))
            ],
            (p, counts) => LogLikelihood(p, counts).Value);

        public static Variable LogPosterior(VariableVector p, int[] counts) =>
            p[0].Map(SharePrior.LogDensity) + p[1].Map(RatePrior.LogDensity) + LogLikelihood(p, counts);

        private static Variable LogLikelihood(VariableVector p, int[] counts)
        {
            // a day without events is a quiet one, or one where the Poisson gave 0, with a probability of e^-rate
            var (share, rate) = (p[0], p[1]);
            var zeros = counts.Count(count => count == 0);
            return zeros * Variable.Log(share + (1 - share) * Variable.Exp(-rate))
                + (counts.Length - zeros) * (Variable.Log(1 - share) - rate)
                + counts.Sum() * Variable.Log(rate);
        }

        public static Draws SampleWithNuts(Func<VariableVector, Variable> logDensity, Random random) => Nuts.Sample(
            WithGradient(logDensity), [0.5, 3], [0.2, 2], random, [0, 0], [1, double.PositiveInfinity], NutsDraws,
            NutsWarmUp);

        public static Draws SampleWithMetropolis(Func<VariableVector, Variable> logDensity, Random random) =>
            Metropolis.Sample(
                Value(logDensity), [0.5, 3], [0.2, 2], random, [0, 0], [1, double.PositiveInfinity], MetropolisDraws,
                MetropolisWarmUp);
    }

    /// <summary>Logistic regression: whether each of 30 patients got better, by their dose and their age.</summary>
    public static class Patients
    {
        private static readonly Normal Prior = Normal.FromStandardDeviation(0, 1.5);

        // a row for each patient: 1 for the intercept, a dose from -2 to 2, and an age from -1.25 to 1.25
        private static readonly Matrix<double> X = Matrix<double>.Create(
            30, 3, (i, j) => j == 0 ? 1 : j == 1 ? i % 5 - 2 : (i / 5 - 2.5) / 2);

        public static readonly Simulation<Vector<double>> Simulation = new(
            "patients",
            ["intercept", "dose", "age"],
            random => Vector<double>.From(Prior.Sample(random, 3)),
            (p, random) =>
            {
                var scores = X * p;
                return Vector<double>.Create(
                    scores.Length, i => random.NextDouble() < 1 / (1 + Math.Exp(-scores[i])) ? 1 : 0);
            },
            (p, gotBetter) => LogLikelihood(p, gotBetter).Value);

        public static Variable LogPosterior(VariableVector p, Vector<double> gotBetter) =>
            p.Map(Prior.LogDensity).Sum() + LogLikelihood(p, gotBetter);

        private static Variable LogLikelihood(VariableVector p, Vector<double> gotBetter)
        {
            // log(1 + e^s), where e^s may be too large for a double
            static Dual Softplus(Dual s) => s.Value > 0 ? s + Dual.Log(1 + Dual.Exp(-s)) : Dual.Log(1 + Dual.Exp(s));

            var scores = X * p;
            return scores.Dot(gotBetter) - scores.Map(Softplus).Sum();
        }

        public static Draws SampleWithNuts(Func<VariableVector, Variable> logDensity, Random random) => Nuts.Sample(
            WithGradient(logDensity), [0, 0, 0], [1.5, 1.5, 1.5], random,
            drawsPerChain: NutsDraws, warmUpPerChain: NutsWarmUp);
    }

    /// <summary>
    /// A hierarchical model: what coaching did in each of eight schools, as in <see cref="NutsTests"/>. The unknowns
    /// are the mean of all schools, their spread, and how many spreads each school is from the mean.
    /// </summary>
    public static class Schools
    {
        private static readonly double[] Errors = [15, 10, 16, 11, 9, 11, 10, 18];
        private static readonly Vector<double> Precisions = Vector<double>.From([.. Errors.Select(x => 1 / x)]);
        private static readonly Normal MeanPrior = Normal.FromStandardDeviation(0, 10);
        private static readonly Gamma SpreadPrior = new(2, rate: 0.2);

        public static readonly Simulation<Vector<double>> Simulation = new(
            "schools",
            ["mean", "spread", .. Errors.Select((_, i) => $"school {i + 1}")],
            random =>
            [
                MeanPrior.Sample(random), SpreadPrior.Sample(random), .. Normal.Standard.Sample(random, Errors.Length)
            ],
            (p, random) => Vector<double>.Create(
                Errors.Length, i => Normal.FromStandardDeviation(p[0] + p[1] * p[i + 2], Errors[i]).Sample(random)),
            (p, effects) => LogLikelihood(p, effects).Value);

        public static Variable LogPosterior(VariableVector p, Vector<double> effects) =>
            p[0].Map(MeanPrior.LogDensity) + p[1].Map(SpreadPrior.LogDensity) - p[2..].Dot(p[2..]) / 2
            + LogLikelihood(p, effects);

        private static Variable LogLikelihood(VariableVector p, Vector<double> effects)
        {
            var misses = (effects - (p[0] + p[1] * p[2..])).PointwiseMultiply(Precisions);
            return -misses.Dot(misses) / 2;
        }

        public static Draws SampleWithNuts(Func<VariableVector, Variable> logDensity, Random random) => Nuts.Sample(
            WithGradient(logDensity),
            [0, 10, .. new double[Errors.Length]],
            [10, 7, .. Enumerable.Repeat(1.0, Errors.Length)],
            random,
            drawsPerChain: NutsDraws,
            lower: [None, 0, .. Enumerable.Repeat(None, Errors.Length)],
            warmUpPerChain: NutsWarmUp);
    }
}
