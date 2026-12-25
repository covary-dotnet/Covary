using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Sampling;

/// <summary>
/// The Metropolis algorithm, a Markov chain Monte Carlo (MCMC) method. It draws from a distribution that is only known
/// as a formula, such as the posterior of a Bayesian model, and needs no gradient.
/// </summary>
public static class Metropolis
{
    // the share of steps to accept that moves a chain on fastest, for a normal in many dimensions, and what one unknown
    // needs more: 44% in all (Gelman, Roberts and Gilks, 1996)
    private const double AcceptanceForMany = 0.234;
    private const double MoreForOne = 0.206;

    // the best step for a normal, in standard deviations
    private const double UsualStep = 2.38;

    // half of this left more ranges of a Cauchy too narrow, and more would slow down the others
    private const double ShareOfFarSteps = 0.2;

    /// <summary>
    /// Runs four chains, and gives their draws. Each draw holds a value for every unknown, in the order of initial.
    /// </summary>
    /// <param name="logDensity">
    /// The log of the density, up to a constant, so the log of the prior plus the log of the likelihood will do for a
    /// posterior. Where a value is impossible, return minus infinity. It is called from this thread, one call at a
    /// time.
    /// </param>
    /// <param name="initial">A guess for each unknown, inside its limits.</param>
    /// <param name="initialSpread">
    /// How far apart the chains start, for each unknown: about as far as the guess may be off. Be generous, because a
    /// second peak of the density that none of them finds is missing from the answer, and nothing shows it.
    /// </param>
    /// <param name="random">
    /// The same seed gives the same draws on the same machine. Another may round differently, and give others.
    /// </param>
    /// <param name="drawsPerChain">
    /// How many to keep from each of the four chains, at least 100. More unknowns need more.
    /// </param>
    /// <param name="lower">
    /// The value that each unknown stays above, such as 0 for a standard deviation. Use minus infinity for none.
    /// </param>
    /// <param name="upper">The value that each unknown stays below. Use infinity for none.</param>
    /// <param name="warmUpPerChain">
    /// How many draws each chain makes first and throws away, while it learns the shape of the density and how long its
    /// steps should be. At least 100, and more unknowns need more.
    /// </param>
    /// <remarks>
    /// Suits up to about 30 unknowns, and Nuts is faster from about 10. The density is never asked for a value on a
    /// limit, or beyond it.
    /// <para>
    /// With flat priors and only about three readings, the ends of a range can come out too close to the middle, and
    /// nothing shows it. Give the deviation a prior that makes values far above the spread of the readings unlikely,
    /// such as an exponential with a mean of ten times that spread.
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// // 7 heads in 10 tosses, of a coin that is probably fair, give or take 0.05
    /// var prior = Normal.FromStandardDeviation(0.5, 0.05);
    /// double LogDensity(Vector&lt;double&gt; p) => prior.LogDensity(p[0]) + new Binomial(10, p[0]).LogProbability(7);
    /// double Share(Vector&lt;double&gt; p) => p[0];
    ///
    /// var draws = Metropolis.Sample(LogDensity, [0.5], [0.1], new Random(1), lower: [0], upper: [1]);
    /// draws.Mean(Share)   // 0.52
    /// </code>
    /// </example>
    /// <exception cref="CalculationException">
    /// The density is 0 at 100 random points around initial. Or the log density is NaN or infinity, or throws one of
    /// these or an ArgumentException. The message names the point. If only a rare far step fails, the chain stays where
    /// it is.
    /// </exception>
    public static Draws Sample(
        Func<Vector<double>, double> logDensity,
        ReadOnlySpan<double> initial,
        ReadOnlySpan<double> initialSpread,
        Random random,
        int drawsPerChain = 50_000,
        ReadOnlySpan<double> lower = default,
        ReadOnlySpan<double> upper = default,
        int warmUpPerChain = 25_000)
    {
        ArgumentNullException.ThrowIfNull(logDensity);
        ArgumentNullException.ThrowIfNull(random);
        ArgumentOutOfRangeException.ThrowIfLessThan(drawsPerChain, 100);
        ArgumentOutOfRangeException.ThrowIfLessThan(warmUpPerChain, 100);
        var start = ChainStart.Checked(initial, initialSpread, lower, upper);

        var chains = new Matrix<double>[ChainStart.Chains];
        for (var c = 0; c < chains.Length; c++)
        {
            // a generator for each chain, so that the draws would be the same if the chains ran side by side
            // not new Random(seed), where each number is the one 55 before minus the one 34 before. With 7 unknowns,
            // the length of a step would then depend on what was accepted before, and the draws would be biased
            var chainRandom = new PhiloxRandom(random.NextInt64());
            chains[c] = RunChain(logDensity, start, chainRandom, drawsPerChain, warmUpPerChain);
        }

        return new Draws(chains);
    }

    /// <summary>One chain, with a row for each draw.</summary>
    private static Matrix<double> RunChain(
        Func<Vector<double>, double> logDensity,
        ChainStart start,
        Random random,
        int drawsPerChain,
        int warmUpSteps)
    {
        // y is the position without limits: the log of a standard deviation, for example. The draws are x again
        var limits = start.Limits;
        var y = start.DrawPosition(logDensity, random);
        var logDensityAtY = limits.LogDensityAt(logDensity, y);

        var n = y.Length;
        var warmUp = new WarmUp(
            start.FirstSteps(y),
            warmUpSteps,
            acceptanceGoal: AcceptanceForMany + MoreForOne / n,
            usualSize: UsualStep / Math.Sqrt(n), // smaller with more unknowns, as they add up
            stepsForOneDraw: 10);
        var kept = new Matrix<double>(drawsPerChain, n);

        double LogDensityAt(Vector<double> position, bool isFar)
        {
            try
            {
                return limits.LogDensityAt(logDensity, position);
            }
            catch (CalculationException) when (isFar)
            {
                // a step this far may leave where logDensity works. A usual step that comes there still throws
                return double.NegativeInfinity;
            }
        }

        for (var step = 0; step < warmUpSteps + drawsPerChain; step++)
        {
            // propose a random step, where a step back would be just as likely
            var isFar = random.NextDouble() < ShareOfFarSteps;
            var proposed = isFar ? FarStepFrom(y, warmUp, random) : StepFrom(y, warmUp, random);
            var logDensityThere = LogDensityAt(proposed, isFar);

            // accept it with the probability density(there) / density(here), at most 1, and stay otherwise
            // take two places, where B is twice as dense as A. From A the chain always accepts B, and from B it accepts
            // A half of the time. So as many go as come when it is twice as often at B, which is what we want
            var acceptance = Math.Min(1, Math.Exp(logDensityThere - logDensityAtY));
            if (random.NextDouble() < acceptance) (y, logDensityAtY) = (proposed, logDensityThere);

            if (step < warmUpSteps)
            {
                warmUp.Learn(y, acceptance);
            }
            else
            {
                // after a step that was refused, the same place counts once more
                limits.FromFree(y).AsSpan().CopyTo(kept.WritableRow(step - warmUpSteps));
            }
        }

        return kept;
    }

    private static Vector<double> StepFrom(Vector<double> y, WarmUp warmUp, Random random)
    {
        // z is independent standard normals, and L * z has the covariance L * L^T. So where the draws lie along a
        // narrow ridge, most steps go along it too
        var z = Vector<double>.Create(y.Length, _ => Normal.Standard.Sample(random));
        return y + warmUp.StepSize * (warmUp.Shape * z);
    }

    /// <summary>A step that is sometimes huge, for a density with heavy tails.</summary>
    private static Vector<double> FarStepFrom(Vector<double> y, WarmUp warmUp, Random random)
    {
        // a tail such as 1 / x^2 has draws 1,000 deviations out. Normal steps need about 1,000^2 to get there, and one
        // from a Cauchy distribution can do it at once. Move one unknown, as all of them together would nearly always
        // miss
        var i = random.Next(y.Length);
        var deviation = Vector<double>.From(warmUp.Shape.Row(i)).Norm;

        var there = y[..];
        there[i] += new Cauchy(0, UsualStep * deviation).Sample(random);
        return there;
    }
}
