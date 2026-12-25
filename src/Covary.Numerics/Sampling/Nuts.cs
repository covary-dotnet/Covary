using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Sampling;

/// <summary>
/// The No-U-Turn Sampler, a kind of Hamiltonian Monte Carlo (HMC) that finds the length of its paths by itself. It
/// draws from a distribution that is only known as a formula, such as the posterior of a Bayesian model, and follows
/// the gradient of its density.
/// </summary>
public static class Nuts
{
    /// <summary>
    /// Runs four chains, and gives their draws. Each draw holds a value for every unknown, in the order of initial.
    /// </summary>
    /// <param name="logDensity">
    /// The log of the density, up to a constant, and its gradient, such as
    /// <c>p => Gradient.ByReverseMode(LogDensity, p)</c>. It is called from this thread, one call at a time.
    /// </param>
    /// <param name="initial">A guess for each unknown, inside its limits.</param>
    /// <param name="initialSpread">
    /// How far apart the chains start, for each unknown: about as far as the guess may be off. Be generous, because a
    /// second peak of the density that none of them finds is missing from the answer, and nothing shows it.
    /// </param>
    /// <param name="random">
    /// The same seed gives the same draws on the same machine. Another may round differently, and give others.
    /// </param>
    /// <param name="drawsPerChain">How many to keep from each of the four chains, at least 100.</param>
    /// <param name="lower">
    /// The value that each unknown stays above, such as 0 for a standard deviation. Use minus infinity for none.
    /// </param>
    /// <param name="upper">The value that each unknown stays below. Use infinity for none.</param>
    /// <param name="warmUpPerChain">
    /// How many draws each chain makes first and throws away, while it learns the shape of the density and how long its
    /// steps should be. At least 100.
    /// </param>
    /// <param name="targetAcceptance">
    /// The share of steps to accept, above 0 and below 1. More takes shorter steps, which are slower, and can follow a
    /// density that bends more sharply. Above 0.99 the warm-up only comes close to it.
    /// </param>
    /// <remarks>
    /// Choose this over Metropolis for more than about 10 unknowns. It suits up to about 200, and none that are whole
    /// numbers, or that a condition such as $p_0 &lt; p_1$ cuts off.
    /// <para>
    /// Where the density bends too sharply for a step, the step diverges, and the draws can miss that part, so Draws
    /// refuses to answer. PyMC and Stan only warn there, which is why targetAcceptance is 0.95 here and not their 0.8.
    /// If steps still diverge, try 0.99, and then write the model in another way, or narrow the prior of a value that
    /// goes far out.
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// // five readings of a thermometer, where neither the temperature nor the size of its errors is known
    /// Vector&lt;double&gt; readings = [20.4, 19.8, 20.6, 20.0, 20.7];
    /// Variable LogDensity(VariableVector p)
    /// {
    ///     var errors = (readings - p[0]) / p[1];
    ///     return -errors.Dot(errors) / 2 - 6 * Variable.Log(p[1]);
    /// }
    ///
    /// var draws = Nuts.Sample(
    ///     p => Gradient.ByReverseMode(LogDensity, p),
    ///     initial: [20, 1], initialSpread: [1, 1], new Random(1), lower: [double.NegativeInfinity, 0]);
    /// draws.Mean(p => p[0])   // 20.3
    /// </code>
    /// </example>
    /// <exception cref="CalculationException">
    /// The density is 0 at 100 random points around initial. Or the gradient is over 1% off what the values nearby say,
    /// or one of them is not finite, or logDensity throws one of these or an ArgumentException. The message names the
    /// point. In the warm-up, which may try values that are far out, such a point counts as a density of 0 instead.
    /// </exception>
    public static Draws Sample(
        Func<Vector<double>, Evaluation<double>> logDensity,
        ReadOnlySpan<double> initial,
        ReadOnlySpan<double> initialSpread,
        Random random,
        int drawsPerChain = 4_000,
        ReadOnlySpan<double> lower = default,
        ReadOnlySpan<double> upper = default,
        int warmUpPerChain = 2_000,
        double targetAcceptance = 0.95)
    {
        ArgumentNullException.ThrowIfNull(logDensity);
        ArgumentNullException.ThrowIfNull(random);
        ArgumentOutOfRangeException.ThrowIfLessThan(drawsPerChain, 100);
        ArgumentOutOfRangeException.ThrowIfLessThan(warmUpPerChain, 100);
        CheckInsideZeroToOne(targetAcceptance, nameof(targetAcceptance));
        var start = ChainStart.Checked(initial, initialSpread, lower, upper);
        CheckGradient(logDensity, start, random);

        var chains = new Matrix<double>[ChainStart.Chains];
        var diverged = new bool[ChainStart.Chains][];
        var pathsCutShort = 0;

        for (var c = 0; c < chains.Length; c++)
        {
            // not new Random(seed), whose numbers depend on each other, as Metropolis explains
            var chainRandom = new PhiloxRandom(random.NextInt64());
            var (y, density, path) = WarmedUp(logDensity, start, chainRandom, warmUpPerChain, targetAcceptance);

            chains[c] = new Matrix<double>(drawsPerChain, y.Length);
            diverged[c] = new bool[drawsPerChain];
            for (var i = 0; i < drawsPerChain; i++)
            {
                (y, density) = path.Next(y, density);
                start.Limits.FromFree(y).AsSpan().CopyTo(chains[c].WritableRow(i));
                diverged[c][i] = path.HasDiverged;
                if (path.WasCutShort) pathsCutShort++;
            }
        }

        return new Draws(chains, diverged, pathsCutShort);
    }

    /// <summary>
    /// Where a chain is after its warm-up, without limits, and the path that makes all its draws from there.
    /// </summary>
    private static (Vector<double> Y, Evaluation<double> Density, HamiltonianPath Path) WarmedUp(
        Func<Vector<double>, Evaluation<double>> logDensity,
        ChainStart start,
        Random random,
        int steps,
        double targetAcceptance)
    {
        Evaluation<double> DensityAt(Vector<double> position) => start.Limits.EvaluateAt(logDensity, position);

        // the first steps are wild, and may go where logDensity fails. Until the warm-up ends, that is a density of 0
        Evaluation<double> DensityOrZeroAt(Vector<double> position)
        {
            try
            {
                return DensityAt(position);
            }
            catch (CalculationException)
            {
                return new Evaluation<double>(double.NegativeInfinity, new Vector<double>(position.Length));
            }
        }

        var y = start.DrawPosition(p => logDensity(p).Value, random);
        var density = DensityAt(y);

        // for n independent normals, the best size falls with the fourth root of n (Neal, 2011)
        // the draws of a chain hardly resemble each other, so each counts as one
        var warmUp = new WarmUp(
            start.FirstSteps(y), steps, targetAcceptance, usualSize: Math.Pow(y.Length, -0.25), stepsForOneDraw: 1);

        for (var i = 0; i < steps; i++)
        {
            var path = new HamiltonianPath(DensityOrZeroAt, warmUp.Shape, warmUp.StepSize, random);
            (y, density) = path.Next(y, density);
            warmUp.Learn(y, path.Acceptance);
        }

        return (y, density, new HamiltonianPath(DensityAt, warmUp.Shape, warmUp.StepSize, random));
    }

    /// <summary>
    /// Compares the gradient with the values on both sides of one point. A wrong one still gives the right draws, but
    /// so slowly that the program seems to hang.
    /// </summary>
    private static void CheckGradient(
        Func<Vector<double>, Evaluation<double>> logDensity, ChainStart start, Random random)
    {
        var limits = start.Limits;
        var y = start.DrawPosition(p => logDensity(p).Value, random);
        limits.EvaluateAt(logDensity, y); // throws if the gradient is not finite, or has the wrong length

        // read both at once, as the function may use the vector of its gradient again
        (double Value, double Derivative) At(Vector<double> x, int i)
        {
            var density = logDensity(x);
            return (density.Value, density.Gradient[i]);
        }

        var firstSteps = start.FirstSteps(y);
        for (var i = 0; i < y.Length; i++)
        {
            // a very short distance can drown in rounding, so try a longer one too. An even longer one could step over
            // the whole peak, where a wrong gradient can fit by chance
            if (Fits(1e-5, out _, out _) || Fits(1e-3, out var derivative, out var estimate)) continue;

            throw new CalculationException(
                $"The gradient by p[{i}] is {derivative:G4} at p = {limits.FromFree(y)}, but the values nearby " +
                $"say {estimate:G4}. Check the gradient, or let Gradient.ByReverseMode work it out");

            bool Fits(double shareOfFirstStep, out double derivative, out double estimate)
            {
                // move y and not x, which could pass a limit. Doubles near y are up to 2e-16 * |y| apart, so move by
                // a few of them at least
                var distance = Math.Max(shareOfFirstStep * firstSteps[i], 1e-15 * Math.Abs(y[i]));
                var (above, below) = (y[..], y[..]);
                above[i] += distance;
                below[i] -= distance;
                var (xAbove, xBelow) = (limits.FromFree(above), limits.FromFree(below));
                var change = xAbove[i] - xBelow[i];
                var (valueAbove, derivativeAbove) = At(xAbove, i);
                var (valueBelow, derivativeBelow) = At(xBelow, i);
                estimate = (valueAbove - valueBelow) / change;

                // not the derivative at y, because after rounding y is not quite in the middle
                derivative = (derivativeAbove + derivativeBelow) / 2;

                // 1% is far more than such an estimate is off, unless rounding hides the change of the value
                var allowed = 0.01 * Math.Max(Math.Abs(estimate), Math.Abs(derivative))
                    + 1e-13 * Math.Abs(valueAbove / change);
                return Math.Abs(estimate - derivative) <= allowed;
            }
        }
    }
}
