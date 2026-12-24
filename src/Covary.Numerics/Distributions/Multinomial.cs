using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// How often each of a few options is chosen in $n$ independent trials, such as the number of ones, twos and so on in
/// 60 rolls of a die. For options with probabilities $p_i$, the counts $k_i$ have the probability
/// $n! \prod_i p_i^{k_i} / k_i!$. A trial is a <see cref="Categorical"/>, and with two options it is a
/// <see cref="Binomial"/>.
/// </summary>
/// <remarks>For probabilities, about 12 digits are right, and 9 for a billion trials or thousands of options.</remarks>
public sealed class Multinomial
{
    private readonly int _trials;
    private readonly int _options;
    private readonly Categorical _trial;

    /// <param name="trials">At least 0.</param>
    /// <param name="weights">
    /// One for each option, at least 0. They need not add up to 1: <c>[2, 5, 3]</c> is the same choice as
    /// <c>[0.2, 0.5, 0.3]</c>.
    /// </param>
    public Multinomial(int trials, ReadOnlySpan<double> weights)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(trials);

        _trials = trials;
        _options = weights.Length;
        _trial = new Categorical(weights);
    }

    /// <summary>The average count of each option, $np_i$.</summary>
    public Vector<double> Mean => Vector<double>.Create(_options, i => _trials * _trial.Probability(i));

    /// <summary>
    /// The variance of each count, which is that of a <see cref="Binomial"/>, and the covariance $-np_i p_j$ of each
    /// two. It is singular, because the counts have a fixed total.
    /// </summary>
    // counts vary against each other, because a trial that goes to one option is lost for the rest
    // in one trial at most one of two counts is 1, so the average of their product is 0 and the covariance is
    // 0 - p_i * p_j. The trials are independent, so their covariances add up
    public Matrix<double> Covariance => Matrix<double>.CreateSymmetric(_options, (i, j) => i == j
        ? new Binomial(_trials, _trial.Probability(i)).Variance
        : -_trials * _trial.Probability(i) * _trial.Probability(j));

    /// <summary>The probability mass function: the probability of exactly these counts.</summary>
    /// <param name="counts">One for each option. They add up to the number of trials.</param>
    public double Probability(ReadOnlySpan<int> counts) => Math.Exp(LogProbability(counts));

    /// <summary>
    /// The log of the probability. It still tells counts apart where the probability rounds to 0, and is minus infinity
    /// if an option with a weight of 0 was chosen.
    /// </summary>
    /// <param name="counts">One for each option. They add up to the number of trials.</param>
    public double LogProbability(ReadOnlySpan<int> counts)
    {
        if (counts.Length != _options)
            throw new ArgumentException($"Expected {_options} counts, but got {counts.Length}", nameof(counts));
        CheckNotNegative(counts, nameof(counts));

        var total = 0L;
        foreach (var count in counts) total += count;
        if (total != _trials)
            throw new ArgumentException(
                $"counts must add up to the {_trials} trials, but they add up to {total}", nameof(counts));

        // probability = n! / (k_1! * k_2! * ...) * p_1^k_1 * p_2^k_2 * ..., for the counts k of n trials
        // the powers are the probability of one sequence of options, and the factorials count the sequences
        // for many trials these do not fit in a double, so divide Poisson probabilities, where each count has a mean of
        // n * p_i and their total a mean of n. All powers of n and e cancel:
        // probability = Poisson(k_1) * Poisson(k_2) * ... / Poisson(n)
        var logProbability = -Poisson.LogProbability(_trials, _trials);
        for (var i = 0; i < _options; i++)
        {
            logProbability += Poisson.LogProbability(counts[i], _trials * _trial.Probability(i));
        }

        return logProbability;
    }

    /// <summary>
    /// Draws the count of each option, in the order of the weights. It runs every trial, so the time it takes grows
    /// with the number of trials.
    /// </summary>
    public int[] Sample(Random random)
    {
        var counts = new int[_options];
        for (var trial = 0; trial < _trials; trial++)
        {
            counts[_trial.Sample(random)]++;
        }

        return counts;
    }
}
