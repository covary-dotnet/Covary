namespace Covary.Numerics.Distributions;

/// <summary>
/// The lower and upper tail probabilities of a count, for <see cref="Hypergeometric"/>, <see cref="BetaBinomial"/> and
/// <see cref="Categorical"/>.
/// </summary>
/// <remarks>
/// Thousands of rounded probabilities can add up to 0.999999999. So add up the smaller tail, below the mean or above
/// it, and take that from 1 to get the larger one. The rounding is then only a share of a small number.
/// </remarks>
internal static class Tails
{
    public static double CumulativeProbability(IEnumerable<double> probabilities, double mean, int value) =>
        value < mean ? LowerTail(value, probabilities) : 1 - UpperTail(value, probabilities);

    public static double ProbabilityAbove(IEnumerable<double> probabilities, double mean, int value)
    {
        // not value < mean, because for a mean of 1e-20 nearly all is at 0, and 1 minus that would lose the rest
        return value <= mean - 1 ? 1 - LowerTail(value, probabilities) : UpperTail(value, probabilities);
    }

    /// <summary>The smallest value whose CumulativeProbability is at least this probability.</summary>
    public static int Quantile(IEnumerable<double> probabilities, double mean, double probability)
    {
        // go up to the mean, as LowerTail does, and keep the probabilities from there on for the way back
        var value = 0;
        var below = 0.0;
        var rest = new Stack<double>();
        foreach (var next in probabilities)
        {
            if (value < mean)
            {
                below += next;
                if (Quantiles.Reaches(below, probability)) return value;

                value++;
            }
            else
            {
                rest.Push(next);
            }
        }

        // then come back from the last value, as UpperTail does, while the value before it still has enough
        value += rest.Count - 1;
        var last = rest.Pop();
        var above = last;
        while (rest.Count > 0 && Quantiles.ReachesFromAbove(above, last, probability))
        {
            value--;
            last = rest.Pop();
            above += last;
        }

        return value;
    }

    private static double LowerTail(int value, IEnumerable<double> probabilities) =>
        probabilities.Take(value + 1).Sum();

    // the smallest first, and two skips because value + 1 can be too large for an int
    private static double UpperTail(int value, IEnumerable<double> probabilities) =>
        probabilities.Skip(value).Skip(1).Reverse().Sum();
}
