using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>Finds the $x$ where a function $f(x)$ of one variable is lowest.</summary>
public static class Minimum
{
    // each trial point goes this fraction of the way into the longer part, 1 - 1 / 1.618... with the golden ratio
    private static readonly double GoldenFraction = (3 - Math.Sqrt(5)) / 2;

    /// <summary>
    /// Finds the position between from and to where $f$ is lowest, and its value there, if $f$ only falls and then
    /// rises. Either part can be missing, so the answer can be from or to. For a maximum, pass <c>x => -f(x)</c>, and
    /// then Value has the opposite sign.
    /// </summary>
    /// <remarks>
    /// Expect about 8 correct digits of Position, the square root of a double's precision, because $f$ barely changes
    /// near its minimum: $1 + x^2$ rounds to 1 for every $x$ below $10^{-8}$. If $f$ has several valleys, this finds
    /// the bottom of one, which may not be the lowest.
    /// </remarks>
    /// <exception cref="CalculationException">$f$ is not finite at a point it uses.</exception>
    public static (double Position, double Value) Between(Func<double, double> f, double from, double to)
    {
        ArgumentNullException.ThrowIfNull(f);
        CheckFinite(from, nameof(from));
        CheckFinite(to, nameof(to));
        if (!double.IsFinite(to - from))
            throw new ArgumentOutOfRangeException(nameof(to), to, $"to is too far from {from}: to - from overflows");

        // golden section search: keep a point inside that is lower than its neighbours, and try one in the longer part
        // the lower of the two stays inside, and the other becomes an end
        //
        // left      best   trial     right        if trial is higher, it is the new right
        //  |---------|------|---------|           if trial is lower, best is the new left
        //
        // with the golden ratio, both cases leave 0.618 of the width, divided in the same proportions as before
        var (left, right) = (Math.Min(from, to), Math.Max(from, to));
        var best = left + GoldenFraction * (right - left);
        var height = f.FiniteValueAt(best);

        while (true)
        {
            var longerEnd = right - best > best - left ? right : left;
            var trial = best + GoldenFraction * (longerEnd - best);
            if (trial == best || trial == longerEnd) break; // no double is left to try

            var trialHeight = f.FiniteValueAt(trial);

            var higher = trial;
            if (trialHeight < height) (best, height, higher) = (trial, trialHeight, best);

            if (higher < best) left = higher;
            else right = higher;
        }

        // the search only comes close to from and to, so compare with the ends in case one of them is the lowest
        (double Position, double Value)[] candidates =
            [(best, height), (left, f.FiniteValueAt(left)), (right, f.FiniteValueAt(right))];

        return candidates.MinBy(candidate => candidate.Value);
    }
}
