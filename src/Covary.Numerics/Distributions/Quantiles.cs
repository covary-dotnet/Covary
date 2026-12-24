namespace Covary.Numerics.Distributions;

/// <summary>Finds quantiles, where no formula gives them.</summary>
internal static class Quantiles
{
    // doubles soon run out below this, so a smaller quantile is given as 0
    private const double Smallest = 1e-307;

    // each step about squares the relative error, so after one this small only rounding is left
    private const double LastStep = 1e-9;

    // the largest gap left by rounding in Reaches, over 7,700 exact cumulative probabilities, was 3e-13
    private const double Room = 1e-12;

    /// <summary>The x above 0 with this area below it. Infinity if it is too large for a double.</summary>
    /// <param name="area">At least 0. Ask for the smaller side, because an area close to 1 has lost digits.</param>
    /// <param name="start">Above 0, and best where the area is not close to 0 or 1.</param>
    /// <param name="areaBelow">The area below an x. It has to grow with x.</param>
    /// <param name="densityTimesX">The density at an x, times that x.</param>
    public static double Find(
        double area, double start, Func<double, double> areaBelow, Func<double, double> densityTimesX)
    {
        if (areaBelow(Smallest) >= area) return 0;

        // Newton's method on the log of the area, as in Normal.Quantile, but with log(x) on the horizontal axis, where
        // the derivative of the area is density * x. There the log of the area is concave for a gamma, for the odds of
        // a beta and for Student's t, with any parameters, so a step from below the answer never passes it
        // a step from above can land so low that the area rounds to 0. So keep the closest x on each side of the
        // answer, and when a step leaves that gap, go to its middle instead, as bisection does
        var (low, high) = (Smallest, double.PositiveInfinity);
        var x = start;
        while (true)
        {
            var below = areaBelow(x);
            if (below < area) low = x;
            else high = x;

            var missing = Math.Log(area / below);
            var step = missing * below / densityTimesX(x);
            var next = x * Math.Exp(step);

            // the area has to be close too, because a gamma with a shape of 1e18 is only 1e-9 of its mean wide
            // rounding in the area of a beta that narrow can prevent it, and then x stops moving
            if (Math.Abs(step) < LastStep && (Math.Abs(missing) < LastStep || next == x)) return next;

            // an area of 0 gives a step of NaN, which is not inside either. The middle is that of the two logs
            var isInside = next > low && next < high;
            x = isInside ? next : Math.Sqrt(low) * Math.Sqrt(high);

            // the start a / b of a beta can round to 0, and then the middle is 0 * infinity
            if (double.IsNaN(x))
                throw new CalculationException("No quantile was found, because a parameter is too close to 0");

            // no double is left between the two, or the answer is too large for one
            if (x <= low || x >= high) return x;
        }
    }

    /// <summary>The same, for an area above x, which shrinks as x grows.</summary>
    public static double FindFromAbove(
        double area, double start, Func<double, double> areaAbove, Func<double, double> densityTimesX)
    {
        // the area above x is the area below y = 1 / x. log(y) is -log(x), so its derivative has the same size
        return 1 / Find(area, 1 / start, y => areaAbove(1 / y), y => densityTimesX(1 / y));
    }

    /// <summary>The first whole number, from smallest on, whose cumulative probability is at least this one.</summary>
    public static int FindWhole(
        double probability,
        int smallest,
        Func<int, double> cumulativeProbability,
        Func<int, double> probabilityAbove,
        Func<int, double> probabilityOf)
    {
        // as for the continuous ones, ask for the smaller side
        bool IsEnough(int value) => probability < 0.5
            ? Reaches(cumulativeProbability(value), probability)
            : ReachesFromAbove(probabilityAbove(value), probabilityOf(value + 1), probability);

        if (IsEnough(smallest)) return smallest;

        // keep one number with too little below it and one with enough, and halve the gap until they are neighbours
        var tooSmall = smallest;
        var enough = int.MaxValue;
        while (enough - tooSmall > 1)
        {
            var middle = tooSmall + (enough - tooSmall) / 2;
            if (IsEnough(middle)) enough = middle;
            else tooSmall = middle;
        }

        return enough;
    }

    /// <summary>Whether a cumulative probability is at least this one, to within rounding.</summary>
    public static bool Reaches(double cumulativeProbability, double probability)
    {
        // one fair coin gives 0 heads with a probability of 1/2, so Quantile(0.5) is 0. But the area under a beta comes
        // out as 0.4999999999999991, and a plain >= would go on to 1. So allow a small share of the smaller side, which
        // is still small next to a tail
        return cumulativeProbability >= probability - Room * Math.Min(probability, 1 - probability);
    }

    /// <summary>The same, from the probability above a whole number k, and that of k + 1.</summary>
    public static bool ReachesFromAbove(double above, double next, double probability)
    {
        // a cumulative probability close to 1 has lost digits, and the probability above has not. 1 - p is exact for a
        // p of 1/2 or more, so ask for P(X > k) <= 1 - p
        var missing = above - (1 - probability);
        if (missing <= Room * Math.Min(probability, 1 - probability)) return true;

        // as a double, 0.9999999 is a little larger, so a k with 1e-7 above it just misses. It is still the one that is
        // meant, because 1 - 1e-7 rounds to p. Closer to 1 the same can hold for many k, so the next step has to be
        // much larger than the rounding
        return 1 - above >= probability && missing < 0.001 * next;
    }
}
