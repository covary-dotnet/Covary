using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// An estimate from three numbers: the lowest value that is possible, $a$, the most likely one (the mode), $c$, and the
/// highest, $b$. The density rises in a straight line from $a$ to $2 / (b - a)$ at $c$, and falls in a straight line to
/// $b$.
/// </summary>
/// <remarks>
/// For an expert's estimate, such as the days that a job takes, when there is no data to fit anything to. Nothing
/// outside the range can happen, and people tend to guess a range that is too narrow. For probabilities, about 15
/// digits are right.
/// </remarks>
public sealed record Triangular : IContinuousDistribution
{
    private readonly double _width;

    /// <param name="min">The lowest possible value.</param>
    /// <param name="mode">The most likely value. It can be equal to min or max.</param>
    /// <param name="max">The highest possible value, above min.</param>
    public Triangular(double min, double mode, double max)
    {
        CheckFinite(min, nameof(min));

        // max - min is not finite if max is NaN or infinite, or if the two are too far apart for a double
        _width = max - min;
        if (!(_width > 0 && double.IsFinite(_width)))
            throw new ArgumentOutOfRangeException(
                nameof(max), max, $"max must be finite, above min, which is {min}, and not too far above it");

        if (!(mode >= min && mode <= max))
            throw new ArgumentOutOfRangeException(
                nameof(mode), mode, $"mode must be from min to max, which are {min} and {max}");

        Min = min;
        Mode = mode;
        Max = max;
    }

    /// <summary>The lowest value that is possible, $a$.</summary>
    public double Min { get; }

    /// <summary>The most likely value, $c$.</summary>
    public double Mode { get; }

    /// <summary>The highest value that is possible, $b$.</summary>
    public double Max { get; }

    /// <summary>The mean, $(a + b + c) / 3$.</summary>
    // a triangle balances at the average of its three corners
    public double Mean => (Min + Mode + Max) / 3;

    /// <summary>The variance, $(a^2 + b^2 + c^2 - ab - ac - bc) / 18$.</summary>
    public double Variance
    {
        get
        {
            // let the sides be l = mode - min and r = max - mode wide, and count x from the mode
            // the averages of x and x^2 over both sides are (r - l) / 3 and (r^2 - l * r + l^2) / 6
            // variance = average of x^2 - (average of x)^2 = (l^2 + l * r + r^2) / 18
            var (l, r) = (Mode - Min, Max - Mode);

            return (l * l + l * r + r * r) / 18;
        }
    }

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    public double Density(double x)
    {
        if (x < Min || x > Max) return 0;

        // the triangle has an area of 1, so height * width / 2 = 1
        var height = 2 / _width;
        if (x == Mode) return height;

        return x < Mode ? height * (x - Min) / (Mode - Min) : height * (Max - x) / (Max - Mode);
    }

    /// <summary>The log of the density at $x$, which is minus infinity outside the range.</summary>
    public double LogDensity(double x) => Math.Log(Density(x));

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x)
    {
        if (x <= Min) return 0;
        if (x >= Max) return 1;

        return x < Mode ? CornerArea(x - Min, Mode - Min) : AreaPastMode(x - Mode, Max - Mode, Mode - Min);
    }

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        if (x <= Min) return 1;
        if (x >= Max) return 0;

        // 1 - CumulativeProbability(x) would lose a small answer
        return x < Mode ? AreaPastMode(Mode - x, Mode - Min, Max - Mode) : CornerArea(Max - x, Max - Mode);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For a job of 2 to 8
    /// days, most likely 3, <c>Quantile(0.9)</c> is 6.27: 9 times in 10 it takes less than 6.27 days.
    /// </summary>
    /// <param name="probability">From 0 to 1. 0 gives Min and 1 gives Max.</param>
    public double Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));

        // the left side has a share (mode - min) / width of the area. Below that, solve CornerArea = probability for
        // the distance from min. In the half of the right side next to max, solve CornerArea = 1 - probability for the
        // distance from max
        var left = (Mode - Min) / _width;
        var right = (Max - Mode) / _width;
        var pastMode = probability - left;
        if (pastMode < 0) return Min + _width * Math.Sqrt(probability * left);
        if (1 - probability <= right / 2) return Max - _width * Math.Sqrt((1 - probability) * right);

        // just past the mode, max minus a distance would lose the digits of a small answer, so measure from the mode
        // a share u of the way to max covers a share s = 2u - u^2 of this side, so u = 1 - root(1 - s), and that is
        // s / (1 + root(1 - s)), where nothing cancels
        var s = pastMode / right;

        return Mode + (Max - Mode) * s / (1 + Math.Sqrt(1 - s));
    }

    /// <summary>Inverse transform sampling: the quantile of a uniform draw.</summary>
    public double Sample(Random random) => Quantile(random.NextDouble());

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>The area within this distance of an end, on a side of the triangle that is this wide.</summary>
    private double CornerArea(double distance, double side)
    {
        // a smaller triangle, with a height of 2 / width * distance / side, so its area is distance^2 / (width * side)
        return distance / _width * (distance / side);
    }

    /// <summary>The area of the other side, and of this one up to a distance from the mode.</summary>
    private double AreaPastMode(double distance, double side, double otherSide)
    {
        // the height falls from 2 / width to 2 / width * (1 - distance / side), so its average is
        // (2 - distance / side) / width. The other side has a share otherSide / width of the area
        // rounding can bring an area of nearly 1 just above it
        return Math.Min((otherSide + distance * (2 - distance / side)) / _width, 1);
    }
}
