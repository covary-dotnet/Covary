namespace Covary.Numerics.Optimization;

/// <summary>
/// Checks an answer to a quadratic program from the numbers of the caller alone. It does not know how the answer was
/// found, and nothing that is wrong gets past it by being large.
/// </summary>
/// <remarks>
/// The least x^2 + y^2 - 2x - 6y with x + y at most 3, x and y at least 0, is at (0.5, 2.5) with a price of -1:
/// <para>1. The sum is 3, and the inputs are within their limits.</para>
/// <para>2. The price is below 0, and the sum is on its upper limit.</para>
/// <para>
/// 3. The slopes 2x - 2 and 2y - 6 are both -1, and the price takes that away, so 0 is left of each. An input on its
/// lower limit may keep a slope above 0, as the value then rises along the only way that it can go.
/// </para>
/// These are the conditions of Karush, Kuhn and Tucker. The value bends down nowhere, so they are enough: it lies above
/// its tangent, and the prices show that the tangent rises towards every position within the limits.
/// </remarks>
internal static class Proof
{
    /// <summary>What a 1 of the caller may be off by.</summary>
    public const double LastDigit = 1.0 / (1L << 52);

    /// <summary>
    /// A sum of n products and a limit, each rounded once and added up. An input, a sum or a slope is right if it is
    /// off by no more than this share of its terms.
    /// </summary>
    public static double Rounding(int inputs) => (inputs + 2) * LastDigit;

    /// <summary>What is wrong with a position and its shadow prices, or null if they are the lowest point.</summary>
    /// <remarks>
    /// An input of 1e29 has large terms, and so would excuse a slope of 1e13. So terms count for no more than the
    /// numbers of the caller can make of them. The sums are those of the doubles that go back.
    /// </remarks>
    public static string? FaultOf(ScaledProgram program, DoubleDouble[] position, DoubleDouble[] prices) =>
        FaultOfInputs(program, position)
        ?? FaultOfSums(program, [.. position.Select(x => (DoubleDouble)x.High)], prices)
        ?? FaultOfSlopes(program, position, prices);

    private static string? FaultOfInputs(ScaledProgram program, DoubleDouble[] position)
    {
        for (var j = 0; j < program.Inputs; j++)
        {
            var x = position[j].High;
            if (!double.IsFinite(x)) return $"Input {j} is {x}";
            if (x < program.Low[j] || x > program.High[j]) return $"Input {j} is beyond its limits";
        }

        return null;
    }

    private static string? FaultOfSums(ScaledProgram program, DoubleDouble[] position, DoubleDouble[] prices)
    {
        for (var i = 0; i < program.Sums; i++)
        {
            var (entry, price) = (program.Inputs + i, prices[i].High);
            if (!double.IsFinite(price)) return $"Price {i} is {price}";

            var sum = SumOf(program.Row(i), position);
            var fault = FaultAt(program.Low[entry], 1) ?? FaultAt(program.High[entry], -1);
            if (fault is not null) return fault;

            string? FaultAt(double limit, int side)
            {
                var hasPrice = side * price > 0;
                if (double.IsInfinity(limit)) return hasPrice ? $"Price {i} is for a limit that is not there" : null;

                var beyond = side * (limit - sum.Sum).High;
                // inputs that cancel can be longer than the numbers of the caller say, but not by any amount
                var size = Math.Min(sum.Size + Math.Abs(limit), 100 * program.Widths[i]);
                var room = Rounding(program.Inputs) * size;
                if (!(beyond <= room)) return $"Sum {i} breaks its limit by {beyond * program.Units[entry]:G3}";
                return hasPrice && !(-beyond <= room) ? $"Sum {i} has a price, but is not on that limit" : null;
            }
        }

        return null;
    }

    private static string? FaultOfSlopes(ScaledProgram program, DoubleDouble[] position, DoubleDouble[] prices)
    {
        // an input counts for no more than its length, and the prices do not count at all
        var n = program.Inputs;
        double[] sizes = [.. position.Select((x, j) => Math.Min(Math.Abs(x.High), program.Lengths[j]))];
        var steepest = program.PassOn(program.Steepness(sizes));

        var most = steepest.Append(0).Max();
        for (var j = 0; j < n; j++)
        {
            for (var i = 0; i < program.Sums; i++)
            {
                if (IsOnlyRounding(program.Row(i)[j] * prices[i].High, most)) return $"Price {i} is only rounding";
            }

            for (var k = 0; k < n; k++)
            {
                var isLost = IsOnlyRounding(program.Given[j, k].High * position[k].High, most);
                if (isLost) return $"Input {k} is only rounding";
            }
        }

        for (var j = 0; j < n; j++)
        {
            var slope = SlopeOf(program, j, position, prices);
            var room = Rounding(n) * Math.Min(slope.Size, steepest[j]) + LastDigitsOfPairs * program.Steepest[j];
            var isRight = (slope.Sum.High <= room || position[j].High == program.Low[j])
                && (slope.Sum.High >= -room || position[j].High == program.High[j]);
            if (!isRight) return $"Input {j} has a slope of {slope.Sum.High / program.Units[j]:G3}";
        }

        return null;
    }

    /// <summary>
    /// Prices go back as doubles too. If the last three digits of a term are worth more than any slope can be, it only
    /// cancels against others, and what is left of that is lost on the way.
    /// </summary>
    private static bool IsOnlyRounding(double term, double size) => Math.Abs(term) * 1000 * LastDigit > size;

    // what working in pairs of doubles leaves of a slope of 0, where the terms at the answer are small
    private const double LastDigitsOfPairs = 1e-29;

    private static Total SumOf(ReadOnlySpan<double> factors, DoubleDouble[] position)
    {
        var sum = new Total();
        for (var j = 0; j < position.Length; j++) sum.Add(factors[j], position[j]);

        return sum;
    }

    /// <summary>What the prices leave of the slope of an input: H x + c - A^T y.</summary>
    private static Total SlopeOf(ScaledProgram program, int input, DoubleDouble[] position, DoubleDouble[] prices)
    {
        var slope = new Total();
        slope.Add(program.Costs[input], 1);
        for (var k = 0; k < program.Inputs; k++) slope.Add(program.Given[input, k], position[k]);
        for (var i = 0; i < program.Sums; i++) slope.Add(-program.Row(i)[input], prices[i]);

        return slope;
    }

    /// <summary>
    /// The entries that conflict, or null if they do not, or only by rounding. The factors say how often to add each
    /// constraint, and at is where the inputs are.
    /// </summary>
    /// <remarks>
    /// For x + y at least 9, x and y at most 4, the factor is 1. The limits ask for 9, and the inputs can give 8. By a
    /// lemma of Farkas there are such factors whenever limits conflict.
    /// </remarks>
    public static List<int>? ConflictOf(ScaledProgram program, DoubleDouble[] factors, double[] at)
    {
        var n = program.Inputs;
        var used = new List<int>();
        var missing = new Total();
        for (var i = 0; i < program.Sums; i++)
        {
            if (factors[i].High == 0) continue;
            var limit = factors[i].High > 0 ? program.Low[n + i] : program.High[n + i];
            if (double.IsInfinity(limit)) return null;

            used.Add(n + i);
            missing.Add(limit, factors[i]);
        }

        var size = 0.0;
        for (var j = 0; j < n; j++)
        {
            var factor = new Total();
            for (var i = 0; i < program.Sums; i++) factor.Add(program.Row(i)[j], factors[i]);

            size += factor.Size * Math.Abs(at[j]);
            var most = factor.Sum.High > 0 ? program.High[j] : program.Low[j];
            if (double.IsInfinity(most))
            {
                // an input that can give anything ends the conflict, unless it is not in the sum
                if (Math.Abs(factor.Sum.High) > Rounding(n) * factor.Size) return null;
                continue;
            }

            missing.Add(-most, factor.Sum);
            if (Math.Abs(factor.Sum.High) > Nothing * factor.Size) used.Add(j);
        }

        return missing.Sum.High > Rounding(n) * (size + missing.Size) ? used : null;
    }

    // a term that cancels to this share of itself in pairs of doubles is not there
    private const double Nothing = 1e-24;

    /// <summary>
    /// The inputs that move along a direction in which the value falls without end, or null if it does not: the costs
    /// have to fall, the value may not bend, and no limit may end it. And isFlat says whether the bend is exactly 0,
    /// and not only less than the rounding of the Hessian.
    /// </summary>
    public static List<int>? WayDownOf(ScaledProgram program, DoubleDouble[] direction, out bool isFlat)
    {
        isFlat = true;
        var n = program.Inputs;
        var largest = direction.Max(step => Math.Abs(step.High));
        DoubleDouble[] steps =
            [.. direction.Select(step => Math.Abs(step.High) <= Nothing * largest ? default : step)];

        int[] moving = [.. Enumerable.Range(0, n).Where(j => steps[j].High != 0)];
        if (moving.Any(j => IsStopped(j, steps[j]))) return null;

        var fall = SumOf(program.Costs, steps);
        if (!(fall.Sum.High < -Rounding(n) * fall.Size)) return null;

        for (var i = 0; i < program.Sums; i++)
        {
            var change = SumOf(program.Row(i), steps);
            if (Math.Abs(change.Sum.High) > Rounding(n) * change.Size && IsStopped(n + i, change.Sum)) return null;
        }

        for (var j = 0; j < n; j++)
        {
            var (bend, given) = (new Total(), new Total());
            foreach (var k in moving)
            {
                bend.Add(program.Hessian[j, k], steps[k]);
                given.Add(program.Given[j, k], steps[k]);
            }

            if (Math.Abs(bend.Sum.High) > ScaledProgram.RoundingOfCovariance(n) * bend.Size) return null;
            if (Math.Abs(given.Sum.High) > Nothing * given.Size) isFlat = false;
        }

        return [.. moving];

        bool IsStopped(int entry, DoubleDouble change) =>
            double.IsFinite(change.High > 0 ? program.High[entry] : program.Low[entry]);
    }
}
