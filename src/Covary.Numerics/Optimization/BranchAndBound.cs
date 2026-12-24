using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Optimization;

/// <summary>
/// Branch and bound: solves a linear program without asking for whole numbers, and splits it in two where an input
/// comes out as a fraction.
/// </summary>
/// <remarks>
/// Things of 4, 3 and 3 kg are worth 9, 6 and 6, and a bag can hold 6 kg. What is the most that fits?
/// <para>
/// 1. With fractions, [1, 2/3, 0] is worth 13, so nothing is worth more. The second either stays, or goes in.
/// </para>
/// <para>
/// 2. If it stays, [1, 0, 2/3] is worth 13 too. If it goes in, [3/4, 1, 0] is worth 12.75, so at most 12, as each
/// worth is whole. Go on with the 13, which promises more, and split it on the third.
/// </para>
/// <para>
/// 3. If that stays, [1, 0, 0] is worth 9. If it goes in, at most 12 is left, as in step 2. Splitting both of these on
/// the first finds [0, 1, 1]. It is worth 12, and nothing that is left promises more.
/// </para>
/// The code looks for the lowest cost, so there the costs are -9, -6 and -6.
/// </remarks>
/// <param name="rows">The factors of each constraint, and the costs in the last row.</param>
/// <param name="isWhole">Whether each input must be whole.</param>
/// <param name="tolerance">How much less than Best an answer may cost and still not be looked for.</param>
internal sealed class BranchAndBound(Matrix<double> rows, bool[] isWhole, double tolerance)
{
    private readonly Vector<double> _costs = Vector<double>.From(rows.Row(rows.Rows - 1));
    private readonly PriorityQueue<Branch, (double Bound, int Order)> _open = new();
    private double _lowestCost = double.PositiveInfinity;
    private int _branches;

    /// <summary>The best position so far, or null.</summary>
    public Vector<double>? Best { get; private set; }

    /// <summary>What no position can cost less than. It rises while Solve runs, up to the cost of Best.</summary>
    public double Bound => _open.TryPeek(out var next, out _) ? Math.Min(next.Bound, _lowestCost) : _lowestCost;

    /// <summary>Returns false if it stops after maxBranches, and something better than Best may be left.</summary>
    /// <param name="low">The lower limits of the inputs, whole where they must be, and then of the constraints.</param>
    /// <param name="high">The upper limits, in the same order.</param>
    /// <param name="maxBranches">How many linear programs to solve at most, without those for rounding.</param>
    public bool Solve(double[] low, double[] high, int maxBranches)
    {
        Add(low, high);

        // the branch that promises the lowest cost comes first. If it cannot beat the best, no other can
        while (_open.TryPeek(out var branch, out _) && !IsBeaten(branch))
        {
            if (_branches + 2 > maxBranches) return false;
            _open.Dequeue();

            // split the input that is furthest from whole. For 2.6 vans, either there are at most 2, or at least 3
            var x = branch.Position;
            var split = Splittable(branch.Low, branch.High).MaxBy(j => Math.Abs(x[j] - Math.Round(x[j])));

            // 3 vans can still break a limit by a little, and then there are at most 3, or at least 4. If 3 is the most
            // that there can be, there are at most 2, or 3
            var most = Math.Min(Math.Floor(x[split]), branch.High[split] - 1);
            Add(branch.Low, With(branch.High, split, most));
            Add(With(branch.Low, split, most + 1), branch.High);
        }

        return true;
    }

    /// <summary>Solves a branch without asking for whole numbers, and keeps it if it can still beat the best.</summary>
    private void Add(double[] low, double[] high)
    {
        _branches++;
        var relaxed = new Simplex(rows, low, high);
        var outcome = relaxed.Solve();
        if (outcome == SimplexOutcome.Infeasible) return;
        if (outcome != SimplexOutcome.Optimal) throw LinearProgram.TooMuchRounding();

        var x = relaxed.Position;
        var branch = new Branch(low, high, x, BoundAt(x));
        if (branch.Bound >= _lowestCost) return;

        double[] nearest = [.. x.AsSpan().ToArray().Select((value, j) => isWhole[j] ? Math.Round(value) : value)];
        if (x.AsSpan().SequenceEqual(nearest) && Keeps(x, low, high, withFractions: true))
        {
            KeepIfBest(x);
            return;
        }

        if (Splittable(low, high).Any())
            _open.Enqueue(branch, (branch.Bound, -_branches)); // if two promise the same, the newest first

        // hold the whole inputs at the nearest whole numbers, and see whether the limits allow that. It finds answers
        // early, so there is one to show if the search has to stop. It also takes 3 where rounding left 2.9999999999
        double[] Held(double[] limits) =>
            [.. limits.Select((limit, i) => i < x.Length && isWhole[i] ? nearest[i] : limit)];
        var rounded = new Simplex(rows, Held(low), Held(high));
        if (rounded.Solve() == SimplexOutcome.Optimal && Keeps(rounded.Position, low, high, withFractions: false))
            KeepIfBest(rounded.Position);
    }

    /// <summary>The whole inputs that still have more than one number to choose from.</summary>
    private IEnumerable<int> Splittable(double[] low, double[] high) =>
        Enumerable.Range(0, isWhole.Length).Where(j => isWhole[j] && low[j] < high[j]);

    /// <summary>
    /// Whether the constraints hold at a position, with those on fractions or without. The simplex method lets a sum
    /// miss its limit by 1e-9 of its terms, because a fraction can move a little to make up for it. A whole number
    /// cannot.
    /// </summary>
    private bool Keeps(Vector<double> x, double[] low, double[] high, bool withFractions)
    {
        for (var i = 0; i < rows.Rows - 1; i++)
        {
            if (!withFractions && Enumerable.Range(0, x.Length).Any(j => !isWhole[j] && rows[i, j] != 0)) continue;

            double[] terms = [.. Enumerable.Range(0, x.Length).Select(j => rows[i, j] * x[j])];
            var (sum, size) = (terms.Sum(), terms.Sum(Math.Abs));

            // 0.1 * 3 is a little more than 0.3. But whole numbers add up exactly below 2^53, so there only the limit
            // can be rounded, in its last digits
            var isExact = size < 1L << 53 && terms.All(double.IsInteger);
            double Rounding(double limit) => isExact
                ? Math.Min(SimplexTable.RoundedLimit * size, Math.Clamp(3e-16 * Math.Abs(limit), 1e-6, 0.1))
                : SimplexTable.RoundedLimit * size;
            var (least, most) = (low[x.Length + i], high[x.Length + i]);
            if (sum < least - Rounding(least) || sum > most + Rounding(most)) return false;
        }

        return true;
    }

    private void KeepIfBest(Vector<double> x)
    {
        var cost = _costs.Dot(x);
        if (cost < _lowestCost) (Best, _lowestCost) = (x, cost);
    }

    private bool IsBeaten(Branch branch) =>
        branch.Bound >= _lowestCost - tolerance - 1e-15 * TermsAt(branch.Position); // apart from rounding

    /// <summary>What a branch costs at least, if x is its answer with fractions.</summary>
    private double BoundAt(Vector<double> x)
    {
        // if each 1 of a whole input costs a whole number, so does every answer, and 12.3 means at least 13
        // the room for rounding can only make the bound too low, which costs time, but never the answer
        var isCostWhole = isWhole.Zip(_costs.AsSpan().ToArray()).All(input =>
            input.Second == 0 || input.First && double.IsInteger(input.Second));
        var cost = _costs.Dot(x);

        return isCostWhole ? Math.Ceiling(cost - 1e-9 * (1 + TermsAt(x))) : cost;
    }

    /// <summary>The size of the terms of the cost, without their signs. Rounding is a share of this.</summary>
    private double TermsAt(Vector<double> x) => Enumerable.Range(0, x.Length).Sum(j => Math.Abs(_costs[j] * x[j]));

    private static double[] With(double[] limits, int index, double limit) =>
        [.. limits.Select((old, i) => i == index ? limit : old)];

    private sealed record Branch(double[] Low, double[] High, Vector<double> Position, double Bound);
}
