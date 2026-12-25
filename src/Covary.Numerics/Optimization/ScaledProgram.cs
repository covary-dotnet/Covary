using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Optimization;

/// <summary>
/// A quadratic program in units where its factors are near 1, the squares that its Hessian is a sum of, and how large
/// the numbers of an answer can be.
/// </summary>
/// <remarks>
/// An input and the sum of a constraint are the same kind of thing, an entry with a lower and an upper limit. The
/// entries are the inputs, 0 to n - 1, and then the sums. The units are powers of 2, so they round nothing.
/// </remarks>
internal sealed class ScaledProgram
{
    private readonly SimplexTable _table;

    public ScaledProgram(Matrix<double> hessian, ReadOnlySpan<double> costs, SimplexTable table)
    {
        _table = table;
        Costs = new double[Inputs];
        Given = new DoubleDouble[Inputs, Inputs];
        for (var i = 0; i < Inputs; i++)
        {
            Costs[i] = costs[i] * Units[i];
            for (var j = 0; j < Inputs; j++) Given[i, j] = Scaled(i, j) + Scaled(j, i); // the mean of the two halves
        }

        Hessian = Given;
        TakeSquares();

        (Low, High) = (table.Low, table.High);
        (Lengths, Steepest, Sizes, Widths) = FindSizes();

        DoubleDouble Scaled(int i, int j) => hessian[i, j] * Units[i] / 2 * Units[j];
    }

    /// <summary>The same program with other limits, or without a value.</summary>
    private ScaledProgram(ScaledProgram whole, double[] low, double[] high, bool hasValue)
    {
        _table = whole._table;
        (Low, High) = (low, high);
        (Costs, Given, Hessian) = hasValue ? (whole.Costs, whole.Given, whole.Hessian)
            : (new double[Inputs], new DoubleDouble[Inputs, Inputs], new DoubleDouble[Inputs, Inputs]);
        if (hasValue) Squares = whole.Squares;
        (Lengths, Steepest, Sizes, Widths) = FindSizes();
    }

    /// <summary>The same limits, where every position is as low.</summary>
    public ScaledProgram WithoutValue() => new(this, Low, High, hasValue: false);

    private ScaledProgram WithoutLimitsAbove(double size) => new(
        this,
        [.. Low.Select(limit => limit < -size ? double.NegativeInfinity : limit)],
        [.. High.Select(limit => limit > size ? double.PositiveInfinity : limit)],
        hasValue: true);

    private (double[] Lengths, double[] Steepest, double[] Sizes, double[] Widths) FindSizes()
    {
        var lengths = FindLengths();
        var steepness = Steepness(lengths);
        var steepest = PassOn(steepness);
        FillZeros(steepest);
        FillZeros(steepness);
        double[] widths = [.. Enumerable.Range(0, Sums).Select(i => Width(i, lengths))];
        return (lengths, steepest, [.. steepness, .. widths], FindWidths(lengths, steepest));
    }

    /// <summary>
    /// The program without its far limits, then with the nearest of those, and so on. Many people write 1e30 for no
    /// limit. If the lowest point without some limits keeps to them all the same, then it is the lowest point with
    /// them, and if there is no position without them, there is none with them.
    /// </summary>
    public IEnumerable<ScaledProgram> WithoutFarLimits()
    {
        var sizes = new List<double>();
        for (var k = 0; k < Inputs + Sums; k++) sizes.AddRange([SizeOf(Low[k]), SizeOf(High[k])]);
        for (var j = 0; j < Inputs; j++)
        {
            if (Given[j, j].High > 0) sizes.Add(Math.Abs(Costs[j]) / Given[j, j].High);
        }

        // the factors are near 1 here. A limit far below that, as 3e-17 in x - y, does not make the others far
        var last = 1.0;
        foreach (var size in sizes.Where(size => size > last).Order())
        {
            if (size > Far * last) yield return WithoutLimitsAbove(last);
            last = size;
        }
    }

    // which limits are left out first decides how long it takes, and never what is right
    private const double Far = 1e6;

    /// <summary>
    /// Whether a position is well within the limits that were left out. If it is on one, that may have a price, and
    /// without it the others can need far larger ones.
    /// </summary>
    public bool KeepsToFarLimits(double[] position)
    {
        for (var k = 0; k < Inputs + Sums; k++)
        {
            var value = new Total();
            if (k < Inputs) value.Add(position[k], 1 / Units[k]);
            else for (var j = 0; j < Inputs; j++) value.Add(Row(k - Inputs)[j] / Units[j], position[j]);

            var isBelow = Low[k] != _table.Low[k] && value.Sum.High <= _table.Low[k];
            var isAbove = High[k] != _table.High[k] && value.Sum.High >= _table.High[k];
            if (isBelow || isAbove) return false;
        }

        return true;
    }

    public int Inputs => _table.Inputs;

    public int Sums => _table.Constraints;

    public double[] Costs { get; }

    /// <summary>The mean of the two halves of the caller's Hessian.</summary>
    public DoubleDouble[,] Given { get; }

    /// <summary>Given without the bends that are only its rounding. Mostly the two are the same.</summary>
    public DoubleDouble[,] Hessian { get; private set; }

    /// <summary>Along a way w the value bends by the sum of (f . w)^2 over these squares, so never below 0.</summary>
    public List<Square> Squares { get; } = [];

    /// <summary>Whether the value bends down in some direction, by more than the rounding of a covariance.</summary>
    public bool BendsDown { get; private set; }

    public double[] Low { get; }

    public double[] High { get; }

    /// <summary>What each input and each sum was divided by.</summary>
    public double[] Units => _table.Scales;

    // how large the numbers of an answer can be, by the numbers of the caller alone

    /// <summary>How large each input can be expected to be. In x + y = 10 with x from 0 to 3 it is 3, and 10.</summary>
    public double[] Lengths { get; }

    /// <summary>
    /// How steep the value can be along each input: its cost, and its bends times the lengths. Then the width of each
    /// sum: its limit, and its factors times the lengths, which is 10 + 3 + 10 for x + y = 10.
    /// </summary>
    public double[] Sizes { get; }

    /// <summary>How wide each sum can be if its limit says nothing about its inputs, as in x - y = 1e-17.</summary>
    public double[] Widths { get; }

    /// <summary>The steepness of each input, or what a price passes on to it from another, if that is more.</summary>
    public double[] Steepest { get; }

    /// <summary>The factors of a constraint.</summary>
    public ReadOnlySpan<double> Row(int constraint) => _table.Rows.Row(constraint);

    /// <summary>The limit of an entry that is furthest from 0, or 0 if it has none.</summary>
    private double LargestLimit(int entry) => Math.Max(SizeOf(Low[entry]), SizeOf(High[entry]));

    private bool HasTwoLimits(int input) => double.IsFinite(Low[input]) && double.IsFinite(High[input]);

    private static double SizeOf(double limit) => double.IsInfinity(limit) ? 0 : Math.Abs(limit);

    private double[] FindLengths()
    {
        var lengths = new double[Inputs];
        for (var j = 0; j < Inputs; j++)
        {
            // two limits say it all. Without them the constraints say it, and without those the cost and the bend
            lengths[j] = LargestLimit(j);
            if (HasTwoLimits(j)) continue;

            for (var i = 0; i < Sums; i++)
            {
                var factor = Math.Abs(Row(i)[j]);
                if (factor != 0) lengths[j] = Math.Max(lengths[j], LargestLimit(Inputs + i) / factor);
            }

            if (lengths[j] == 0 && Given[j, j].High > 0) lengths[j] = Math.Abs(Costs[j]) / Given[j, j].High;
        }

        FillZeros(lengths);
        return lengths;
    }

    private double Width(int constraint, double[] lengths)
    {
        var width = LargestLimit(Inputs + constraint);
        var row = Row(constraint);
        for (var j = 0; j < Inputs; j++) width += Math.Abs(row[j]) * lengths[j];

        return width;
    }

    /// <summary>
    /// Here an input also counts for where its slope and bend alone would put it. For the least -x + 9y^2 / 2 with x at
    /// most 100y the slope is what x passes on, 100, so y can be 100 / 9. And the largest term of a sum counts
    /// for the other inputs in it, if nothing has said more about those yet: x near 3 makes y near 3 in x - y = 1e-17.
    /// </summary>
    private double[] FindWidths(double[] expected, double[] steepest)
    {
        var lengths = (double[])expected.Clone();
        for (var j = 0; j < Inputs; j++)
        {
            if (!HasTwoLimits(j) && Given[j, j].High > 0)
                lengths[j] = Math.Max(lengths[j], steepest[j] / Given[j, j].High);
        }

        // the sum with the largest term goes first, so the order that they are given in does not matter
        var widths = new double[Sums];
        var isSaid = Enumerable.Range(0, Inputs).Select(HasTwoLimits).ToArray();
        var open = Enumerable.Range(0, Sums).ToList();
        while (open.Count > 0)
        {
            var (largest, next) = open.Select(i => (LargestTerm(i), i)).Max();
            open.Remove(next);
            var row = Row(next);
            widths[next] = LargestLimit(Inputs + next);
            for (var j = 0; j < Inputs; j++)
            {
                if (row[j] == 0) continue;
                if (!isSaid[j]) lengths[j] = Math.Max(lengths[j], largest / Math.Abs(row[j]));
                isSaid[j] = true;
                widths[next] += Math.Abs(row[j]) * lengths[j];
            }
        }

        return widths;

        double LargestTerm(int constraint)
        {
            var row = Row(constraint);
            var largest = LargestLimit(Inputs + constraint);
            for (var j = 0; j < Inputs; j++) largest = Math.Max(largest, Math.Abs(row[j]) * lengths[j]);

            return largest;
        }
    }

    /// <summary>What costs and bends make of inputs of these sizes, for the slope of each input.</summary>
    public double[] Steepness(double[] sizes)
    {
        var steepness = new double[Inputs];
        for (var j = 0; j < Inputs; j++)
        {
            steepness[j] = Math.Abs(Costs[j]);
            for (var k = 0; k < Inputs; k++) steepness[j] += Math.Abs(Given[j, k].High) * sizes[k];
        }

        return steepness;
    }

    /// <summary>
    /// How steep each input can be if a constraint passes the slope of another one on to it. With x + 5y = 1 and a
    /// slope of 2 along x, the price is 2, and that is a slope of 10 along y. An input that has nothing yet gets
    /// it from those that did, as z does in y - z = 0.
    /// </summary>
    public double[] PassOn(double[] steepness)
    {
        var passed = (double[])steepness.Clone();
        for (var i = 0; i < Sums; i++) Pass(i, steepness, _ => true);

        var before = -1;
        while (passed.Count(size => size == 0) is > 0 and var zeros && zeros != before)
        {
            before = zeros;
            var from = (double[])passed.Clone();
            for (var i = 0; i < Sums; i++) Pass(i, from, j => from[j] == 0);
        }

        return passed;

        void Pass(int constraint, double[] from, Func<int, bool> isOpen)
        {
            var row = Row(constraint);
            var price = 0.0;
            for (var j = 0; j < Inputs; j++)
            {
                if (row[j] != 0) price = Math.Max(price, from[j] / Math.Abs(row[j]));
            }

            for (var j = 0; j < Inputs; j++)
            {
                if (isOpen(j)) passed[j] = Math.Max(passed[j], price * Math.Abs(row[j]));
            }
        }
    }

    /// <summary>A size of 0 says nothing, so take the largest of the others in its place, or 1.</summary>
    private static void FillZeros(double[] sizes)
    {
        var largest = sizes.Append(0).Max();
        for (var j = 0; j < sizes.Length; j++)
        {
            if (sizes[j] == 0) sizes[j] = largest == 0 ? 1 : largest;
        }
    }

    /// <summary>What adding up a covariance in doubles can leave in place of 0, beside a diagonal of 1.</summary>
    public static double RoundingOfCovariance(int inputs) => 1e-15 * (inputs + 10);

    /// <summary>
    /// Takes the Hessian apart into squares, the largest first: Cholesky with pivots. For 2x^2 + 4xy + 3y^2 they are
    /// 2(x + y)^2 and y^2.
    /// </summary>
    private void TakeSquares()
    {
        var n = Inputs;
        var left = (DoubleDouble[,])Given.Clone();
        List<int> open = [.. Enumerable.Range(0, n)];
        var pivots = new List<int>();

        // if more than rounding is left where no square is, as in [0, 1; 1, 0], the value bends down
        var rounding = RoundingOfCovariance(n);
        TakeAbove(rounding);
        BendsDown = IsMoreLeftThan(10 * rounding);
        if (BendsDown) return;

        // an entry can be a sum of n products, so a square of less than n last digits of the diagonal is only rounding.
        // If the Hessian bends down by rounding, then all squares of that size are
        var sure = Squares.Count;
        TakeAbove(n * Proof.LastDigit);
        var real = Squares.Count;
        var lost = 64 * n * DoubleDouble.LastDigit;
        TakeAbove(lost / 8);
        var isExact = !IsMoreLeftThan(lost);
        if (!isExact)
        {
            real = sure;
            lost = rounding;
        }

        // a square is as far off as what it was worked out from, divided by its largest factor
        for (var r = 0; r < real; r++)
        {
            for (var j = 0; j < n; j++)
                Squares[r].Rounding[j] = lost * Size(pivots[r], j) / Squares[r].Factors[pivots[r]].High;
        }

        if (isExact && real == Squares.Count) return;
        Squares.RemoveRange(real, Squares.Count - real);
        Hessian = AddUp(Squares);

        double Size(int i, int j) => Math.Sqrt(Given[i, i].High) * Math.Sqrt(Given[j, j].High);

        double Share(int i) => Given[i, i].High <= 0 ? 0 : left[i, i].High / Given[i, i].High;

        bool IsMoreLeftThan(double share) =>
            open.Any(i => open.Any(j => Math.Abs(left[i, j].High) > share * Size(i, j)));

        void TakeAbove(double share)
        {
            while (open.Count > 0)
            {
                var pivot = open.MaxBy(Share);
                if (Share(pivot) <= share) return;

                open.Remove(pivot);
                pivots.Add(pivot);
                var factors = new DoubleDouble[n];
                factors[pivot] = DoubleDouble.Sqrt(left[pivot, pivot]);
                foreach (var j in open) factors[j] = left[pivot, j] / factors[pivot];
                foreach (var i in open)
                {
                    if (factors[i].High == 0) continue;
                    foreach (var j in open) left[i, j] -= factors[i] * factors[j];
                }

                Squares.Add(new Square(factors, new double[n]));
            }
        }
    }

    private DoubleDouble[,] AddUp(List<Square> squares)
    {
        var sum = new DoubleDouble[Inputs, Inputs];
        foreach (var (factors, _) in squares)
        {
            for (var i = 0; i < Inputs; i++)
            {
                for (var j = 0; j < Inputs; j++) sum[i, j] += factors[i] * factors[j];
            }
        }

        return sum;
    }

    /// <summary>The square of factors . x.</summary>
    /// <param name="Factors">One for each input.</param>
    /// <param name="Rounding">What the rounding of the Hessian can do to each factor.</param>
    public readonly record struct Square(DoubleDouble[] Factors, double[] Rounding);
}
