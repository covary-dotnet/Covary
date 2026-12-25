using QuickCheck;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>What makes a program hard. A program can have several of these at once.</summary>
[Flags]
internal enum Twist
{
    None = 0,

    /// <summary>Constraints that are given again, also times 2 or -1, and equalities that follow from others.</summary>
    Repeated = 1,

    /// <summary>Constraints that agree to 4 to 10 digits, and may both hold the answer.</summary>
    NearlyEqual = 2,

    /// <summary>Prices of up to 1e11 that cancel between two such constraints.</summary>
    HugePrices = 4,

    /// <summary>A constant of 2^4 to 2^34 in the inputs, their limits and the constraints.</summary>
    LargeConstant = 8,

    /// <summary>Large inputs whose terms cancel in H x, beside costs that are down to 1e-11 of those terms.</summary>
    Cancel = 16,

    /// <summary>The two halves of the hessian are up to 6e-6 apart.</summary>
    Halves = 32,

    /// <summary>Inputs and constraints counted in units from 1e-9 to 1e9.</summary>
    Units = 64,

    /// <summary>Many limits that meet in one point.</summary>
    ManyMet = 128,

    /// <summary>Inputs that are held at one value, and inputs without limits, which can be below 0.</summary>
    HeldAndFree = 256,
}

/// <summary>
/// A program that is made from its answer. Choose the lowest point, the limits that hold it and their prices, and then
/// the costs that fit: c = A^T prices + push - H x, where a push holds an input on its limit.
/// </summary>
/// <remarks>
/// The numbers are small whole ones times a power of 2, so most programs have no rounding at all, and IsExact says so.
/// Where a double had to round, the answer is only nearly this one, and the judge has to do without it.
/// </remarks>
internal sealed record ChosenProgram(QuadraticCase Program, double[] Position, double[] Prices, Twist Twists)
{
    /// <summary>What the nearest two constraints are apart, or 1.</summary>
    public double Apart { get; private init; } = 1;

    /// <summary>With exactly these twists.</summary>
    public static Generator<ChosenProgram> With(Twist twists, int mostInputs = 5) =>
        Generate.From(source => new Drawing(source, twists).Draw(mostInputs));

    /// <summary>With two to four twists at once.</summary>
    public static Generator<ChosenProgram> Mixed(int mostInputs = 5)
    {
        var twist = Generate.Elements(Enum.GetValues<Twist>().Where(twist => twist != Twist.None));
        return twist.Array(2, 4).SelectMany(
            twists => With(twists.Aggregate((all, next) => all | next), mostInputs));
    }

    /// <summary>
    /// True if the chosen answer meets every condition without any room. The hessian is a sum of squares, so that is a
    /// proof.
    /// </summary>
    public bool IsExact()
    {
        var (program, x) = (Program, Position.Select(value => (Exact)value).ToArray());
        for (var k = 0; k < Prices.Length; k++)
        {
            var row = program.Rows[k];
            Exact sum = 0;
            for (var i = 0; i < x.Length; i++) sum += (Exact)row.Factors[i] * x[i];
            if (double.IsFinite(row.Lower) && sum < row.Lower) return false;
            if (double.IsFinite(row.Upper) && sum > row.Upper) return false;
            if (Prices[k] > 0 && sum.CompareTo(row.Lower) != 0) return false;
            if (Prices[k] < 0 && sum.CompareTo(row.Upper) != 0) return false;
        }

        for (var i = 0; i < x.Length; i++)
        {
            Exact push = program.Costs[i];
            for (var j = 0; j < x.Length; j++)
                push += ((Exact)program.Hessian[i][j] + program.Hessian[j][i]) * 0.5 * x[j];
            for (var k = 0; k < Prices.Length; k++) push -= (Exact)Prices[k] * program.Rows[k].Factors[i];

            if (Position[i] < program.Lower[i] || Position[i] > program.Upper[i]) return false;
            if (push.Sign > 0 && Position[i] != program.Lower[i]) return false;
            if (push.Sign < 0 && Position[i] != program.Upper[i]) return false;
        }

        return true;
    }

    private sealed class Drawing(QuickCheck.Choices.ChoiceSource source, Twist twists)
    {
        private sealed record Priced(double[] Factors, double Lower, double Upper, double Price);

        private readonly List<Priced> _rows = [];
        private double[] _x = [];
        private double _apart = 1;

        public ChosenProgram Draw(int mostInputs)
        {
            var n = Whole(1, mostInputs);
            var size = Has(Twist.Cancel) ? Power(4, 30) : 1;
            _x = [.. Enumerable.Range(0, n).Select(_ => OneIn(3) ? 0 : size * Whole(1, 15) / 4)];

            // to cancel, each square is of z_j * x_i - z_i * x_j for the chosen point z, where that is 0
            double[][] squares = [.. Enumerable.Range(0, Whole(0, n + 2)).Select(_ => Square(size))];
            double[][] hessian = [.. Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n)
                .Select(j => squares.Sum(square => square[i] * square[j])).ToArray())];

            var tiny = Has(Twist.Cancel) ? Power(-34, 0) : 1;
            var (lower, upper, costs) = (new double[n], new double[n], new double[n]);
            for (var i = 0; i < n; i++) (lower[i], upper[i], costs[i]) = LimitsAndPush(_x[i], size, tiny);

            var count = Has(Twist.ManyMet) ? Whole(n, 2 * n + 1) : Whole(0, 3);
            for (var k = 0; k < count; k++) AddRow(size, tiny);

            double[] units = [.. _x.Select(_ => Has(Twist.Units) ? Power(-30, 30) : 1)];
            double[] shift = [.. _x.Select(_ => Has(Twist.LargeConstant) ? Whole(0, 2) * Power(4, 34) : 0)];
            for (var i = 0; i < n; i++)
            {
                costs[i] += _rows.Sum(row => row.Price * row.Factors[i]);
                for (var j = 0; j < n; j++) costs[i] -= hessian[i][j] * (_x[j] + shift[j]);
            }

            // one half goes up and the other down, by up to 2^-19 or 1.9e-6 of the smallest that a diagonal has
            var least = Enumerable.Range(0, n).Select(i => hessian[i][i]).Min();
            var half = Has(Twist.Halves) ? Math.ScaleB(least, -19) * Whole(0, 3) / 2 : 0;
            var program = new QuadraticCase(
                [.. hessian.Select((row, i) => row.Select((bend, j) => bend + Math.Sign(i - j) * half).ToArray())],
                costs,
                [.. _rows.Select(row =>
                {
                    var by = row.Factors.Zip(shift, (factor, value) => factor * value).Sum();
                    return new Row(row.Factors, row.Lower + by, row.Upper + by);
                })],
                [.. lower.Zip(shift, (limit, by) => limit + by)],
                [.. upper.Zip(shift, (limit, by) => limit + by)]);

            double[] rowUnits = [.. _rows.Select(_ => Has(Twist.Units) ? Power(-30, 30) : 1)];
            var valueUnit = Has(Twist.Units) ? Power(-30, 30) : 1;
            return new(
                program.InUnits(units, rowUnits, valueUnit),
                [.. _x.Select((value, i) => (value + shift[i]) * units[i])],
                [.. _rows.Select((row, k) => row.Price * valueUnit / rowUnits[k] + 0)], // -0 + 0 is 0
                twists)
            { Apart = _apart };
        }

        private double[] Square(double size)
        {
            var n = _x.Length;
            if (!Has(Twist.Cancel)) return [.. Enumerable.Range(0, n).Select(_ => (double)Whole(-3, 3))];

            var (square, i, j) = (new double[n], Whole(0, n - 1), Whole(0, n - 1));
            if (i != j) (square[i], square[j]) = (_x[j] / size, -_x[i] / size);
            return square;
        }

        // an input between its limits has no push
        private (double Lower, double Upper, double Push) LimitsAndPush(double x, double size, double tiny)
        {
            if (Has(Twist.HeldAndFree))
            {
                if (OneIn(3)) return (x, x, tiny * Whole(-3, 3));
                if (OneIn(3)) return (double.NegativeInfinity, double.PositiveInfinity, 0);
                if (OneIn(3)) return (x - size * Whole(1, 4), double.PositiveInfinity, 0);
            }

            if (x == 0) return (0, 16 * size, tiny * Whole(0, 3));
            return OneIn(3) ? (0, x, -tiny * Whole(0, 3)) : (0, 16 * size, 0);
        }

        private void AddRow(double size, double tiny)
        {
            double[] factors = [.. _x.Select(_ => Whole(-8, 8) / 8.0)];
            var slack = !Has(Twist.ManyMet) && OneIn(3) ? size * Whole(1, 4) / 4 : 0;
            Add(factors, price: tiny * Whole(-4, 4) / 2, slack, isEqual: OneIn(4));

            if (Has(Twist.Repeated))
            {
                var times = source.Draw(Generate.Elements(1.0, 1, 2, -1, 0.5, 4));
                Add([.. factors.Select(factor => times * factor)], tiny * Whole(-4, 4) / 2, slack: 0, OneIn(4));
            }

            if (!Has(Twist.NearlyEqual) && !Has(Twist.HugePrices)) return;

            // 2^-32 is about 2e-10. A third digit that differs is ordinary
            var apart = Power(-32, -12);
            _apart = Math.Min(_apart, apart);
            var (scale, own) = (source.Draw(Generate.Elements(1.0, 1, 2, -1, 3)), tiny * Whole(-4, 4) / 2);
            double[] almost = [.. factors.Select(factor => scale * factor + apart * Whole(-3, 3))];
            if (Has(Twist.HugePrices))
            {
                // the two prices cancel, but for what the constraints are apart
                own = (OneIn(2) ? 1 : -1) * Whole(1, 3) / apart;
                _rows[^1] = Hold(_rows[^1] with { Price = -scale * own });
            }

            Add(almost, own, slack: 0, isEqual: OneIn(4));
        }

        private void Add(double[] factors, double price, double slack, bool isEqual)
        {
            var sum = SumOf(factors);
            if (slack > 0) price = 0;
            var isLeast = price > 0 || (price == 0 && OneIn(2));
            _rows.Add(isEqual && slack == 0 ? new(factors, sum, sum, price)
                : isLeast ? new(factors, sum - slack, double.PositiveInfinity, price)
                : new(factors, double.NegativeInfinity, sum + slack, price));
        }

        // a price above 0 needs a lower limit that is met, and one below 0 an upper one
        private Priced Hold(Priced row) => row.Price > 0 ? row with { Lower = SumOf(row.Factors) }
            : row with { Upper = SumOf(row.Factors) };

        private double SumOf(double[] factors) => factors.Zip(_x, (factor, value) => factor * value).Sum();

        private bool Has(Twist twist) => (twists & twist) != 0;

        private bool OneIn(int count) => source.Draw(Generate.Between(0, count - 1)) == count - 1;

        private int Whole(int least, int most) => source.Draw(Generate.Between(least, most));

        // shrinks towards 1, or as near as the range allows
        private double Power(int least, int most) => Math.ScaleB(1, Whole(least, most));
    }
}
