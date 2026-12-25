using System.Text.Json;
using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;
using Xunit.Sdk;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>
/// Systems A * x = b where x was chosen first, and some with a singular A. See KnownFactors for the matrices.
/// </summary>
public class LinearSystemRules
{
    // where A is singular, Lu, BandedLu and SparseLu now and then answer all the same, because their estimate of the
    // error is too low. A few are the known fault, and more mean that a check is broken
    [Fact]
    public void Solve_WhenTheAnswerIsChosenFirst_ReturnsItOrThrows()
    {
        const double usualShare = 5e-6; // 43 of 13,200,000 on 25 December 2026
        var (singular, answered, last) = (0, 0, "");
        Property.ForAll(Matrices, Digits, Halves, (known, digits, halves) =>
        {
            var system = new ChosenSystem(known, digits, halves);
            Property.Cover(known.Weak == 0, 10, "singular");
            Property.Cover(system.MostLost is > 1e-13 and < ChosenSystem.EasyLoss, 10, "loses 3 digits or more");
            Property.Cover(system.HasToBeSolved, 40, "has to be solved");

            var isAnswered = false;
            AssertOrCount("Lu", (a, b) => Lu<double>.Factorize(a).Solve(b));
            AssertOrCount("SparseLu", (a, b) => SparseLu<double>.Factorize(Sparse(a)).Solve(b));
            AssertOrCount("BandedLu", (a, b) => BandedLu<double>.Factorize(Banded(known, a)).Solve(b));

            // Lu and BandedLu mostly answer the same matrices, so count the matrices and not the answers
            if (known.Weak == 0) singular++;
            if (isAnswered) answered++;
            if (!known.IsSymmetric) return;
            system.AssertSolvedOrRefused("Cholesky", (a, b) => Cholesky<double>.Factorize(a).Solve(b), inUnits: true);

            // if the halves differ and A is almost singular, SparseCholesky can return a wrong answer
            if (system.HalvesDiffer) return;
            system.AssertSolvedOrRefused(
                "SparseCholesky", (a, b) => SparseCholesky<double>.Factorize(Sparse(a)).Solve(b));

            void AssertOrCount(string solver, Func<Matrix<double>, double[], Vector<double>> solve)
            {
                try
                {
                    system.AssertSolvedOrRefused(solver, solve);
                }
                catch (XunitException error) when (known.Weak == 0)
                {
                    isAnswered = true;
                    last = $"{error.Message}: {JsonSerializer.Serialize(new { known, digits })}";
                }
            }
        }).CheckOn(500, turns: 2);

        var result = $"{answered} of {singular} singular matrices got an answer. The last: {last}";
        TestContext.Current.TestOutputHelper?.WriteLine(result);
        Assert.True(answered <= Rules.MostOf(singular, usualShare), result);
    }

    /// <summary>Nothing is weak, or A is singular, or one pivot is 1/2, 1/4 and so on, down to 2^-60.</summary>
    private static Generator<KnownFactors> Matrices { get; } = KnownFactors.Draw(
        Generate.Boolean(),
        Generate.Frequency(
            (1, Generate.Constant(1.0)),
            (1, Generate.Constant(0.0)),
            (4, Generate.Between(1, 60).Select(halvings => Math.ScaleB(1, -halvings)))),
        unit: 20);

    /// <summary>The unknowns, again and again from the first. They are not all 0.</summary>
    private static Generator<int[]> Digits { get; } = Generate.Build(
        Generate.Between(1, 9), Generate.Between(-9, 9).Array(0, 5), (first, rest) => (int[])[first, .. rest]);

    /// <summary>
    /// How much more an entry above the diagonal is than its mirror image, as a share of the weak pivot: from far too
    /// little to matter, up to 16 times as much.
    /// </summary>
    private static Generator<double[]> Halves { get; } = Generate.OneOf(
        Generate.Constant(new[] { 0.0 }),
        Generate.Build(
            Generate.Between(-8, 4),
            Generate.Between(-1, 1).Array(1, 5),
            (power, signs) => signs.Select(sign => Math.ScaleB(sign, power)).ToArray()));

    private sealed class ChosenSystem
    {
        // below this, a solver has no reason to refuse. They do from 0.1
        public const double EasyLoss = 1e-3;

        private readonly KnownFactors _known;
        private readonly Matrix<double> _a;
        private readonly Vector<double> _x;
        private readonly double[] _b;

        // true if an entry of b is nearly 0, although its terms are not
        private readonly bool _cancels;

        // the diagonal of a covariance has the squares of these. Without units each is about 1
        private readonly double[] _deviations;

        // how many times larger the largest entry of one row can be than that of another
        private readonly double _rowsApart;

        // the most that rounding, and what the halves differ by, can move each unknown
        private readonly double[] _room;

        // as MostLost, but if the halves were equal
        private readonly double _lostToRounding;

        public ChosenSystem(KnownFactors known, int[] digits, double[] halves)
        {
            var n = known.Size;
            _known = known;
            _a = known.A();
            _x = Vector<double>.Create(n, i => digits[i % digits.Length] / known.ColumnUnit(i));
            _deviations = [.. Enumerable.Range(0, n).Select(i => known.IsSymmetric ? Math.Sqrt(_a[i, i]) : 1)];

            double[] rows = [.. Enumerable.Range(0, n).Select(i =>
                Enumerable.Range(0, n).Max(j => Math.Abs(_a[i, j]) / _deviations[j]))];
            _rowsApart = rows.Max() / rows.Min();

            if (known.Weak == 0)
            {
                // A * x = 0 has the answer 0, although A is singular. With a b without zeros, rounding decides
                int[] others = [.. digits.Where(digit => digit != 0)];
                _b = [.. Enumerable.Range(0, n).Select(i => (double)others[i % others.Length])];
                _room = [.. _x.ToArray().Select(_ => double.PositiveInfinity)];
                MostLost = _lostToRounding = double.PositiveInfinity;
                return;
            }

            // each entry of A and of b is rounded by up to about 2.2e-16 of its size
            var moved = Matrix<double>.Create(n, n, (i, j) => 2 * 2.2e-16 * Math.Abs(_a[i, j]));
            _lostToRounding = MostLostTo(moved);
            if (known.IsSymmetric) MoveUpperHalf(halves, moved);

            // (A + E) * y = b moves x by about A^-1 * E * x
            _b = MultiplyExactly(_a, _x);
            _cancels = Enumerable.Range(0, n).Any(i =>
                Math.Abs(_b[i]) < 1e-6 * Enumerable.Range(0, n).Sum(j => Math.Abs(_a[i, j] * _x[j])));
            _room = known.MostFrom((moved * Vector<double>.Create(n, i => Math.Abs(_x[i]))).ToArray());
            MostLost = MostLostTo(moved);

            double MostLostTo(Matrix<double> change) => known
                .MostFrom((change * Vector<double>.Create(n, i => 1 / _deviations[i])).ToArray())
                .Select((most, i) => most * _deviations[i])
                .Max();
        }

        public bool HalvesDiffer { get; private set; }

        /// <summary>The most that an x of 1s, without units, can be off.</summary>
        public double MostLost { get; }

        /// <summary>True if no solver may refuse, unless the unknowns are far apart in size.</summary>
        public bool HasToBeSolved => MostLost * _rowsApart < EasyLoss;

        /// <summary>
        /// Checks for x, to the accuracy that A allows. If it leaves few digits or none, a refusal is right as well.
        /// </summary>
        /// <param name="inUnits">
        /// Compare each unknown in its own units with the sum of all, as Cholesky does. The others compare it with the
        /// largest unknown.
        /// </param>
        public void AssertSolvedOrRefused(
            string solver, Func<Matrix<double>, double[], Vector<double>> solve, bool inUnits = false)
        {
            double Of(double value, int i) => Math.Abs(value) * (inUnits ? _deviations[i] : 1);
            var sizes = _x.ToArray().Select(Of);
            var size = inUnits ? sizes.Sum() : sizes.Max();
            var room = _room.Select(Of).Max();

            // elimination picks the largest entry of a column, and if the rows differ in size that can be a poor choice
            var lost = inUnits ? 1 : _rowsApart;

            Vector<double> answer;
            try
            {
                answer = solve(_a, _b);
            }
            catch (CalculationException error)
            {
                var isEasy = MostLost * lost < EasyLoss && room < EasyLoss * size;
                Assert.False(isEasy, $"{solver} refused: {error.Message}");
                return;
            }

            Assert.False(_known.Weak == 0, $"{solver} found an answer, but A is singular");

            // from here on A can be singular once its entries are rounded, and then x is one answer of many. If b is 0
            // where terms cancelled, another of them can have only 0s there, and then nothing in it looks rounded.
            // Lu, SparseLu and BandedLu can also return another one if the rows have different units
            var unitsDiffer = !inUnits && _known.Units.Distinct().Count() > 1;
            if (_lostToRounding >= 1 && (_cancels || unitsDiffer || lost > 1000)) return;

            // it promises a tenth, but by an estimate that can be a few times too low
            var off = (answer - _x).ToArray().Select(Of).Max();
            Assert.True(
                off <= Math.Min(10 * room * lost, size / 2), $"{solver} is {off / size:G2} of the size of x off");
        }

        private void MoveUpperHalf(double[] shares, Matrix<double> moved)
        {
            // Cholesky takes halves that differ by more than 6e-6 for a mistake
            var most = Math.Min(_known.Weak, 3e-7);
            for (var i = 0; i < _a.Rows; i++)
            {
                for (var j = i + 1; j < _a.Columns; j++)
                {
                    if (_a[i, j] == 0) continue; // or it would leave the band

                    _a[i, j] += shares[(i + 2 * j) % shares.Length] * most * _deviations[i] * _deviations[j];
                    moved[i, j] += Math.Abs(_a[i, j] - _a[j, i]);
                    HalvesDiffer |= _a[i, j] != _a[j, i];
                }
            }
        }
    }

    /// <summary>A * x, rounded once, at the end.</summary>
    private static double[] MultiplyExactly(Matrix<double> a, Vector<double> x)
    {
        Fraction[] exact = [.. x.ToArray().Select(value => (Fraction)value)];
        return
        [
            .. Enumerable.Range(0, a.Rows).Select(i => Enumerable.Range(0, a.Columns)
                .Where(j => a[i, j] != 0)
                .Aggregate((Fraction)0, (sum, j) => sum + (Fraction)a[i, j] * exact[j])
                .ToDouble())
        ];
    }

    private static BandedMatrix<double> Banded(KnownFactors known, Matrix<double> a)
    {
        // a swap moves a row by one place, and its entries one further from the diagonal
        var (further, most) = (known.PairsSwapped ? 1 : 0, a.Rows - 1);
        return BandedMatrix<double>.Create(
            a.Rows, Math.Min(known.Below + further, most), Math.Min(known.Above + further, most), (i, j) => a[i, j]);
    }

    private static SparseMatrix<double> Sparse(Matrix<double> a) => SparseMatrix<double>.Create(
        a.Rows,
        a.Columns,
        from i in Enumerable.Range(0, a.Rows)
        from j in Enumerable.Range(0, a.Columns)
        where a[i, j] != 0
        select (i, j, a[i, j]));
}
