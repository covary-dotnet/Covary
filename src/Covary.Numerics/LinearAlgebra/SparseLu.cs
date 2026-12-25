using System.Numerics;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// The LU factorisation of a sparse square matrix $A$ that need not be symmetric, to solve $Ax = b$ directly, as for
/// heat in a moving liquid, an electric circuit or a Markov chain.
/// </summary>
/// <remarks>
/// It is Gaussian elimination, as in <see cref="Lu{T}"/>, in an order that keeps the factors sparse. If $A$ is
/// symmetric and positive definite, <see cref="SparseCholesky{T}"/> is faster. In a large grid in three dimensions, or
/// a large network with many links across it, the factors fill up, so try <see cref="Gmres{T}"/> first.
/// <para>
/// Scale the equations so that the largest entry in each is about 1. Otherwise the pivots leave the diagonal, and the
/// factors fill up. Many zeros on the diagonal do the same.
/// </para>
/// </remarks>
public sealed class SparseLu<T> where T : IFloatingPointIeee754<T>
{
    // a pivot on the diagonal may be this much smaller than the largest in its column. 1 would leave the order for the
    // smallest reason, and a very small one would lose digits
    private const double SmallestShare = 0.1;

    // step k eliminated unknown _unknowns[k] with equation _equations[k], and divided by _pivots[k]
    private readonly int[] _unknowns;
    private readonly int[] _equations;
    private readonly T[] _pivots;

    // column k of L, with the row in A and without its 1, and column k of U above its pivot, with the step as the row
    private readonly List<(int Row, T Value)>[] _lower;
    private readonly List<(int Step, T Value)>[] _upper;

    // so that Solve can put its answer back into the equations
    private readonly SparseMatrix<T> _a;

    private SparseLu(SparseMatrix<T> a, int[] unknowns)
    {
        _a = a;
        _unknowns = unknowns;
        _equations = new int[unknowns.Length];
        _pivots = new T[unknowns.Length];
        _lower = Array.ConvertAll(unknowns, _ => new List<(int Row, T Value)>());
        _upper = Array.ConvertAll(unknowns, _ => new List<(int Step, T Value)>());
    }

    /// <summary>Finds what elimination does to $A$, so that Solve only has to do it to $b$.</summary>
    /// <exception cref="CalculationException">
    /// $A$ is singular, to within rounding: one of its rows is a combination of the others. A pivot counts as 0 under
    /// 100 epsilon of what elimination took from it, or about $2 \times 10^{-14}$ for a double.
    /// </exception>
    public static SparseLu<T> Factorize(SparseMatrix<T> a)
    {
        ArgumentNullException.ThrowIfNull(a);
        CheckSquare(a, nameof(a));
        CheckFinite(a, nameof(a));

        // the order of the unknowns decides how many 0s the elimination fills. Taking unknown 0 first fills all of them
        // here, and taking it last fills none. It is chosen for pivots on the diagonal:
        //
        // [ 4 1 1 1 ]
        // [ 1 4 . . ]
        // [ 1 . 4 . ]
        // [ 1 . . 4 ]
        var lu = new SparseLu<T>(a, MinimumDegree.FindOrder(a));
        lu.Eliminate();

        return lu;
    }

    private void Eliminate()
    {
        var columns = Array.ConvertAll(_unknowns, _ => new List<(int Row, T Value)>());
        foreach (var (row, unknown, value) in _a.Entries) columns[unknown].Add((row, value));

        // one column of A at a time, with the total size of what elimination takes from each entry
        var column = new T[_unknowns.Length];
        var taken = new T[_unknowns.Length];

        // which step used each row as its equation, or -1 while it is free, and the last step that reached the row
        var steps = Enumerable.Repeat(-1, _unknowns.Length).ToArray();
        var reached = Enumerable.Repeat(-1, _unknowns.Length).ToArray();
        var earlier = new PriorityQueue<int, int>();
        var free = new List<int>();

        // do to column k what the earlier steps did to the rows. In the last column of this matrix, step 0 takes half
        // of row 0 from row 1, which fills a 0 with -0.5, and step 1 takes half of row 1 from row 2:
        //
        // [ 2 . 1 ]           [ 2 .  1    ]            [ 1   .   . ]
        // [ 1 4 . ]       U = [ . 4 -0.5  ]        L = [ 0.5 1   . ]
        // [ . 2 3 ]           [ . .  3.25 ]            [ .   0.5 1 ]
        //
        // only a step whose equation has an entry in this column matters. Each one can bring in later steps, and never
        // an earlier one, so a queue gives them in order
        for (var k = 0; k < _unknowns.Length; k++)
        {
            free.Clear();
            foreach (var (row, value) in columns[_unknowns[k]])
            {
                Reach(row, k);
                column[row] = value;
            }

            while (earlier.TryDequeue(out var step, out _))
            {
                var value = column[_equations[step]];
                _upper[k].Add((step, value));
                foreach (var (row, multiple) in _lower[step])
                {
                    Reach(row, k);
                    column[row] -= multiple * value;
                    taken[row] += T.Abs(multiple * value);
                }
            }

            var pivot = FindPivot(column, free, _unknowns[k]);
            Conditioning.CheckPivot(pivot < 0 ? T.Zero : column[pivot], pivot < 0 ? T.Zero : taken[pivot]);
            steps[pivot] = k;
            _equations[k] = pivot;
            _pivots[k] = column[pivot];
            foreach (var row in free)
            {
                if (row != pivot && column[row] != T.Zero) _lower[k].Add((row, column[row] / column[pivot]));
            }
        }

        void Reach(int row, int k)
        {
            if (reached[row] == k) return;

            reached[row] = k;
            column[row] = T.Zero;
            taken[row] = T.Zero;
            if (steps[row] < 0) free.Add(row);
            else earlier.Enqueue(steps[row], steps[row]);
        }
    }

    /// <summary>
    /// The free row with the largest entry, ignoring its sign, or the one on the diagonal if that is nearly as large,
    /// because the order was chosen for the diagonal. Returns -1 if there is none.
    /// </summary>
    private static int FindPivot(T[] column, List<int> free, int diagonal)
    {
        var best = -1;
        foreach (var row in free)
        {
            if (best < 0 || T.Abs(column[row]) > T.Abs(column[best])) best = row;
        }

        var isNearlyAsLarge = free.Contains(diagonal)
                              && T.Abs(column[diagonal]) >= T.CreateChecked(SmallestShare) * T.Abs(column[best]);

        return isNearlyAsLarge ? diagonal : best;
    }

    /// <summary>Finds $x$ where $Ax = b$, for the matrix $A$ that was factorised.</summary>
    /// <remarks>As in Lu, the error is compared with the largest unknown.</remarks>
    /// <exception cref="CalculationException">
    /// Rounding can change an unknown by a tenth of the largest one or more.
    /// </exception>
    public Vector<T> Solve(ReadOnlySpan<T> b)
    {
        if (b.Length != _a.Rows)
            throw new ArgumentException($"Expected {_a.Rows} values, but got {b.Length}", nameof(b));
        CheckFinite(b, nameof(b));

        return Conditioning.SolveAndCheck(_a, Vector<T>.From(b), Substitute, SubstituteTransposed);
    }

    private Vector<T> Substitute(Vector<T> b)
    {
        // do to b what the steps did to the rows. What is left of equation k is then row k of U * x = z
        var left = Vector<T>.From(b.AsSpan());
        var z = new T[b.Length];
        for (var k = 0; k < z.Length; k++)
        {
            z[k] = left[_equations[k]];
            foreach (var (row, multiple) in _lower[k]) left[row] -= multiple * z[k];
        }

        // from the last unknown up. U is stored by columns, so once an unknown is known, take its terms from the rest
        var x = new Vector<T>(b.Length);
        for (var k = z.Length - 1; k >= 0; k--)
        {
            var value = z[k] / _pivots[k];
            foreach (var (step, above) in _upper[k]) z[step] -= above * value;
            x[_unknowns[k]] = value;
        }

        return x;
    }

    /// <summary>Finds x where A^T * x = b.</summary>
    private Vector<T> SubstituteTransposed(Vector<T> b)
    {
        // the transpose of a product has its factors in the opposite order, so first solve U^T * z = b from the top
        var z = new T[b.Length];
        for (var k = 0; k < z.Length; k++)
        {
            z[k] = b[_unknowns[k]];
            foreach (var (step, above) in _upper[k]) z[k] -= above * z[step];
            z[k] /= _pivots[k];
        }

        // then the transposes of the steps, from the last to the first
        var x = new Vector<T>(b.Length);
        for (var k = z.Length - 1; k >= 0; k--)
        {
            var value = z[k];
            foreach (var (row, multiple) in _lower[k]) value -= multiple * x[row];
            x[_equations[k]] = value;
        }

        return x;
    }
}
