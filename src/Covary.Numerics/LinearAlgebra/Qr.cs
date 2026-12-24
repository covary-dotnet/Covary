using System.Numerics;
using System.Numerics.Tensors;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// Splits a matrix $A$ into $QR$, to find the $x$ that brings $Ax$ closest to $b$ when $A$ has too many rows for an
/// exact answer. This is least squares: it makes $\lVert Ax - b \rVert$ as small as possible.
/// </summary>
/// <remarks>
/// The columns of $Q$ are orthonormal: each has length 1, and any two are orthogonal (at right angles). $R$ says how
/// much of each one rebuilds $A$.
/// <para>
/// Solving $A^T A x = A^T b$ (the normal equations) with Cholesky is faster, but can fail when the columns are almost
/// linearly dependent.
/// </para>
/// </remarks>
public sealed class Qr<T> where T : IFloatingPointIeee754<T>
{
    // 1 / root(2). By Pythagoras, a column with less than this share of its length has lost more than it keeps
    private static readonly T HalfGone = T.Sqrt(T.One / T.CreateChecked(2));

    // each row is one column of Q, so this is Q^T
    private readonly Matrix<T> _directions;

    // entry (k, j) is how much of the direction made from column k is in column j
    // with rows and columns sorted into the order they were picked, everything below the diagonal is 0
    private readonly Matrix<T> _r;

    // the columns of A in the order they were picked, and the number each one was divided by first
    private readonly List<int> _order;
    private readonly Vector<T> _scales;

    private Qr(Matrix<T> directions, Matrix<T> r, List<int> order, Vector<T> scales)
    {
        _directions = directions;
        _r = r;
        _order = order;
        _scales = scales;
    }

    /// <summary>Splits $A$ into $QR$. It needs at least as many rows as columns.</summary>
    /// <exception cref="CalculationException">
    /// The columns are linearly dependent: one is a combination of the others, so many answers are equally close. Or
    /// they are so close to it that rounding can change $x$ by a tenth or more, once the units of the columns are taken
    /// out: at a condition number of $4.5 \times 10^{14}$ in the 1-norm for a double, and $8 \times 10^5$ for a float.
    /// </exception>
    public static Qr<T> Factorize(Matrix<T> a)
    {
        if (a.Rows < a.Columns)
            throw new ArgumentException(
                $"Matrix needs at least as many rows as columns, but is {a.Rows} by {a.Columns}", nameof(a));
        CheckFinite(a, nameof(a));

        return TryFactorize(a, out var dependent)
            ?? throw new CalculationException(
                $"Column {dependent} is a linear combination of the other columns, to within rounding, so many " +
                "answers are equally close. Leave out that column, or one that it is made from");
    }

    /// <summary>
    /// Gives null if a column is a linear combination of the others, and says which one, so a caller can explain it in
    /// its own terms. If there are several, it names the one with the least left. It does not check the size or the
    /// entries.
    /// </summary>
    internal static Qr<T>? TryFactorize(Matrix<T> a, out int dependent)
    {
        // each row holds a column of a, and is turned into a direction in place, so this ends as Q^T
        var columns = a.Transpose();
        var scales = DivideByLargest(columns);
        var r = new Matrix<T>(a.Columns, a.Columns);

        // this is modified Gram-Schmidt with column pivoting: make the columns orthonormal, one at a time
        // 1. pick a column. Its projections onto the directions found so far have already been subtracted
        // 2. divide what is left by its length, which makes it the next direction
        // 3. subtract from every waiting column its projection onto that direction
        var order = new List<int>();
        var waiting = Enumerable.Range(0, a.Columns).ToList();
        var lengths = Vector<T>.Create(a.Columns, j => TensorPrimitives.Norm(columns.Row(j)));

        // how long each column still is, and what that was when it was last measured
        var left = lengths[..];
        var measured = lengths[..];

        while (waiting.Count > 0)
        {
            // the longest is the furthest from rounding error. It also leaves a dependent column until last
            var p = waiting.MaxBy(j => left[j]);
            waiting.Remove(p);

            // if more of a column has been subtracted than is left, rounding error is large next to what is left, which
            // is then not quite orthogonal. Subtracting the projections a second time corrects that
            if (left[p] <= HalfGone * lengths[p])
            {
                foreach (var k in order)
                {
                    SubtractProjection(columns, r, k, p);
                }
            }

            var length = TensorPrimitives.Norm(columns.Row(p));
            if (length == T.Zero)
            {
                dependent = p;
                return null;
            }

            r[p, p] = length;
            Entries.Divide(columns.Row(p), length, columns.WritableRow(p));
            order.Add(p);

            foreach (var j in waiting)
            {
                // by Pythagoras, left^2 = before^2 - amount^2, which is quicker than measuring the column again
                var amount = SubtractProjection(columns, r, p, j);
                left[j] = T.Sqrt(T.Max(left[j] * left[j] - amount * amount, T.Zero));

                // that subtraction rounds too, so measure once half of the square is gone
                if (left[j] <= HalfGone * measured[j])
                {
                    left[j] = TensorPrimitives.Norm(columns.Row(j));
                    measured[j] = left[j];
                }
            }
        }

        // rounding A moves each entry by about epsilon of its size, and x by up to the condition number times as much
        var qr = new Qr<T>(columns, r, order, scales);
        if (Conditioning.IsTooUncertain(qr.ConditionNumber() * Rounding.MachineEpsilon<T>(), T.One))
        {
            // the last column to be picked had the least left
            dependent = order[^1];
            return null;
        }

        dependent = -1;
        return qr;
    }

    /// <summary>
    /// Least squares: finds the $x$ that makes the length of $Ax - b$ as small as possible. $Ax$ equals $b$ only if an
    /// exact answer exists.
    /// </summary>
    /// <remarks>
    /// An unknown whose part of $Ax$ is small beside the others can be all rounding error, and this does not say so.
    /// The intercept of a line through points far from 0 is one. Measure the points from their mean then.
    /// </remarks>
    public Vector<T> SolveClosest(ReadOnlySpan<T> b)
    {
        if (b.Length != _directions.Columns)
            throw new ArgumentException($"Expected {_directions.Columns} values, but got {b.Length}", nameof(b));
        CheckFinite(b, nameof(b));

        // for two columns, the points A * x can reach form a plane. The closest one to b is straight below it, so the
        // residual b - A * x is orthogonal to the plane, and to every column of A
        // the columns of Q are combinations of those of A, so it is orthogonal to them too: Q^T * (b - A * x) = 0
        // put in A = Q * R and Q^T * Q = I, which leaves R * x = Q^T * b
        var x = SolveR(_directions * Vector<T>.From(b));

        // each column was divided by its scale, so its x came out that many times too large
        return Vector<T>.Create(x.Length, j => x[j] / _scales[j]);
    }

    /// <summary>
    /// Least squares: finds the $X$ that makes each column of $AX - B$ as short as possible, with one right-hand side
    /// in each column of $B$.
    /// </summary>
    public Matrix<T> SolveClosest(Matrix<T> b)
    {
        CheckRightHandSides(b, _directions.Columns, nameof(b));

        return b.MapColumns(_order.Count, column => SolveClosest(column));
    }

    /// <summary>Finds x where R * x = target.</summary>
    private Vector<T> SolveR(Vector<T> target)
    {
        // back substitution: only the last column picked contains the last direction, so that row of R has one unknown
        // x_p = (target_p - sum_{j picked after p}(r_{p,j} * x_j)) / r_{p,p}
        // the sum can run over every j, because the x values that are not found yet are still 0
        var x = new Vector<T>(_order.Count);
        for (var i = _order.Count - 1; i >= 0; i--)
        {
            var p = _order[i];
            x[p] = (target[p] - TensorPrimitives.Dot(_r.Row(p), x.AsSpan())) / _r[p, p];
        }

        return x;
    }

    /// <summary>log(det(A^T * A)), which likelihoods need.</summary>
    internal T LogDeterminantOfSquare()
    {
        // A^T * A = R^T * Q^T * Q * R = R^T * R, and the determinant of a triangular matrix is the product of its
        // diagonal. Each column was divided by its scale, so its part of A is that many times larger
        return _order.Aggregate(T.Zero, (sum, p) => sum + T.CreateChecked(2) * T.Log(_r[p, p] * _scales[p]));
    }

    /// <summary>
    /// How much of the noise in b reaches v * x, where x is the answer from SolveClosest. If the entries of b are
    /// independent with variance s^2, then v * x has variance s^2 * Leverage(v).
    /// </summary>
    internal T Leverage(Vector<T> v) => NoiseInAnswer(v).SquaredNorm;

    /// <summary>
    /// The vector w where v * x = w * (Q^T * b), for the x from SolveClosest. If the entries of b are independent with
    /// variance s^2, the covariance of u * x and v * x is s^2 * NoiseInAnswer(u).Dot(NoiseInAnswer(v)).
    /// </summary>
    internal Vector<T> NoiseInAnswer(Vector<T> v)
    {
        // the textbook formula is v^T * (A^T * A)^-1 * v, but R gives it without squaring A
        // R * x = Q^T * b, so v * x = w * (Q^T * b), where R^T * w = v. That is a sum of b with the weights Q * w
        // variances add up with the squares of the weights, and Q keeps lengths, so those squares add up to w * w
        // R belongs to the scaled columns, where x is scale times as large, so v has to be that much smaller
        return SolveRTransposed(Vector<T>.Create(v.Length, j => v[j] / _scales[j]));
    }

    /// <summary>Finds w where R^T * w = target.</summary>
    private Vector<T> SolveRTransposed(Vector<T> target)
    {
        // forward substitution: the first column picked contains only the first direction, so that row of R^T has one
        // unknown. For each column p, in the order they were picked:
        // w_p = (target_p - sum_{k picked before p}(r_{k,p} * w_k)) / r_{p,p}
        var w = new Vector<T>(_order.Count);
        foreach (var p in _order)
        {
            w[p] = (target[p] - _r.Column(p).Dot(w)) / _r[p, p];
        }

        return w;
    }

    /// <summary>
    /// Estimates norm(R) * norm(R^-1), where the norm is the largest sum of magnitudes in a column. It says how many
    /// times larger a relative error in the scaled A can be in x.
    /// </summary>
    private T ConditionNumber()
    {
        // A * x = Q * (R * x), and Q keeps every length, so R says as much about x as A does, and is smaller
        // [1, 1; 0, 0.01] has the inverse [1, -100; 0, 100], which gives 1.01 * 200 = 202, so x loses about 2 digits
        var largest = T.Zero;
        foreach (var j in _order)
        {
            largest = T.Max(largest, TensorPrimitives.SumOfMagnitudes(_r.Column(j).AsSpan()));
        }

        return largest * T.CreateChecked(Conditioning.EstimateNorm<T>(_order.Count, SolveR, SolveRTransposed));
    }

    /// <summary>
    /// Subtracts from column j its projection onto direction k, adds the amount to r, and returns it.
    /// </summary>
    private static T SubtractProjection(Matrix<T> columns, Matrix<T> r, int k, int j)
    {
        // the direction has length 1, so the dot product is how far column j goes along it
        // column_j - amount * direction_k then goes no distance along it, so the two are orthogonal
        var direction = columns.Row(k);
        var column = columns.WritableRow(j);
        var amount = TensorPrimitives.Dot(direction, column);

        r[k, j] += amount;
        Entries.MultiplyAdd(direction, -amount, column, column);

        return amount;
    }

    /// <summary>
    /// Divides each column by its largest value, and returns those values. This removes the units, so measuring x in
    /// metres or kilometres makes no difference, and squaring a very large value cannot overflow.
    /// </summary>
    internal static Vector<T> DivideByLargest(Matrix<T> columns)
    {
        var scales = new Vector<T>(columns.Rows);
        for (var j = 0; j < columns.Rows; j++)
        {
            var column = columns.WritableRow(j);
            var largest = T.Abs(TensorPrimitives.MaxMagnitude(column));

            // a column of zeros stays as it is, and Factorize refuses it
            scales[j] = largest == T.Zero ? T.One : largest;
            Entries.Divide(column, scales[j], column);
        }

        return scales;
    }
}
