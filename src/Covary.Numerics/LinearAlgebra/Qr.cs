using System.Numerics;
using System.Numerics.Tensors;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.LinearAlgebra.NumberSize;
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

    // each row is a column of A divided by a power of 2, which rounds nothing, so that SolveClosest can put its answer
    // back into the exact equations. The power of column j is 2^exponents[j]
    private readonly Matrix<T> _columns;
    private readonly int[] _exponents;

    private Qr(Matrix<T> a, Matrix<T> directions, Matrix<T> r, List<int> order, Vector<T> scales)
    {
        _exponents = [.. scales.ToArray().Select(Exponent)];
        _columns = Matrix<T>.Create(a.Columns, a.Rows, (j, i) => T.ScaleB(a[i, j], -_exponents[j]));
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
        var qr = new Qr<T>(a, columns, r, order, scales);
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
    /// $x$ is right for the numbers as they are stored. But storing a number rounds it, and an unknown whose part of
    /// $Ax$ is small can depend on that: for $5 + t/3$ at 10 seconds near $t = 1.7 \times 10^9$, the stored values give
    /// an intercept of 7.5. Measure $t$ from its mean then.
    /// </remarks>
    /// <exception cref="CalculationException">$x$ is too large to store.</exception>
    public Vector<T> SolveClosest(ReadOnlySpan<T> b)
    {
        CheckRightSide(b);

        // one solve is off by the rounding of the largest A_j * x_j. In 5 + t at t = 1.7e9, that can be more than the 5
        // so solve again for what the answer misses, and add that. This is iterative refinement
        //
        // the residual r = b - A * x is orthogonal to every column of A. That makes two equations, for x and r:
        //   r + A * x = b
        //   A^T * r   = 0
        // f and g are what is missing on the right. It starts as b and 0, because x and r start at 0
        // b is divided by a power of 2 too, so that nothing on the way is too large or too small to store
        var exponent = Exponent(T.Abs(TensorPrimitives.MaxMagnitude(b)));
        var target = Vector<T>.From([.. b.ToArray().Select(value => T.ScaleB(value, -exponent))]);
        var (x, r) = (new Vector<T>(_order.Count), new Vector<T>(b.Length));
        var (f, g) = (target, new Vector<T>(_order.Count));

        // each step leaves about condition * epsilon of the error, which Factorize keeps below 0.1, so 20 are plenty
        // stop once the change in x is lost in the rounding of the largest number. Allow 100 epsilon for that
        var rounding = 100 * Rounding.MachineEpsilonAsDouble<T>();
        for (var step = 0; step < 20; step++)
        {
            var (moveX, moveR) = SolveBoth(f, g);
            x += moveX;
            r += moveR;

            var size = Math.Max(LargestMagnitude(x), LargestMagnitude(target));
            if (step > 0 && LargestMagnitude(moveX) <= rounding * size)
            {
                var answer = Vector<T>.Create(x.Length, j => T.ScaleB(x[j], exponent - _exponents[j]));
                if (double.IsFinite(LargestMagnitude(answer))) return answer;
                throw new CalculationException("The closest x is too large to store");
            }

            (f, g) = Missing(target, x, r);
        }

        throw new CalculationException("No answer was found, because rounding became too large");
    }

    /// <summary>
    /// SolveClosest without the refinement, which takes about a tenth of the time. An unknown whose part of A * x is
    /// small can then be all rounding error. That does no harm where only A * x is used, where a next step corrects x,
    /// or where making A has rounded it as much. The derivatives of SavitzkyGolay are none of these: far from 0 they
    /// lose digits.
    /// </summary>
    internal Vector<T> SolveOnce(ReadOnlySpan<T> b)
    {
        CheckRightSide(b);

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

    private void CheckRightSide(ReadOnlySpan<T> b)
    {
        if (b.Length != _directions.Columns)
            throw new ArgumentException($"Expected {_directions.Columns} values, but got {b.Length}", nameof(b));
        CheckFinite(b, nameof(b));
    }

    /// <summary>Finds x and r where r + A * x = f and A^T * r = g, for the A of _columns.</summary>
    private (Vector<T> X, Vector<T> R) SolveBoth(Vector<T> f, Vector<T> g)
    {
        // put in A = Q * R, and let w = Q^T * r. The second equation is R^T * w = g, which gives w
        // Q^T times the first is w + R * x = Q^T * f, which gives R * x. Then r = f - Q * (R * x)
        // Q and R belong to columns that were divided by their scales and not by powers of 2, so x and g change units
        var units = Vector<T>.Create(_order.Count, j => T.One / T.ScaleB(_scales[j], -_exponents[j]));
        var along = _directions * f - SolveRTransposed(g.PointwiseMultiply(units));

        var r = f[..];
        for (var k = 0; k < along.Length; k++)
        {
            Entries.MultiplyAdd(_directions.Row(k), -along[k], r.AsSpan(), r.AsWritableSpan());
        }

        return (SolveR(along).PointwiseMultiply(units), r);
    }

    /// <summary>
    /// What x and r miss in the two equations: b - r - A * x and -A^T * r, each worked out in twice the digits.
    /// </summary>
    private (Vector<T> F, Vector<T> G) Missing(Vector<T> b, Vector<T> x, Vector<T> r)
    {
        // the terms cancel almost completely, so without the extra digits only their rounding would be left
        // lost holds what each sum has rounded away so far
        var f = b.AsSpan().ToArray();
        var lost = new T[f.Length];
        for (var i = 0; i < f.Length; i++) (f[i], lost[i]) = Rounding.AddProduct(f[i], lost[i], -T.One, r[i]);
        for (var j = 0; j < x.Length; j++)
        {
            var column = _columns.Row(j);
            for (var i = 0; i < f.Length; i++)
            {
                (f[i], lost[i]) = Rounding.AddProduct(f[i], lost[i], -x[j], column[i]);
            }
        }

        var g = Vector<T>.Create(x.Length, j =>
        {
            var column = _columns.Row(j);
            var (sum, rest) = (T.Zero, T.Zero);
            for (var i = 0; i < column.Length; i++)
            {
                (sum, rest) = Rounding.AddProduct(sum, rest, -column[i], r[i]);
            }

            return sum + rest;
        });

        return (Vector<T>.Create(f.Length, i => f[i] + lost[i]), g);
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
