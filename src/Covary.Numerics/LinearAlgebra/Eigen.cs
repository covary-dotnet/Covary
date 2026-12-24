using System.Collections;
using System.Numerics.Tensors;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// Finds the eigenvectors $v$ of any square matrix $A$, the directions it only stretches, and the eigenvalues
/// $\lambda$, how much it stretches each one: $Av = \lambda v$. Both can be complex.
/// </summary>
/// <remarks>
/// $\begin{pmatrix} 0 &amp; -1 \\ 1 &amp; 0 \end{pmatrix}$ rotates the plane by 90 degrees, so no real vector keeps its
/// direction. But it sends $(1, -i)$ to $(i, 1)$, which is $i\,(1, -i)$, so $i$ is an eigenvalue. The other is $-i$,
/// with the vector $(1, i)$.
/// <para><see cref="SymmetricEigen{T}"/> gives real values and orthonormal vectors for a symmetric matrix.</para>
/// <para>The time grows with $n^3$ for $n$ rows, so it suits up to a few hundred.</para>
/// <para>It is for double only, because the answers are Complex, which .NET has for double only.</para>
/// </remarks>
public sealed class Eigen
{
    // the most steps to separate a value. The hardest matrices tried needed about 100 in all, and repeated values can
    // need more as the matrix grows, so the limit grows with it
    private const int MaxStepsPerRow = 100;

    private Eigen(Vector<Complex> values, Matrix<Complex> vectors, bool isNearlyDefective)
    {
        Values = values;
        Vectors = vectors;
        IsNearlyDefective = isNearlyDefective;
    }

    /// <summary>
    /// The eigenvalues, from the largest real part to the smallest. A value that is not real is followed by its
    /// conjugate, and the one with the positive imaginary part comes first.
    /// </summary>
    /// <remarks>
    /// A real value has an imaginary part of exactly 0. If several real parts are equal, rounding can decide their
    /// order, but a pair stays together. Values that should be equal can come out about $10^{-8}$ of the size of $A$
    /// apart, or more if over two are equal. See IsNearlyDefective.
    /// </remarks>
    public Vector<Complex> Values { get; }

    /// <summary>
    /// The eigenvectors: <c>Vectors.Column(k)</c> is the vector that belongs to <c>Values[k]</c>. Each has length 1,
    /// but they are not orthogonal in general. With $V$ for this matrix, and $D$ for the one with Values on its
    /// diagonal, $AV = VD$.
    /// </summary>
    /// <remarks>
    /// Any multiple of an eigenvector is one too, so its largest entry is made real and positive, or the first of them
    /// if several are within 1%. A real value has a real vector, and the vectors of a pair are conjugates.
    /// <para>
    /// $Av$ is usually right to about $10^{-15}$ of the largest entry of $A$. If entries differ by $10^8$ or more, and
    /// units do not explain it, the error can reach about $10^{-7}$ of that entry.
    /// </para>
    /// </remarks>
    public Matrix<Complex> Vectors { get; }

    /// <summary>
    /// True if $A$ is defective, which means that it has too few eigenvectors, or so nearly that a column of Vectors is
    /// almost a linear combination of the others: within about $1.5 \times 10^{-6}$, once the units of the axes are
    /// matched. Do not rely on the inverse of Vectors then.
    /// </summary>
    /// <remarks>
    /// $\begin{pmatrix} 1 &amp; 1 \\ 0 &amp; 1 \end{pmatrix}$ has the eigenvalue 1 twice, but only the vector $(1, 0)$,
    /// so both columns of Vectors are $(1, 0)$. Equal values alone do not cause this: the identity matrix has a full
    /// set of vectors. Different values can, as in $\begin{pmatrix} 1 &amp; 1 \\ 0 &amp; 1.000001 \end{pmatrix}$, where
    /// the vectors are $(1, 0)$ and almost $(1, 10^{-6})$. Rounding can hide that a vector is missing, if only a small
    /// entry joins two equal values, such as $10^{-6}$ beside a 1, or if it left $10^{-17}$ in place of a 0.
    /// </remarks>
    public bool IsNearlyDefective { get; }

    /// <summary>Finds the eigenvalues and eigenvectors of $A$.</summary>
    /// <exception cref="CalculationException">They do not converge.</exception>
    public static Eigen Factorize(Matrix<double> a)
    {
        CheckSquare(a, nameof(a));
        CheckFinite(a, nameof(a));

        // bring the largest entry near 1, so that squaring cannot overflow. A power of 2 makes no rounding error
        var largest = a.LargestMagnitude;
        var scale = largest == 0 ? 1 : Math.Pow(2, Math.Floor(Math.Log2(largest)));

        // with the axes listed block by block, every entry below the blocks is exactly 0, and stays 0
        // so no rotation mixes two blocks, and what is large in one adds no rounding error to another
        var n = a.Rows;
        var (listed, block) = FindBlocks(a);
        var balanced = Matrix<double>.Create(n, n, (i, j) => a[listed[i], listed[j]] / scale);
        var units = Balance(balanced);
        var rounding = RoundingInBlocks(balanced, block);

        // measured along other axes, the columns of a matrix, A becomes h = axes^-1 * A * axes
        // each step changes the axes and keeps A * axes = axes * h, until h is triangular
        // that is the Schur form of the balanced matrix
        // then h * x = value * x is easy to solve, and A * (axes * x) = axes * h * x = value * (axes * x)
        var h = Matrix<Complex>.Create(n, n, (i, j) => balanced[i, j]);
        var axes = Matrix<Complex>.Create(n, n, (i, j) => i == listed[j] ? units[j] : 0);
        ReduceToHessenberg(h, axes);
        ReduceToBlocks(h, axes, rounding);
        SplitBlocks(h, axes);

        // the two halves of a pair are neighbours in h and have equal keys, and OrderBy keeps such neighbours in order
        var order = Enumerable.Range(0, n)
            .OrderByDescending(k => h[k, k].Real)
            .ThenByDescending(k => Math.Abs(h[k, k].Imaginary))
            .ToArray();
        var values = Vector<Complex>.Create(n, k => scale * h[order[k], order[k]]);
        var solutions = order.Select(k => SolveTriangular(h, k, rounding)).ToArray();

        var vectors = new Matrix<Complex>(n, n);
        for (var k = 0; k < n; k++)
        {
            var vector = FixPhase(axes * solutions[k], values[k]);
            for (var i = 0; i < n; i++)
            {
                // the second of a pair is the conjugate of the first, without a difference in rounding
                vectors[i, k] = values[k].Imaginary < 0 ? Complex.Conjugate(vectors[i, k - 1]) : vector[i];
            }
        }

        // the angles between the vectors depend on the units, so nearly dependent means so in any sensible ones
        // other units enlarge the rounding errors of the vectors, so ask in those of Balance first
        var isNearlyDefective = AreDependentIn(units)
            && AreDependentIn(units.PointwiseMultiply(MatchUnits(balanced, block)));

        return new Eigen(values, vectors, isNearlyDefective);

        bool AreDependentIn(Vector<double> rowUnits) =>
            HasDependentColumn(Matrix<Complex>.Create(n, n, (i, k) => vectors[listed[i], k] / rowUnits[i]));
    }

    /// <summary>
    /// Orders the axes so that a has blocks on its diagonal and only 0 below them, with blocks as small as they can be.
    /// Returns the axis for each place, and a number for its block.
    /// </summary>
    private static (int[] Axes, int[] Block) FindBlocks(Matrix<double> a)
    {
        // say that axis i needs axis j if entry (i, j) is not 0. In [1, 2, 0; 3, 4, 0; 5, 6, 7] the first two need each
        // other, so they are a block. The third needs both, and they do not need it
        // listed first, it leaves only 0 below the blocks: [7, 5, 6; 0, 1, 2; 0, 3, 4]
        var axes = Enumerable.Range(0, a.Rows).ToArray();
        var needs = axes.Select(i => new BitArray(axes.Select(j => i == j || a[i, j] != 0).ToArray())).ToArray();

        // an axis also needs all that the axes it needs do. This is Warshall's algorithm
        foreach (var k in axes)
        {
            foreach (var i in axes)
            {
                if (needs[i][k]) needs[i].Or(needs[k]);
            }
        }

        // so the axes of a block all need the same ones, and a block needs more than any other block that it needs
        var first = axes.Select(i => axes.First(j => needs[i][j] && needs[j][i])).ToArray();
        var order = axes.OrderByDescending(i => axes.Count(j => needs[i][j])).ThenBy(i => first[i]).ToArray();

        return (order, order.Select(i => first[i]).ToArray());
    }

    /// <summary>The size of a rounding error in the block of each axis.</summary>
    private static Vector<double> RoundingInBlocks(Matrix<double> a, int[] block)
    {
        var largest = new Vector<double>(a.Rows);
        for (var i = 0; i < a.Rows; i++)
        {
            for (var j = 0; j < a.Rows; j++)
            {
                if (block[i] == block[j]) largest[block[i]] = Math.Max(largest[block[i]], Math.Abs(a[i, j]));
            }
        }

        return Vector<double>.Create(a.Rows, i => Rounding.MachineEpsilon<double>() * largest[block[i]]);
    }

    /// <summary>
    /// Changes the unit of each axis to bring the sizes of row i and column i together, because rounding error is
    /// relative to the largest entry. Returns the new units.
    /// </summary>
    private static Vector<double> Balance(Matrix<double> a)
    {
        // [1, 1e6; 1e-6, 1] mixes two units a million apart. In matching units it is [1, 1; 1, 1]
        // a unit f times as large multiplies column i by f and divides row i by f
        // the lengths are then equal if f = root(row / column). A power of 2 makes no rounding error
        var units = Vector<double>.Create(a.Rows, _ => 1);
        bool anyChanged;
        do
        {
            anyChanged = false;
            for (var i = 0; i < a.Rows; i++)
            {
                var row = TensorPrimitives.Norm(a.Row(i));
                var column = a.Column(i).Norm;
                if (row == 0 || column == 0) continue;

                // this ends, because each change makes the sum of the squares of the entries smaller. Skip a small gain
                var f = Math.Pow(2, Math.Round(Math.Log2(row / column) / 2));
                if (double.Hypot(row / f, column * f) < 0.95 * double.Hypot(row, column))
                {
                    for (var k = 0; k < a.Rows; k++)
                    {
                        a[k, i] *= f;
                        a[i, k] /= f;
                    }

                    units[i] *= f;
                    anyChanged = true;
                }
            }
        } while (anyChanged);

        return units;
    }

    /// <summary>Finds units that make row i and column i about equally long, whatever is on the diagonal.</summary>
    private static Vector<double> MatchUnits(Matrix<double> a, int[] block)
    {
        // [1, 1; 1e-14, 1] is symmetric in other units, [1, 1e-7; 1e-7, 1], but with the 1s of the diagonal its rows
        // and columns look equal already. No unit changes the diagonal, so leave it out
        var n = a.Rows;
        var units = Balance(Matrix<double>.Create(n, n, (i, j) => i != j && block[i] == block[j] ? a[i, j] : 0));

        // between two blocks one side is 0, and no unit can match that. So match whole blocks, with their diagonals
        var lengths = new Matrix<double>(n, n);
        for (var i = 0; i < n; i++)
        {
            for (var j = 0; j < n; j++)
            {
                var (p, q) = (block[i], block[j]);
                lengths[p, q] = double.Hypot(lengths[p, q], a[i, j] * units[j] / units[i]);
            }
        }

        var blockUnits = Balance(lengths);

        return Vector<double>.Create(n, i => units[i] * blockUnits[block[i]]);
    }

    /// <summary>True if a column of v is almost a linear combination of the others.</summary>
    private static bool HasDependentColumn(Matrix<Complex> v)
    {
        var lu = Lu<Complex>.Factorize(v);
        if (lu.IsSingular) return true;

        // row k of v^-1 times column k is 1, and times any other column 0. So the row is at right angles to the span of
        // the others, and column k ends 1 / |row k| away from it. Divided by |column k|, that is the sine of the angle
        var n = v.Rows;
        var inverse = Matrix<Complex>.Identity(n).MapColumns(n, lu.SolveUnchecked).Transpose();
        var sines = Enumerable.Range(0, n).Select(k => 1 / inverse.Column(k).Norm / v.Column(k).Norm);

        // rounding can turn (value - 1)^2 = 0 into (value - 1)^2 = epsilon, which moves two equal values, and their
        // vectors, about root(epsilon) apart. Allow 100 times that
        var smallestSine = 100 * Math.Sqrt(Rounding.MachineEpsilon<double>());
        return sines.Any(sine => !(sine >= smallestSine));
    }

    /// <summary>Makes every entry 0 that is more than one place below the diagonal.</summary>
    private static void ReduceToHessenberg(Matrix<Complex> h, Matrix<Complex> axes)
    {
        // going on to clear the entry just below the diagonal would rotate axis k, and refill column k
        for (var k = 0; k < h.Rows - 2; k++)
        {
            for (var i = h.Rows - 1; i > k + 1; i--)
            {
                ClearEntry(h, axes, i, k);
            }
        }
    }

    /// <summary>
    /// Repeats the QR algorithm until h is triangular, except for 2 by 2 blocks on its diagonal. Each block holds two
    /// eigenvalues.
    /// </summary>
    private static void ReduceToBlocks(Matrix<Complex> h, Matrix<Complex> axes, Vector<double> rounding)
    {
        var steps = 0;
        var end = h.Rows - 1;
        while (end > 1)
        {
            // a 0 below the diagonal cuts h into blocks. Rows start to end are the last block that is not finished
            var start = end;
            while (start > 0 && !IsNegligible(h, start, rounding[start])) start--;
            if (start > 0) h[start, start - 1] = 0;

            if (start >= end - 1)
            {
                end = start - 1;
                steps = 0;
                continue;
            }

            if (++steps > MaxStepsPerRow * h.Rows)
                throw new CalculationException($"The eigenvalues did not converge in {steps - 1} steps");
            TakeStep(h, axes, start, end, isStuck: steps % 10 == 0);
        }
    }

    /// <summary>True if the entry just below the diagonal in row i is only rounding error.</summary>
    private static bool IsNegligible(Matrix<Complex> h, int i, double rounding)
    {
        // compare it with its neighbours, so that small values keep their digits beside large ones
        var epsilon = Rounding.MachineEpsilon<double>();
        var (a, b) = (h[i - 1, i - 1].Magnitude, h[i - 1, i].Magnitude);
        var (c, d) = (h[i, i - 1].Magnitude, h[i, i].Magnitude);
        var limit = a + d == 0 ? rounding : epsilon * (a + d);
        if (c > limit) return false;

        // but what c does to the values also depends on b, which can be large. [a, b; c, d] has the values a + t and
        // d - t, where t * (a - d + t) = b * c. So t is about b * c / (a - d), or root(b * c) if a = d
        var gap = (h[i - 1, i - 1] - h[i, i]).Magnitude;

        return b * c <= Math.Max(epsilon * Math.Min(a, d) * gap, limit * limit);
    }

    /// <summary>Takes one step of the QR algorithm, with a double shift, on rows start to end.</summary>
    private static void TakeStep(Matrix<Complex> h, Matrix<Complex> axes, int start, int end, bool isStuck)
    {
        // take the two eigenvalues of the last 2 by 2 corner as guesses, r and s, of two eigenvalues of h
        // M = (h - r * I) * (h - s * I) = h^2 - (r + s) * h + r * s * I almost removes the vectors that belong to them
        // so rotating axis start to where M sends it turns it towards the others, and leaves r and s to the end
        // r + s = p + q and r * s = p * q - coupling, which are real even when r and s are not, so h stays real
        var (p, q) = (h[end - 1, end - 1], h[end, end]);
        var coupling = h[end - 1, end] * h[end, end - 1];
        var near = FindDistances(h, end).Near;
        if (isStuck)
        {
            // [0, 0, 1; 1, 0, 0; 0, 1, 0] has the guesses 0 and 0, and a step returns it unchanged. So guess again, off
            // by about as much as is left to remove
            var guess = q + h[end, end - 1].Magnitude + h[end - 1, end - 2].Magnitude;
            (p, q, coupling) = (guess, guess, 0);
        }
        else if (near.Imaginary == 0)
        {
            // if r and s are real, take the one closer to q twice. With both, [1, 1, 0; c, 1, 1; 0, c, 1] has x = y = 0
            // for any c. The step would then swap two axes, which moves a 1 to where the tiny c was
            (p, q, coupling) = (q + near, q + near, 0);
        }

        // h has one entry below the diagonal, so the first column of M has only three entries, x, y and z
        // x = a^2 + b * c - (r + s) * a + r * s, but if the values are close, a^2 and r * s agree in almost every digit
        // so subtract before multiplying: a^2 - (p + q) * a + p * q = (a - p) * (a - q)
        var (a, b) = (h[start, start], h[start, start + 1]);
        var (c, d) = (h[start + 1, start], h[start + 1, start + 1]);
        var x = (a - p) * (a - q) - coupling + b * c;
        var y = c * (a - p + (d - q));
        var z = c * h[start + 2, start + 1];
        Rotate(h, axes, start + 1, y, z);
        Rotate(h, axes, start, x, double.Hypot(y.Real, z.Real));

        // those rotations fill entries two and three places below the diagonal, so clear them again
        for (var k = start; k < end - 1; k++)
        {
            for (var i = Math.Min(k + 3, end); i > k + 1; i--)
            {
                ClearEntry(h, axes, i, k);
            }
        }
    }

    /// <summary>Makes h triangular, by rotating the first axis of each 2 by 2 block onto an eigenvector.</summary>
    private static void SplitBlocks(Matrix<Complex> h, Matrix<Complex> axes)
    {
        for (var k = 1; k < h.Rows; k++)
        {
            if (h[k, k - 1] == 0) continue;

            // [a, b; c, d] has the eigenvector [t, c] if its value is d + t
            var (c, d) = (h[k, k - 1], h[k, k]);
            var (first, second) = FindDistances(h, k);
            Rotate(h, axes, k - 1, first, c);
            h[k - 1, k - 1] = d + first;
            h[k, k] = d + second;
            h[k, k - 1] = 0;
        }
    }

    /// <summary>
    /// Finds how far the two eigenvalues of the block [a, b; c, d] in rows k - 1 and k are from d, the larger distance
    /// first.
    /// </summary>
    private static (Complex Far, Complex Near) FindDistances(Matrix<Complex> h, int k)
    {
        // if d + t is an eigenvalue, then t^2 - (a - d) * t - b * c = 0
        var half = (h[k - 1, k - 1].Real - h[k, k].Real) / 2;
        var product = h[k - 1, k].Real * h[k, k - 1].Real;
        var square = half * half + product;
        if (square < 0)
        {
            var root = new Complex(half, Math.Sqrt(-square));
            return (root, Complex.Conjugate(root));
        }

        // half and the root have the same sign here, so no digits cancel. The product of the two distances is -b * c
        var far = half + Math.CopySign(Math.Sqrt(square), half);
        return (far, far == 0 ? 0 : -product / far);
    }

    /// <summary>Rotates axes i - 1 and i so that entry (i, k) becomes 0.</summary>
    private static void ClearEntry(Matrix<Complex> h, Matrix<Complex> axes, int i, int k)
    {
        if (h[i, k] == 0) return;

        Rotate(h, axes, i - 1, h[i - 1, k], h[i, k]);
        h[i, k] = 0; // it was only 0 to within rounding
    }

    /// <summary>
    /// Rotates axes p and p + 1, in the plane they span, so that the first points along x * axis_p + y * axis_{p+1}.
    /// </summary>
    private static void Rotate(Matrix<Complex> h, Matrix<Complex> axes, int p, Complex x, Complex y)
    {
        // new axis_p = c * axis_p + s * axis_{p+1}, and new axis_{p+1} = conj(c) * axis_{p+1} - conj(s) * axis_p
        // for real numbers, c and s are the cosine and sine of the angle
        var length = double.Hypot(x.Magnitude, y.Magnitude);
        var (c, s) = (x / length, y / length);
        RotateColumns(axes, p, c, s);

        // h = axes^-1 * A * axes, so its columns change with the axes, and its rows with the inverse
        RotateColumns(h, p, c, s);
        var first = h.WritableRow(p);
        var second = h.WritableRow(p + 1);
        for (var k = 0; k < first.Length; k++)
        {
            (first[k], second[k]) = (
                Complex.Conjugate(c) * first[k] + Complex.Conjugate(s) * second[k],
                c * second[k] - s * first[k]);
        }
    }

    private static void RotateColumns(Matrix<Complex> matrix, int p, Complex c, Complex s)
    {
        for (var k = 0; k < matrix.Rows; k++)
        {
            var row = matrix.WritableRow(k);
            (row[p], row[p + 1]) = (
                c * row[p] + s * row[p + 1],
                Complex.Conjugate(c) * row[p + 1] - Complex.Conjugate(s) * row[p]);
        }
    }

    /// <summary>Finds the x of length 1 where h * x = h_{k,k} * x, for a triangular h.</summary>
    private static Vector<Complex> SolveTriangular(Matrix<Complex> h, int k, Vector<double> rounding)
    {
        // back substitution: x is 0 after entry k, and any multiple of x will do, so start with x_k = 1
        // row i says h_{i,i} * x_i + sum_{j>i}(h_{i,j} * x_j) = h_{k,k} * x_i, which gives x_i
        var x = new Vector<Complex>(h.Rows);
        x[k] = 1;
        for (var i = k - 1; i >= 0; i--)
        {
            var sum = TensorPrimitives.Dot(h.Row(i), x.AsSpan());
            if (sum == 0) continue;

            // if two values are equal, there may be no answer. In [1, 1; 0, 1], the first row says x_0 + 1 = x_0
            // a gap as small as rounding error makes x_0 so large that x points along [1, 0], the only eigenvector
            var gap = h[k, k] - h[i, i];

            // that error comes from the two blocks alone. There is none if both are a single 0, so take that of a 1
            var smallest = Math.Max(rounding[k], rounding[i]);
            if (smallest == 0) smallest = Rounding.MachineEpsilon<double>();
            x[i] = sum / (gap.Magnitude < smallest ? smallest : gap);

            // with many equal values, each entry can be 1e16 times the one before, so stop them from overflowing
            if (x[i].Magnitude > 1e100) x /= x[i].Magnitude;
        }

        return x / x.Norm;
    }

    /// <summary>Gives an eigenvector length 1, and makes its largest entry real and positive.</summary>
    private static Vector<Complex> FixPhase(Vector<Complex> vector, Complex value)
    {
        var result = vector * AxisDirection.FixedPhase(vector);

        // if A * (u + i * w) = value * (u + i * w) and value is real, then A * u = value * u, so u is enough
        if (value.Imaginary == 0) result = Vector<Complex>.Create(result.Length, i => result[i].Real);

        return result / result.Norm;
    }
}
