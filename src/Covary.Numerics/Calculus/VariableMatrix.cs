using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Calculus;

/// <summary>
/// A matrix that remembers how it was made, as a Variable does. A whole matrix is one step.
/// </summary>
/// <remarks>
/// A Matrix turns into a constant by itself, and is copied. If the function needs the same one in every call, such as
/// the inputs of a neural network, write <c>VariableMatrix inputs = x;</c> once, outside it. Then no call copies it.
/// </remarks>
public sealed class VariableMatrix : ITapeStep
{
    private readonly Action<Matrix<double>>? _passBack;
    private Matrix<double>? _derivatives; // of the result by each entry. Null if the result does not depend on them

    internal VariableMatrix(Matrix<double> values, Tape? tape, Action<Matrix<double>>? passBack)
    {
        Values = values;
        Tape = tape;
        _passBack = passBack;
        tape?.Add(this);
    }

    /// <summary>The number of rows.</summary>
    public int Rows => Values.Rows;

    /// <summary>The number of columns.</summary>
    public int Columns => Values.Columns;

    internal Matrix<double> Values { get; }

    /// <summary>Null for a constant.</summary>
    internal Tape? Tape { get; }

    private Matrix<double> Derivatives => _derivatives ??= new Matrix<double>(Rows, Columns);

    /// <summary>A constant matrix, which needs no derivatives.</summary>
    public static implicit operator VariableMatrix(Matrix<double> constant)
    {
        ArgumentNullException.ThrowIfNull(constant);

        return new VariableMatrix(constant.Copy(), null, null);
    }

    /// <summary>Builds a table from its columns, each with a value for every row.</summary>
    public static VariableMatrix FromColumns(params ReadOnlySpan<VariableVector> columns)
    {
        var kept = columns.ToArray();
        var values = Matrix<double>.FromColumns(Array.ConvertAll(kept, column => column.Values.ToArray()));
        var tape = kept.Aggregate((Tape?)null, (tape, column) => Tape.Shared(tape, column.Tape));

        return new VariableMatrix(values, tape, d =>
        {
            for (var j = 0; j < kept.Length; j++) kept[j].AddDerivatives(d.Column(j).AsSpan());
        });
    }

    /// <summary>
    /// Builds a symmetric matrix whose entry $(i, j)$ is a function of a few settings, written with Dual. Asks for each
    /// pair once for each setting, with $j$ at most $i$.
    /// </summary>
    public static VariableMatrix CreateSymmetric(
        int size, VariableVector settings, Func<Vector<Dual>, int, int, Dual> entry)
    {
        // each run follows one setting and gives the values, and how fast they change with that setting
        // without any settings, one run is still needed for the values
        var values = new Matrix<double>(size, size);
        var slopes = Array.ConvertAll([.. Enumerable.Range(0, Math.Max(1, settings.Length))], setting =>
        {
            var followed = Gradient.Follow(settings.Values, setting);
            return Matrix<double>.CreateSymmetric(size, (i, j) =>
            {
                var y = entry(followed, i, j);
                (values[i, j], values[j, i]) = (y.Value, y.Value);
                return y.Derivative;
            });
        });

        return new VariableMatrix(values, settings.Tape, d =>
        {
            var derivatives = Vector<double>.Create(settings.Length, s => SumOfProducts(d, slopes[s]));
            settings.AddDerivatives(derivatives.AsSpan());
        });
    }

    /// <summary>
    /// The squared distance from each row of $a$ to each row of $b$, where column $k$ counts <c>weights[k]</c> times,
    /// such as $1 / \ell^2$ for an input with a length scale $\ell$.
    /// </summary>
    /// <remarks>A square root in Map does no harm where two points are the same.</remarks>
    public static VariableMatrix SquaredDistances(VariableMatrix a, VariableMatrix b, VariableVector weights)
    {
        if (a.Columns != weights.Length || b.Columns != weights.Length)
            throw new ArgumentException(
                $"There are {weights.Length} weights, but the points have {a.Columns} and {b.Columns} columns",
                nameof(weights));

        // |a|^2 + |b|^2 - 2 * a . b needs only a product, but loses the digits of two points that are close together
        var squares = Matrix<double>.Create(a.Rows, b.Rows, (i, j) =>
        {
            var sum = 0.0;
            for (var k = 0; k < weights.Length; k++)
            {
                var gap = a.Values[i, k] - b.Values[j, k];
                sum += weights.Values[k] * gap * gap;
            }

            return sum;
        });

        return new VariableMatrix(squares, Tape.Shared(Tape.Shared(a.Tape, b.Tape), weights.Tape), d =>
        {
            var (forA, forB) = (new Matrix<double>(a.Rows, a.Columns), new Matrix<double>(b.Rows, b.Columns));
            var forWeights = new Vector<double>(weights.Length);
            for (var i = 0; i < a.Rows; i++)
            {
                for (var j = 0; j < b.Rows; j++)
                {
                    for (var k = 0; k < weights.Length; k++)
                    {
                        // w * (a - b)^2 has the derivatives 2w * (a - b), -2w * (a - b) and (a - b)^2
                        // they are 0 where a = b, but a root of the distance is infinitely steep there, and
                        // 0 * infinity is NaN
                        var gap = a.Values[i, k] - b.Values[j, k];
                        if (gap == 0) continue;

                        var change = 2 * d[i, j] * weights.Values[k] * gap;
                        forA[i, k] += change;
                        forB[j, k] -= change;
                        forWeights[k] += d[i, j] * gap * gap;
                    }
                }
            }

            a.AddDerivatives(forA);
            b.AddDerivatives(forB);
            weights.AddDerivatives(forWeights.AsSpan());
        });
    }

    /// <summary>
    /// Adds factor * derivatives to those of the entries. A matrix that is used twice gets both.
    /// </summary>
    internal void AddDerivatives(Matrix<double> derivatives, double factor = 1)
    {
        if (Tape is null) return;

        for (var i = 0; i < Rows; i++)
        {
            var row = Derivatives.WritableRow(i);
            Entries.MultiplyAdd(derivatives.Row(i), factor, row, row);
        }
    }

    void ITapeStep.PassBack()
    {
        if (_derivatives is { } derivatives) _passBack?.Invoke(derivatives);
    }

    /// <summary>sum_{i,j}(a_{i,j} * b_{i,j}).</summary>
    private static double SumOfProducts(Matrix<double> a, Matrix<double> b)
    {
        var sum = 0.0;
        for (var i = 0; i < a.Rows; i++) sum += TensorPrimitives.Dot(a.Row(i), b.Row(i));

        return sum;
    }

    // ----- entries ------

    /// <summary>The rows at these positions. A row can be used many times, or never.</summary>
    public VariableMatrix At(ReadOnlySpan<int> rows)
    {
        var kept = rows.ToArray(); // the caller may use the list again
        var values = Matrix<double>.Create(kept.Length, Columns, (i, j) => Values[kept[i], j]);

        return new VariableMatrix(values, Tape, d =>
        {
            for (var i = 0; i < kept.Length; i++)
            {
                var row = Derivatives.WritableRow(kept[i]);
                Entries.Add(row, d.Row(i), row);
            }
        });
    }

    /// <summary>The entries where row and column are equal. The matrix does not have to be square.</summary>
    public VariableVector Diagonal()
    {
        return new VariableVector(Values.Diagonal(), Tape, d =>
        {
            for (var i = 0; i < d.Length; i++) Derivatives[i, i] += d[i];
        });
    }

    /// <summary>The sum of the diagonal of a square matrix.</summary>
    public Variable Trace()
    {
        return new Variable(Values.Trace(), Tape, d =>
        {
            for (var i = 0; i < Rows; i++) Derivatives[i, i] += d;
        });
    }

    // ----- functions ------

    /// <summary>$f$ of each entry, for any function written with Dual, which finds its derivative.</summary>
    /// <inheritdoc cref="VariableVector.Map(Func{Dual, Dual})" path="/remarks" />
    public VariableMatrix Map(Func<Dual, Dual> f)
    {
        ArgumentNullException.ThrowIfNull(f);

        var values = new Matrix<double>(Rows, Columns);
        var slopes = new Matrix<double>(Rows, Columns);
        for (var i = 0; i < Rows; i++)
        {
            for (var j = 0; j < Columns; j++)
            {
                var y = f(new Dual(Values[i, j], 1));
                (values[i, j], slopes[i, j]) = (y.Value, y.Derivative);
            }
        }

        return new VariableMatrix(values, Tape, d => AddDerivatives(d.PointwiseMultiply(slopes)));
    }

    /// <summary>The sum of the entries, $\sum_{i,j} a_{ij}$.</summary>
    public Variable Sum()
    {
        var sum = 0.0;
        for (var i = 0; i < Rows; i++) sum += TensorPrimitives.Sum(Values.Row(i));

        return new Variable(sum, Tape, d => AddDerivatives(Matrix<double>.Create(Rows, Columns, (_, _) => d)));
    }

    /// <summary>The sum of each column.</summary>
    public VariableVector ColumnSums()
    {
        var sums = new Vector<double>(Columns);
        for (var i = 0; i < Rows; i++) Entries.Add(sums.AsSpan(), Values.Row(i), sums.AsWritableSpan());

        return new VariableVector(sums, Tape, d =>
            AddDerivatives(Matrix<double>.Create(Rows, Columns, (_, j) => d[j])));
    }

    /// <summary>Swaps rows and columns.</summary>
    public VariableMatrix Transpose() => new(Values.Transpose(), Tape, d => AddDerivatives(d.Transpose()));

    /// <summary>Multiplies entry by entry. For the matrix product, use *.</summary>
    public VariableMatrix PointwiseMultiply(VariableMatrix other)
    {
        return new VariableMatrix(Values.PointwiseMultiply(other.Values), Tape.Shared(Tape, other.Tape), d =>
        {
            AddDerivatives(d.PointwiseMultiply(other.Values));
            other.AddDerivatives(d.PointwiseMultiply(Values));
        });
    }

    /// <summary>Adds $v$ to every row, such as the constants of a layer in a neural network.</summary>
    public VariableMatrix AddToRows(VariableVector v)
    {
        if (v.Length != Columns)
            throw new ArgumentException(
                $"Expected {Columns} values, one for each column, but got {v.Length}", nameof(v));

        var sums = Matrix<double>.Create(Rows, Columns, (i, j) => Values[i, j] + v.Values[j]);

        return new VariableMatrix(sums, Tape.Shared(Tape, v.Tape), d =>
        {
            AddDerivatives(d);
            for (var i = 0; i < Rows; i++) v.AddDerivatives(d.Row(i)); // v is in every row, so it gets them all
        });
    }

    /// <summary>Adds the number to every entry on the diagonal, such as the noise of each reading.</summary>
    public VariableMatrix AddToDiagonal(Variable number)
    {
        var sum = Values.Copy();
        for (var i = 0; i < Math.Min(Rows, Columns); i++) sum[i, i] += number.Value;

        return new VariableMatrix(sum, Tape.Shared(Tape, number.Tape), d =>
        {
            AddDerivatives(d);
            number.AddDerivative(TensorPrimitives.Sum(d.Diagonal().AsSpan()));
        });
    }

    /// <summary>The Cholesky factorisation, for a symmetric, positive definite matrix.</summary>
    /// <exception cref="CalculationException">
    /// The matrix is not positive definite, or too close to singular: at a condition number of about
    /// $5 \times 10^{14}$, as in <see cref="Cholesky{T}"/>. Or an entry is not finite.
    /// </exception>
    public VariableCholesky Cholesky() => new(this);

    // ----- operator overloads ------

    /// <summary>The sum, entry by entry.</summary>
    public static VariableMatrix operator +(VariableMatrix a, VariableMatrix b) =>
        new(a.Values + b.Values, Tape.Shared(a.Tape, b.Tape), d =>
        {
            a.AddDerivatives(d);
            b.AddDerivatives(d);
        });

    /// <summary>The difference, entry by entry.</summary>
    public static VariableMatrix operator -(VariableMatrix a, VariableMatrix b) =>
        new(a.Values - b.Values, Tape.Shared(a.Tape, b.Tape), d =>
        {
            a.AddDerivatives(d);
            b.AddDerivatives(d, -1);
        });

    /// <summary>Every entry with its sign changed.</summary>
    public static VariableMatrix operator -(VariableMatrix a) => -1 * a;

    /// <summary>Every entry times the number.</summary>
    public static VariableMatrix operator *(Variable number, VariableMatrix a) =>
        new(number.Value * a.Values, Tape.Shared(number.Tape, a.Tape), d =>
        {
            number.AddDerivative(SumOfProducts(d, a.Values));
            a.AddDerivatives(d, number.Value);
        });

    /// <summary>Every entry times the number.</summary>
    public static VariableMatrix operator *(VariableMatrix a, Variable number) => number * a;

    /// <summary>Every entry divided by the number.</summary>
    public static VariableMatrix operator /(VariableMatrix a, Variable number) => 1 / number * a;

    /// <summary>The product $Av$, with one entry for each row.</summary>
    public static VariableVector operator *(VariableMatrix a, VariableVector v) =>
        new(a.Values * v.Values, Tape.Shared(a.Tape, v.Tape), d =>
        {
            // y_i = sum_j(a_{i,j} * v_j), so v gets A^T * d, as for a matrix of constants, and a_{i,j} gets d_i * v_j
            // for A = [1, 2; 3, 4], v = (5, 6) and d = (1, 10), A gets [5, 6; 50, 60]
            for (var i = 0; i < a.Rows; i++) v.AddDerivatives(a.Values.Row(i), d[i]);
            if (a.Tape is not null) a.AddDerivatives(d.OuterProduct(v.Values));
        });

    /// <summary>The matrix product $AB$.</summary>
    public static VariableMatrix operator *(VariableMatrix a, VariableMatrix b) =>
        new(a.Values * b.Values, Tape.Shared(a.Tape, b.Tape), d =>
        {
            // c_{i,j} = sum_k(a_{i,k} * b_{k,j}), so a_{i,k} gets sum_j(d_{i,j} * b_{k,j}), which is D * B^T
            // in the same way b_{k,j} gets sum_i(a_{i,k} * d_{i,j}), which is A^T * D
            // for [1, 2] * [3; 4] = 11 and d = 10, A gets [30, 40] and B gets [10; 20]
            if (a.Tape is not null) a.AddDerivatives(d * b.Values.Transpose());
            if (b.Tape is not null) b.AddDerivatives(a.Values.Transpose() * d);
        });

    /// <summary>The values, as Matrix writes them.</summary>
    public override string ToString() => Values.ToString();
}
