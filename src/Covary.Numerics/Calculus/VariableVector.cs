using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Calculus;

/// <summary>
/// A vector that remembers how it was made, as a Variable does. A whole vector is one step.
/// </summary>
/// <remarks>
/// A Vector turns into a constant by itself. For an array, write <c>Vector&lt;double&gt;.From(values)</c>. Both are
/// copied, so they can change afterwards.
/// </remarks>
public sealed class VariableVector : ITapeStep
{
    private readonly Action<Vector<double>>? _passBack;
    private Vector<double>? _derivatives; // of the result by each entry. Null if the result does not depend on them

    internal VariableVector(Vector<double> values, Tape? tape, Action<Vector<double>>? passBack)
    {
        Values = values;
        Tape = tape;
        _passBack = passBack;
        tape?.Add(this);
    }

    /// <summary>The number of entries.</summary>
    public int Length => Values.Length;

    internal Vector<double> Values { get; }

    /// <summary>Null for a constant.</summary>
    internal Tape? Tape { get; }

    /// <summary>The derivatives of the result by each entry, once the tape has been back to the start.</summary>
    internal Vector<double> Derivatives => _derivatives ??= new Vector<double>(Length);

    /// <summary>A constant vector, which needs no derivatives.</summary>
    public static implicit operator VariableVector(Vector<double> constant)
    {
        ArgumentNullException.ThrowIfNull(constant);

        return new VariableVector(constant[..], null, null);
    }

    /// <summary>
    /// Adds factor * derivatives to those of the entries from start. An entry that is used twice gets both.
    /// </summary>
    internal void AddDerivatives(ReadOnlySpan<double> derivatives, double factor = 1, int start = 0)
    {
        if (Tape is null) return;

        var part = Derivatives.AsWritableSpan().Slice(start, derivatives.Length);
        Entries.MultiplyAdd(derivatives, factor, part, part);
    }

    void ITapeStep.PassBack()
    {
        if (_derivatives is { } derivatives) _passBack?.Invoke(derivatives);
    }

    // ----- entries ------

    /// <summary>One entry, counted from 0.</summary>
    public Variable this[int index] => new(Values[index], Tape, d => AddDerivatives([d], start: index));

    /// <summary>Part of the vector.</summary>
    public VariableVector this[Range range]
    {
        get
        {
            var start = range.GetOffsetAndLength(Length).Offset;

            return new VariableVector(Values[range], Tape, d => AddDerivatives(d, start: start));
        }
    }

    /// <summary>
    /// The entries at these positions, such as the mean of the school that each pupil goes to. An entry can be used
    /// many times, or never.
    /// </summary>
    public VariableVector At(ReadOnlySpan<int> positions)
    {
        var kept = positions.ToArray(); // the caller may use the list again

        return new VariableVector(Vector<double>.Create(kept.Length, i => Values[kept[i]]), Tape, d =>
        {
            for (var i = 0; i < kept.Length; i++) Derivatives[kept[i]] += d[i];
        });
    }

    /// <summary>
    /// These entries as a matrix, row after row, such as the weights of a layer in a neural network.
    /// </summary>
    public VariableMatrix ToMatrix(int rows, int columns)
    {
        if ((long)rows * columns != Length)
            throw new ArgumentException($"{rows} by {columns} does not fit a vector with {Length} values");

        var values = Matrix<double>.Create(rows, columns, (i, j) => Values[i * columns + j]);

        return new VariableMatrix(values, Tape, d =>
        {
            for (var i = 0; i < rows; i++) AddDerivatives(d.Row(i), start: i * columns);
        });
    }

    /// <summary>
    /// These entries as a lower triangular matrix, row after row, with zeros above the diagonal: $(1, 2, 3)$ gives
    /// $\begin{pmatrix} 1 &amp; 0 \\ 2 &amp; 3 \end{pmatrix}$.
    /// </summary>
    public VariableMatrix ToLowerTriangle(int size)
    {
        // 1 + 2 + ... + i entries come before row i
        static int Start(int row) => row * (row + 1) / 2;

        if (size < 0 || Start(size) != Length)
            throw new ArgumentException(
                $"A lower triangle of {size} by {size} has {Start(size)} entries, but the vector has {Length}",
                nameof(size));

        var values = Matrix<double>.Create(size, size, (i, j) => j <= i ? Values[Start(i) + j] : 0);

        return new VariableMatrix(values, Tape, d =>
        {
            for (var i = 0; i < size; i++) AddDerivatives(d.Row(i)[..(i + 1)], start: Start(i));
        });
    }

    // ----- functions ------

    /// <summary>$f$ of each entry, for any function written with Dual, which finds its derivative.</summary>
    /// <remarks>
    /// $f$ must use only its own $x$: what it keeps from other entries gives a wrong derivative. Inside $f$,
    /// <c>x.Value</c> is a plain number, so whatever is made from it counts as a constant. Where $f$ has an infinite
    /// slope, the derivative by that entry is NaN if the result does not use it.
    /// </remarks>
    public VariableVector Map(Func<Dual, Dual> f)
    {
        ArgumentNullException.ThrowIfNull(f);

        return Map((x, _) => f(x));
    }

    /// <summary>$f$ of each entry and its position.</summary>
    /// <inheritdoc cref="Map(Func{Dual, Dual})" path="/remarks" />
    public VariableVector Map(Func<Dual, int, Dual> f)
    {
        ArgumentNullException.ThrowIfNull(f);

        var values = new Vector<double>(Length);
        var slopes = new Vector<double>(Length);
        for (var i = 0; i < Length; i++)
        {
            var y = f(new Dual(Values[i], 1), i);
            (values[i], slopes[i]) = (y.Value, y.Derivative);
        }

        // entry i of the result only depends on entry i, so this is the chain rule for each of them alone
        return new VariableVector(values, Tape, d => AddDerivatives(d.PointwiseMultiply(slopes)));
    }

    /// <summary>The sum of the entries, $\sum_i v_i$.</summary>
    public Variable Sum()
    {
        return new Variable(TensorPrimitives.Sum(Values.AsSpan()), Tape, d =>
            AddDerivatives(Vector<double>.Create(Length, _ => d)));
    }

    /// <summary>The dot product $\sum_i v_i w_i$ of this vector $v$ and another, $w$.</summary>
    public Variable Dot(VariableVector other)
    {
        // a sum of products, so a_i gets d * b_i, and b_i gets d * a_i. For a . a both go to a, which makes 2 * d * a_i
        return new Variable(Values.Dot(other.Values), Tape.Shared(Tape, other.Tape), d =>
        {
            AddDerivatives(other.Values, d);
            other.AddDerivatives(Values, d);
        });
    }

    /// <summary>Multiplies entry by entry. For the dot product, use Dot.</summary>
    public VariableVector PointwiseMultiply(VariableVector other)
    {
        return new VariableVector(Values.PointwiseMultiply(other.Values), Tape.Shared(Tape, other.Tape), d =>
        {
            AddDerivatives(d.PointwiseMultiply(other.Values));
            other.AddDerivatives(d.PointwiseMultiply(Values));
        });
    }

    // ----- operator overloads ------

    /// <summary>The sum, entry by entry.</summary>
    public static VariableVector operator +(VariableVector a, VariableVector b) =>
        new(a.Values + b.Values, Tape.Shared(a.Tape, b.Tape), d =>
        {
            a.AddDerivatives(d);
            b.AddDerivatives(d);
        });

    /// <summary>The difference, entry by entry.</summary>
    public static VariableVector operator -(VariableVector a, VariableVector b) =>
        new(a.Values - b.Values, Tape.Shared(a.Tape, b.Tape), d =>
        {
            a.AddDerivatives(d);
            b.AddDerivatives(d, -1);
        });

    /// <summary>Every entry with its sign changed.</summary>
    public static VariableVector operator -(VariableVector v) => -1 * v;

    /// <summary>Adds the number to every entry.</summary>
    public static VariableVector operator +(Variable number, VariableVector v)
    {
        var sums = Vector<double>.Create(v.Length, i => number.Value + v.Values[i]);

        return new VariableVector(sums, Tape.Shared(number.Tape, v.Tape), d =>
        {
            // the number is in every entry, so it gets the derivatives of them all
            number.AddDerivative(TensorPrimitives.Sum(d.AsSpan()));
            v.AddDerivatives(d);
        });
    }

    /// <inheritdoc cref="op_Addition(Variable, VariableVector)" />
    public static VariableVector operator +(VariableVector v, Variable number) => number + v;

    /// <summary>The number minus each entry.</summary>
    public static VariableVector operator -(Variable number, VariableVector v) => number + -v;

    /// <summary>Subtracts the number from every entry.</summary>
    public static VariableVector operator -(VariableVector v, Variable number) => -number + v;

    /// <summary>Every entry times the number.</summary>
    public static VariableVector operator *(Variable number, VariableVector v) =>
        new(number.Value * v.Values, Tape.Shared(number.Tape, v.Tape), d =>
        {
            number.AddDerivative(d.Dot(v.Values));
            v.AddDerivatives(d, number.Value);
        });

    /// <summary>Every entry times the number.</summary>
    public static VariableVector operator *(VariableVector v, Variable number) => number * v;

    /// <summary>Every entry divided by the number.</summary>
    public static VariableVector operator /(VariableVector v, Variable number) => 1 / number * v;

    /// <summary>The product of a matrix of constants, such as the inputs of a regression, and a vector.</summary>
    public static VariableVector operator *(Matrix<double> matrix, VariableVector v)
    {
        var (rows, columns) = (matrix.Rows, matrix.Columns);
        var product = matrix * v.Values;
        var a = v.Tape?.Copy(matrix) ?? []; // the caller may change the matrix before the way back

        return new VariableVector(product, v.Tape, d =>
        {
            // y_i = sum_j(a_{i,j} * v_j), so v_j is in every y_i and gets sum_i(d_i * a_{i,j}). That is A^T * d
            // for A = [1, 2; 3, 4] and d = (1, 10) it is 1 * (1, 2) + 10 * (3, 4) = (31, 42)
            for (var i = 0; i < rows; i++) v.AddDerivatives(a.AsSpan(i * columns, columns), d[i]);
        });
    }

    /// <summary>The values, as Vector writes them.</summary>
    public override string ToString() => Values.ToString();
}
