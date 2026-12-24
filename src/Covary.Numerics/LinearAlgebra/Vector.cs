using System.ComponentModel;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>A vector of numbers, such as double or Complex, with addition, scaling and the dot product.</summary>
/// <typeparam name="T">
/// Use Half to store numbers, and float or double to calculate. Half has only 3 digits, and a sum in it rounds at every
/// addition: 2,048 + 1 is 2,048.
/// </typeparam>
/// <remarks>
/// As with arrays, <c>v == w</c> is false for two vectors with the same numbers. To compare them, use
/// <c>v.ToArray().SequenceEqual(w.ToArray())</c>, or see whether their distance, <c>(v - w).Norm</c>, is small enough.
/// </remarks>
/// <param name="length">The number of entries, which all start at 0.</param>
[CollectionBuilder(typeof(VectorOperations), nameof(VectorOperations.CreateVector))]
public sealed class Vector<T>(int length) where T : INumberBase<T>
{
    private readonly T[] _values = new T[length];

    /// <summary>The number of entries.</summary>
    public int Length => length;

    /// <summary>One entry, counted from 0.</summary>
    public T this[int index]
    {
        get => Entry(index);
        set => Entry(index) = value;
    }

    /// <summary>A copy of part of the vector, so writing to it does not change this one.</summary>
    public Vector<T> this[Range range] => From(AsSpan()[range]);

    /// <summary>The entries as a read-only span, without a copy.</summary>
    public ReadOnlySpan<T> AsSpan() => _values;

    /// <summary>The vector's own storage, so writing to the span changes the vector.</summary>
    public Span<T> AsWritableSpan() => _values;

    /// <summary>A copy of the values, which LINQ and tests can use.</summary>
    public T[] ToArray() => [.. _values];

    /// <summary>A view of the values, so a vector can go wherever a list of numbers can.</summary>
    public static implicit operator ReadOnlySpan<T>(Vector<T> vector)
    {
        ArgumentNullException.ThrowIfNull(vector);

        return vector.AsSpan();
    }

    /// <summary>What foreach calls.</summary>
    [EditorBrowsable(EditorBrowsableState.Never)]
    public ReadOnlySpan<T>.Enumerator GetEnumerator() => AsSpan().GetEnumerator();

    /// <summary>Builds a vector by working out each entry from its index.</summary>
    public static Vector<T> Create(int length, Func<int, T> entry)
    {
        var result = new Vector<T>(length);

        for (var i = 0; i < length; i++)
        {
            result[i] = entry(i);
        }

        return result;
    }

    /// <summary>Copies the values.</summary>
    public static Vector<T> From(ReadOnlySpan<T> values)
    {
        var result = new Vector<T>(values.Length);
        values.CopyTo(result._values);
        return result;
    }

    /// <summary>Joins two vectors: the entries of $a$, and then those of $b$.</summary>
    public static Vector<T> Concat(Vector<T> a, Vector<T> b)
    {
        // intentionally allowing concat of 0 length vectors.
        // No val logic for that needed.
        // Concat([],[1]) -> [1], Concat([],[]) -> []

        var result = new Vector<T>(a.Length + b.Length);
        a._values.CopyTo(result._values, 0);
        b._values.CopyTo(result._values, a.Length);
        return result;
    }

    /// <summary>
    /// The dot product $\sum_i v_i w_i$ of this vector $v$ and another, $w$. Complex values are not conjugated, unlike
    /// in InnerProduct.
    /// </summary>
    public T Dot(Vector<T> other)
    {
        CheckSameLength(other);

        return Dot(_values, other._values);
    }

    /// <summary>The sum of a[i] * b[i], for two lists of one length.</summary>
    internal static T Dot(ReadOnlySpan<T> a, ReadOnlySpan<T> b)
    {
        if (a.Length <= 1024) return TensorPrimitives.Dot(a, b);

        // every addition rounds, so add up each half on its own, and then the two sums (pairwise summation)
        // a million products of floats keep about 2 more digits. Parts of up to 1024 are large enough to be fast
        var half = a.Length / 2;

        return Dot(a[..half], b[..half]) + Dot(a[half..], b[half..]);
    }

    /// <summary>The matrix $vw^T$, where entry $(i, j)$ is $v_i w_j$. Complex values are not conjugated.</summary>
    public Matrix<T> OuterProduct(Vector<T> other)
    {
        var result = new Matrix<T>(Length, other.Length);
        for (var i = 0; i < Length; i++)
        {
            Entries.Multiply(other.AsSpan(), this[i], result.WritableRow(i));
        }

        return result;
    }

    /// <summary>Multiplies entry by entry. For the dot product, use Dot.</summary>
    public Vector<T> PointwiseMultiply(Vector<T> other)
    {
        CheckSameLength(other);

        var result = new Vector<T>(Length);
        Entries.Multiply<T>(_values, other._values, result._values);
        return result;
    }

    // ----- operator overloads ------

    /// <summary>The sum, entry by entry.</summary>
    public static Vector<T> operator +(Vector<T> a, Vector<T> b)
    {
        a.CheckSameLength(b);

        var result = new Vector<T>(a.Length);
        Entries.Add<T>(a._values, b._values, result._values);
        return result;
    }

    /// <summary>The difference, entry by entry.</summary>
    public static Vector<T> operator -(Vector<T> a, Vector<T> b)
    {
        a.CheckSameLength(b);

        var result = new Vector<T>(a.Length);
        Entries.Subtract<T>(a._values, b._values, result._values);
        return result;
    }

    /// <summary>Every entry with its sign changed.</summary>
    public static Vector<T> operator -(Vector<T> v)
    {
        var result = new Vector<T>(v.Length);
        Entries.Negate<T>(v._values, result._values);
        return result;
    }

    /// <summary>Adds the number to every entry. A textbook writes $v + c \mathbf{1}$, with a vector of ones.</summary>
    public static Vector<T> operator +(Vector<T> v, T scalar) => Create(v.Length, i => v[i] + scalar);

    /// <inheritdoc cref="op_Addition(Vector{T}, T)" />
    public static Vector<T> operator +(T scalar, Vector<T> v) => v + scalar;

    /// <summary>Subtracts the number from every entry.</summary>
    public static Vector<T> operator -(Vector<T> v, T scalar) => v + -scalar;

    /// <summary>The number minus each entry.</summary>
    public static Vector<T> operator -(T scalar, Vector<T> v) => -v + scalar;

    /// <summary>Every entry times the number.</summary>
    public static Vector<T> operator *(Vector<T> v, T scalar)
    {
        var result = new Vector<T>(v.Length);
        Entries.Multiply<T>(v._values, scalar, result._values);
        return result;
    }

    /// <summary>Every entry times the number.</summary>
    public static Vector<T> operator *(T scalar, Vector<T> v) => v * scalar;

    /// <summary>Every entry divided by the number.</summary>
    public static Vector<T> operator /(Vector<T> v, T scalar)
    {
        var result = new Vector<T>(v.Length);
        Entries.Divide<T>(v._values, scalar, result._values);
        return result;
    }

    // ----- text ------

    /// <summary>
    /// The values to 6 digits, and most whole numbers in full, such as <c>[1, 2.5, 0.333333]</c>. Above 20 values it
    /// shows both ends and the length. It is for people to read, and can change, so do not parse it.
    /// </summary>
    public override string ToString()
    {
        const int limit = 20;
        var values = NumberText.IndicesToShow(Length, limit)
            .Select(index => index is { } i ? NumberText.Format(this[i]) : "...");
        var text = $"[{string.Join(", ", values)}]";

        return Length > limit ? $"{text} ({Length} values)" : text;
    }

    private ref T Entry(int index)
    {
        var values = _values; // one read, so that .NET sees that the check is also its own
        if ((uint)index >= (uint)values.Length) ThrowOutside(index, values.Length);

        return ref values[index];
    }

    // kept out of Entry, so it stays small enough to inline
    private static void ThrowOutside(int index, int length) =>
        throw new IndexOutOfRangeException($"Index {index} is outside a vector of length {length}");

    internal void CheckSameLength(Vector<T> other)
    {
        if (Length != other.Length)
            throw new ArgumentException(
                $"Vectors must be the same length, but have lengths {Length} and {other.Length}");
    }
}
