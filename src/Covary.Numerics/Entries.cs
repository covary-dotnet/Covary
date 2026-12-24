using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace Covary.Numerics;

/// <summary>
/// Calculations on every entry of a list, in place of those in TensorPrimitives that write to memory. On Arm, .NET has
/// a fault there: if a garbage collection moves the result while its last entries are being written, they go to the
/// old place.
/// </summary>
/// <remarks>
/// The fault is https://github.com/dotnet/runtime/issues/138268, in .NET 10 and 11. The repair is in .NET itself, so a
/// program on an older patch keeps the fault. Only when such patches are no longer in use, go back to TensorPrimitives,
/// which has all of these but Rotate. MatrixCollectionTests notices the fault. Methods that only read, such as
/// TensorPrimitives.Dot, do not have it.
/// </remarks>
internal static class Entries
{
    // on x64, .NET 10 and 11 save the address of a result of double or float while the array still cannot move. Their
    // machine code shows it, and 290 billion calls beside garbage collections had no fault. Arm had 19 in 18 billion
    private static bool IsSafe<T>() =>
        X86Base.X64.IsSupported && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    /// <summary>result = x * factor + y, the innermost loop of the factorisations.</summary>
    public static void MultiplyAdd<T>(ReadOnlySpan<T> x, T factor, ReadOnlySpan<T> y, Span<T> result)
        where T : INumberBase<T>
    {
        // the vector instructions do not check the lengths, so do that here
        x = x[..result.Length];
        y = y[..result.Length];

        if (IsSafe<T>())
        {
            TensorPrimitives.MultiplyAdd(x, factor, y, result);
            return;
        }

        var i = 0;
        if (Vector<T>.IsSupported)
        {
            // a processor works on a few entries at once, 2 doubles on Arm, and can do several such sums side by side
            var width = Vector<T>.Count;
            for (; i <= result.Length - 4 * width; i += 4 * width)
            {
                MultiplyAddVector(x, factor, y, result, i);
                MultiplyAddVector(x, factor, y, result, i + width);
                MultiplyAddVector(x, factor, y, result, i + 2 * width);
                MultiplyAddVector(x, factor, y, result, i + 3 * width);
            }

            for (; i <= result.Length - width; i += width) MultiplyAddVector(x, factor, y, result, i);
        }

        for (; i < result.Length; i++) result[i] = x[i] * factor + y[i];
    }

    public static void Add<T>(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> result) where T : INumberBase<T>
    {
        if (IsSafe<T>()) TensorPrimitives.Add(x, y, result);
        else for (var i = 0; i < result.Length; i++) result[i] = x[i] + y[i];
    }

    public static void Subtract<T>(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> result) where T : INumberBase<T>
    {
        if (IsSafe<T>()) TensorPrimitives.Subtract(x, y, result);
        else for (var i = 0; i < result.Length; i++) result[i] = x[i] - y[i];
    }

    public static void Multiply<T>(ReadOnlySpan<T> x, ReadOnlySpan<T> y, Span<T> result) where T : INumberBase<T>
    {
        if (IsSafe<T>()) TensorPrimitives.Multiply(x, y, result);
        else for (var i = 0; i < result.Length; i++) result[i] = x[i] * y[i];
    }

    public static void Multiply<T>(ReadOnlySpan<T> x, T factor, Span<T> result) where T : INumberBase<T>
    {
        if (IsSafe<T>()) TensorPrimitives.Multiply(x, factor, result);
        else for (var i = 0; i < result.Length; i++) result[i] = x[i] * factor;
    }

    public static void Divide<T>(ReadOnlySpan<T> x, T divisor, Span<T> result) where T : INumberBase<T>
    {
        if (IsSafe<T>()) TensorPrimitives.Divide(x, divisor, result);
        else for (var i = 0; i < result.Length; i++) result[i] = x[i] / divisor;
    }

    public static void Negate<T>(ReadOnlySpan<T> x, Span<T> result) where T : INumberBase<T>
    {
        if (IsSafe<T>()) TensorPrimitives.Negate(x, result);
        else for (var i = 0; i < result.Length; i++) result[i] = -x[i];
    }

    public static void Abs<T>(ReadOnlySpan<T> x, Span<T> result) where T : INumberBase<T>
    {
        if (IsSafe<T>()) TensorPrimitives.Abs(x, result);
        else for (var i = 0; i < result.Length; i++) result[i] = T.Abs(x[i]);
    }

    public static void Clamp<T>(ReadOnlySpan<T> x, ReadOnlySpan<T> lowest, ReadOnlySpan<T> highest, Span<T> result)
        where T : INumber<T>
    {
        if (IsSafe<T>()) TensorPrimitives.Clamp(x, lowest, highest, result);
        else for (var i = 0; i < result.Length; i++) result[i] = T.Clamp(x[i], lowest[i], highest[i]);
    }

    /// <summary>
    /// Rotates every point (x[i], y[i]) in place: x becomes c * x - s * y, and y becomes s * x + c * y, where c and
    /// s are the cosine and sine of the angle.
    /// </summary>
    public static void Rotate<T>(Span<T> x, Span<T> y, T c, T s) where T : INumberBase<T>
    {
        y = y[..x.Length];

        var i = 0;
        if (Vector<T>.IsSupported)
        {
            ref var firstX = ref MemoryMarshal.GetReference(x);
            ref var firstY = ref MemoryMarshal.GetReference(y);
            for (; i <= x.Length - Vector<T>.Count; i += Vector<T>.Count)
            {
                var oldX = Vector.LoadUnsafe(ref firstX, (nuint)i);
                var oldY = Vector.LoadUnsafe(ref firstY, (nuint)i);
                (c * oldX - s * oldY).StoreUnsafe(ref firstX, (nuint)i);
                (s * oldX + c * oldY).StoreUnsafe(ref firstY, (nuint)i);
            }
        }

        for (; i < x.Length; i++) (x[i], y[i]) = (c * x[i] - s * y[i], s * x[i] + c * y[i]);
    }

    /// <summary>The entries of MultiplyAdd from start, as many as fit in one vector of the processor.</summary>
    private static void MultiplyAddVector<T>(
        ReadOnlySpan<T> x, T factor, ReadOnlySpan<T> y, Span<T> result, int start) where T : INumberBase<T>
    {
        var product = Vector.LoadUnsafe(ref MemoryMarshal.GetReference(x), (nuint)start) * factor;
        var sum = product + Vector.LoadUnsafe(ref MemoryMarshal.GetReference(y), (nuint)start);
        sum.StoreUnsafe(ref MemoryMarshal.GetReference(result), (nuint)start);
    }
}
