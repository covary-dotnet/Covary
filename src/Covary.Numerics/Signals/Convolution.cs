using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;
using BitOperations = System.Numerics.BitOperations;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Signals;

/// <summary>
/// The convolution of two lists $a$ and $b$, with the entries $c_k = \sum_{i+j=k} a_i b_j$. It multiplies polynomials,
/// gives the probabilities of the sum of two dice, and smooths a signal, as a moving average does, if the other list is
/// a few weights that add up to 1.
/// </summary>
/// <remarks>
/// It has <c>a.Length + b.Length - 1</c> entries, as beyond its ends a list counts as 0. So for a signal and $2m + 1$
/// weights, <c>[m..^m]</c> lines up with the signal, but is wrong near both ends. <c>[(2 * m)..^(2 * m)]</c> leaves
/// those entries out, so its first entry belongs to <c>signal[m]</c>. To choose what to keep by its frequency, use
/// <see cref="Filter"/>.
/// </remarks>
public static class Convolution
{
    /// <summary>
    /// Adds up the products themselves, so small entries keep their digits, and whole numbers stay exact up to
    /// $2^{53}$. The time grows with the length of $a$ times that of $b$.
    /// </summary>
    public static double[] Of(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        CheckValues(a, nameof(a));
        CheckValues(b, nameof(b));

        // every entry of the shorter list adds a copy of the longer one, multiplied by it and moved along by its index
        // for [1, 2] and [3, 4, 5], that is [3, 4, 5, 0] + [0, 6, 8, 10] = [3, 10, 13, 10]
        var longer = a.Length > b.Length ? a : b;
        var shorter = a.Length > b.Length ? b : a;
        var convolution = new double[a.Length + b.Length - 1];
        for (var i = 0; i < shorter.Length; i++)
        {
            var moved = convolution.AsSpan(i, longer.Length);
            Entries.MultiplyAdd(longer, shorter[i], moved, moved);
        }

        return convolution;
    }

    /// <summary>
    /// The same by fast Fourier transforms, for two lists of thousands of values. The time grows as $n \log n$, for $n$
    /// entries.
    /// </summary>
    /// <remarks>
    /// Every entry has an error of a few times $10^{-16}$ of the largest it could be,
    /// $\lVert a \rVert \lVert b \rVert$. So a much smaller entry has no correct digits, and can be negative where it
    /// should be 0. Whole numbers need rounding.
    /// </remarks>
    public static double[] ByFourierTransform(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        CheckValues(a, nameof(a));
        CheckValues(b, nameof(b));

        // the convolution theorem: the transform of a convolution is the product of the two transforms
        // read each list as a polynomial. Its transform is its values at the n roots of unity, and the values of a
        // product are the products of the values
        // the roots repeat after n, so pad with zeros to at least the length of the answer, or its ends overlap
        var length = a.Length + b.Length - 1;
        var padded = (int)BitOperations.RoundUpToPowerOf2((uint)length);
        var product = Transform(a, padded).PointwiseMultiply(Transform(b, padded));
        var convolution = FourierTransform.Inverse(product);

        return [.. Enumerable.Range(0, length).Select(k => convolution[k].Real)];
    }

    private static Vector<Complex> Transform(ReadOnlySpan<double> values, int length)
    {
        var padded = new Vector<Complex>(length);
        for (var i = 0; i < values.Length; i++)
        {
            padded[i] = values[i];
        }

        return FourierTransform.Forward(padded);
    }
}
