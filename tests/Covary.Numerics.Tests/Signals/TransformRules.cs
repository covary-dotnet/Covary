using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Signals;
using Covary.Tests;
using QuickCheck;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.Signals;

/// <summary>The fast transforms against the plain sums that define them, which take n^2 products.</summary>
public class TransformRules
{
    // of the largest that an entry could be. It is 5 times the worst rounding in 80,000 signals
    private const double Share = 2e-14;

    /// <summary>One wave of a transform at one sample: the factor of sample t in entry k, for n samples.</summary>
    private delegate Complex Wave(long k, long t, long n);

    private static readonly Wave Fourier = (k, t, n) => HalfTurns(-2 * k * t, n);
    private static readonly Wave Cosine = (k, t, n) => HalfTurns(k * (2 * t + 1), 2 * n).Real;
    private static readonly Wave Sine = (k, t, n) => HalfTurns((k + 1) * (t + 1), n + 1).Imaginary;

    [Fact]
    public void Fourier_ForEveryLength_IsTheSumInItsDefinitionAndComesBack() =>
        Property.ForAll(HardSignal.Draw, HardSignal.Scale, (drawn, power) =>
        {
            CoverHardLengths(drawn.Length);
            var scale = Math.ScaleB(1, power);
            var (real, imaginary) = (drawn.Values(), (drawn with { Seed = drawn.Seed + 1 }).Values());
            var signal = Vector<Complex>.Create(drawn.Length, t => new Complex(real[t], imaginary[t]));

            var transform = FourierTransform.Forward(scale * signal);
            var back = FourierTransform.Inverse(transform);

            AssertSame(Sums(Fourier, signal), transform, scale, Math.Sqrt(drawn.Length) * Norm(signal));
            AssertSame(signal, back, scale, Norm(signal));
        }).CheckOn(150);

    [Fact]
    public void CosineAndSine_ForEveryLength_AreTheSumsInTheirDefinitionsAndComeBack() =>
        Property.ForAll(HardSignal.Draw, HardSignal.Scale, (drawn, power) =>
        {
            CoverHardLengths(drawn.Length);
            var scale = Math.ScaleB(1, power);
            var values = drawn.Values();
            var signal = Vector<Complex>.Create(values.Length, t => values[t]);
            double[] scaled = [.. values.Select(value => value * scale)];
            var largest = Math.Sqrt(drawn.Length) * Norm(signal);

            var cosines = CosineTransform.Forward(scaled);
            var sines = SineTransform.Forward(scaled);

            AssertSame(Sums(Cosine, signal), ToComplex(cosines), scale, largest);
            AssertSame(Sums(Sine, signal), ToComplex(sines), scale, largest);
            AssertSame(signal, ToComplex(CosineTransform.Inverse(cosines.AsSpan())), scale, Norm(signal));
            AssertSame(signal, ToComplex(SineTransform.Inverse(sines.AsSpan())), scale, Norm(signal));
        }).CheckOn(150);

    [Fact]
    public void OfAGrid_ForEveryShape_IsTheSumOverBothDirectionsAndComesBack() =>
        Property.ForAll(Generate.Between(1, 14), Generate.Between(1, 14), HardSignal.Draw, (rows, columns, drawn) =>
        {
            Property.Cover(rows != columns, 50, "more rows than columns, or fewer");
            Property.Cover(rows == 1 || columns == 1, 5, "a single row or column");
            var values = (drawn with { Length = rows * columns }).Values();
            var grid = Matrix<double>.Create(rows, columns, (s, t) => values[s * columns + t]);
            var complex = Matrix<Complex>.Create(rows, columns, (s, t) => grid[s, t]);

            var fourier = FourierTransform.Forward(complex);
            var cosines = CosineTransform.Forward(grid);
            var sines = SineTransform.Forward(grid);

            AssertGrid(Fourier, fourier, FourierTransform.Inverse(fourier));
            AssertGrid(Cosine, ToComplexGrid(cosines), ToComplexGrid(CosineTransform.Inverse(cosines)));
            AssertGrid(Sine, ToComplexGrid(sines), ToComplexGrid(SineTransform.Inverse(sines)));

            void AssertGrid(Wave wave, Matrix<Complex> transform, Matrix<Complex> back)
            {
                var size = Math.Sqrt(values.Sum(value => value * value));
                for (var k = 0; k < rows; k++)
                {
                    for (var l = 0; l < columns; l++)
                    {
                        Complex sum = 0;
                        for (var s = 0; s < rows; s++)
                            for (var t = 0; t < columns; t++)
                                sum += wave(k, s, rows) * wave(l, t, columns) * grid[s, t];

                        AssertClose(sum, transform[k, l], Share * Math.Sqrt(values.Length) * size);
                        AssertClose(grid[k, l], back[k, l], Share * size);
                    }
                }
            }
        }).CheckOn(100);

    private static void CoverHardLengths(int n)
    {
        Property.Cover(n == 1, 1, "a single sample");
        Property.Cover(n > 175 && Enumerable.Range(2, 20).All(factor => n % factor != 0), 10, "a large prime");
        Property.Cover(n > 175 && int.IsPow2(n), 5, "a large power of 2");
    }

    private static Vector<Complex> Sums(Wave wave, Vector<Complex> signal)
    {
        var n = signal.Length;
        return Vector<Complex>.Create(n, k =>
        {
            Complex sum = 0;
            for (var t = 0; t < n; t++) sum += wave(k, t, n) * signal[t];
            return sum;
        });
    }

    /// <summary>The point on the unit circle after part / whole half turns.</summary>
    private static Complex HalfTurns(long part, long whole)
    {
        var (sin, cos) = double.SinCosPi((double)(part % (2 * whole)) / whole);
        return new Complex(cos, sin);
    }

    private static void AssertSame(Vector<Complex> expected, Vector<Complex> actual, double scale, double size)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var k = 0; k < expected.Length; k++) AssertClose(expected[k], actual[k] / scale, Share * size);
    }

    private static void AssertClose(Complex expected, Complex actual, double tolerance) =>
        Assert.InRange((actual - expected).Magnitude, 0, tolerance);

    private static double Norm(Vector<Complex> signal) =>
        Math.Sqrt(signal.AsSpan().ToArray().Sum(value => value.Real * value.Real + value.Imaginary * value.Imaginary));

    private static Vector<Complex> ToComplex(Vector<double> values) =>
        Vector<Complex>.Create(values.Length, k => values[k]);

    private static Matrix<Complex> ToComplexGrid(Matrix<double> grid) =>
        Matrix<Complex>.Create(grid.Rows, grid.Columns, (k, l) => grid[k, l]);
}
