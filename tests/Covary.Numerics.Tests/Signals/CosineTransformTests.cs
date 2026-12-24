using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Signals;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Signals;

public class CosineTransformTests
{
    /// <summary>One, powers of 2, small primes, their products, and two with a prime factor above 175.</summary>
    public static TheoryData<int> Lengths => [1, 2, 3, 4, 5, 8, 9, 15, 97, 307, 360, 422, 1024];

    [Fact]
    public void Forward_WhenLengthIsFour_MatchesHandWorking()
    {
        // wave 0 is 1, 1, 1, 1, so entry 0 is 5 + 1 + 1 + 5 = 12
        // wave 2 is the cosine of 45, 135, 225 and 315 degrees, which is root(1/2) times 1, -1, -1 and 1
        // so entry 2 is (5 - 1 - 1 + 5) * root(1/2). Waves 1 and 3 change sign when reversed, and the samples do not
        var transform = CosineTransform.Forward([5, 1, 1, 5]);

        AssertClose([12, 0, 8 * Math.Sqrt(0.5), 0], transform, 1e-14);

        // sample 0 is (12 + 2 * 8 * root(1/2) * root(1/2)) / 4 = (12 + 8) / 4 = 5
        AssertClose([5, 1, 1, 5], CosineTransform.Inverse(transform), 1e-14);
    }

    [Fact]
    public void Forward_WhenLengthIsFive_MatchesSciPy()
    {
        // from scipy.fft.dct([3, 1, 4, 1, 5]) / 2, because SciPy doubles each entry
        AssertClose(
            [14, -1.90211303, 1.85410197, -1.1755705, 4.85410197], CosineTransform.Forward([3, 1, 4, 1, 5]), 1e-8);
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Forward_WhenLengthVaries_GivesThePlainSum(int n)
    {
        var signal = Signal(n);

        var expected = Vector<double>.Create(n, k =>
            Enumerable.Range(0, n).Sum(t => signal[t] * Math.Cos(Math.PI * (k * (2 * t + 1) % (4 * n)) / (2 * n))));

        AssertClose(expected, CosineTransform.Forward(signal), 1e-13);
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Inverse_WhenLengthVaries_ReturnsTheSignal(int n)
    {
        var signal = Signal(n);

        AssertClose(signal, CosineTransform.Inverse(CosineTransform.Forward(signal)), 1e-14);
        AssertClose(signal, CosineTransform.Forward(CosineTransform.Inverse(signal)), 1e-14);
    }

    [Fact]
    public void Forward_WhenASignalIsARamp_NeedsFewerWavesThanAFourierTransform()
    {
        // a ramp jumps from 63 to 0 if it repeats, and not if it turns back
        var ramp = Enumerable.Range(0, 64).Select(t => (double)t).ToArray();
        var cosines = CosineTransform.Forward(ramp);
        var waves = FourierTransform.Forward([.. ramp]);

        // keep 5 numbers of each: 5 cosines, or the mean and two waves with a height and a phase
        for (var k = 0; k < 64; k++)
        {
            if (k > 4) cosines[k] = 0;
            if (k is > 2 and < 62) waves[k] = 0;
        }

        Assert.InRange(LargestError(CosineTransform.Inverse(cosines).ToArray()), 0, 3);
        Assert.InRange(LargestError(FourierTransform.Inverse(waves).ToArray().Select(z => z.Real)), 25, 40);

        double LargestError(IEnumerable<double> values) => values.Zip(ramp, (a, b) => Math.Abs(a - b)).Max();
    }

    [Fact]
    public void Transform_WhenHeatMovesInAnInsulatedRod_MultipliesEachEntryByItself()
    {
        // each piece gains 0.1 of the difference from each neighbour, and the end pieces have only one
        // wave k then shrinks by 1 - 0.2 * (1 - cos(pi * k / n)) in each step
        const int n = 12;
        var signal = Signal(n);
        var heat = signal[..];
        for (var step = 0; step < 50; step++)
        {
            var before = heat;
            heat = Vector<double>.Create(n, t => before[t]
                + 0.1 * (before[Math.Max(t - 1, 0)] - before[t]) + 0.1 * (before[Math.Min(t + 1, n - 1)] - before[t]));
        }

        var transform = CosineTransform.Forward(signal);
        for (var k = 0; k < n; k++)
        {
            transform[k] *= Math.Pow(1 - 0.2 * (1 - Math.Cos(Math.PI * k / n)), 50);
        }

        AssertClose(heat, CosineTransform.Inverse(transform), 1e-14);
    }

    [Fact]
    public void Forward_OfAFunctionAtTheChebyshevPoints_GivesItsChebyshevSeries()
    {
        // exp(x) = I_0(1) + 2 * sum_{k>0}(I_k(1) * T_k(x)), with modified Bessel functions from mpmath
        // at x = cos(angle), T_k is cos(k * angle), and the angles of the points are pi * (t + 1/2) / n
        const int n = 20;
        var values = Vector<double>.Create(n, t => Math.Exp(Math.Cos(Math.PI * (t + 0.5) / n)));

        var series = 2.0 / n * CosineTransform.Forward(values);

        double[] expected =
        [
            2 * 1.2660658777520084, 1.1303182079849701, 0.27149533953407656, 0.044336849848663804,
            0.0054742404420937323, 0.00054292631191394378, 4.4977322954295149e-5, 3.1984364624019905e-6
        ];
        AssertClose(expected, series[..8], 1e-15);
    }

    [Fact]
    public void Forward_WhenGridIsNotSquare_MatchesSciPy()
    {
        // from scipy.fft.dctn([[3, 1, 4], [1, 5, 9]]) / 4, because SciPy doubles once for each direction
        var grid = Matrix<double>.From([[3, 1, 4], [1, 5, 9]]);

        var transform = CosineTransform.Forward(grid);

        AssertClose(
            Matrix<double>.From([[23, -7.79422863, 2.5], [-4.94974747, 4.28660705, 1.76776695]]), transform, 1e-8);
        AssertClose(grid, CosineTransform.Inverse(transform), 1e-14);
    }

    [Fact]
    public void Transform_WhenAValueIsNotFiniteOrThereAreNone_ThrowsArgumentException()
    {
        var bad = Matrix<double>.From([[1, double.NaN]]);

        Assert.Throws<ArgumentException>("signal", () => CosineTransform.Forward(Array.Empty<double>()));
        Assert.Throws<ArgumentException>("signal", () => CosineTransform.Forward([1, double.NaN]));
        Assert.Throws<ArgumentException>("transform", () => CosineTransform.Inverse(Array.Empty<double>()));
        Assert.Throws<ArgumentException>("transform", () => CosineTransform.Inverse([1, double.NaN]));
        Assert.Throws<ArgumentException>("grid", () => CosineTransform.Forward(bad));
        Assert.Throws<ArgumentException>("transform", () => CosineTransform.Inverse(bad));
    }

    private static Vector<double> Signal(int n)
    {
        var random = new Random(1);

        return Vector<double>.Create(n, _ => random.NextDouble() - 0.5);
    }
}
