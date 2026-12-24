using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Signals;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Signals;

public class SineTransformTests
{
    /// <summary>One, powers of 2 and one less, and primes. 306 and 421 give 307 and 422, with large factors.</summary>
    public static TheoryData<int> Lengths => [1, 2, 3, 4, 7, 8, 11, 97, 306, 421, 1023];

    [Fact]
    public void Forward_WhenLengthIsThree_MatchesHandWorking()
    {
        // the waves are the sine of 45, 90 and 135 degrees, of 90, 180 and 270, and of 135, 270 and 405
        // with r = root(1/2) they are r, 1, r and 1, 0, -1 and r, -1, r
        // so the entries are (1 + 3) * r + 2, 1 - 3 and (1 + 3) * r - 2
        var transform = SineTransform.Forward([1, 2, 3]);

        AssertClose([4 * Math.Sqrt(0.5) + 2, -2, 4 * Math.Sqrt(0.5) - 2], transform, 1e-14);

        // the squared norm of each wave is 2, so sample 1 is ((4r + 2) * 1 - 2 * 0 - (4r - 2) * 1) / 2 = 2
        AssertClose([1, 2, 3], SineTransform.Inverse(transform), 1e-14);
    }

    [Fact]
    public void Forward_WhenSignalIsZero_HasNoMinusZero()
    {
        var transform = SineTransform.Forward([0, 0, 0]).AsSpan().ToArray();

        Assert.All(transform, entry => Assert.False(double.IsNegative(entry)));
    }

    [Fact]
    public void Forward_WhenLengthIsFive_MatchesSciPy()
    {
        // from scipy.fft.dst([3, 1, 4, 1, 5], type=1) / 2, because SciPy doubles each entry
        AssertClose(
            [9.73205081, -1.73205081, 4, -1.73205081, 6.26794919], SineTransform.Forward([3, 1, 4, 1, 5]), 1e-8);
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Forward_WhenLengthVaries_GivesThePlainSum(int n)
    {
        var signal = Signal(n);

        var expected = Vector<double>.Create(n, k => Enumerable.Range(0, n).Sum(t =>
            signal[t] * Math.Sin(Math.PI * ((k + 1) * (t + 1) % (2 * (n + 1))) / (n + 1))));

        AssertClose(expected, SineTransform.Forward(signal), 1e-13);
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Inverse_WhenLengthVaries_ReturnsTheSignal(int n)
    {
        var signal = Signal(n);

        AssertClose(signal, SineTransform.Inverse(SineTransform.Forward(signal)), 1e-14);
    }

    [Fact]
    public void Transform_WhenAPlateIsHeldAtZeroAroundItsEdges_FindsTheTemperatureFromTheHeating()
    {
        // at rest, the heating of each place is what flows to its four neighbours: 4 * its own temperature, less theirs
        const int rows = 6;
        const int columns = 9;
        var random = new Random(1);
        var temperature = Matrix<double>.Create(rows, columns, (_, _) => random.NextDouble());
        var heating = Matrix<double>.Create(rows, columns, (s, t) =>
            4 * temperature[s, t] - At(s - 1, t) - At(s + 1, t) - At(s, t - 1) - At(s, t + 1));

        // sin(a - b) + sin(a + b) = 2 * cos(b) * sin(a), so for one wave the neighbours are only a multiple of it
        var transform = SineTransform.Forward(heating);
        var solution = SineTransform.Inverse(Matrix<double>.Create(rows, columns, (k, l) =>
            transform[k, l]
            / (4 - 2 * Math.Cos(Math.PI * (k + 1) / (rows + 1)) - 2 * Math.Cos(Math.PI * (l + 1) / (columns + 1)))));

        AssertClose(temperature, solution, 1e-14);

        double At(int s, int t) => s is < 0 or >= rows || t is < 0 or >= columns ? 0 : temperature[s, t];
    }

    [Fact]
    public void Forward_WhenGridIsNotSquare_MatchesSciPy()
    {
        // from scipy.fft.dstn([[3, 1, 4], [1, 5, 9]], type=1) / 4, because SciPy doubles once for each direction
        var grid = Matrix<double>.From([[3, 1, 4], [1, 5, 9]]);

        AssertClose(
            Matrix<double>.From([[15.60648383, -7.79422863, 5.21417898], [-5.30121892, 6.06217783, 1.62698431]]),
            SineTransform.Forward(grid), 1e-8);
    }

    [Fact]
    public void Transform_WhenAValueIsNotFiniteOrThereAreNone_ThrowsArgumentException()
    {
        var bad = Matrix<double>.From([[1, double.NaN]]);

        Assert.Throws<ArgumentException>("signal", () => SineTransform.Forward(Array.Empty<double>()));
        Assert.Throws<ArgumentException>("signal", () => SineTransform.Forward([1, double.NaN]));
        Assert.Throws<ArgumentException>("transform", () => SineTransform.Inverse(Array.Empty<double>()));
        Assert.Throws<ArgumentException>("transform", () => SineTransform.Inverse([1, double.NaN]));
        Assert.Throws<ArgumentException>("grid", () => SineTransform.Forward(bad));
        Assert.Throws<ArgumentException>("transform", () => SineTransform.Inverse(bad));
    }

    private static Vector<double> Signal(int n)
    {
        var random = new Random(1);

        return Vector<double>.Create(n, _ => random.NextDouble() - 0.5);
    }
}
