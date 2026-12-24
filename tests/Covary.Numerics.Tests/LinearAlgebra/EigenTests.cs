using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class EigenTests
{
    // [1, 1], [1, -1] and [1, i] have length root(2), so dividing by it gives entries of this size
    private static readonly double Half = Math.Sqrt(0.5);
    private static readonly Complex I = Complex.ImaginaryOne;

    [Fact]
    public void Factorize_WhenGivenWorkedExample_ReturnsValuesAndVectors()
    {
        // [4 1; 2 3] * [1, 1] = [5, 5] = 5 * [1, 1], and [4 1; 2 3] * [-1, 2] = [-2, 4] = 2 * [-1, 2]
        var eigen = Eigen.Factorize(Matrix<double>.From([[4, 1], [2, 3]]));

        AssertClose([5, 2], eigen.Values, 1e-15);
        AssertClose([Half, Half], eigen.Vectors.Column(0), 1e-15);
        AssertClose([-1 / Math.Sqrt(5), 2 / Math.Sqrt(5)], eigen.Vectors.Column(1), 1e-15);
        Assert.False(eigen.IsNearlyDefective);
    }

    [Fact]
    public void Factorize_WhenGivenARotation_ReturnsAConjugatePair()
    {
        // [0 -1; 1 0] * [1, -i] = [i, 1] = i * [1, -i], and with every i negated, [1, i] has the value -i
        var eigen = Eigen.Factorize(Matrix<double>.From([[0, -1], [1, 0]]));

        AssertClose([I, -I], eigen.Values, 0);
        AssertClose([Half, -Half * I], eigen.Vectors.Column(0), 1e-15);
        AssertClose([Half, Half * I], eigen.Vectors.Column(1), 1e-15);
    }

    [Fact]
    public void Factorize_WhenGivenFourRows_AgreesWithHighPrecisionValues()
    {
        // the expected values were worked out separately with 40 digits, using mpmath
        var a = Matrix<double>.From([[4, -3, 1, 0], [2, 1, 0, -1], [0, 5, -2, 3], [1, 0, 2, -1]]);

        var eigen = Eigen.Factorize(a);

        var pair = new Complex(1.4482487029712409, 2.1478055537526085);
        AssertClose([3.2006850442153627, pair, Complex.Conjugate(pair), -4.0971824501578445], eigen.Values, 1e-14);
        AssertClose(
            [0.59932249505428792, 0.35382880602561274, 0.58243898444178154, 0.41997922847543129],
            eigen.Vectors.Column(0), 1e-14);
        AssertClose(
            [
                new Complex(-0.20108809458529451, 0.30351146369441972),
                new Complex(0.27849907982398378, 0.40212796582971935),
                0.69674043829656050,
                new Complex(0.33667963784793658, -0.17139228208373915)
            ],
            eigen.Vectors.Column(1), 1e-14);
    }

    [Fact]
    public void Factorize_WhenGivenRandomMatrices_AgreesWithTheDefinition()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 100; trial++)
        {
            // small whole numbers often give repeated values, zeros, and too few vectors
            var n = random.Next(1, 13);
            var a = Matrix<double>.Create(n, n, (_, _) => random.Next(-2, 3));

            AssertDefinitionHolds(a, Eigen.Factorize(a), 1e-14);
        }
    }

    [Fact]
    public void Factorize_WhenDeterminantIsKnown_ReturnsValuesWithThatProduct()
    {
        // the determinant of a triangular matrix is the product of its diagonal: 1 for L, and 2 * -1 * 3 * 1 = -6 for U
        var l = Matrix<double>.From([[1, 0, 0, 0], [2, 1, 0, 0], [-1, 3, 1, 0], [0, 1, -2, 1]]);
        var u = Matrix<double>.From([[2, 1, 0, 3], [0, -1, 2, 1], [0, 0, 3, -1], [0, 0, 0, 1]]);

        var values = Eigen.Factorize(l * u).Values;

        var product = values.AsSpan().ToArray().Aggregate((x, y) => x * y);
        AssertClose([-6], Vector<Complex>.From([product]), 1e-12);
    }

    [Fact]
    public void Factorize_WhenValuesAreKnown_FindsThemWithTheirVectors()
    {
        var random = new Random(4);
        for (var trial = 0; trial < 100; trial++)
        {
            // [a, -b; b, a] has the values a + bi and a - bi. Other whole numbers above the blocks do not change them
            var n = 2 * random.Next(1, 6);
            var expected = new Complex[n];
            var a = Matrix<double>.Create(n, n, (i, j) => j > i ? random.Next(-2, 3) : 0);
            for (var k = 0; k < n; k += 2)
            {
                var (real, imaginary) = (random.Next(-5, 6), k + 1);
                (a[k, k], a[k, k + 1], a[k + 1, k], a[k + 1, k + 1]) = (real, -imaginary, imaginary, real);
                (expected[k], expected[k + 1]) = (new Complex(real, imaginary), new Complex(real, -imaginary));
            }

            ChangeAxes(a, random, steps: n);
            var eigen = Eigen.Factorize(a);

            AssertContains(expected, eigen.Values, 1e-9);
            AssertDefinitionHolds(a, eigen, 1e-14);
        }
    }

    [Theory]
    [InlineData(1000)]
    [InlineData(-3)]
    public void Factorize_WhenAMultipleOfTheIdentityIsAdded_MovesOnlyTheValues(double shift)
    {
        // (A + s * I) * v = (value + s) * v
        var random = new Random(5);
        var a = Matrix<double>.Create(8, 8, (_, _) => random.NextDouble() - 0.5);

        var eigen = Eigen.Factorize(a);
        var moved = Eigen.Factorize(a + shift * Matrix<double>.Identity(8));

        for (var k = 0; k < 8; k++)
        {
            Assert.Equal(0, (eigen.Values[k] + shift - moved.Values[k]).Magnitude, 1e-11);
            AssertClose(eigen.Vectors.Column(k).AsSpan(), moved.Vectors.Column(k), 1e-10);
        }

        Assert.False(moved.IsNearlyDefective);
    }

    [Fact]
    public void Factorize_WhenGivenACompanionMatrix_ReturnsTheRootsOfItsPolynomial()
    {
        // (x - 1) * (x - 2) * (x - 3) = x^3 - 6x^2 + 11x - 6, and if x is a root, the vector is [x^2, x, 1]
        // the first row then says 6x^2 - 11x + 6 = x^3
        var eigen = Eigen.Factorize(Matrix<double>.From([[6, -11, 6], [1, 0, 0], [0, 1, 0]]));

        AssertClose([3, 2, 1], eigen.Values, 1e-13);
        AssertClose((Vector<Complex>.From([9, 3, 1]) / Math.Sqrt(91)).AsSpan(), eigen.Vectors.Column(0), 1e-14);
    }

    [Fact]
    public void Factorize_WhenOneValueIsMuchSmaller_KeepsItsDigits()
    {
        // x^2 - 1e8 * x + 1 has the roots 1e8 and 1e-8, to 16 digits. Taking a square root from 1e8 / 2 gives 1.5e-8
        var values = Eigen.Factorize(Matrix<double>.From([[1e8, -1], [1, 0]])).Values;

        Assert.Equal(1e8, values[0].Real, 1e-7);
        Assert.Equal(1e-8, values[1].Real, 1e-22);
    }

    [Fact]
    public void Factorize_WhenABlockIsMuchSmaller_KeepsItsDigits()
    {
        // [4 1; 2 3] has the values 5 and 2. Next to the 1, its 2e-20 looks like rounding error, but not next to 4e-20
        var a = Matrix<double>.From([[1, 0, 0], [0, 4e-20, 1e-20], [0, 2e-20, 3e-20]]);

        var values = Eigen.Factorize(a).Values;

        Assert.Equal(5e-20, values[1].Real, 1e-34);
        Assert.Equal(2e-20, values[2].Real, 1e-34);
    }

    [Fact]
    public void Factorize_WhenAColumnIsOnlyRounding_KeepsTheVectors()
    {
        // the last entry should be 0, but is 5.6e-17. By hand, x^2 - 5x - 2 = 0 gives 5.37228 for the first value, and
        // rows 1 and 3 give [1, (value - 1) / 2, (1 + 2.18614) / value] for its vector
        var a = Matrix<double>.From([[1, 2, 0], [3, 4, 0], [1, 1, 0.1 + 0.2 - 0.3]]);

        var eigen = Eigen.Factorize(a);

        var value = (5 + Math.Sqrt(33)) / 2;
        var second = (value - 1) / 2;
        var expected = Vector<Complex>.From([1, second, (1 + second) / value]);
        Assert.Equal(value, eigen.Values[0].Real, 1e-14);
        AssertClose((expected / expected.Norm).AsSpan(), eigen.Vectors.Column(0), 1e-15);
        AssertDefinitionHolds(a, eigen, 1e-15);
    }

    [Fact]
    public void Factorize_WhenBlocksAreJoinedOneWay_FindsTheValuesOfEachAlone()
    {
        var random = new Random(6);
        for (var trial = 0; trial < 60; trial++)
        {
            // three blocks of 1 to 3 rows, up to 1e12 apart in size, with 0 on one side of them, in any order of axes
            var ends = new[] { random.Next(1, 4), random.Next(4, 7), random.Next(7, 10) };
            var sizes = ends.Select(_ => Math.Pow(10, -random.Next(13))).ToArray();
            var n = ends[^1];
            var block = Enumerable.Range(0, n).Select(i => ends.Count(end => end <= i)).ToArray();
            var axes = Enumerable.Range(0, n).ToArray();
            random.Shuffle(axes);
            var a = new Matrix<double>(n, n);
            for (var i = 0; i < n; i++)
            {
                for (var j = 0; j < n; j++)
                {
                    var entry = random.NextDouble() - 0.5;
                    if (block[i] == block[j]) a[axes[i], axes[j]] = sizes[block[i]] * entry;
                    if (block[i] > block[j]) a[axes[i], axes[j]] = entry;
                }
            }

            var eigen = Eigen.Factorize(a);

            AssertDefinitionHolds(a, eigen, 1e-14);
            for (var b = 0; b < ends.Length; b++)
            {
                var own = axes.Where((_, i) => block[i] == b).ToArray();
                var alone = Eigen.Factorize(Matrix<double>.Create(own.Length, own.Length, (i, j) => a[own[i], own[j]]));
                AssertContains(alone.Values.AsSpan(), eigen.Values, 1e-12 * sizes[b]);
            }
        }
    }

    [Fact]
    public void Factorize_WhenAxesOfTwoBlocksAlternate_FindsBoth()
    {
        // axes 1 and 3 hold [1, 2; 3, 4], with the values (5 +- root(33)) / 2, and axes 2 and 4 hold 1e-20 times that
        const double tiny = 1e-20;
        var a = Matrix<double>.From([[1, 0, 2, 0], [0, tiny, 0, 2 * tiny], [3, 0, 4, 0], [0, 3 * tiny, 0, 4 * tiny]]);

        var eigen = Eigen.Factorize(a);

        var values = eigen.Values;
        double[] expected = [(5 + Math.Sqrt(33)) / 2, (5 - Math.Sqrt(33)) / 2];
        AssertClose([expected[0], expected[0] * tiny, expected[1] * tiny, expected[1]], values, 1e-14);
        Assert.Equal(expected[0], values[1].Real / tiny, 1e-14);
        Assert.Equal(expected[1], values[2].Real / tiny, 1e-14);

        // the second entry of [1, y] is y = (value - 1) / 2, for both blocks
        for (var k = 0; k < 2; k++)
        {
            Assert.Equal((expected[k] - 1) / 2, (eigen.Vectors[2, 3 * k] / eigen.Vectors[0, 3 * k]).Real, 1e-14);
            Assert.Equal((expected[k] - 1) / 2, (eigen.Vectors[3, k + 1] / eigen.Vectors[1, k + 1]).Real, 1e-14);
        }
    }

    [Fact]
    public void Factorize_WhenATriangleIsHiddenByTheOrderOfTheAxes_ReturnsItsDiagonalExactly()
    {
        // whichever axis comes first, the values are the entries that a triangular matrix has on its diagonal
        var random = new Random(7);
        var axes = Enumerable.Range(0, 12).ToArray();
        for (var trial = 0; trial < 50; trial++)
        {
            random.Shuffle(axes);
            var a = Matrix<double>.Create(12, 12, (i, j) => axes[i] >= axes[j] ? random.NextDouble() : 0);

            var expected = a.Diagonal().AsSpan().ToArray().OrderDescending().Select(value => (Complex)value).ToArray();
            AssertClose(expected, Eigen.Factorize(a).Values, 0);
        }
    }

    [Theory]
    [InlineData(3, 1000, 1e-7)]
    [InlineData(6, 1, 1e-6)]
    [InlineData(20, 1, 1e-6)]
    [InlineData(20, 0, 1e-6)]
    [InlineData(12, 5, 0.5)]
    [InlineData(12, 5, -0.1)]
    public void Factorize_WhenEntriesBelowTheDiagonalAreTiny_KeepsTheDigitsOfTheValues(int n, double d, double c)
    {
        // with d on the diagonal, 1 above it and c below it, the values are d + 2 * root(c) * cos(k * pi / (n + 1))
        var a = Matrix<double>.Create(n, n, (i, j) => i == j ? d : j == i + 1 ? 1 : i == j + 1 ? c : 0);

        var eigen = Eigen.Factorize(a);

        var expected = Enumerable.Range(1, n)
            .Select(k => d + 2 * Complex.Sqrt(c) * double.CosPi(k / (n + 1.0)))
            .ToArray();
        AssertContains(expected, eigen.Values, 1e-14 * Math.Max(1, d));
        AssertDefinitionHolds(a, eigen, 1e-14);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Factorize_ForPlainMatricesWithTinyEntries_FitsEveryRow(double unit)
    {
        // 1 on and above the diagonal and c below it, with the values 1 + 2 * root(c) * cos(k * pi / (n + 1))
        foreach (var n in new[] { 2, 3, 6, 10 })
        {
            foreach (var c in new[] { 1, 1e-2, -1e-2, 1e-4, 1e-6, 1e-8, 1e-10 })
            {
                AssertFits(
                    Matrix<double>.Create(n, n, (i, j) => j == i || j == i + 1 ? 1 : j == i - 1 ? c : 0),
                    [.. Enumerable.Range(1, n).Select(k => 1 + 2 * Complex.Sqrt(c) * double.CosPi(k / (n + 1.0)))],
                    1e-9 * Math.Sqrt(Math.Abs(c)),
                    $"{n} rows with {c} below the diagonal");
            }
        }

        // a block s * [1, 1; 0, 2] beside a 1
        foreach (var s in new[] { 1, 1e-5, 1e-10, 1e-20, 1e-100 })
        {
            AssertFits(
                Matrix<double>.From([[1, 0, 0], [0, s, s], [0, 0, 2 * s]]), [1, s, 2 * s], 1e-9 * s, $"a block of {s}");
        }

        // a last column that is 0, or almost. [1, 2; 3, 4] has the values (5 +- root(33)) / 2
        foreach (var rest in new[] { 0, 0.1 + 0.2 - 0.3, 1e-300 })
        {
            AssertFits(
                Matrix<double>.From([[1, 2, 0], [3, 4, 0], [1, 1, rest]]),
                [(5 + Math.Sqrt(33)) / 2, (5 - Math.Sqrt(33)) / 2, rest],
                1e-9,
                $"a column of {rest}");
        }

        void AssertFits(Matrix<double> a, Complex[] values, double tolerance, string name)
        {
            var eigen = Eigen.Factorize(unit * a);

            var found = eigen.Values.AsSpan().ToArray();
            Assert.All(values, value => Assert.True(
                found.Any(other => (other - unit * value).Magnitude <= tolerance * unit),
                $"{name}, times {unit}: no {unit * value} in {string.Join(", ", found)}"));
            AssertEveryRowHolds(unit * a, eigen, $"{name}, times {unit}");
        }
    }

    [Fact]
    public void Factorize_WhenATinyEntryStandsBesideALargeOne_KeepsTheDigitsOfSmallValues()
    {
        // 2e-14 looks like rounding beside the 1, but times the 3 above it, it is as large as the small values
        // the expected values were worked out separately with 50 digits, using mpmath
        var a = Matrix<double>.From([[1, 3, -2], [2e-14, 1e-13, 2], [-1e-14, -3e-14, 1e-13]]);

        AssertClose([1 + 2e-14, 1.6e-13, 2e-14], Eigen.Factorize(a).Values, 1e-15);
    }

    [Fact]
    public void Factorize_WhenAllValuesAreTinyBesideOneEntry_KeepsTheirVectors()
    {
        // three decays, each into the next, and the last into something stable. For the value -r_k, row i says
        // r_{i-1} * x_{i-1} = (r_i - r_k) * x_i, so what comes before k is exactly 0
        double[] rates = [9e-14, 3e-13, 4219, 0];
        var a = Matrix<double>.Create(4, 4, (i, j) => i == j ? -rates[i] : i == j + 1 ? rates[j] : 0);

        var eigen = Eigen.Factorize(a);

        int[] order = [3, 0, 1, 2];
        for (var k = 0; k < 4; k++)
        {
            var start = order[k];
            var expected = new Vector<Complex>(4) { [start] = 1 };
            for (var i = start + 1; i < 4; i++)
            {
                expected[i] = rates[i - 1] * expected[i - 1] / (rates[i] - rates[start]);
            }

            Assert.Equal(-rates[start], eigen.Values[k].Real);
            var sign = expected.AsSpan().ToArray().MaxBy(entry => entry.Magnitude).Real < 0 ? -1 : 1;
            AssertClose((expected * sign / expected.Norm).AsSpan(), eigen.Vectors.Column(k), 1e-15);
        }
    }

    [Fact]
    public void Factorize_WhenRoundingReplacesTheZeros_KeepsTheVectors()
    {
        // whole numbers on and above the diagonal, often the same twice, and about 1e-17 below it or none
        var random = new Random(8);
        for (var trial = 0; trial < 40; trial++)
        {
            var n = random.Next(3, 13);
            var a = Matrix<double>.Create(n, n, (i, j) =>
                j >= i ? random.Next(1, 4) : random.Next(2) * 1e-17 * random.NextDouble());

            AssertDefinitionHolds(a, Eigen.Factorize(a), 1e-14);
            AssertDefinitionHolds(a.Transpose(), Eigen.Factorize(a.Transpose()), 1e-14);
        }
    }

    [Fact]
    public void Factorize_WhenAWeakLinkJoinsEqualValues_KeepsTheOthers()
    {
        // a cycle of four axes with the values 1, i, -i and -1, and a fifth with 1, joined by 3e-18
        const double tiny = 3e-18;
        var a = Matrix<double>.From([
            [1, 0, 0, 0, tiny],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            [tiny, 1, 0, 0, 0]
        ]);

        var eigen = Eigen.Factorize(a);

        AssertClose([1, 1, I, -I, -1], eigen.Values, 1e-15);
        AssertDefinitionHolds(a, eigen, 1e-14);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(11)]
    public void Factorize_WhenGivenACyclicPermutation_ReturnsTheRootsOfUnity(int n)
    {
        // n moves bring every entry back, so A^n = I and value^n = 1. These are cos(angle) + i * sin(angle) for each
        // whole multiple of 360 / n degrees. The QR algorithm without shifts returns this matrix unchanged, for ever
        var a = Matrix<double>.Create(n, n, (i, j) => i == (j + 1) % n ? 1 : 0);

        var eigen = Eigen.Factorize(a);

        // the real part falls as the angle grows, so they come in the order 0, 1, -1, 2, -2, and so on
        for (var k = 0; k < n; k++)
        {
            var turns = k % 2 == 1 ? (k + 1) / 2 : -k / 2;
            var expected = Complex.FromPolarCoordinates(1, 2 * Math.PI * turns / n);
            if (2 * Math.Abs(turns) == n) expected = -1;
            Assert.Equal(0, (expected - eigen.Values[k]).Magnitude, 1e-14);
        }

        AssertDefinitionHolds(a, eigen, 1e-14);
    }

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1e-6)]
    public void Factorize_WhenTheUsualShiftIsSlow_StillConverges(double h)
    {
        // each half is [0 1; 1 0], and h joins them so weakly that a normal step hardly changes the matrix
        // the characteristic polynomial is x^4 - (2 - h^2) * x^2 + 1, so x^2 + 1 / x^2 = 2 - h^2
        // for x = cos(angle) + i * sin(angle) that is 2 * cos(2 * angle) = 2 - h^2, which gives sin(angle) = +-h / 2
        var a = Matrix<double>.From([[0, 1, 0, 0], [1, 0, -h, 0], [0, h, 0, 1], [0, 0, 1, 0]]);

        var values = Eigen.Factorize(a).Values;

        var x = new Complex(Math.Sqrt(1 - h * h / 4), h / 2);
        AssertClose([x, Complex.Conjugate(x), -Complex.Conjugate(x), -x], values, 1e-14);
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(0, 1)]
    public void Factorize_WhenThereIsOnlyOneVector_IsDefective(double upper, double lower)
    {
        // [1 1; 0 1] * [x, y] = [x + y, y], which is only a multiple of [x, y] if y = 0
        // its transpose keeps only [0, 1]
        var eigen = Eigen.Factorize(Matrix<double>.From([[1, upper], [lower, 1]]));

        AssertClose([1, 1], eigen.Values, 0);
        AssertClose([upper, lower], eigen.Vectors.Column(0), 1e-15);
        AssertClose([upper, lower], eigen.Vectors.Column(1), 1e-15);
        Assert.True(eigen.IsNearlyDefective);
    }

    [Fact]
    public void Factorize_WhenRoundingSeparatesEqualValues_IsStillDefective()
    {
        // P * [2 1 0; 0 2 0; 0 0 5] * P^-1, where P = [1 1 0; 0 1 1; 1 0 1] and P^-1 = [1 -1 1; 1 1 -1; -1 1 1] / 2
        // the value 2 comes twice, with one vector. Half the digits are lost: (x - 2)^2 = 1e-16 gives x = 2 + 1e-8
        var a = Matrix<double>.From([[2.5, 0.5, -0.5], [-1.5, 3.5, 1.5], [-1, 2, 3]]);

        var eigen = Eigen.Factorize(a);

        AssertClose([5, 2, 2], eigen.Values, 1e-7);
        Assert.True(eigen.IsNearlyDefective);
        AssertDefinitionHolds(a, eigen, 1e-14);
    }

    [Fact]
    public void Factorize_WhenEqualValuesHaveEnoughVectors_IsNotDefective()
    {
        // P * [2 0 0; 0 2 0; 0 0 5] * P^-1 for the same P
        var a = Matrix<double>.From([[2, 0, 0], [-1.5, 3.5, 1.5], [-1.5, 1.5, 3.5]]);

        var eigen = Eigen.Factorize(a);

        AssertClose([5, 2, 2], eigen.Values, 1e-14);
        Assert.False(eigen.IsNearlyDefective);
        AssertDefinitionHolds(a, eigen, 1e-14);
    }

    [Fact]
    public void Factorize_WhenValuesAreVeryClose_StillConverges()
    {
        // I + small * C, where C moves every entry of a vector on by one place, so its values are 1, i, -1 and -i
        // the shift differs from the diagonal by only 1e-12 here, and has to survive the rounding
        const double small = 1e-12;
        var a = Matrix<double>.Create(4, 4, (i, j) => i == j ? 1 : i == (j + 1) % 4 ? small : 0);

        var eigen = Eigen.Factorize(a);

        AssertClose([1 + small, 1 + small * I, 1 - small * I, 1 - small], eigen.Values, 1e-15);
        AssertDefinitionHolds(a, eigen, 1e-14);
    }

    [Fact]
    public void Factorize_WhenValuesRepeat_StillConverges()
    {
        // a matrix with the values 2, 2, 1, -1, -1 and -1, and a full set of vectors
        var a = Matrix<double>.From([
            [6, 5, -1, -3, 2, 3],
            [-7, 0, 1, 3, -5, 3],
            [-3, -3, 2, 3, 0, -3],
            [7, 5, -1, -4, 2, 3],
            [0, -6, 0, 0, 2, -6],
            [7, -1, -1, -3, 5, -4]
        ]);

        var eigen = Eigen.Factorize(a);

        AssertClose([2, 2, 1, -1, -1, -1], eigen.Values, 1e-13);
        Assert.False(eigen.IsNearlyDefective);
        AssertDefinitionHolds(a, eigen, 1e-14);
    }

    [Fact]
    public void Factorize_WhenRandomMatricesHaveRepeatedValues_FindsThem()
    {
        var random = new Random(3);
        for (var trial = 0; trial < 50; trial++)
        {
            // whole numbers have no rounding error, so the values are exactly 2 for half the rows, and -1 for the rest
            var a = Matrix<double>.Create(12, 12, (i, j) => i != j ? 0 : i < 6 ? 2 : -1);
            ChangeAxes(a, random, steps: 36);

            var eigen = Eigen.Factorize(a);

            var expected = Vector<Complex>.Create(12, k => k < 6 ? 2 : -1);
            AssertClose(expected.AsSpan(), eigen.Values, 1e-7);
            AssertDefinitionHolds(a, eigen, 1e-14);
        }
    }

    [Fact]
    public void Factorize_WhenAlmostDefective_SaysSo()
    {
        // the values are different, but the vectors are [1, 0] and [1, 1e-6] / length: 1 + 1e-6 = 1.000001 * 1
        var eigen = Eigen.Factorize(Matrix<double>.From([[1, 1], [0, 1.000001]]));

        AssertClose([1.000001, 1], eigen.Values, 0);
        Assert.True(eigen.IsNearlyDefective);

        // ten times as far apart is enough
        Assert.False(Eigen.Factorize(Matrix<double>.From([[1, 1], [0, 1.00001]])).IsNearlyDefective);
    }

    [Theory]
    [InlineData(1.4e-6, true)]
    [InlineData(1.6e-6, false)]
    public void IsNearlyDefective_WhenTheVectorsMoveApart_ChangesAtTheLimit(double gap, bool expected)
    {
        // the vectors [1, 0] and [1, gap] / length are gap / length apart, and the limit is 1.49e-6
        Assert.Equal(expected, Eigen.Factorize(Matrix<double>.From([[1, 1], [0, 1 + gap]])).IsNearlyDefective);
    }

    [Theory]
    [InlineData(8, false)]
    [InlineData(10, true)]
    [InlineData(12, true)]
    public void IsNearlyDefective_WhenOnlyAllVectorsTogetherAreDependent_IsTrue(int n, bool expected)
    {
        // for the companion matrix of (x - 1) * (x - 2) * ... * (x - n), the vector of k is within the product of
        // |k - j| / (k + j) over the other j of the span of the rest, in any units: at best 2e-5 for 8 rows, 9e-7 for
        // 10 and 3e-8 for 12. No two of them are that close
        var c = new double[n + 1];
        c[0] = 1;
        for (var root = 1; root <= n; root++)
        {
            for (var i = root; i > 0; i--) c[i] -= root * c[i - 1];
        }

        var a = Matrix<double>.Create(n, n, (i, j) => i == 0 ? -c[j + 1] : i == j + 1 ? 1 : 0);

        Assert.Equal(expected, Eigen.Factorize(a).IsNearlyDefective);
    }

    [Theory]
    [InlineData(1e-7, 1e-7)]
    [InlineData(1, 1e-14)]
    [InlineData(1e-14, 1)]
    [InlineData(1e7, 1e-21)]
    public void IsNearlyDefective_WhenOtherUnitsMakeItSymmetric_IsFalse(double upper, double lower)
    {
        // these are all [1, 1e-7; 1e-7, 1] in other units, and a symmetric matrix has orthogonal vectors
        // a third axis, joined one way, does not change that
        Assert.False(Eigen.Factorize(Matrix<double>.From([[1, upper], [lower, 1]])).IsNearlyDefective);
        Assert.False(Eigen.Factorize(Matrix<double>.From([[1, upper, 1], [lower, 1, 1], [0, 0, 2]])).IsNearlyDefective);
    }

    [Fact]
    public void Factorize_WhenAxesHaveOtherUnits_ChangesOnlyTheVectors()
    {
        var random = new Random(9);
        for (var trial = 0; trial < 100; trial++)
        {
            // B = D^-1 * A * D has the values of A, and D^-1 * v for v. Powers of 2 have no rounding error
            // every other matrix has the value 2 twice, with one vector
            var n = random.Next(2, 9);
            var isDefective = trial % 2 == 0;
            var a = Matrix<double>.Create(n, n, (i, j) =>
                i == j ? Math.Max(2, i + 1) : isDefective && j == i + 1 ? 1 : 0);
            ChangeAxes(a, random, steps: 2 * n);
            var units = Vector<double>.Create(n, _ => Math.Pow(2, random.Next(-20, 21)));
            var b = Matrix<double>.Create(n, n, (i, j) => a[i, j] * units[j] / units[i]);

            var eigen = Eigen.Factorize(b);

            var expected = Vector<Complex>.Create(n, k => Math.Max(2, n - k));
            AssertClose(expected.AsSpan(), eigen.Values, 1e-4);
            Assert.Equal(isDefective, Eigen.Factorize(a).IsNearlyDefective);
            Assert.Equal(isDefective, eigen.IsNearlyDefective);
            AssertDefinitionHolds(b, eigen, 1e-14);
        }
    }

    [Fact]
    public void IsNearlyDefective_WhenRoundingReplacesTheZeros_StaysFalse()
    {
        // the values 1 to 6 are well apart, so their vectors are too, with 1e-17 below the diagonal as with 0
        var a = Matrix<double>.Create(6, 6, (i, j) => i == j ? i + 1 : j > i ? 1 : i == j + 1 ? 1e-17 : 0);

        Assert.False(Eigen.Factorize(a).IsNearlyDefective);
        Assert.False(Eigen.Factorize(a.Transpose()).IsNearlyDefective);
    }

    [Fact]
    public void Factorize_WhenAZeroValueRepeats_FindsBothOfItsVectors()
    {
        // it sends [x, y, z] to [-2y, y, -2y], which is 0 for [1, 0, 0] and [0, 0, 1], and [-2, 1, -2] stays as it is
        // rounding leaves entries that look large beside a value of 0, but not beside the 1
        var a = Matrix<double>.From([[0, -2, 0], [0, 1, 0], [0, -2, 0]]);

        var eigen = Eigen.Factorize(a);

        AssertClose([1, 0, 0], eigen.Values, 1e-15);
        Assert.False(eigen.IsNearlyDefective);
        AssertDefinitionHolds(a, eigen, 1e-14);
    }

    [Fact]
    public void Factorize_WhenRoundingSeparatesValuesOfZero_FindsAllTheirVectors()
    {
        // u * v^T sends every x with v . x = 0 to 0, which leaves n - 1 vectors for the value 0, and u for v . u
        // rounding makes those zeros about 1e-17, and the distances between them mean nothing
        var random = new Random(10);
        for (var trial = 0; trial < 60; trial++)
        {
            var n = random.Next(3, 11);
            var u = Vector<double>.Create(n, _ => 0.5 + random.NextDouble());
            var v = Vector<double>.Create(n, _ => 0.5 + random.NextDouble());
            var a = u.OuterProduct(v);

            var eigen = Eigen.Factorize(a);

            Assert.Equal(u.Dot(v), eigen.Values[0].Real, 1e-13);
            Assert.False(eigen.IsNearlyDefective);
            AssertDefinitionHolds(a, eigen, 1e-14);
        }
    }

    [Fact]
    public void IsNearlyDefective_WhenSeveralValuesAreZeroApartFromRounding_IsFalse()
    {
        // two rows are combined in five ways here, so three independent vectors have the value 0, and the others have
        // (3 +- i * root(79)) / 6. Dividing by 3 leaves rounding, and zeros that are 1e-17 or less apart
        var a = Matrix<double>.From([
            [2, -2, 0, 2, -6],
            [3, -4, 0, 2, -6],
            [-2, 2, 0, -2, 6],
            [7, -12, 0, 2, -6],
            [-5, 9, 0, -1, 3]
        ]) / 3;

        var eigen = Eigen.Factorize(a);

        var pair = new Complex(3, Math.Sqrt(79)) / 6;
        AssertClose([pair, Complex.Conjugate(pair), 0, 0, 0], eigen.Values, 1e-14);
        Assert.False(eigen.IsNearlyDefective);
    }

    [Fact]
    public void Factorize_WhenManyValuesAreEqual_DoesNotOverflow()
    {
        // this moves every entry up one place, so only [1, 0, 0, ...] keeps its direction, with the value 0
        var eigen = Eigen.Factorize(Matrix<double>.Create(40, 40, (i, j) => j == i + 1 ? 1 : 0));

        Assert.True(eigen.IsNearlyDefective);
        for (var k = 0; k < 40; k++)
        {
            Assert.Equal(Complex.Zero, eigen.Values[k]);
            Assert.Equal(1, eigen.Vectors[0, k].Real, 1e-15);
        }
    }

    [Fact]
    public void Factorize_WhenUnitsAreFarApart_KeepsTheDigitsOfEveryValue()
    {
        // the rows measure in units a million apart, but the values are all about 1
        // the expected values were worked out separately with 40 digits, using mpmath
        var a = Matrix<double>.From([[2, 3e6, 0], [-1e-6, 1, 4e6], [0, 2e-6, -1]]);

        var eigen = Eigen.Factorize(a);

        var pair = new Complex(2.4029186183573862, 1.3078146603843240);
        AssertClose([pair, Complex.Conjugate(pair), -2.8058372367147724], eigen.Values, 1e-14);
        AssertDefinitionHolds(a, eigen, 1e-14);
    }

    [Fact]
    public void Factorize_WhenEachUnitIsFarFromTheNext_KeepsTheDigitsOfEveryValue()
    {
        // 6 rows with 2 on the diagonal and 1 beside it have the values 2 + 2 * cos(k * pi / 7), in any units
        // matching the units of two neighbours upsets those of the next pair, so one pass is not enough
        var a = Matrix<double>.Create(6, 6, (i, j) =>
            (i == j ? 2 : Math.Abs(i - j) == 1 ? 1 : 0) * Math.Pow(10, 6 * (i - j)));

        var expected = Vector<Complex>.Create(6, k => 2 + 2 * double.CosPi((k + 1) / 7.0));
        AssertClose(expected.AsSpan(), Eigen.Factorize(a).Values, 1e-13);
    }

    [Theory]
    [InlineData(-1e-14)]
    [InlineData(0)]
    [InlineData(1e-14)]
    public void Factorize_WhenRoundingMovesTheLargestEntry_KeepsTheSign(double rounding)
    {
        // the first vector is close to [1, -1], and the rounding decides which entry is slightly larger
        var eigen = Eigen.Factorize(Matrix<double>.From([[2, -1], [-1, 2 + rounding]]));

        AssertClose([Half, -Half], eigen.Vectors.Column(0), 1e-13);
    }

    [Fact]
    public void Factorize_WhenMatrixIsFarFromNormal_KeepsTheVectorsOfItsValues()
    {
        // the diagonal of a triangular matrix holds its values. The vectors are [1, 0], and [1000, 1] from
        // x + 1000 * y = 2x, so they are almost parallel, but there are two of them
        var eigen = Eigen.Factorize(Matrix<double>.From([[1, 1000], [0, 2]]));

        AssertClose([2, 1], eigen.Values, 1e-15);
        AssertClose((Vector<Complex>.From([1000, 1]) / Math.Sqrt(1_000_001)).AsSpan(), eigen.Vectors.Column(0), 1e-15);
        AssertClose([1, 0], eigen.Vectors.Column(1), 1e-15);
        Assert.False(eigen.IsNearlyDefective);
    }

    [Fact]
    public void Factorize_WhenMatrixIsSymmetric_AgreesWithSymmetricEigen()
    {
        var a = Matrix<double>.CreateSymmetric(12, (i, j) => Math.Sin(i * j) + Math.Cos(i + j));

        var eigen = Eigen.Factorize(a);

        var expected = SymmetricEigen<double>.Factorize(a);
        AssertClose(ToComplex(expected.Values).AsSpan(), eigen.Values, 1e-13);
        for (var k = 0; k < 12; k++)
        {
            AssertClose(ToComplex(expected.Vectors.Column(k)).AsSpan(), eigen.Vectors.Column(k), 1e-12);
        }
    }

    [Fact]
    public void Factorize_WhenPairsShareARealPart_KeepsEachPairTogether()
    {
        // two rotations side by side, the second three times as strong, so the values are +-i and +-3i
        var a = Matrix<double>.From([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -3], [0, 0, 3, 0]]);

        AssertClose([3 * I, -3 * I, I, -I], Eigen.Factorize(a).Values, 1e-15);
    }

    [Fact]
    public void Factorize_WhenEveryEntryIsZero_ReturnsZerosAndTheAxes()
    {
        var eigen = Eigen.Factorize(new Matrix<double>(3, 3));

        AssertClose([0, 0, 0], eigen.Values, 0);
        AssertRows(eigen.Vectors, [1, 0, 0], [0, 1, 0], [0, 0, 1]);
        Assert.False(eigen.IsNearlyDefective);
    }

    [Fact]
    public void Factorize_WhenThereIsOneRow_ReturnsItsEntry()
    {
        var eigen = Eigen.Factorize(Matrix<double>.From([[-7]]));

        AssertClose([-7], eigen.Values, 0);
        AssertRows(eigen.Vectors, [1]);
    }

    [Fact]
    public void Factorize_WhenThereAreNoRows_ReturnsNothing()
    {
        var eigen = Eigen.Factorize(new Matrix<double>(0, 0));

        Assert.Equal(0, eigen.Values.Length);
        Assert.Equal(0, eigen.Vectors.Rows);
        Assert.False(eigen.IsNearlyDefective);
    }

    [Theory]
    [InlineData(1e-200)]
    [InlineData(1e200)]
    public void Factorize_WhenUnitsChange_ChangesOnlyTheValues(double unit)
    {
        // [1 2; 2 1] * [1, 1] = 3 * [1, 1], and [1 2; 2 1] * [1, -1] = -1 * [1, -1]
        // a double cannot hold the square of the unit
        var eigen = Eigen.Factorize(Matrix<double>.From([[unit, 2 * unit], [2 * unit, unit]]));

        AssertClose([3, -1], eigen.Values / unit, 1e-14);
        AssertClose([Half, Half], eigen.Vectors.Column(0), 1e-15);
        AssertClose([Half, -Half], eigen.Vectors.Column(1), 1e-15);
    }

    [Fact]
    public void Factorize_WhenCalled_LeavesInputUnchanged()
    {
        var a = Matrix<double>.From([[1, 1e6], [1e-6, 2]]);

        Eigen.Factorize(a);

        AssertRows(a, [1, 1e6], [1e-6, 2]);
    }

    [Fact]
    public void Factorize_WhenMatrixIsNotSquare_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>("a", () => Eigen.Factorize(new Matrix<double>(2, 3)));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Factorize_WhenAnEntryIsNotFinite_NamesItsPosition(double value)
    {
        var a = Matrix<double>.From([[1, 0], [value, 1]]);

        var error = Assert.Throws<ArgumentException>("a", () => Eigen.Factorize(a));

        Assert.Contains("(1, 0)", error.Message);
    }

    /// <summary>
    /// Checks A * v = value * v, with an error of at most the tolerance times the largest entry of A, and everything
    /// that Values and Vectors promise: the order, the pairs, and the length of a vector.
    /// </summary>
    private static void AssertDefinitionHolds(Matrix<double> a, Eigen eigen, double tolerance)
    {
        var n = a.Rows;
        var allowed = tolerance * Enumerable.Range(0, n).Max(i => a.Row(i).ToArray().Max(Math.Abs));
        var complexA = Matrix<Complex>.Create(n, n, (i, j) => a[i, j]);
        var values = eigen.Values;

        // the sum of the values is the trace
        var sum = values.AsSpan().ToArray().Aggregate((x, y) => x + y);
        Assert.Equal(0, (sum - a.Trace()).Magnitude, n * allowed);
        for (var k = 0; k < n; k++)
        {
            var vector = eigen.Vectors.Column(k);
            AssertClose((vector * values[k]).AsSpan(), complexA * vector, allowed);
            Assert.Equal(1, vector.Norm, 1e-14);
            if (k > 0) Assert.True(values[k - 1].Real >= values[k].Real);

            if (values[k].Imaginary == 0)
            {
                Assert.All(vector.AsSpan().ToArray(), entry => Assert.Equal(0, entry.Imaginary));
            }
            else if (values[k].Imaginary < 0)
            {
                Assert.Equal(Complex.Conjugate(values[k]), values[k - 1]);
                var partner = eigen.Vectors.Column(k - 1).AsSpan().ToArray();
                Assert.Equal(partner.Select(Complex.Conjugate), vector.AsSpan().ToArray());
            }
        }
    }

    /// <summary>
    /// Checks each row of A * v = value * v beside the terms of that row alone, so that the largest entry of A cannot
    /// hide an error in a row of small ones.
    /// </summary>
    private static void AssertEveryRowHolds(Matrix<double> a, Eigen eigen, string name)
    {
        for (var k = 0; k < a.Rows; k++)
        {
            var (value, vector) = (eigen.Values[k], eigen.Vectors.Column(k));
            for (var i = 0; i < a.Rows; i++)
            {
                Complex[] terms = [-value * vector[i], .. Enumerable.Range(0, a.Rows).Select(j => a[i, j] * vector[j])];
                var error = terms.Aggregate((x, y) => x + y).Magnitude;

                Assert.True(
                    error <= 1e-10 * terms.Sum(term => term.Magnitude),
                    $"{name}: row {i} is wrong by {error} for the value {value} and the vector " +
                    string.Join(", ", vector.AsSpan().ToArray()));
            }
        }
    }

    /// <summary>
    /// Adds row j to row i, and takes column i from column j, for random i and j. That is E * A * E^-1, which keeps the
    /// values.
    /// </summary>
    private static void ChangeAxes(Matrix<double> a, Random random, int steps)
    {
        for (var step = 0; step < steps; step++)
        {
            var i = random.Next(a.Rows);
            var j = (i + random.Next(1, a.Rows)) % a.Rows;
            for (var k = 0; k < a.Rows; k++) a[i, k] += a[j, k];
            for (var k = 0; k < a.Rows; k++) a[k, j] -= a[k, i];
        }
    }

    private static Vector<Complex> ToComplex(Vector<double> vector) =>
        Vector<Complex>.Create(vector.Length, i => vector[i]);

    /// <summary>Checks that each expected value is there, in any order.</summary>
    private static void AssertContains(ReadOnlySpan<Complex> expected, Vector<Complex> actual, double tolerance)
    {
        Assert.All(expected.ToArray(), value =>
            Assert.Equal(0, actual.AsSpan().ToArray().Min(other => (other - value).Magnitude), tolerance));
    }

    private static void AssertClose(ReadOnlySpan<Complex> expected, Vector<Complex> actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);

        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(0, (expected[i] - actual[i]).Magnitude, tolerance);
        }
    }
}
