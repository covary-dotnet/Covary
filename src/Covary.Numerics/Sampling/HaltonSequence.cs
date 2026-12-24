using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Sampling;

/// <summary>
/// Points that fill a square, a cube or a box of more dimensions more evenly than random ones (a low-discrepancy,
/// quasi-random sequence). They are for averages over many inputs (quasi-Monte Carlo), for the design of experiments,
/// and for where to start a search.
/// </summary>
/// <remarks>
/// For a smooth function, the error of an average over $n$ points falls almost with $1 / n$, and with random points it
/// falls with $1 / \sqrt{n}$. Jumps and more dimensions make the gain smaller, and above about 20 dimensions there may
/// be none.
/// </remarks>
public static class HaltonSequence
{
    // one more bit could round the largest point up to 1
    private const long MostPlaces = 1L << 52;

    /// <summary>
    /// Draws a table with a row for each point. Every entry is between 0 and 1, and never exactly either, so Quantile
    /// turns it into a draw of any distribution: <c>new Uniform(20, 80).Quantile(points[i, 0])</c> is from 20 to 80.
    /// </summary>
    /// <param name="random">The same seed gives the same points, and a larger count adds points after them.</param>
    /// <param name="count">The number of points.</param>
    /// <param name="dimensions">The number of columns.</param>
    /// <remarks>
    /// The points are not independent, so <c>ConfidenceInterval.ForMean</c> of one draw is far too wide. To see how far
    /// to trust an average, make several draws of the same size with one Random, and call it on their averages.
    /// </remarks>
    public static Matrix<double> Sample(Random random, int count, int dimensions)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        ArgumentOutOfRangeException.ThrowIfLessThan(dimensions, 1);

        // each dimension counts in a base of its own. Two bases that share a factor would move together, so use primes
        var bases = Enumerable.Range(2, int.MaxValue - 2).Where(number => WholeNumbers.IsPrime(number));
        var points = new Matrix<double>(count, dimensions);
        foreach (var (column, numberBase) in bases.Take(dimensions).Index())
        {
            FillColumn(points, column, numberBase, random);
        }

        return points;
    }

    private static void FillColumn(Matrix<double> points, int column, int numberBase, Random random)
    {
        // write the index in the base, and mirror its digits behind the point. In base 2, the indices 0, 1, 2, 3 are
        // 00, 01, 10, 11, and become 0.00, 0.10, 0.01, 0.11, which is 0, 1/2, 1/4, 3/4. Each lands in the widest gap
        //
        // the bases 17 and 19 start with 1/17, 2/17, ... and 1/19, 2/19, ..., and those points lie on a line. So
        // shuffle the digits, in another way for each place. The first 17 points still have one in each 17th
        // shuffle the zeros in front of the index too, so that a point can land anywhere, and not only on a few values
        var shuffles = new List<int[]>();
        var places = 1L; // the number of values that so many digits can have
        while (places <= MostPlaces / numberBase)
        {
            var digits = Enumerable.Range(0, numberBase).ToArray();
            random.Shuffle(digits);
            shuffles.Add(digits);
            places *= numberBase;
        }

        for (var i = 0; i < points.Rows; i++)
        {
            var rest = i;
            var mirrored = 0L;
            foreach (var digits in shuffles)
            {
                mirrored = mirrored * numberBase + digits[rest % numberBase];
                rest /= numberBase;
            }

            // the middle of a place, so that it is never 0
            points[i, column] = (mirrored + 0.5) / places;
        }
    }
}
