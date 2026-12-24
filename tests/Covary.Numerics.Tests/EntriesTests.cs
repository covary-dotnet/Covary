namespace Covary.Numerics.Tests;

public class EntriesTests
{
    [Fact]
    public void Rotate_WhenGivenAnyLength_RotatesEveryPoint()
    {
        // a quarter of a turn sends (x, y) to (-y, x). 2 to 8 doubles go at once, and the rest one by one
        for (var length = 0; length <= 20; length++)
        {
            var x = Enumerable.Range(1, length).Select(i => (double)i).ToArray();
            var y = Enumerable.Range(101, length).Select(i => (double)i).ToArray();
            var (oldX, oldY) = (x.ToArray(), y.ToArray());

            Entries.Rotate(x, y, c: 0, s: 1);

            Assert.Equal(oldY.Select(value => -value), x);
            Assert.Equal(oldX, y);
        }
    }

    [Fact]
    public void Rotate_WhenGivenAnAngle_KeepsBothTerms()
    {
        // cos = 0.6 and sin = 0.8 send (5, 10) to (3 - 8, 4 + 6)
        double[] x = [5, 5, 5, 5, 5, 5, 5, 5, 5];
        double[] y = [10, 10, 10, 10, 10, 10, 10, 10, 10];

        Entries.Rotate(x, y, c: 0.6, s: 0.8);

        Assert.All(x, value => Assert.Equal(-5, value, 1e-14));
        Assert.All(y, value => Assert.Equal(10, value, 1e-14));
    }
}
