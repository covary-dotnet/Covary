namespace Covary.Site.Tests;

public class AgreeingDigitsTests
{
    [Theory]
    [InlineData(101, "100", 2)] // off by one part in 100
    [InlineData(99.9, "1e2", 3)]
    [InlineData(-0.0102, "-1.0E-2", 1.69897)] // one part in 50, and log10(50) = 1.69897
    [InlineData(22.0 / 7, "3.14159265358979323846", 3.39523)] // off by one part in 2,484.47
    [InlineData(1.001e-300, "0.001e-297", 3)]
    [InlineData(1.001e300, "1000e297", 3)]
    public void Count_WhenAnAnswerIsOff_IsTheLogOfItsShare(double ours, string reference, double expected) =>
        Assert.Equal(expected, AgreeingDigits.Count(ours, reference), 1e-5);

    [Fact]
    public void Count_WhenOnlyTheLastBitIsOff_DoesNotRound()
    {
        // the next double after 1 is 2.220446e-16 above it, so a double cannot hold either of these references
        var expected = -Math.Log10(2.220446e-16 - 1e-16);
        Assert.Equal(expected, AgreeingDigits.Count(Math.BitIncrement(1.0), "1.0000000000000001"), 1e-6);
        Assert.Equal(16, AgreeingDigits.Count(1, "1.00000000000000009"));
    }

    [Theory]
    [InlineData(0.5, "0.5", 16)]
    [InlineData(0, "3", 0)]
    [InlineData(-3, "3", 0)] // twice the answer away
    [InlineData(5e-324, "4.9406564584124654418e-324", 16)] // the smallest double
    public void Count_StopsAt16AndAt0(double ours, string reference, double expected) =>
        Assert.Equal(expected, AgreeingDigits.Count(ours, reference));

    [Theory]
    [InlineData(double.NaN, "1")]
    [InlineData(double.PositiveInfinity, "1")]
    [InlineData(1, "0")]
    [InlineData(1, "0.00e5")]
    public void Count_WhenThereIsNoShare_Throws(double ours, string reference) =>
        Assert.Throws<ArgumentException>(() => AgreeingDigits.Count(ours, reference));
}
