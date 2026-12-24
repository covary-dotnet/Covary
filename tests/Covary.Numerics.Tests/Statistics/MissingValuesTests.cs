using System.Numerics;
using System.Runtime.InteropServices;
using Covary.Numerics.Calculus;
using Covary.Numerics.Statistics;
using Microsoft.FSharp.Core;

namespace Covary.Numerics.Tests.Statistics;

public class MissingValuesTests
{
    [Fact]
    public void SkipMissing_WhenSomeValuesAreMissing_SplitsTheRecordsInTheirOrder()
    {
        (int Id, double? Area, string? District)[] houses =
        [
            (0, 50, "north"), (1, null, "north"), (2, 70, " "), (3, 80, "south"), (4, double.NaN, null), (5, 0, "south")
        ];

        var (kept, skipped) = houses.SkipMissing(house => house.Area, house => house.District);

        Assert.Equal([0, 3, 5], kept.Select(house => house.Id));
        Assert.Equal([1, 2, 4], skipped.Select(house => house.Id));
    }

    [Fact]
    public void SkipMissing_WhenAValueIsNotNamed_IgnoresIt()
    {
        (double? Area, double? Price)[] houses = [(50, null), (null, 140)];

        Assert.Equal([(50, null)], houses.SkipMissing(house => house.Area).Kept);
    }

    [Fact]
    public void SkipMissing_ForEachKindOfValue_CountsOnlyNullNaNAndBlankTextsAsMissing()
    {
        // infinity is a mistake and not a gap, so it stays, and the calculation refuses it
        object?[] there =
        [
            0, 0.0, Half.Zero, new NFloat(0), Complex.Zero, false, double.PositiveInfinity, Complex.Infinity,
            new Dual(1, double.NaN), "n/a", new DateOnly(2024, 2, 29), 1.5m
        ];
        object?[] missing =
        [
            null, double.NaN, float.NaN, Half.NaN, NFloat.NaN, Complex.NaN, new Complex(double.NaN, 1),
            new Complex(1, double.NaN), new Dual(double.NaN, 1), "", " \t", DBNull.Value
        ];

        var (kept, skipped) = there.Concat(missing).SkipMissing(value => value);

        Assert.Equal(there, kept);
        Assert.Equal(missing, skipped);
    }

    [Fact]
    public void SkipMissing_WhenAGapIsInsideAnotherValue_KeepsTheRecord()
    {
        // a tuple and an array, which it does not look inside
        object[] values = [(1.0, double.NaN), new[] { double.NaN }];

        Assert.Empty(values.SkipMissing(value => value).Skipped);
    }

    [Fact]
    public void SkipMissing_WhenAValueIsAnOptionOfFSharp_ThrowsSayingWhatToUse()
    {
        object[] options =
        [
            FSharpOption<double>.Some(1), FSharpOption<double>.Some(double.NaN), FSharpOption<string>.Some(""),
            FSharpValueOption<double>.Some(double.NaN), FSharpValueOption<double>.None
        ];

        foreach (var option in options)
        {
            var error = Assert.Throws<ArgumentException>("value", () => new[] { 1 }.SkipMissing(_ => option));
            Assert.Contains("Option.toNullable", error.Message);
            Assert.Throws<ArgumentException>("more", () => new[] { 1 }.SkipMissing(record => record, _ => option));
        }

        // None is null once it is an object
        Assert.Single(new[] { 1 }.SkipMissing(_ => FSharpOption<double>.None).Skipped);
    }

    [Fact]
    public void SkipMissing_WhenPairsHaveGapsInDifferentPlaces_KeepsThePairsTogether()
    {
        // each list has one gap, so skipping them one by one gives equal lengths, and pairs of different people
        double?[] before = [82, 91, 77, null, 88, 85];
        double?[] after = [79, null, 75, 80, 82, 84];

        var (pairs, _) = before.Zip(after).SkipMissing(pair => pair.First, pair => pair.Second);
        var test = HypothesisTest.PairedT(
            [.. pairs.Select(pair => pair.First!.Value)], [.. pairs.Select(pair => pair.Second!.Value)]);

        // the differences are 3, 2, 6 and 1. Their mean is 3 and their variance 14/3, so t = 3 / root(14/3 / 4)
        Assert.Equal(3 / Math.Sqrt(14 / 12.0), test.Statistic, 1e-14);
    }

    [Fact]
    public void SkipMissing_WhenRecordsHaveTheirIndex_SaysWhereAnAnswerBelongs()
    {
        double?[] degrees = [8.1, null, 9.0];

        var (kept, skipped) = degrees.Index().SkipMissing(reading => reading.Item);

        Assert.Equal([(0, 8.1), (2, 9.0)], kept);
        Assert.Equal([(1, null)], skipped);
    }

    [Fact]
    public void SkipMissing_WhenAllOrNoneAreMissing_LeavesOnePartEmpty()
    {
        Assert.Empty(new double?[] { 1, 2 }.SkipMissing(value => value).Skipped);
        Assert.Empty(new double?[] { null, null }.SkipMissing(value => value).Kept);
        Assert.Equal(([], []), Array.Empty<double?>().SkipMissing(value => value));
    }

    [Fact]
    public void SkipMissing_WhenAnArgumentIsNull_ThrowsNamingIt()
    {
        double?[] values = [1];

        Assert.Throws<ArgumentNullException>("records", () => ((double?[])null!).SkipMissing(value => value));
        Assert.Throws<ArgumentNullException>("value", () => values.SkipMissing(null!));
        Assert.Throws<ArgumentNullException>("more", () => values.SkipMissing(value => value, [null!]));
    }
}
