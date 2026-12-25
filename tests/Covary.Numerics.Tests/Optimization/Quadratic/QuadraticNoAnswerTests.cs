namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>Programs whose limits conflict, or whose value falls without end, and those that only nearly do.</summary>
public class QuadraticNoAnswerTests
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Minimize_WhenConstraintsConflict_NamesThoseAndNoOthers()
    {
        // x + y <= 2 and y + z <= 2 leave x + 2y + z at most 4, so it cannot be 5. The other two have no part in it
        var program = new QuadraticCase(
            Diagonal(1, 1, 1), [-1, -2, -3],
            [
                new Row([1, 0, -1], -Infinity, 7), new Row([1, 1, 0], -Infinity, 2), new Row([0, 1, 1], -Infinity, 2),
                new Row([1, 2, 1], 5, Infinity), new Row([1, 1, 1], -9, 9),
            ],
            [0, 0, 0], [9, 9, 9]);

        Assert.Equal(
            "These cannot all be true at once: constraints[1], [2], [3]", QuadraticAssert.IsImpossible(program));

        // with room for 4 there is an answer
        QuadraticAssert.Solves(program with
        {
            Rows = [.. program.Rows.Select((row, k) => k == 3 ? row with { Lower = 4 } : row)],
        });
    }

    [Fact]
    public void Minimize_WhenAConstraintConflictsWithTheLimitsOfInputs_NamesTheInputs()
    {
        // x + y is at most 1 + 2, whatever z is
        var program = new QuadraticCase(
            Diagonal(1, 1, 1), [0, 0, 0], [new Row([1, 1, 0], 4, Infinity)], [0, 0, 0], [1, 2, 3]);

        Assert.Equal(
            "These cannot all be true at once: constraints[0], and the limits of inputs 0, 1",
            QuadraticAssert.IsImpossible(program));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Minimize_WhenLimitsNearlyConflict_TellsAnswerFromConflict(double size)
    {
        // x + y >= size and x + y <= size + gap. A gap of 0, or of one last digit, still has an answer. A gap of -2e-10
        // of the size has none, and is no rounding
        foreach (var gap in new[] { 1, 1e-6, 1e-12, 2.3e-16, 0 }) QuadraticAssert.Solves(With(gap * size));
        foreach (var gap in new[] { -2e-10, -1e-6, -1 }) QuadraticAssert.IsImpossible(With(gap * size));

        // the same between a constraint and the limits of the inputs, and between two equalities that are a multiple
        foreach (var gap in new[] { 1e-12, 0 })
            QuadraticAssert.Solves(With(size) with { Upper = [size / 4, size * 0.75 + (gap * size)] });
        QuadraticAssert.IsImpossible(With(size) with { Upper = [size / 4, size * (0.75 - 2e-10)] });
        Row equal = new([1, 1], size, size), twice = new([2, 2], 2 * size, 2 * size);
        QuadraticAssert.Solves(With(size) with { Rows = [equal, twice] });
        QuadraticAssert.IsImpossible(With(size) with
        {
            Rows = [equal, twice with { Lower = 2 * size * (1 + 2e-10), Upper = 2 * size * (1 + 2e-10) }],
        });

        QuadraticCase With(double gap) => new(
            Diagonal(1, 2), [-size, 0],
            [new Row([1, 1], size, Infinity), new Row([1, 1], -Infinity, size + gap)], [0, 0], [Infinity, Infinity]);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Minimize_WhenNothingStopsTheFall_SaysWhichInputs(double unit)
    {
        // (x - y)^2 / 2 is flat along (1, 1), and the costs are -1 and 1 - fall there. z is stopped by its square
        foreach (var fall in new[] { 2e-10, 1e-6, 1 })
        {
            var message = QuadraticAssert.IsEndless(With(fall));
            Assert.Equal("The value can fall without end, as nothing stops inputs 0, 1", message);

            // an upper limit on one of them stops both
            QuadraticAssert.Solves(With(fall) with { Upper = [5 * unit, Infinity, Infinity] });
        }

        // where the costs along it are 0, or go up, there is an answer
        QuadraticAssert.Solves(With(0));
        QuadraticAssert.Solves(With(-2e-10));

        QuadraticCase With(double fall) => new(
            [[1 / unit / unit, -1 / unit / unit, 0], [-1 / unit / unit, 1 / unit / unit, 0], [0, 0, 1 / unit / unit]],
            [-1 / unit, (1 - fall) / unit, -3 / unit], [], [0, 0, 0], [Infinity, Infinity, Infinity]);
    }

    [Fact]
    public void Minimize_WhenTheLimitsConflictAndTheValueWouldFall_SaysThatTheyConflict()
    {
        // x costs -1 and has no square, so it would grow without end. But no position keeps both constraints of y,
        // and that is what the error has to say, also where x has no lower limit either
        foreach (var lower in new[] { 0, -Infinity })
        {
            var program = new QuadraticCase(
                [[0, 0], [0, 2]], [-1, 0], [new Row([0, 1], 3, Infinity), new Row([0, 1], -Infinity, 2)],
                [lower, 0], [Infinity, Infinity]);

            Assert.Equal(
                "These cannot all be true at once: constraints[0], [1]", QuadraticAssert.IsImpossible(program));
            QuadraticAssert.IsEndless(program with { Rows = [program.Rows[0]] });
        }
    }

    [Fact]
    public void Minimize_WhenAConstraintHasNoFactors_ConflictsOnlyIfItsLimitsExcludeZero()
    {
        var program = new QuadraticCase(Diagonal(1, 1), [-1, -1], [], [0, 0], [9, 9]);

        QuadraticAssert.Solves(program with { Rows = [new Row([0, 0], -1, 1)] });
        QuadraticAssert.Solves(program with { Rows = [new Row([0, 0], 0, 0)] });
        QuadraticAssert.IsImpossible(program with { Rows = [new Row([0, 0], 1, Infinity)] });
    }

    private static double[][] Diagonal(params double[] bends) =>
        [.. bends.Select((bend, i) => bends.Select((_, j) => i == j ? bend : 0).ToArray())];
}
