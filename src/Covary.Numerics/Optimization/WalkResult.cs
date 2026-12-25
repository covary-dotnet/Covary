namespace Covary.Numerics.Optimization;

/// <summary>
/// What a walk found and Proof has proved: the lowest point, or why there is none.
/// </summary>
internal sealed class WalkResult
{
    /// <summary>The program has no lowest point, because of these entries.</summary>
    public WalkResult(SimplexOutcome outcome, List<int> blamed, bool isFlat = true)
    {
        (Outcome, Blamed, IsFlat) = (outcome, blamed, isFlat);
    }

    /// <summary>The lowest point, in the units of the program.</summary>
    public WalkResult(ScaledProgram program, DoubleDouble[] position, DoubleDouble[] prices)
    {
        Outcome = SimplexOutcome.Optimal;
        Position = [.. position.Select((x, j) => x.High * program.Units[j] + 0)]; // -0 + 0 is 0
        Prices = [.. prices.Select((price, i) => price.High / program.Units[program.Inputs + i] + 0)];

        var twice = new Total();
        for (var j = 0; j < program.Inputs; j++)
        {
            twice.Add(2 * program.Costs[j], position[j]);
            for (var k = 0; k < program.Inputs; k++) twice.Add(program.Given[j, k] * position[k], position[j]);
        }

        // where the terms cancel, less than their last digits is 0
        var isRounding = Math.Abs(twice.Sum.High) <= (program.Inputs + 2) * DoubleDouble.LastDigit * twice.Size;
        Value = isRounding ? 0 : twice.Sum.High / 2;

        double[] sizes = [.. position.Select(x => Math.Abs(x.High))];
        var steepness = program.Steepness(sizes);
        for (var j = 0; j < program.Inputs; j++)
        {
            for (var i = 0; i < program.Sums; i++) steepness[j] += Math.Abs(program.Row(i)[j] * prices[i].High);
        }

        Steepness = steepness.Append(0).Max();
        for (var i = 0; i < program.Sums; i++)
        {
            var width = 0.0;
            for (var j = 0; j < program.Inputs; j++) width += Math.Abs(program.Row(i)[j]) * sizes[j];
            Width = Math.Max(Width, width / program.Sizes[program.Inputs + i]);
        }
    }

    public SimplexOutcome Outcome { get; }

    public List<int> Blamed { get; } = [];

    /// <summary>
    /// Whether a value without end does not bend at all. Otherwise it bends by less than the rounding of the Hessian,
    /// up or down, and nobody can say where it ends.
    /// </summary>
    public bool IsFlat { get; } = true;

    public double[] Position { get; } = [];

    public double Value { get; }

    public double[] Prices { get; } = [];

    /// <summary>The largest size that the terms of a slope add up to, with the prices.</summary>
    public double Steepness { get; }

    /// <summary>The same for the terms of a sum, as a share of the width that it can be expected to have.</summary>
    public double Width { get; }
}
