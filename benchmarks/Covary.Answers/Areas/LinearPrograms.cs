using Covary.Numerics.Optimization;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

internal sealed class LinearPrograms : IArea
{
    public string Name => "Linear programs";

    public IEnumerable<Question> Questions()
    {
        var random = new Random(1);
        for (var i = 0; i < 1500; i++)
        {
            var p = KnownProgram.Draw(random, "linear");

            // the same program in other units: one input in thousandths, and one constraint times a million
            var scale = i % 3 == 0 ? new[] { 1e-6, 1e-3, 1e3, 1e6 }[random.Next(4)] : 1;
            LinearConstraint[] rows = [.. p.Constraints.Select(row => LinearConstraint.Between(
                [.. row.Factors.ToArray().Select(factor => factor * scale)], row.Lower * scale, row.Upper * scale))];
            yield return Ask(
                new { costs = p.Costs, rows, lower = p.Lower, upper = p.Upper },
                q => LinearProgram.Minimize(q.costs, q.rows, q.lower, q.upper).Position,
                known: p.Lowest, isRight: p.IsLowest);
        }

        // x + y >= sum and x + y <= sum - gap, which nothing meets
        foreach (var sum in new[] { 1, 1e3, 1e6 })
            foreach (var gap in new[] { 1, 1e-3, 1e-6 })
            {
                yield return Ask(
                    new
                    {
                        costs = new double[] { 1, 1 },
                        rows = new[]
                        {
                        LinearConstraint.AtLeast([1, 1], sum),
                        LinearConstraint.AtMost([1, 1], sum - sum * gap),
                        },
                        lower = new double[] { 0, 0 },
                    },
                    q => LinearProgram.Minimize(q.costs, q.rows, q.lower).Position, NoAnswer);
            }
    }
}
