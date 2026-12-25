using Covary.Numerics.Sampling;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

/// <summary>
/// Nuts checks the gradient that it is given. This asks only whether it accepts one, as the draws may change.
/// </summary>
internal sealed class Sampling : IArea
{
    public string Name => "Sampling";

    public IEnumerable<Question> Questions()
    {
        // the log of a Student's t with 3 degrees of freedom, with the right gradient and with wrong ones. The doubles
        // near the centre have to be much closer together than the peak is wide. The right gradient takes all the
        // draws, and so the most time
        var models =
            from centre in new[] { 0, 1000, 1.7e9, 1.7e12 }
            from width in new[] { 1e-3, 1, 1e3 }
            where width >= 1e-11 * centre
            from widths in new[] { 1, 10, 1000 }
            from constant in new[] { 0, -1e5 }
            from factor in new[] { 1, 0.97, 1.03, -1, 0 }
            from seed in Enumerable.Range(1, factor == 1 ? 2 : 6)
            select new { centre, width, spread = widths * width, constant, factor, seed };
        foreach (var model in models)
        {
            yield return Ask(
                model,
                q => Nuts.Sample(
                    p =>
                    {
                        var z = (p[0] - q.centre) / q.width;
                        return new(
                            q.constant - 2 * Math.Log(1 + z * z / 3), [q.factor * -4 * z / (3 + z * z) / q.width]);
                    },
                    [q.centre], [q.spread], new Random(q.seed), drawsPerChain: 100).Values(p => p[0]).Length,
                known: model.factor == 1 ? 400 : NoAnswer);
        }
    }
}
