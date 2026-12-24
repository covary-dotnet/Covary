using Covary.Numerics.Algebra;
using Covary.Numerics.Calculus;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

internal sealed class Roots : IArea
{
    public string Name => "Roots of functions";

    public IEnumerable<Question> Questions()
    {
        foreach (var at in new[] { 0, 1e-6, 0.3, 1, 1e6 })
            foreach (var width in new[] { 1e-9, 1e-3, 1, 1e3 })
            {
                // a root is known to about 16 digits, which are few if it is far away and the range is narrow
                if (width < 1e-9 * at) continue;
                var range = new { at, from = at - width, to = at + 0.7 * width };
                Func<double[], bool> isNear = found => Math.Abs(found[0] - at) <= 1e-4 * width;
                yield return Ask(range, q => Root.Between(x => x - q.at, q.from, q.to), at, isRight: isNear);
                yield return Ask(
                    range, q => Root.Between(x => Math.Pow(x - q.at, 3), q.from, q.to), at, isRight: isNear);
                yield return Ask(range, q => Root.Between(x => Math.Tanh(x - q.at), q.from, q.to), at, isRight: isNear);
                yield return Ask(
                    range, q => Root.Between(x => x < q.at ? x - q.at : 5 * (x - q.at), q.from, q.to),
                    at, isRight: isNear);

                // a jump past 0 is no root
                yield return Ask(range, q => Root.Between(x => x < q.at ? -1 : 2, q.from, q.to), known: NoAnswer);
                yield return Ask(range, q => Root.Between(x => 1 / (x - q.at), q.from, q.to), known: NoAnswer);
            }

        foreach (var start in new[] { -10, -1, -1e-3, 0, 1e-3, 0.5, 1, 3, 10, 1000 })
        {
            // each has one root
            yield return Ask(new { start }, q => Root.Near(x => [x[0] * x[0] * x[0] - 8], [q.start]), known: 2.0);
            yield return Ask(new { start }, q => Root.Near(x => [Dual.Exp(x[0]) - 1], [q.start]), known: 0.0,
                isRight: x => Math.Abs(x[0]) < 1e-9);
            yield return Ask(new { start }, q => Root.Near(x => [x[0] * x[0] + 1], [q.start]), known: NoAnswer);
            yield return Ask(
                new { start }, q => Root.Near(x => [x[0] + x[1] - 3, x[0] - 2 * x[1]], [q.start, q.start]),
                known: new double[] { 2, 1 });

            // a circle and a line meet at (3, 4) and (4, 3)
            yield return Ask(
                new { start },
                q => Root.Near(x => [x[0] * x[0] + x[1] * x[1] - 25, x[0] + x[1] - 7], [q.start, q.start + 1]),
                known: new double[] { 3, 4 },
                isRight: x => Close(x, [3, 4], 1e-9) || Close(x, [4, 3], 1e-9));
        }
    }
}
