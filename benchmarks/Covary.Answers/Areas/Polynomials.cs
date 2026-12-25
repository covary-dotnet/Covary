using Covary.Numerics.Algebra;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

/// <summary>The roots are chosen first, and the polynomial is worked out from them.</summary>
internal sealed class Polynomials : IArea
{
    public string Name => "Polynomials";

    public IEnumerable<Question> Questions()
    {
        // every pair and triple, with 0, equal sizes and 1% apart
        double[] plain = [-100, -3, -1, -0.5, 0, 0.5, 1, 2, 99, 100, 101];
        for (var i = 0; i < plain.Length; i++)
            for (var j = i + 1; j < plain.Length; j++)
                for (var k = j; k < plain.Length; k++)
                {
                    double[] roots = k == j ? [plain[i], plain[j]] : [plain[i], plain[j], plain[k]];
                    yield return FromRoots(roots, 1e-9, isKnown: true);
                }

        // up to seven roots, in other units and moved away from 0
        var random = new Random(1);
        for (var i = 0; i < 600; i++)
        {
            var unit = new[] { 1, 1e-6, 1e-3, 1e3, 1e6 }[random.Next(5)];
            var moved = new[] { 0, 0, 100, 1000 }[random.Next(4)];
            double[] roots = [.. Enumerable.Range(-9, 19).OrderBy(_ => random.Next()).Take(random.Next(2, 8)).Order()
                .Select(root => (root + moved) * unit)];

            // the coefficients of many roots that are close together are rounded so much that other roots fit them
            yield return FromRoots(roots, 1e-3, isKnown: moved == 0 || roots.Length < 4);
        }

        // (x - a)^2 + gap has two roots, one or none
        foreach (var a in new[] { 0, 1, 100, 1e4 })
            foreach (var gap in new[] { -1, -1e-4, -1e-8, 1e-8, 1e-4, 1 })
            {
                double[] known = gap > 0 ? [] : [a - Math.Sqrt(-gap), a + Math.Sqrt(-gap)];
                var isClear = Math.Abs(gap) > 1e-10 * a * a;
                yield return Ask(
                    new { constant = a * a + gap, slope = -2 * a },
                    q => new Polynomial(q.constant, q.slope, 1).RealRoots(),
                    known: isClear ? known : null, within: 1e-3);
            }
    }

    private static Question FromRoots(double[] roots, double within, bool isKnown)
    {
        // times (x - root), one after the other
        double[] coefficients = [1];
        foreach (var root in roots)
        {
            coefficients = [.. Enumerable.Range(0, coefficients.Length + 1).Select(power =>
                (power == 0 ? 0 : coefficients[power - 1])
                - (power == coefficients.Length ? 0 : root * coefficients[power]))];
        }

        return Ask(
            new { coefficients }, q => new Polynomial(q.coefficients).RealRoots(), isKnown ? roots : null, within);
    }
}
