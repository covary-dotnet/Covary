using Covary.Numerics.Algebra;

namespace Covary.Site;

public sealed partial class AccuracyChecks
{
    private IEnumerable<AccuracyCheck> CheckAlgebra()
    {
        const string Refused = "Wilkinson's polynomial (x - 1)(x - 2) ... (x - 20)";

        yield return new(
            "Algebra",
            "Roots of polynomials, real and complex",
            ManyDigits,
            "Arb, in FLINT 3.6.0",
            "https://flintlib.org",
            Use("algebra/polynomials.txt", lines =>
            {
                var problems = ReadBlocks(lines);
                Expect(53, problems.Count, "polynomials");

                return problems.Select(problem =>
                {
                    var name = string.Join(" ", problem["about"]);
                    var coefficients = ReadNumbers(problem["coefficients"]);

                    return name == Refused
                        ? ExpectRefusal(name, "rounding could change every digit of a root", FindRoots)
                        : new AccuracyCase(name, CountWorstRoot(
                            Ask(name, FindRoots), problem["real parts"], problem["imaginary parts"]));

                    double[] FindRoots() =>
                        [.. new Polynomial(coefficients).ComplexRoots().SelectMany(z => new[] { z.Real, z.Imaginary })];
                }).ToList();
            }))
        {
            Note = "36 with random whole coefficients, of degree 3 to 20, and 17 hard ones: with roots that are " +
                   "close together or occur twice, and those of Wilkinson and Chebyshev. The worst root of each " +
                   "counts, as a share of its own size. A root that occurs twice can only have half the digits, " +
                   "about 8. The case that Covary refuses is also the worst of NumPy and JAX. Without it, both have " +
                   "5.7 at worst.",
        };
    }

    private static double CountWorstRoot(double[] ours, string[] real, string[] imaginary)
    {
        Expect(real.Length, imaginary.Length, "imaginary parts");
        string[] references = ExpectWholeOrZero([.. real.SelectMany((part, k) => new[] { part, imaginary[k] })]);

        return PairUp(ours, ReadNumbers(references)).Chunk(2)
            .Zip(references.Chunk(2), (root, reference) => AgreeingDigits.CountTogether(root, reference, parts: 2))
            .Min();
    }
}
