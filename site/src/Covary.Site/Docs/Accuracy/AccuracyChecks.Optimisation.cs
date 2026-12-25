using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Site.Docs.Accuracy;

public sealed partial class AccuracyChecks
{
    private IEnumerable<AccuracyCheck> CheckOptimisation()
    {
        const string Area = "Optimisation";
        const string Url = "https://flintlib.org";

        yield return new(
            Area,
            "Linear programs",
            ManyDigits,
            Fractions,
            Url,
            CheckPrograms("linear-programs", 22, problem =>
            {
                var costs = ReadNumbers(problem["costs"]);
                return LinearProgram.Minimize(costs, ReadLimits(problem), lower: new double[costs.Length]).Position;
            }))
        {
            Note = "2 to 60 inputs and 3 to 60 limits, with whole numbers, and each has one best place. In " +
                   "the hardest, all limits are almost parallel. The place counts, not its cost: the largest error, " +
                   "as a share of the largest input. SciPy and CVXPY call the solver HiGHS here, " +
                   "and CVXOPT calls GLPK.",
        };
        yield return new(
            Area,
            "Quadratic programs",
            ManyDigits,
            Fractions,
            Url,
            CheckPrograms("quadratic-programs", 18, problem =>
            {
                var costs = ReadNumbers(problem["costs"]);
                var hessian = Matrix<double>.From([.. ReadNumbers(problem["hessian"]).Chunk(costs.Length)]);
                var limits = ReadLimits(problem);

                return problem["inputs"] is ["free"]
                    ? QuadraticProgram.Minimize(hessian, costs, limits, lower: []).Position
                    : QuadraticProgram.Minimize(hessian, costs, limits, lower: new double[costs.Length]).Position;
            }))
        {
            Note = "2 to 40 inputs, with whole numbers, among them portfolios, where the shares add up to 1. " +
                   "Six have a Hilbert matrix, with a condition number of up to 480,000,000. The largest error in " +
                   "the place counts, as a share of the largest input.",
        };
    }

    private static LinearConstraint[] ReadLimits(Dictionary<string, string[]> problem)
    {
        var inputs = problem["costs"].Length;
        return
        [
            .. ReadRows("factors", "limits").Select(row => LinearConstraint.AtMost(row.Factors, row.Limit)),
            .. ReadRows("fixed factors", "sums").Select(row => LinearConstraint.Exactly(row.Factors, row.Limit)),
        ];

        IEnumerable<(double[] Factors, double Limit)> ReadRows(string factors, string limits)
        {
            if (!problem.TryGetValue(factors, out var words)) return [];

            var rows = ReadNumbers(words).Chunk(inputs).ToList();
            var numbers = ReadNumbers(problem[limits]);
            Expect(numbers.Length, rows.Count, factors);

            return rows.Zip(numbers);
        }
    }

    private IReadOnlyList<AccuracyCase> CheckPrograms(
        string file, int cases, Func<Dictionary<string, string[]>, Vector<double>> covary) =>
        Use($"optimisation/{file}.txt", lines =>
        {
            var problems = ReadBlocks(lines);
            Expect(cases, problems.Count, "programs");

            return problems.Select(problem =>
            {
                var name = string.Join(" ", problem["about"]);
                var ours = Ask(name, () => covary(problem).ToArray());

                return new AccuracyCase(name, AgreeingDigits.CountTogether(ours, ExpectWholeOrZero(problem["answer"])));
            }).ToList();
        });
}
