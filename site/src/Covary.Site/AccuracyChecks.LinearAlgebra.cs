using Covary.Numerics.LinearAlgebra;
using Complex = System.Numerics.Complex;

namespace Covary.Site;

public sealed partial class AccuracyChecks
{
    /// <summary>The entries that are not whole numbers, for row i and column j from 0.</summary>
    private static readonly Dictionary<string, Func<int, int, double>> EntryFormulas = new()
    {
        ["1 / (i + j + 1)"] = (i, j) => 1.0 / (i + j + 1),
        ["1 / (i + 2j + 1)"] = (i, j) => 1.0 / (i + 2 * j + 1),
        ["16 / (16 + (i - j)^2)"] = (i, j) => 16.0 / (16 + (i - j) * (i - j)),
    };

    private IEnumerable<AccuracyCheck> CheckLinearAlgebra()
    {
        const string Area = "Linear algebra";
        const string Flint = "FLINT 3.6.0, in exact fractions";
        const string Arb = "Arb, in FLINT 3.6.0";
        const string Url = "https://flintlib.org";

        yield return new(
            Area, "Solving a linear system", ManyDigits, Flint, Url,
            [
                .. CheckMatrices("linear-systems", 20, (a, b) => Lu<double>.Factorize(a).Solve(b)),
                .. CheckMatrices("positive-definite-systems", 16, (a, b) => Cholesky<double>.Factorize(a).Solve(b)),
            ])
        {
            Note = "The largest error in x counts, as a share of the largest entry of x. There are 3 to 50 " +
                   "equations, with Lu, or with Cholesky if the matrix is symmetric and positive definite. The " +
                   "condition numbers go from 7 to 2,800,000,000,000, and each factor of 10 can cost a digit. No " +
                   "matrix is singular, because Covary refuses those.",
        };
        yield return new(
            Area, "Least squares", ManyDigits, Flint, Url,
            CheckMatrices("least-squares", 22, (a, b) => Qr<double>.Factorize(a).SolveClosest(b)))
        {
            Note = "The largest error in x counts, as a share of the largest entry of x. There are 4 to 50 equations " +
                   "for 3 to 15 unknowns, some with a good fit and some with a bad one, and condition numbers from " +
                   "1.5 to 1,200,000,000,000. No column is a combination of the others, because Covary refuses that. " +
                   "Covary works out what its first answer misses with twice the digits, and corrects it. The " +
                   "Python calls here do not. The digits are for the numbers as they are stored: if the data was " +
                   "measured or rounded, a high condition number still costs digits, whoever solves it.",
        };
        yield return new(
            Area, "Eigenvalues of a symmetric matrix, and singular values", ManyDigits, Arb, Url,
            [
                .. CheckMatrices("symmetric-eigenvalues", 16, (a, _) => SymmetricEigen<double>.Factorize(a).Values),
                .. CheckMatrices("singular-values", 14, (a, _) => Svd<double>.Factorize(a).Values),
            ])
        {
            Note = "The largest error counts, as a share of the largest value. So a value that is much smaller has " +
                   "fewer digits of its own: one that is a millionth of the largest can have 6 fewer. The matrices " +
                   "are 3 by 3 to 50 by 50.",
        };
        yield return new(
            Area, "Eigenvalues of a general matrix", ManyDigits, Arb, Url,
            CheckEigenvalues("eigenvalues", 19, a => Eigen.Factorize(a).Values))
        {
            Note = "The largest error counts, as a share of the largest eigenvalue. The matrices are 3 by 3 to 50 by " +
                   "50, with real and complex eigenvalues. In the hardest, a small change in the entries can move " +
                   "an eigenvalue about 6,000,000 times as much. Defective matrices, which have too few " +
                   "eigenvectors, are not here. Rounding moves their eigenvalues much further.",
        };
    }

    private IReadOnlyList<AccuracyCase> CheckMatrices(
        string file, int cases, Func<Matrix<double>, double[], Vector<double>> covary) =>
        ReadMatrices(file, cases, (name, a, problem) =>
        {
            var b = problem.TryGetValue("b", out var words) ? ReadNumbers(words) : [];
            var ours = Ask(name, () => covary(a, b).ToArray());

            return AgreeingDigits.CountTogether(ours, ExpectWholeOrZero(problem["answer"]));
        });

    private IReadOnlyList<AccuracyCase> CheckEigenvalues(
        string file, int cases, Func<Matrix<double>, Vector<Complex>> covary) =>
        ReadMatrices(file, cases, (name, a, problem) =>
        {
            var (real, imaginary) = (problem["real parts"], problem["imaginary parts"]);
            Expect(real.Length, imaginary.Length, "imaginary parts");
            var ours = Ask(
                name, () => [.. covary(a).ToArray().SelectMany(value => new[] { value.Real, value.Imaginary })]);

            return CountEigenvalues(ours, ExpectWholeOrZero(real), ExpectWholeOrZero(imaginary));
        });

    /// <summary>The digits of the largest error, as a share of the largest eigenvalue.</summary>
    /// <param name="ours">The real and the imaginary part of each eigenvalue, in any order of the eigenvalues.</param>
    public static double CountEigenvalues(double[] ours, string[] real, string[] imaginary)
    {
        string[] references = [.. real.SelectMany((part, k) => new[] { part, imaginary[k] })];
        return AgreeingDigits.CountTogether(PairUp(ours, ReadNumbers(references)), references, parts: 2);
    }

    /// <summary>
    /// Puts our eigenvalues in the order of the references, because rounding can change which one comes first. The two
    /// that are closest are a pair, then the closest two of the others, and so on.
    /// </summary>
    private static double[] PairUp(double[] ours, double[] references)
    {
        Expect(references.Length, ours.Length, "parts of eigenvalues");
        Complex[] values = [.. ours.Chunk(2).Select(pair => new Complex(pair[0], pair[1]))];
        Complex[] targets = [.. references.Chunk(2).Select(pair => new Complex(pair[0], pair[1]))];

        var places = new int?[values.Length];
        var pairs = values.SelectMany(
            (value, i) => targets.Select((target, j) => (i, j, Gap: (value - target).Magnitude)));
        foreach (var (i, j, _) in pairs.OrderBy(pair => pair.Gap))
        {
            if (places[j] is null && !places.Contains(i)) places[j] = i;
        }

        return [.. places.SelectMany(i => new[] { values[i!.Value].Real, values[i.Value].Imaginary })];
    }

    /// <summary>Goes through the matrices of a file, and counts the digits of each.</summary>
    /// <param name="count">Takes what the matrix is, the matrix, and the parts of its block.</param>
    private IReadOnlyList<AccuracyCase> ReadMatrices(
        string file, int cases, Func<string, Matrix<double>, Dictionary<string, string[]>, double> count) =>
        Use($"linear-algebra/{file}.txt", lines =>
        {
            var problems = ReadBlocks(lines);
            Expect(cases, problems.Count, "matrices");

            return problems.Select(problem =>
            {
                var name = string.Join(" ", problem["about"]);
                return new AccuracyCase(name, count(name, ReadMatrix(problem), problem));
            }).ToList();
        });

    private static Matrix<double> ReadMatrix(Dictionary<string, string[]> problem)
    {
        var size = ReadNumbers(problem["size"]);
        var (rows, columns) = ((int)size[0], (int)size[1]);
        var rowPowers = problem.TryGetValue("row powers of 2", out var words) ? ReadNumbers(words) : new double[rows];
        var columnPowers = problem.TryGetValue("column powers of 2", out words)
            ? ReadNumbers(words)
            : new double[columns];

        Func<int, int, double> entry;
        if (problem.TryGetValue("formula", out words)) entry = EntryFormulas[string.Join(" ", words)];
        else
        {
            var entries = ReadNumbers(problem["entries"]);
            Expect(rows * columns, entries.Length, "entries");
            entry = (i, j) => entries[i * columns + j];
        }

        return Matrix<double>.Create(
            rows, columns, (i, j) => Math.ScaleB(entry(i, j), (int)(rowPowers[i] + columnPowers[j])));
    }

    /// <summary>An eigenvalue can be exactly 0, and then its answer is 0 without more digits.</summary>
    private static string[] ExpectWholeOrZero(string[] answers)
    {
        ExpectWhole([.. answers.Where(answer => answer != "0")]);
        return answers;
    }
}
