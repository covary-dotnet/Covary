using QuickCheck;

namespace Covary.Tests;

/// <summary>
/// Least squares with a known answer, where a few common causes almost determine up to 40 variables, such as the
/// temperatures in one town. X has a column for each variable, in a unit of its own.
/// </summary>
/// <remarks>
/// There are fewer causes than variables, so the first rows alone, one for each cause, leave the columns dependent.
/// Then each variable has a row where it moves by Own, and no other does. With a tiny Own, X is almost singular.
/// <para>The answer and the residual are chosen first, and B is X * Answer + the residual.</para>
/// </remarks>
internal sealed record DependentColumns(double[][] X, double[] B, double[] Answer, double Own)
{
    private sealed record Variable(int[] Effects, double Unit, int Answer);

    /// <summary>Own is as small as 2^-halvings, times the number of variables.</summary>
    public static Generator<DependentColumns> Draw(int halvings)
    {
        // lists of variables, and not a matrix, so that QuickCheck can leave out those that a failure does not need
        var four = Generate.Between(-3, 3).Array(4, 4);
        var variables = Generate.Build(
            four,
            HardNumbers.Unit,
            Generate.Between(-9, 9),
            (effects, unit, answer) => new Variable(effects, unit, answer));

        return Generate.Build(
            variables.Array(1, 10).Array(1, 4).Select(lists => lists.SelectMany(list => list).ToArray()),
            Generate.Between(1, 4),
            four,
            Generate.Between(0, halvings),
            (variables, causes, shares, halving) => Create(
                variables,
                shares[..Math.Min(causes, variables.Length - 1)],
                own: variables.Length * Math.ScaleB(1, -halving)));
    }

    private static DependentColumns Create(Variable[] variables, int[] shares, double own)
    {
        // without units, X is [E; own * I] for the effects E, and the residual is [own * s; -E^T * s] for the shares s
        // it is at right angles to every column, because E^T * own * s - own * E^T * s = 0
        // all of these are whole numbers times a power of 2, so B is not rounded
        var (x, b) = (new List<double[]>(), new List<double>());
        for (var k = 0; k < shares.Length; k++)
        {
            x.Add([.. variables.Select(v => v.Effects[k] * v.Unit)]);
            b.Add(variables.Sum(v => v.Effects[k] * v.Answer) + own * shares[k]);
        }

        for (var i = 0; i < variables.Length; i++)
        {
            x.Add([.. variables.Select((v, j) => i == j ? own * v.Unit : 0)]);
            b.Add(own * variables[i].Answer - shares.Select((share, k) => variables[i].Effects[k] * share).Sum());
        }

        return new DependentColumns([.. x], [.. b], [.. variables.Select(v => v.Answer / v.Unit)], own);
    }
}
