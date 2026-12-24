using System.Numerics;
using static Covary.Numerics.LinearAlgebra.IterativeSolver;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// GMRES, the generalised minimal residual method. Solves $Ax = b$ for a square matrix $A$ that need not be symmetric,
/// using only products of $A$ and a vector. So $A$ can be a SparseMatrix, or a function that never stores a matrix.
/// </summary>
/// <remarks>
/// It works in rounds of at most 30 steps, and stops if a round has not made $b - Ax$ shorter. That can happen before
/// $x$ is found. It did if Converged is false and Iterations is below maxIterations. Try a preconditioner, then the
/// equations with $A^T A$ in the remarks of <see cref="ConjugateGradient{T}"/>, which can work where this does not. For
/// an electric circuit or a strong current, use <see cref="SparseLu{T}"/>.
/// <para>
/// It keeps up to 60 vectors as long as $x$. If $A$ is symmetric and positive definite, ConjugateGradient keeps 4, and
/// is faster.
/// </para>
/// </remarks>
public sealed class Gmres<T> where T : IFloatingPointIeee754<T>
{
    // each pair takes two vectors, and time in every step. 20 can need many more steps, and 50 is no faster
    private const int MostPairs = 30;

    // of those pairs, the most that can be the whole step of an earlier round, which leaves 10 for new ones. If all are
    // new, some problems take 10 times as many steps
    private const int MostKept = 20;

    private readonly T _tolerance;
    private readonly int _maxIterations;

    /// <param name="tolerance">
    /// How large $\lVert b - Ax \rVert$ may be at the end, as a fraction of $\lVert b \rVert$. Start with $10^{-8}$.
    /// Rounding limits it to about the condition number of $A$ times $10^{-16}$ for a double, and $10^{-7}$ for a
    /// float.
    /// </param>
    /// <param name="maxIterations">
    /// The most steps to take, with one product each, and one more after each round. Start with 1,000. If they run out,
    /// try a preconditioner first.
    /// </param>
    public Gmres(T tolerance, int maxIterations)
    {
        CheckPositive(tolerance, nameof(tolerance));
        ArgumentOutOfRangeException.ThrowIfNegative(maxIterations);

        _tolerance = tolerance;
        _maxIterations = maxIterations;
    }

    /// <summary>
    /// Finds $x$ where $Ax = b$. Running out of steps does not throw, and neither does a matrix without a solution, so
    /// check Converged in the result.
    /// </summary>
    /// <param name="multiply">Gives $Ax$ for any $x$, such as <c>x => a * x</c>.</param>
    /// <param name="b">The right-hand side, with one value for each row of $A$.</param>
    /// <param name="precondition">
    /// Roughly solves $Az = r$ for any $r$, to need fewer steps. If the diagonal of $A$ varies a lot, divide each $r_i$
    /// by $a_{ii}$.
    /// </param>
    public LinearSolution<T> Solve(
        Func<Vector<T>, Vector<T>> multiply, ReadOnlySpan<T> b, Func<Vector<T>, Vector<T>>? precondition = null)
    {
        ArgumentNullException.ThrowIfNull(multiply);
        CheckFinite(b, nameof(b));
        var rightSide = Vector<T>.From(b);

        // solve for b / |b|, and scale x at the end. The length of the residual is then relative to |b|
        var size = rightSide.Norm;
        if (size == T.Zero) return new LinearSolution<T>(new Vector<T>(b.Length), T.Zero, 0, Converged: true);

        // a step of alpha * d changes the residual r = b - A * x by -alpha * q, where q = A * d
        // scale d so that |q| = 1. Then alpha = q . r makes r as short as it can be, with nothing left along q
        //
        // if every new q is perpendicular to the older ones, no step brings back what an earlier one took away. So
        // after k steps r is the shortest that any combination of the k directions can give
        //
        // the first d is r, and each later one the last q, as A * q shows something new even if r is still the same
        // for A = [3, -1; 4, 2] and b = [1, 0]:
        //   d = [1, 0] / 5        q = [3, 4] / 5     alpha = 3/5     x = [3, 0] / 25    r = [16, -12] / 25
        //   d = [-1, 5] / 10      q = [-4, 3] / 5    alpha = -4/5    x = [1, -2] / 5    r = [0, 0]
        var target = rightSide / size;
        var x = new Vector<T>(b.Length);
        var r = target;
        List<Pair> pairs = [];
        var iterations = 0;

        while (r.Norm > _tolerance && iterations < _maxIterations)
        {
            // one round, until there is no room for more pairs
            var (roundX, roundR, kept) = (x, r, pairs.Count);
            var start = r;
            while (r.Norm > _tolerance && iterations < _maxIterations && pairs.Count < MostPairs
                   && NextPair(multiply, precondition, start, pairs) is { } pair)
            {
                var alpha = pair.Q.Dot(r);
                x += alpha * pair.D;
                r -= alpha * pair.Q;
                pairs.Add(pair);
                start = pair.Q;
                iterations++;
            }

            // rounding makes r drift away from b - A * x, so work that out. If the round did not help, undo it and stop
            r = target - Apply(multiply, x, nameof(multiply));
            if (!(r.Norm < roundR.Norm))
            {
                x = roundX;
                break;
            }

            // the steps of this round add up to one step, which left nothing along its q. So it is a pair too. Keep it
            // in place of theirs, and the next rounds will not undo this one (GCRO, by de Sturler)
            var length = (roundR - r).Norm;
            pairs.RemoveRange(kept, pairs.Count - kept);
            pairs.Add(new Pair((x - roundX) / length, (roundR - r) / length));
            if (pairs.Count > MostKept) pairs.RemoveAt(0);
        }

        return Finish(multiply, rightSide, size * x, iterations, _tolerance);
    }

    /// <summary>
    /// A direction d and q = A * d, with q perpendicular to those of the pairs and of length 1. Returns null if A * d
    /// is only a combination of the older q, so that no step can make r shorter.
    /// </summary>
    private static Pair? NextPair(
        Func<Vector<T>, Vector<T>> multiply,
        Func<Vector<T>, Vector<T>>? precondition,
        Vector<T> start,
        List<Pair> pairs)
    {
        // copies, because both are changed here, and the vectors belong to the caller
        var d = precondition is null ? start[..] : Apply(precondition, start, nameof(precondition))[..];
        var q = Apply(multiply, d, nameof(multiply))[..];
        var before = q.Norm;

        // take away what q has along each older one (Gram-Schmidt). The same for d keeps q = A * d
        foreach (var older in pairs)
        {
            var overlap = older.Q.Dot(q);
            Entries.MultiplyAdd(older.Q.AsSpan(), -overlap, q.AsSpan(), q.AsWritableSpan());
            Entries.MultiplyAdd(older.D.AsSpan(), -overlap, d.AsSpan(), d.AsWritableSpan());
        }

        // less than this is mostly rounding, and dividing by it would make d enormous
        var smallest = T.Sqrt(Rounding.MachineEpsilon<T>()) * before;

        var length = q.Norm;
        return length > smallest ? new Pair(d / length, q / length) : null;
    }

    /// <summary>A direction D, and Q = A * D.</summary>
    private readonly record struct Pair(Vector<T> D, Vector<T> Q);
}
