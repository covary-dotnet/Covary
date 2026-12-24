using System.Numerics;
using static Covary.Numerics.LinearAlgebra.IterativeSolver;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// The conjugate gradient method. Solves $Ax = b$ for a symmetric, positive definite matrix $A$, using only products of
/// $A$ and a vector. So $A$ can be a SparseMatrix, or a function that never stores a matrix.
/// </summary>
/// <remarks>
/// Positive definite means that $x^T A x > 0$ for every $x$ except 0. Symmetry is not checked. Without it this usually
/// ends with an error, or runs out of steps. Converged is true only if $b - Ax$ is small, whatever the matrix.
/// <para>
/// If $A$ is not symmetric, use <see cref="SparseLu{T}"/>, or <see cref="Gmres{T}"/> for a function. If that runs out
/// of steps, solve $A^T A x = A^T b$, where $A^T A$ is symmetric: with <c>t = a.Transpose()</c>, pass
/// <c>x => t * (a * x)</c> and <c>t * b</c>. That squares the condition number, and Converged is about these new
/// equations, so check <c>(b - a * x).Norm</c> yourself.
/// </para>
/// </remarks>
public sealed class ConjugateGradient<T> where T : IFloatingPointIeee754<T>
{
    private readonly T _tolerance;
    private readonly int _maxIterations;

    /// <param name="tolerance">
    /// How large $\lVert b - Ax \rVert$ may be at the end, as a fraction of $\lVert b \rVert$. Start with $10^{-8}$.
    /// Rounding limits it to about the condition number of $A$ times $10^{-16}$ for a double, and $10^{-7}$ for a
    /// float.
    /// </param>
    /// <param name="maxIterations">
    /// The most steps to take, with one product each. Start with the number of rows, which would be enough without
    /// rounding. Most problems need far fewer: they grow with the root of the condition number.
    /// </param>
    public ConjugateGradient(T tolerance, int maxIterations)
    {
        CheckPositive(tolerance, nameof(tolerance));
        ArgumentOutOfRangeException.ThrowIfNegative(maxIterations);

        _tolerance = tolerance;
        _maxIterations = maxIterations;
    }

    /// <summary>
    /// Finds $x$ where $Ax = b$. Running out of steps does not throw, so check Converged in the result.
    /// </summary>
    /// <param name="multiply">Gives $Ax$ for any $x$, such as <c>x => a * x</c>.</param>
    /// <param name="b">The right-hand side, with one value for each row of $A$.</param>
    /// <param name="precondition">
    /// Roughly solves $Az = r$ for any $r$, to need fewer steps. If the diagonal of $A$ varies a lot, divide each $r_i$
    /// by $a_{ii}$. It has to act as a symmetric, positive definite matrix too.
    /// </param>
    /// <exception cref="CalculationException">$A$ or precondition is not positive definite, or gives NaN.</exception>
    public LinearSolution<T> Solve(
        Func<Vector<T>, Vector<T>> multiply, ReadOnlySpan<T> b, Func<Vector<T>, Vector<T>>? precondition = null)
    {
        ArgumentNullException.ThrowIfNull(multiply);
        CheckFinite(b, nameof(b));
        var rightSide = Vector<T>.From(b);

        // solve for b / |b|, and scale x at the end. The length of the residual is then relative to |b|
        var size = rightSide.Norm;
        if (size == T.Zero) return new LinearSolution<T>(new Vector<T>(b.Length), T.Zero, 0, Converged: true);

        // step along directions d that are conjugate: d_i . (A * d_j) = 0 for i != j, both ways round as A is symmetric
        // one step then never undoes another, so n steps would reach x if there were no rounding
        //
        // x += alpha * d changes the residual r = b - A * x by -alpha * (A * d). Choose alpha so that the new r has
        // nothing along d: d . r = alpha * d . (A * d), where d . (A * d) is the curvature along d
        // d . r is r . r, as r has nothing along the older directions
        //
        // the next direction is the new r, made conjugate to d:
        // d_new = r_new + beta * d, with beta = (r_new . r_new) / (r . r)
        // the older directions are conjugate to it already, so only the last one is kept
        //
        // for A = [2, 1; 1, 2] and b = [1, 0], where the two directions are conjugate: [1, 0] . [0, -3/4] = 0
        //   d = [1, 0]          A * d = [2, 1]       alpha = 1/2    x = [1/2, 0]       r = [0, -1/2]    beta = 1/4
        //   d = [1/4, -1/2]     A * d = [0, -3/4]    alpha = 2/3    x = [2/3, -1/3]    r = [0, 0]
        var target = rightSide / size;
        var x = new Vector<T>(b.Length);
        var r = target;
        var d = new Vector<T>(b.Length); // 0, so the first direction is r alone
        var previous = T.One;

        // rounding seldom lets b - A * x become smaller than this. r can, until r . r is 0 and the steps fail
        var smallest = T.Max(_tolerance, Rounding.MachineEpsilon<T>());

        var iterations = 0;
        for (; iterations < _maxIterations && r.Norm > smallest; iterations++)
        {
            // with a preconditioner, z takes the place of r in the directions, and r . z that of r . r
            var z = precondition is null ? r : Apply(precondition, r, nameof(precondition));
            var product = r.Dot(z);
            if (!(product > T.Zero))
                throw new CalculationException(
                    $"The preconditioner is not positive definite: r . z is {product} in step {iterations + 1}, and " +
                    "has to be above 0");

            var beta = product / previous;
            d = z + beta * d;

            var ad = Apply(multiply, d, nameof(multiply));
            var curvature = d.Dot(ad);
            if (!(curvature > T.Zero))
                throw new CalculationException(
                    $"The matrix is not positive definite: d . (A * d) is {curvature} for the direction d of step " +
                    $"{iterations + 1}, and has to be above 0. Use SparseLu or Gmres for other matrices");

            var alpha = product / curvature;
            x += alpha * d;
            r -= alpha * ad;
            previous = product;
        }

        return Finish(multiply, rightSide, size * x, iterations, _tolerance);
    }
}
