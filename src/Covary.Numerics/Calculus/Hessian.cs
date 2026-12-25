using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Calculus;

/// <summary>
/// The Hessian $H$ of a function with several inputs and one output: its second partial derivatives
/// $H_{ij} = \partial^2 f / \partial x_i\,\partial x_j$, which describe how it curves.
/// </summary>
public static class Hessian
{
    /// <summary>
    /// Estimates the Hessian of $f$ at a point, usually to 9 digits or more. Entry $(i, j)$ is
    /// $\partial^2 f / \partial x_i\,\partial x_j$: how fast the derivative along input $i$ changes with input $j$.
    /// </summary>
    /// <param name="f">The same function that Gradient.At takes.</param>
    /// <param name="point">Where to find the curvature.</param>
    /// <param name="largestStep">
    /// How far to move each input at first. <c>Derivative.At</c> says how to choose it, and what it can miss. One step
    /// serves every input, so if their sizes are very different, write $f$ in units that make them similar.
    /// </param>
    /// <remarks>
    /// Runs $f$ about 15 times for each entry on or below the diagonal. Off the diagonal, an error of
    /// $10^{-10} \sqrt{H_{ii} H_{jj}}$ is accepted, so a far smaller entry keeps fewer digits. Curvature that is lost
    /// in the rounding of the derivative throws, or is given as 0 if the derivative moves by at most two gaps between
    /// doubles, as in <c>Derivative.At</c>. If you can write the gradient of $f$ with Dual, then <c>Jacobian.At</c> of
    /// that is the exact Hessian.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// $f$ has no second derivative there, as at a corner or a jump of its gradient, or none that can be found: the
    /// estimates of an entry have to agree to within $10^{-7}$ of it, or a little more, as in <c>Derivative.At</c>.
    /// </exception>
    public static Matrix<double> At(Func<Vector<Dual>, Dual> f, ReadOnlySpan<double> point, double largestStep)
    {
        ArgumentNullException.ThrowIfNull(f);
        CheckValues(point, nameof(point));

        var at = Vector<double>.From(point);

        // Dual gives the first derivatives exactly, so only the second have to be estimated
        // the order does not matter, d/dx(df/dy) = d/dy(df/dx), so half of the matrix is enough
        var diagonal = Vector<double>.Create(at.Length, i => Entry(f, at, largestStep, i, i, allowedError: 0));

        return Matrix<double>.CreateSymmetric(at.Length, (i, j) =>
        {
            if (i == j) return diagonal[i];

            // an entry that should be 0 comes out as rounding error, and is only small beside something else
            // root(H_ii * H_jj) has the units of H_ij, and at a minimum no H_ij is larger
            var allowedError = 1e-10 * Math.Sqrt(Math.Abs(diagonal[i] * diagonal[j]));
            return Entry(f, at, largestStep, i, j, allowedError);
        });
    }

    private static double Entry(
        Func<Vector<Dual>, Dual> f, Vector<double> point, double largestStep, int i, int j, double allowedError)
    {
        double DerivativeAlongI(double x)
        {
            var moved = point[..];
            moved[j] = x;
            return f(Gradient.Follow(moved, i)).Derivative;
        }

        try
        {
            return Derivative.At(DerivativeAlongI, point[j], largestStep, allowedError);
        }
        catch (CalculationException error)
        {
            throw new CalculationException(
                $"Entry ({i}, {j}) of the Hessian was not found. Below, f is the derivative along input {i}, and x " +
                $"is input {j}. {error.Message}", error);
        }
    }
}
