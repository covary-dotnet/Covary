using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Calculus;

/// <summary>
/// The Jacobian $J$ of a function with several inputs and several outputs: the partial derivative
/// $J_{ij} = \partial f_i / \partial x_j$ of each output with respect to each input, found by forward-mode automatic
/// differentiation.
/// </summary>
public static class Jacobian
{
    /// <summary>
    /// The exact Jacobian of $f$ at a point. Row $i$ is the gradient of output $i$, so entry $(i, j)$ belongs to input
    /// $j$.
    /// </summary>
    /// <remarks>
    /// Runs $f$ once for each input. Where $f$ has no finite derivative, an entry is usually not finite either, with
    /// the limits that Dual describes.
    /// </remarks>
    public static Matrix<double> At(Func<Vector<Dual>, Vector<Dual>> f, ReadOnlySpan<double> point)
    {
        ArgumentNullException.ThrowIfNull(f);
        CheckValues(point, nameof(point));

        var at = Vector<double>.From(point);

        // each run follows one input, and gives its column. For (x * y, x + y) at (3, 4), letting x change gives the
        // derivatives (4, 1), and letting y change gives (3, 1). The Jacobian is [4, 3; 1, 1]
        var columns = new Vector<double>[point.Length];
        for (var j = 0; j < point.Length; j++)
        {
            var outputs = f(Gradient.Follow(at, j));
            if (j > 0 && outputs.Length != columns[0].Length)
                throw new ArgumentException(
                    $"f returned {outputs.Length} values for input {j}, but {columns[0].Length} for input 0",
                    nameof(f));

            columns[j] = Vector<double>.Create(outputs.Length, i => outputs[i].Derivative);
        }

        return Matrix<double>.Create(columns[0].Length, columns.Length, (i, j) => columns[j][i]);
    }

    /// <summary>f as plain numbers. Every input is a constant, so no derivative is worked out.</summary>
    internal static Vector<double> ValueAt(Func<Vector<Dual>, Vector<Dual>> f, Vector<double> point)
    {
        var values = f(Vector<Dual>.Create(point.Length, j => point[j]));

        return Vector<double>.Create(values.Length, i => values[i].Value);
    }
}
