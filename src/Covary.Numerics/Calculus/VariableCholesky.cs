using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.LinearAlgebra.MatrixOperations;

namespace Covary.Numerics.Calculus;

/// <summary>
/// The Cholesky factorisation of a VariableMatrix $A$, with the lower triangular $L$ where $L L^T = A$. Its answers
/// pass their derivatives back to $A$.
/// </summary>
/// <remarks>
/// $A$ is symmetric, so the entries $(i, j)$ and $(j, i)$ only move together, and each gets half of the derivative by
/// both.
/// </remarks>
public sealed class VariableCholesky
{
    private readonly VariableMatrix _a;
    private readonly Cholesky<double> _cholesky;
    private VariableMatrix? _lower;
    private Matrix<double>? _inverse;
    private Matrix<double>? _inverseLower;

    internal VariableCholesky(VariableMatrix a)
    {
        CheckFinite(a.Values, "Matrix");

        _a = a;
        _cholesky = Cholesky<double>.Factorize(a.Values);
    }

    /// <summary>$\log \det A$.</summary>
    public Variable LogDeterminant
    {
        get
        {
            // along row i, det(A) = sum_j(a_{i,j} * c_{i,j}), and the cofactors c_{i,j} do not contain that row
            // so a_{i,j} changes the log by c_{i,j} / det(A), which is entry (j, i) of A^-1
            // for diag(2, 5) the log is log(2) + log(5), and A^-1 has 1/2 and 1/5
            return new Variable(_cholesky.LogDeterminant, _a.Tape, d => _a.AddDerivatives(Inverse, d));
        }
    }

    /// <summary>$L$, with zeros above the diagonal.</summary>
    public VariableMatrix Lower
    {
        get
        {
            return _lower ??= new VariableMatrix(_cholesky.Lower, _a.Tape, d =>
            {
                // A = L * L^T, so a small change gives dA = dL * L^T + L * dL^T. With W = L^-1,
                // W * dA * W^T = W * dL + (W * dL)^T, a lower triangle and its mirror image, which share the diagonal
                // so dL = L * half(W * dA * W^T), where half keeps the lower triangle, and half of the diagonal
                // backwards that is W^T * half(L^T * D) * W (Murray, 2016)
                // for l = root(a) it is (l * d / 2) / l^2 = d / (2l)
                var half = _cholesky.Lower.Transpose() * d;
                for (var i = 0; i < half.Rows; i++)
                {
                    half[i, i] /= 2;
                    half.WritableRow(i)[(i + 1)..].Clear();
                }

                _a.AddDerivatives(Symmetric(InverseLower.Transpose() * half * InverseLower));
            });
        }
    }

    private Matrix<double> Inverse => _inverse ??= _cholesky.Inverse();

    private Matrix<double> InverseLower => _inverseLower ??= _cholesky.InverseLower();

    /// <summary>Finds $x$ where $Ax = b$.</summary>
    public VariableVector Solve(VariableVector b)
    {
        CheckFinite(b.Values.AsSpan(), nameof(b));
        var x = _cholesky.Solve(b.Values.AsSpan());

        return new VariableVector(x, Tape.Shared(_a.Tape, b.Tape), d =>
        {
            // a small change gives dA * x + A * dx = db, so dx = A^-1 * (db - dA * x)
            // the result changes by d . dx = e . (db - dA * x), where e = A^-1 * d
            // so b_i gets e_i, and a_{i,j} gets -e_i * x_j. For 6 / 2 = 3 and d = 1, b gets 1/2 and a gets -3/2
            // solving keeps more digits than the inverse, but it refuses a NaN, which has to pass here
            var e = TensorPrimitives.IsFiniteAll(d.AsSpan()) ? _cholesky.Solve(d.AsSpan()) : Inverse * d;
            b.AddDerivatives(e.AsSpan());
            if (_a.Tape is not null) _a.AddDerivatives(Symmetric(e.OuterProduct(x)), -1);
        });
    }

    /// <summary>Finds $Z$ where $LZ = B$, with one right-hand side in each column of $B$.</summary>
    public VariableMatrix SolveLower(VariableMatrix b)
    {
        CheckFinite(b.Values, nameof(b));
        var lower = Lower;
        var z = _cholesky.SolveLower(b.Values);

        return new VariableMatrix(z, Tape.Shared(lower.Tape, b.Tape), d =>
        {
            // as in Solve, but L is not symmetric: with E = L^-T * D, B gets E and L gets -E * Z^T
            var e = InverseLower.Transpose() * d;
            b.AddDerivatives(e);
            if (lower.Tape is not null) lower.AddDerivatives(e * z.Transpose(), -1);
        });
    }

    private static void CheckFinite(Matrix<double> matrix, string name)
    {
        for (var i = 0; i < matrix.Rows; i++) CheckFinite(matrix.Row(i), name);
    }

    private static void CheckFinite(ReadOnlySpan<double> entries, string name)
    {
        // a step that is too long can make an entry infinite, so this is no mistake in the arguments
        if (!TensorPrimitives.IsFiniteAll(entries))
            throw new CalculationException($"{name} has an entry that is not finite, so there is no answer");
    }
}
