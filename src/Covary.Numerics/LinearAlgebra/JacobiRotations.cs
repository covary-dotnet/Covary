using System.Numerics;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// The steps SymmetricEigen, HermitianEigen and Svd share: rotating two axes in the plane they span, and repeating that
/// for every pair. Each axis is a row of a matrix.
/// </summary>
internal static class JacobiRotations
{
    // no matrix needed more than 2 for each row, in a search for bad ones with up to 300 rows
    private const int MaxSweepsPerRow = 10;

    /// <summary>
    /// Goes through every pair of axes, p and q, until none of them needs a rotation any more. The function rotates a
    /// pair, or returns false if that pair needs nothing.
    /// </summary>
    public static void RotateEveryPair(int count, Func<int, int, bool> rotateIfNeeded)
    {
        // a later rotation can undo part of an earlier one, so one sweep through the pairs is not enough
        var anyRotated = count > 1;
        for (var sweeps = 0; anyRotated; sweeps++)
        {
            if (sweeps == MaxSweepsPerRow * count)
                throw new CalculationException($"The rotations did not converge in {sweeps} sweeps");

            anyRotated = false;
            for (var p = 0; p < count; p++)
            {
                for (var q = p + 1; q < count; q++)
                {
                    anyRotated |= rotateIfNeeded(p, q);
                }
            }
        }
    }

    /// <summary>
    /// Finds the rotation that makes entry (p, q) of a symmetric matrix equal to 0, from the entries (p, p), (q, q) and
    /// (p, q). Returns the cosine and sine of its angle, which is positive in the direction from axis q to axis p.
    /// </summary>
    public static (T C, T S) FindRotation<T>(T pp, T qq, T pq) where T : IFloatingPointIeee754<T>
    {
        // with c = cos(angle) and s = sin(angle), axis_p becomes c * axis_p - s * axis_q, and axis_q becomes
        // s * axis_p + c * axis_q. Multiplied out, the new entry (p, q) is c * s * (pp - qq) + (c^2 - s^2) * pq
        // c * s = sin(2 * angle) / 2 and c^2 - s^2 = cos(2 * angle), so it is 0 if tan(2 * angle) = 2 * pq / (qq - pp)
        // if pp = qq that is infinite, and Atan gives 90 or -90 degrees, so the angle is 45 or -45
        var two = T.CreateChecked(2);
        var angle = T.Atan(two * pq / (qq - pp)) / two;
        var (s, c) = T.SinCos(angle);

        return (c, s);
    }

    public static void RotateRows<T>(Matrix<T> matrix, int p, int q, T c, T s) where T : INumberBase<T> =>
        Entries.Rotate(matrix.WritableRow(p), matrix.WritableRow(q), c, s);

    public static void RotateColumns<T>(Matrix<T> matrix, int p, int q, T c, T s) where T : INumberBase<T>
    {
        for (var k = 0; k < matrix.Rows; k++)
        {
            var row = matrix.WritableRow(k);
            (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
        }
    }
}
