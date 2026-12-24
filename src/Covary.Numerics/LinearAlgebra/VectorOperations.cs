using System.ComponentModel;
using System.Numerics;
using System.Numerics.Tensors;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// The norm (length) $\lVert v \rVert$ of a vector, and the inner product $\sum_i \overline{v_i} w_i$ of two complex
/// vectors.
/// </summary>
public static class VectorOperations
{
    extension<T>(Vector<T> vector) where T : IFloatingPointIeee754<T>
    {
        /// <summary>The sum of the squares, $\sum_i v_i^2$.</summary>
        public T SquaredNorm => vector.Dot(vector);

        /// <summary>The Euclidean or L2 norm, $\sqrt{\sum_i v_i^2}$.</summary>
        public T Norm
        {
            get
            {
                var squared = vector.SquaredNorm;
                if (T.IsNormal(squared)) return T.Sqrt(squared);

                // the vector is 0, or its squares do not fit in T. For a double, 1e200^2 is infinite and 1e-200^2 is 0
                var largest = vector.Length == 0 ? T.Zero : T.Abs(TensorPrimitives.MaxMagnitude(vector.AsSpan()));
                if (largest == T.Zero || !T.IsFinite(largest)) return largest;

                // so divide by the largest entry first. The squares are then at most 1, and one of them is 1
                return largest * T.Sqrt((vector / largest).SquaredNorm);
            }
        }
    }

    extension(Vector<Complex> vector)
    {
        /// <summary>The sum of the squared magnitudes, $\sum_i |v_i|^2$.</summary>
        public double SquaredNorm => vector.InnerProduct(vector).Real;

        /// <summary>The Euclidean or L2 norm, $\sqrt{\sum_i |v_i|^2}$.</summary>
        public double Norm
        {
            get
            {
                var norm = 0.0;
                foreach (var value in vector.AsSpan())
                {
                    // hypot(a, b) = root(a^2 + b^2), worked out so that the squares cannot overflow
                    norm = double.Hypot(norm, value.Magnitude);
                }

                return norm;
            }
        }

        /// <summary>
        /// The inner product $\sum_i \overline{v_i} w_i$ of this vector $v$ and another, $w$. Some books conjugate the
        /// second instead.
        /// </summary>
        public Complex InnerProduct(Vector<Complex> other)
        {
            vector.CheckSameLength(other);

            // conjugate(z) * z = |z|^2, so a vector with itself gives its squared norm
            // without the conjugate, [1, i] would give 1 + i^2 = 0
            var sum = Complex.Zero;
            for (var i = 0; i < vector.Length; i++)
            {
                sum += Complex.Conjugate(vector[i]) * other[i];
            }

            return sum;
        }
    }

    /// <summary>What <c>Vector&lt;double&gt; v = [1, 2]</c> calls. It does the same as <c>Vector.From</c>.</summary>
    [EditorBrowsable(EditorBrowsableState.Never)]
    public static Vector<T> CreateVector<T>(ReadOnlySpan<T> values) where T : INumberBase<T> => Vector<T>.From(values);
}
