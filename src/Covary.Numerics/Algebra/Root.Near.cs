using System.Numerics.Tensors;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Algebra;

// the root of several equations at once
public static partial class Root
{
    // a good start needs 5 to 20. Where curves only touch it takes about 30, as each step only halves the error
    private const int MostSteps = 100;

    /// <summary>
    /// Solves several equations in as many unknowns by Newton's method: finds an $x$ where every value of $f$ is 0. For
    /// $x^2 + y^2 = 4$ and $y = e^x$, let $f$ return $x^2 + y^2 - 4$ and $y - e^x$.
    /// </summary>
    /// <remarks>
    /// If there are several roots, this finds the one that the steps from initial lead to, often but not always the
    /// nearest. An error does not prove that there is no root, so try other initial values. With $n$ unknowns, each
    /// step runs $f$ at least $n + 2$ times.
    /// <para>
    /// Where curves only touch, as $y = x^2$ and $y = 0$ do, expect about 8 digits, and a gap below about $10^{-13}$ of
    /// the terms can count as touching. A function that only tends to 0 can round to it: $1 - \tanh(x)$ is exactly 0
    /// from about 20, and that counts as a root.
    /// </para>
    /// <para>
    /// From 0, rounding inside $f$ can hide a root at 0, and then this throws: <c>0.6 + 0.3 - 0.9</c> is
    /// $-10^{-16}$ in doubles.
    /// Start away from 0, where the terms with $x$ are about as large as the other numbers in $f$.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The steps from initial lead to no root, or to a point where $f$ or its derivatives are not finite.
    /// </exception>
    public static Vector<double> Near(Func<Vector<Dual>, Vector<Dual>> f, ReadOnlySpan<double> initial)
    {
        ArgumentNullException.ThrowIfNull(f);
        CheckValues(initial, nameof(initial));

        var start = Vector<double>.From(initial);
        var x = start;
        for (var count = 0; count < MostSteps; count++)
        {
            var values = ValuesAt(f, x);
            if (!values.AsSpan().ContainsAnyExcept(0)) return x;

            // Newton's method: near x, f(x + step) is close to f(x) + J * step, where J is the Jacobian
            // that is 0 if J * step = -f(x). For x^2 - 2 at 1.5 it says 3 * step = -0.25, so x becomes 1.41667
            var jacobian = Jacobian.At(f, x);
            var step = NewtonStep(jacobian, values, x);

            var closer = StepCloser(f, x, step, values, TermSizes(jacobian, Sizes(x, start)));
            if (closer is null) break;

            x = closer;
        }

        if (IsRoot(f, x, start)) return x;

        var hidden = start.AsSpan().Contains(0) ? ", or is one that rounding hides from a start at 0" : "";
        throw NotFound($"The steps end at {x}, which is not a root{hidden}");
    }

    /// <summary>The size of each unknown, or a millionth of its initial value if larger, as a root can be 0.</summary>
    private static Vector<double> Sizes(Vector<double> x, Vector<double> initial) =>
        Vector<double>.Create(x.Length, j => Math.Max(Math.Abs(x[j]), 1e-6 * Math.Abs(initial[j])));

    /// <summary>Solves J * step = -f(x).</summary>
    private static Vector<double> NewtonStep(Matrix<double> jacobian, Vector<double> values, Vector<double> x)
    {
        // a sum is not finite if one of its terms is not
        var sum = TensorPrimitives.Sum(values.AsSpan()) + TensorPrimitives.Sum(TermSizes(jacobian, x).AsSpan());
        if (!double.IsFinite(sum)) throw NotFound($"f or its derivatives are not finite at {x}");

        try
        {
            // a step only has to bring f closer to 0, and the search checks that. So it can be uncertain
            return Lu<double>.Factorize(jacobian).SolveUnchecked(-values);
        }
        catch (CalculationException error)
        {
            throw NotFound($"The Jacobian of f is singular at {x}, so there is no Newton step", error);
        }
    }

    /// <summary>Tries the whole step, then half of it, and so on. Returns null if none brings f closer to 0.</summary>
    private static Vector<double>? StepCloser(Func<Vector<Dual>, Vector<Dual>> f,
        Vector<double> x, Vector<double> step, Vector<double> values, Vector<double> terms)
    {
        // divide each equation by the size of its terms, so that its units do not matter
        // an equation whose unknowns are all 0, and started at 0, has no size, so use it as it is
        double DistanceFromZero(Vector<double> v) =>
            Vector<double>.Create(v.Length, i => v[i] / (terms[i] == 0 ? 1 : terms[i])).Norm;

        for (var length = 1.0; length > 0; length /= 2)
        {
            var trial = x + length * step;
            if (trial.AsSpan().SequenceEqual(x.AsSpan())) break; // too short to move x at all

            // where f has no value the distance is NaN or infinite, so a shorter step comes next
            if (DistanceFromZero(ValuesAt(f, trial)) < DistanceFromZero(values)) return trial;
        }

        return null;
    }

    /// <summary>Whether x, where the steps end, is a root.</summary>
    private static bool IsRoot(Func<Vector<Dual>, Vector<Dual>> f, Vector<double> x, Vector<double> initial)
    {
        // near a root the next step is tiny, but near a pole it is too: tan(pi / 2) is 1.6e16 in doubles, and its
        // derivative is 2.7e32. A short way off, the derivative at a root is the same, and at a pole far smaller
        //
        // each unknown moves by a share of its own, because x - y stays the same if both move together
        // with cosines, no combination such as x - 2y or x + y - z stays the same
        var sizes = Sizes(x, initial);
        var nearby = Vector<double>.Create(x.Length, j => x[j] + 1e-6 * (3 + Math.Cos(j + 1)) / 4 * sizes[j]);
        var jacobian = Jacobian.At(f, nearby);
        var step = NewtonStep(jacobian, ValuesAt(f, x), nearby);

        // compare the terms in each equation, as the unknowns can have different units
        var (moved, terms) = (TermSizes(jacobian, step), TermSizes(jacobian, sizes));
        return Enumerable.Range(0, x.Length).All(i => moved[i] <= 1e-7 * terms[i]);
    }

    /// <summary>The value of each equation at x.</summary>
    private static Vector<double> ValuesAt(Func<Vector<Dual>, Vector<Dual>> f, Vector<double> x)
    {
        var values = Jacobian.ValueAt(f, x);
        if (values.Length != x.Length)
            throw new ArgumentException(
                $"f has {values.Length} values for {x.Length} unknowns, but must have one for each", nameof(f));

        return values;
    }

    /// <summary>The size of the terms in each equation of J * v, which is sum_j(|J_{i,j} * v_j|).</summary>
    private static Vector<double> TermSizes(Matrix<double> jacobian, Vector<double> v) =>
        Vector<double>.Create(jacobian.Rows, i =>
            TensorPrimitives.SumOfMagnitudes(Vector<double>.From(jacobian.Row(i)).PointwiseMultiply(v).AsSpan()));

    private static CalculationException NotFound(string reason, Exception? innerException = null) =>
        new($"{reason}. There may be no root near there, so try other initial values", innerException);
}
