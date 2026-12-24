using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Calculus;

/// <summary>
/// The gradient $\nabla f$ of a function: its partial derivative $\partial f / \partial x_i$ with respect to each
/// input, found by automatic differentiation.
/// </summary>
public static class Gradient
{
    /// <summary>
    /// The value and the exact gradient of $f$ at a point, by forward mode. Choose this for up to about 10 inputs, as
    /// $f$ runs once for each input and keeps nothing in memory.
    /// </summary>
    /// <remarks>
    /// For an optimiser, pass <c>p => Gradient.At(f, p)</c>. Where $f$ has no finite value or derivative, the result is
    /// usually not finite either, with the limits that Dual describes. This does not throw, so that Bfgs can try a
    /// shorter step.
    /// </remarks>
    public static Evaluation<double> At(Func<Vector<Dual>, Dual> f, ReadOnlySpan<double> point)
    {
        ArgumentNullException.ThrowIfNull(f);
        if (point.Length == 0) throw new ArgumentException("At least one value is required", nameof(point));

        var at = Vector<double>.From(point);
        var value = 0.0;
        var gradient = new Vector<double>(point.Length);

        // a Dual follows one input at a time. For x * y at (3, 4), let x change and hold y constant: (3, 1) * (4, 0)
        // has derivative 4. Then hold x constant: (3, 0) * (4, 1) has derivative 3. The gradient is (4, 3)
        for (var i = 0; i < point.Length; i++)
        {
            var result = f(Follow(at, i));

            value = result.Value; // the same in every run
            gradient[i] = result.Derivative;
        }

        return new Evaluation<double>(value, gradient);
    }

    /// <summary>
    /// The same by reverse mode, also called backpropagation. Choose this for many inputs, as $f$ runs once however
    /// many there are, and then the calculation is followed back once.
    /// </summary>
    /// <remarks>
    /// Write $f$ with whole vectors and matrices. In a loop over single numbers each one is a step to keep in memory,
    /// and At is faster for up to about 50 inputs. Where a value or a derivative is not finite, this does not throw
    /// either.
    /// </remarks>
    /// <example>
    /// <code>
    /// // least squares, where x is a Matrix with a row for each reading, and y a Vector
    /// Variable Loss(VariableVector w)
    /// {
    ///     var errors = x * w - y;
    ///     return errors.Dot(errors);
    /// }
    /// var fit = new Bfgs&lt;double&gt;(1e-6, 200).Minimize(w => Gradient.ByReverseMode(Loss, w), start);
    /// </code>
    /// </example>
    /// <exception cref="InvalidOperationException">
    /// A variable is used outside the call that it belongs to, or on another thread.
    /// </exception>
    public static Evaluation<double> ByReverseMode(Func<VariableVector, Variable> f, ReadOnlySpan<double> point)
    {
        ArgumentNullException.ThrowIfNull(f);
        if (point.Length == 0) throw new ArgumentException("At least one value is required", nameof(point));

        // take f = x * y + sin(x) at (0, 3). Forwards, the steps are a = x * y = 0, b = sin(x) = 0 and f = a + b = 0
        // backwards, ask how fast f changes with each of them, beginning with 1 for f itself:
        //   f = a + b    a and b get 1 each
        //   b = sin(x)   x gets 1 * cos(0) = 1
        //   a = x * y    x gets 1 * y = 3 as well, and y gets 1 * x = 0
        // x was used twice, and what it gets adds up. So the gradient is (4, 0), from one way back for all inputs
        var tape = new Tape();
        try
        {
            var inputs = new VariableVector(Vector<double>.From(point), tape, passBack: null);
            var value = RunForwards(f, inputs, tape);
            tape.PassBack();

            return new Evaluation<double>(value, inputs.Derivatives);
        }
        finally
        {
            tape.Finish();
        }
    }

    /// <summary>Records the steps of f, and gives its result the derivative 1. Returns the value.</summary>
    private static double RunForwards(Func<VariableVector, Variable> f, VariableVector inputs, Tape tape)
    {
        // on its own, because the result holds every step, and none could be freed on the way back beside it
        var result = f(inputs);
        Tape.Shared(result.Tape, tape); // throws if the result is from another call
        result.AddDerivative(1);

        return result.Value;
    }

    /// <summary>The point as dual numbers that follow one input: it has the derivative 1, and the others 0.</summary>
    internal static Vector<Dual> Follow(Vector<double> point, int input) =>
        Vector<Dual>.Create(point.Length, i => new Dual(point[i], i == input ? 1 : 0));
}
