using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Calculus;

/// <summary>
/// A number that remembers how it was made, as a node of a computational graph, so that Gradient.ByReverseMode can go
/// back over the calculation and find its derivatives.
/// </summary>
/// <remarks>
/// A double turns into a constant by itself. Comparisons look at the values, so the result has the derivatives of the
/// branch it takes. For a function that is missing here, write it with Dual and use Map.
/// <para>
/// Each operation is a step to remember, so for many numbers use the operations of VariableVector and not a loop.
/// </para>
/// </remarks>
public sealed class Variable : ITapeStep
{
    private readonly Action<double>? _passBack;
    private double? _derivative; // of the result by this number. Null if the result does not depend on it

    internal Variable(double value, Tape? tape, Action<double>? passBack)
    {
        Value = value;
        Tape = tape;
        _passBack = passBack;
        tape?.Add(this);
    }

    // not public: p[0].Value * p[1] would lose a derivative without a word
    internal double Value { get; }

    /// <summary>Null for a constant.</summary>
    internal Tape? Tape { get; }

    /// <summary>A constant, which needs no derivative.</summary>
    public static implicit operator Variable(double constant) => new(constant, null, null);

    /// <summary>
    /// Adds what one use of this number gives. The derivative of the result by it is the sum over all its uses.
    /// </summary>
    internal void AddDerivative(double derivative)
    {
        if (Tape is not null) _derivative = (_derivative ?? 0) + derivative;
    }

    void ITapeStep.PassBack()
    {
        if (_derivative is { } derivative) _passBack?.Invoke(derivative);
    }

    // ----- arithmetic ------

    // in each rule, d is the derivative of the result by z, the number that is made here. By the chain rule, a gets d
    // times the derivative of z by a

    /// <summary>The sum, $a + b$.</summary>
    public static Variable operator +(Variable a, Variable b) =>
        new(a.Value + b.Value, Tape.Shared(a.Tape, b.Tape), d =>
        {
            a.AddDerivative(d);
            b.AddDerivative(d);
        });

    /// <summary>The difference, $a - b$.</summary>
    public static Variable operator -(Variable a, Variable b) => a + -b;

    /// <summary>The number with its sign changed.</summary>
    public static Variable operator -(Variable x) => new(-x.Value, x.Tape, d => x.AddDerivative(-d));

    /// <summary>The product, $ab$.</summary>
    public static Variable operator *(Variable a, Variable b) =>
        new(a.Value * b.Value, Tape.Shared(a.Tape, b.Tape), d =>
        {
            // z = a * b at (3, 4) changes 4 times as fast as a, and 3 times as fast as b
            a.AddDerivative(d * b.Value);
            b.AddDerivative(d * a.Value);
        });

    /// <summary>The quotient, $a / b$.</summary>
    public static Variable operator /(Variable a, Variable b)
    {
        var quotient = a.Value / b.Value;

        return new Variable(quotient, Tape.Shared(a.Tape, b.Tape), d =>
        {
            // a / b has the derivatives 1 / b and -a / b^2
            a.AddDerivative(d / b.Value);
            b.AddDerivative(-d * quotient / b.Value);
        });
    }

    /// <summary>The number plus every entry.</summary>
    public static VariableVector operator +(Variable number, Vector<double> v) => number + (VariableVector)v;

    /// <summary>The number plus every entry.</summary>
    public static VariableVector operator +(Vector<double> v, Variable number) => number + (VariableVector)v;

    /// <summary>The number minus every entry.</summary>
    public static VariableVector operator -(Variable number, Vector<double> v) => number - (VariableVector)v;

    /// <summary>Every entry minus the number.</summary>
    public static VariableVector operator -(Vector<double> v, Variable number) => (VariableVector)v - number;

    /// <summary>Every entry times the number.</summary>
    public static VariableVector operator *(Variable number, Vector<double> v) => number * (VariableVector)v;

    /// <summary>Every entry times the number.</summary>
    public static VariableVector operator *(Vector<double> v, Variable number) => number * (VariableVector)v;

    /// <summary>Every entry divided by the number.</summary>
    public static VariableVector operator /(Vector<double> v, Variable number) => (VariableVector)v / number;

    /// <summary>Every entry times the number.</summary>
    public static VariableMatrix operator *(Variable number, Matrix<double> a) => number * (VariableMatrix)a;

    /// <summary>Every entry times the number.</summary>
    public static VariableMatrix operator *(Matrix<double> a, Variable number) => number * (VariableMatrix)a;

    /// <summary>Every entry divided by the number.</summary>
    public static VariableMatrix operator /(Matrix<double> a, Variable number) => (VariableMatrix)a / number;

    // ----- functions ------

    /// <summary>$f$ of this number, for any function written with Dual, which finds its derivative.</summary>
    /// <remarks>
    /// Inside $f$, <c>x.Value</c> is a plain number, so whatever is made from it counts as a constant.
    /// </remarks>
    public Variable Map(Func<Dual, Dual> f)
    {
        ArgumentNullException.ThrowIfNull(f);
        var y = f(new Dual(Value, 1));

        return new Variable(y.Value, Tape, d => AddDerivative(d * y.Derivative));
    }

    /// <inheritdoc cref="Dual.Abs" />
    public static Variable Abs(Variable x) => x.Map(Dual.Abs);

    /// <summary>The larger of $a$ and $b$. If they are equal, the derivative is halfway between theirs.</summary>
    public static Variable Max(Variable a, Variable b)
    {
        if (a == b) return a / 2 + b / 2;

        return a > b || double.IsNaN(a.Value) ? a : b;
    }

    /// <summary>The smaller of $a$ and $b$. If they are equal, the derivative is halfway between theirs.</summary>
    public static Variable Min(Variable a, Variable b) => -Max(-a, -b);

    /// <summary>At 0 the derivative is infinite.</summary>
    public static Variable Sqrt(Variable x) => x.Map(Dual.Sqrt);

    /// <summary>$x$ to a power that is a constant.</summary>
    public static Variable Pow(Variable x, double power) => x.Map(value => Dual.Pow(value, power));

    /// <inheritdoc cref="Dual.Exp" />
    public static Variable Exp(Variable x) => x.Map(Dual.Exp);

    /// <inheritdoc cref="Dual.Log" />
    public static Variable Log(Variable x) => x.Map(Dual.Log);

    /// <summary>The sine of $x$.</summary>
    /// <param name="x">The angle in radians.</param>
    public static Variable Sin(Variable x) => x.Map(Dual.Sin);

    /// <summary>The cosine of $x$.</summary>
    /// <inheritdoc cref="Sin" path="/param" />
    public static Variable Cos(Variable x) => x.Map(Dual.Cos);

    /// <summary>The tangent of $x$.</summary>
    /// <inheritdoc cref="Sin" path="/param" />
    public static Variable Tan(Variable x) => x.Map(Dual.Tan);

    /// <inheritdoc cref="Dual.Tanh" />
    public static Variable Tanh(Variable x) => x.Map(Dual.Tanh);

    // ----- comparisons ------

    /// <summary>Whether $a = b$.</summary>
    public static bool operator ==(Variable a, Variable b) => a.Value == b.Value;

    /// <summary>Whether $a \ne b$.</summary>
    public static bool operator !=(Variable a, Variable b) => a.Value != b.Value;

    /// <summary>Whether $a &lt; b$.</summary>
    public static bool operator <(Variable a, Variable b) => a.Value < b.Value;

    /// <summary>Whether $a > b$.</summary>
    public static bool operator >(Variable a, Variable b) => a.Value > b.Value;

    /// <summary>Whether $a \le b$.</summary>
    public static bool operator <=(Variable a, Variable b) => a.Value <= b.Value;

    /// <summary>Whether $a \ge b$.</summary>
    public static bool operator >=(Variable a, Variable b) => a.Value >= b.Value;

    /// <summary>Compares the values, like the operators.</summary>
    public override bool Equals(object? obj) => obj is Variable other && Value.Equals(other.Value);

    /// <summary>The hash code of the value.</summary>
    public override int GetHashCode() => Value.GetHashCode();

    /// <summary>The value.</summary>
    public override string ToString() => $"{Value}";
}
