using static Covary.Numerics.ValueChecks;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Algebra;

/// <summary>
/// A polynomial $a_0 + a_1 x + \dots + a_n x^n$, written with the constant first: <c>new Polynomial(6, -5, 1)</c> is
/// $6 - 5x + x^2$.
/// </summary>
/// <remarks>
/// To fit one to points, use Qr with a row $[1, x, x^2]$ for each point. If $x$ is far from 0, as with years, subtract
/// the middle of the range from it first.
/// </remarks>
public sealed class Polynomial
{
    // entry i belongs to x^i. The last one is not 0, except in the zero polynomial, which is [0]
    private readonly double[] _coefficients;

    /// <param name="coefficients">
    /// The constant, then the numbers in front of $x$, $x^2$ and so on. Write 0 for a power that is missing. The values
    /// are copied, without any zeros at the end.
    /// </param>
    public Polynomial(params ReadOnlySpan<double> coefficients)
    {
        if (coefficients.IsEmpty)
            throw new ArgumentException("A polynomial needs at least one coefficient", nameof(coefficients));
        CheckFinite(coefficients, nameof(coefficients));

        // 3 + 2x + 0x^2 is only a line
        var degree = coefficients.Length - 1;
        while (degree > 0 && coefficients[degree] == 0) degree--;

        _coefficients = coefficients[..(degree + 1)].ToArray();
    }

    /// <summary>The number in front of each power, so <c>Coefficients[2]</c> belongs to $x^2$.</summary>
    public ReadOnlySpan<double> Coefficients => _coefficients;

    /// <summary>The highest power. It is 0 for a constant, including 0 itself.</summary>
    public int Degree => _coefficients.Length - 1;

    /// <summary>
    /// A number is a constant polynomial, so <c>2 * p</c> works, and <c>(p - 3).RealRoots()</c> is where $p$ reaches 3.
    /// </summary>
    public static implicit operator Polynomial(double value) => new(value);

    /// <summary>The value at $x$.</summary>
    public double At(double x)
    {
        // Horner's method takes out one x at a time, so that no power is needed:
        // 6 - 5x + x^2 = 6 + x * (-5 + x * 1)
        var value = 0.0;
        for (var power = Degree; power >= 0; power--)
        {
            value = value * x + _coefficients[power];
        }

        return value;
    }

    // ----- arithmetic ------

    /// <summary>The sum, $a(x) + b(x)$.</summary>
    public static Polynomial operator +(Polynomial a, Polynomial b)
    {
        // add the coefficients that belong to the same power
        var (longer, shorter) = a.Degree > b.Degree ? (a, b) : (b, a);
        var sum = longer._coefficients.ToArray();
        for (var power = 0; power <= shorter.Degree; power++)
        {
            sum[power] += shorter._coefficients[power];
        }

        return new Polynomial(sum);
    }

    /// <summary>Every coefficient with its sign changed.</summary>
    public static Polynomial operator -(Polynomial value) => -1 * value;

    /// <summary>The difference, $a(x) - b(x)$.</summary>
    public static Polynomial operator -(Polynomial a, Polynomial b) => a + -b;

    /// <summary>The product, $a(x)\,b(x)$.</summary>
    public static Polynomial operator *(Polynomial a, Polynomial b)
    {
        // multiply every term of a by every term of b. The powers add up, because x^i * x^j = x^(i + j):
        // (x - 2) * (x - 3) = x^2 - 3x - 2x + 6
        var product = new double[a.Degree + b.Degree + 1];
        for (var i = 0; i <= a.Degree; i++)
        {
            for (var j = 0; j <= b.Degree; j++)
            {
                product[i + j] += a._coefficients[i] * b._coefficients[j];
            }
        }

        return new Polynomial(product);
    }

    // ----- calculus ------

    /// <summary>The derivative, which gives the slope at each $x$.</summary>
    public Polynomial Derivative()
    {
        if (Degree == 0) return 0;

        // the derivative of x^i is i * x^(i - 1), so each coefficient moves down one power
        var derivative = new double[Degree];
        for (var power = 1; power <= Degree; power++)
        {
            derivative[power - 1] = power * _coefficients[power];
        }

        return new Polynomial(derivative);
    }

    /// <summary>
    /// The definite integral, which is the exact area between the curve and the $x$ axis. Area below the axis counts as
    /// negative.
    /// </summary>
    public double Integral(double from, double to)
    {
        CheckFinite(from, nameof(from));
        CheckFinite(to, nameof(to));

        // x^(i + 1) / (i + 1) has the derivative x^i, so it is the antiderivative. The area is how much that changes:
        // x^2 from 1 to 2 is 2^3 / 3 - 1^3 / 3 = 7/3
        var coefficients = new double[Degree + 2];
        for (var power = 0; power <= Degree; power++)
        {
            coefficients[power + 1] = _coefficients[power] / (power + 1);
        }

        var antiderivative = new Polynomial(coefficients);
        return antiderivative.At(to) - antiderivative.At(from);
    }

    // ----- roots ------

    /// <summary>
    /// Finds every real $x$ where the polynomial is 0, smallest first. A repeated root is listed once, so $(x - 1)^2$
    /// gives 1, and $x^2 + 1$ gives an empty array. <see cref="ComplexRoots"/> finds the others too.
    /// </summary>
    /// <remarks>
    /// A high degree loses digits: $(x - 1)(x - 2) \dots (x - 15)$ keeps 6 of them. This throws where rounding could
    /// change a root by more than 1%, as from $(x - 19)$ on. Then use
    /// <see cref="Root.Between(Func{double, double}, double, double)"/> on the curve in another form, such as a
    /// product, or <c>OrthogonalPolynomial.Chebyshev</c> in place of its coefficients.
    /// <para>
    /// Two roots can come back as one if they are within about a millionth of each other, and three if they are within
    /// about 1 in 10,000. For more of them, or a high degree, it can be 1%.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// This is the zero polynomial, where every $x$ is a root. Or rounding could change a root by more than 1%, and
    /// hide others close by, as with $(x - 1)^7$.
    /// </exception>
    public double[] RealRoots()
    {
        var (zeros, rest) = ScaledForRoots().WithoutZeros();

        var found = rest.UncheckedRoots();
        for (var i = 0; i < found.Length; i++)
        {
            rest.CheckDigits(found[i], i > 0 ? found[i - 1] : double.NegativeInfinity);
            rest.CheckDigits(found[i], i < found.Length - 1 ? found[i + 1] : double.PositiveInfinity);
        }

        // where rounding hides the curve all the way from one to the next, they are one root
        var others = found.Where((root, i) => i == 0 || rest.SignAt((found[i - 1] + root) / 2) != 0);

        return zeros == 0 ? [.. others] : [.. others.Append(0).Order()];
    }

    /// <summary>
    /// Finds all the roots, real and complex, in order of their real parts. A repeated root is listed each time, so
    /// there are as many as the degree: $(x - 1)^2$ gives 1 and 1, and $x^2 + 1$ gives $-i$ and $i$.
    /// </summary>
    /// <remarks>
    /// Use <see cref="RealRoots"/> for only the real ones, each listed once. Here a real root has an imaginary part of
    /// exactly 0, and the others are exact conjugate pairs. Above degree 2, a root that occurs $m$ times comes back as
    /// $m$ nearby numbers with about $16 / m$ right digits, and fewer beside other close roots, or at a high degree.
    /// $(x - 4)^6 (x - 5)^6$ leaves 1. Some of them can be complex.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// This is the zero polynomial, where every $x$ is a root. Or rounding could move a root by a third of its size or
    /// more, as with $(x - 1)^{11}$ and $(x - 1)(x - 2) \dots (x - 19)$. From a root that occurs 3 times on, this can
    /// throw although 1 to 3 digits are right, but rarely. Or the powers of a root could be too large for a double.
    /// </exception>
    public Complex[] ComplexRoots()
    {
        var (zeros, rest) = ScaledForRoots().WithoutZeros();

        Complex[] others = rest.Degree switch
        {
            0 => [],
            2 => rest.ComplexQuadraticRoots(),
            _ => AberthMethod.Roots(rest)
        };

        // -0 + 0 is 0, so nothing prints as "-0"
        return Enumerable.Repeat(Complex.Zero, zeros)
            .Concat(others.Select(root => root + Complex.Zero))
            .OrderBy(root => root.Real)
            .ThenBy(root => root.Imaginary)
            .ToArray();
    }

    /// <summary>A polynomial with the same roots, and a largest coefficient close to 1.</summary>
    private Polynomial ScaledForRoots()
    {
        if (Degree == 0 && _coefficients[0] == 0)
            throw new CalculationException("Every x is a root of the zero polynomial");

        // 2p has the same roots as p, so bring the largest coefficient close to 1, and no square below can overflow
        // each derivative does this again, or its coefficients would grow like degree! (1 * 2 * 3 * ...)
        // a power of 2 only changes the exponent of a double, so this does not round
        var exponent = _coefficients.Max(Math.ILogB);
        return new Polynomial([.. _coefficients.Select(value => Math.ScaleB(value, -exponent))]);
    }

    /// <summary>How many times 0 is a root, and the polynomial divided by x that often.</summary>
    private (int Zeros, Polynomial Quotient) WithoutZeros()
    {
        // -3x^2 + x^3 = x^2 * (x - 3) has the root 0 twice, and x - 3 has the others. Bisection can miss the 0 and
        // stop beside it, where x is so small that the curve rounds to 0
        var zeros = _coefficients.TakeWhile(value => value == 0).Count();

        return (zeros, new Polynomial(_coefficients.AsSpan(zeros)));
    }

    /// <summary>
    /// The roots of a scaled polynomial, and every turning point where rounding hides the sign.
    /// </summary>
    private double[] UncheckedRoots() => Degree switch
    {
        0 => [],
        1 => [-_coefficients[0] / _coefficients[1]],
        2 => QuadraticRoots(),
        _ => RootsBetweenTurningPoints()
    };

    private double[] QuadraticRoots()
    {
        // divide a * x^2 + b * x + c = 0 by a and complete the square, so that x appears once:
        // (x + b / (2a))^2 = (b^2 - 4ac) / (4a^2), so x = (-b +- root(b^2 - 4ac)) / (2a)
        var (c, b, a) = (_coefficients[0], _coefficients[1], _coefficients[2]);
        var discriminant = b * b - 4 * a * c;

        // for a repeated root b^2 = 4ac. Each side has three roundings of half an epsilon, which is 3 in all
        if (Math.Abs(discriminant) <= 3 * Rounding.MachineEpsilon<double>() * b * b) return [-b / (2 * a)];
        if (discriminant < 0) return [];

        // for x^2 + 1e8x + 1, -b + root(...) subtracts two nearly equal numbers and gives -7.5e-9 instead of -1e-8
        // so add numbers of the same sign to get one root, and use that the two roots multiply to c / a
        var sum = -(b + Math.CopySign(Math.Sqrt(discriminant), b)) / 2;
        var (first, second) = (sum / a, c / sum);

        return first < second ? [first, second] : [second, first];
    }

    private Complex[] ComplexQuadraticRoots()
    {
        var real = QuadraticRoots();
        if (real.Length > 0) return [real[0], real[^1]];

        // the square root of a negative discriminant is i * root(4ac - b^2)
        var (c, b, a) = (_coefficients[0], _coefficients[1], _coefficients[2]);
        var root = new Complex(-b, Math.Sqrt(4 * a * c - b * b)) / (2 * a);

        return [root, Complex.Conjugate(root)];
    }

    private double[] RootsBetweenTurningPoints()
    {
        // a curve can only turn where its derivative is 0, and that has one degree less, so find those points first
        // between two of them it only rises or only falls, so it crosses 0 once if the ends have different signs, and
        // not at all if they have the same
        // an end too many does no harm, but with one too few the curve could turn between two of them. So keep every
        // point that could be a turning point
        var limit = RootLimit();
        double[] ends = [-limit, .. Derivative().ScaledForRoots().UncheckedRoots(), limit];

        var roots = new List<double>();
        for (var i = 1; i < ends.Length; i++)
        {
            var (left, right) = (SignAt(ends[i - 1]), SignAt(ends[i]));

            // a curve that turns on the axis has a repeated root there
            if (right == 0) roots.Add(ends[i]);
            if (left * right < 0) roots.Add(CrossingBetween(ends[i - 1], ends[i]));
        }

        return roots.ToArray();
    }

    /// <summary>A distance from 0 that every root is closer than.</summary>
    internal double RootLimit()
    {
        // take r so that |c_(n-k) / c_n| <= r^k for every k. Where |x| > 2r, the lower terms add up to less than
        // |c_n * x^n| * (1/2 + 1/4 + 1/8 + ...), so they cannot cancel the top term
        var r = 0.0;
        for (var k = 1; k <= Degree; k++)
        {
            r = Math.Max(r, Math.Pow(Math.Abs(_coefficients[Degree - k] / _coefficients[Degree]), 1.0 / k));
        }

        // the 1 is for x^3, where r is 0 and so is the root
        return 2 * r + 1;
    }

    /// <summary>Throws if rounding could move a root by more than 1% towards its neighbour.</summary>
    private void CheckDigits(double root, double neighbour)
    {
        // 1% to that side the curve has to be clearly off the axis. If it is not, the root could be further away than
        // that, and so could others that it hides
        var onePercent = 0.01 * Math.Abs(root);
        if (SignAt(root + Math.CopySign(onePercent, neighbour - root)) != 0) return;

        // from 100, 1% to the left is 99, which can be a root as well. Then halfway between them will do
        var halfway = (root + neighbour) / 2;
        if (Math.Abs(halfway - root) < onePercent && SignAt(halfway) != 0) return;

        throw new CalculationException(
            $"Rounding could change the root near {root:G2} by more than 1%, and hide others close to it. The degree " +
            "is too high, or the root is repeated too often. Use Root.Between on the curve in another form, such as " +
            "a product");
    }

    /// <summary>1 above the axis, -1 below it, and 0 if rounding could hide which.</summary>
    private int SignAt(double x)
    {
        // At rounds twice for each power, by half an epsilon of the sizes it adds. The coefficients are rounded too
        var rounding = (Degree + 1) * Rounding.MachineEpsilon<double>() * SizeOfTerms(Math.Abs(x));
        var value = At(x);

        return Math.Abs(value) < rounding ? 0 : Math.Sign(value);
    }

    /// <summary>|c_0| + |c_1 * x| + |c_2 * x^2| and so on, at a distance |x| from 0.</summary>
    internal double SizeOfTerms(double distance)
    {
        var size = 0.0;
        for (var power = Degree; power >= 0; power--)
        {
            size = size * distance + Math.Abs(_coefficients[power]);
        }

        return size;
    }

    /// <summary>Finds the root between two points where the curve has different signs.</summary>
    private double CrossingBetween(double left, double right)
    {
        // Root.Between also checks for a jump, and can mistake rounding for one where the curve stays close to 0
        var (closest, _) = Root.Narrow(At, new(left, At(left)), new(right, At(right)));

        return closest.X;
    }

    // ----- text ------

    /// <summary>For example $6 - 5x + x^2$, in the order of the coefficients.</summary>
    public override string ToString()
    {
        var text = "";
        for (var power = 0; power <= Degree; power++)
        {
            var coefficient = _coefficients[power];
            if (coefficient == 0) continue;

            if (text != "") text += coefficient < 0 ? " - " : " + ";
            else if (coefficient < 0) text = "-";

            text += Term(Math.Abs(coefficient), power);
        }

        return text == "" ? "0" : text;
    }

    private static string Term(double size, int power)
    {
        // 1x^2 is written x^2
        var number = size == 1 && power > 0 ? "" : $"{size}";

        return power switch
        {
            0 => number,
            1 => $"{number}x",
            _ => $"{number}x^{power}"
        };
    }
}
