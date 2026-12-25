using Covary.Numerics.Algebra;
using Covary.Numerics.Arithmetic;
using Covary.Tests;
using QuickCheck;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.Algebra;

/// <summary>A root that occurs Times times, and how far rounding can move it.</summary>
internal sealed record ChosenRoot(Complex Value, int Times, double Room);

/// <summary>
/// A polynomial with known roots: Lead * (x - r) * (x - s) and so on, some of them repeated, close together, or far
/// apart in size. It is multiplied out in fractions, so only the coefficients at the end are rounded.
/// </summary>
internal sealed record ChosenRoots(double Lead, double Unit, ChosenRoots.Factor[] Factors)
{
    // from degree 24 on, RealRoots can lose a root without an error: 2 of 44,000, and none of 2 million below that. In
    // the high derivatives rounding can hide a wide range, and only one point of it is kept
    private const int HighestDegree = 20;

    /// <summary>
    /// The root 2^Power * Whole. With Height, it is a pair of complex roots that far above and below that place, times
    /// 2^Power as well. With Apart, there is a second one 2^-Apart times 2^Power further on.
    /// </summary>
    internal sealed record Factor(int Whole, int Height, int Power, int? Apart, int Times)
    {
        public int Degree => Times * (Height == 0 ? 1 : 2) * (Apart is null ? 1 : 2);

        public IEnumerable<Complex> Roots(double unit)
        {
            double[] places = Apart is { } halvings ? [Whole, Whole + Math.ScaleB(1, -halvings)] : [Whole];
            var size = Math.ScaleB(unit, Power);
            return places.Select(place => new Complex(place * size, Height * size));
        }
    }

    // a root is at most about 1e10 in any unit, and its 20th power still fits in a double
    private static Generator<Factor> AnyFactor { get; } =
        from whole in Generate.Between(-9, 9)
        from height in Generate.Frequency((3, Generate.Constant(0)), (1, Generate.Between(1, 9)))
        from power in Generate.Frequency((3, Generate.Constant(0)), (1, Generate.Between(-10, 10)))
        from apart in Generate.Frequency(
            (5, Generate.Constant<int?>(null)), (1, Generate.Between(1, 30).Select(halvings => (int?)halvings)))
        from times in Generate.Frequency((6, Generate.Constant(1)), (1, Generate.Between(2, 3)))
        select new Factor(whole, height, power, apart, times);

    public static Generator<ChosenRoots> Draw { get; } = Generate.Build(
        HardNumbers.Positive(-6, 6),
        HardNumbers.Unit,
        Generate.OneOf(AnyFactor.Array(1, 5), AnyFactor.Array(1, 12)),
        (lead, unit, factors) =>
        {
            // leave out the factors that would make the degree too high
            var degree = 0;
            return new ChosenRoots(lead, unit, [.. factors.Where(factor =>
            {
                if (degree + factor.Degree > HighestDegree) return false;
                degree += factor.Degree;
                return true;
            })]);
        });

    /// <summary>Each different root, with its room. The room of the root 0 is 0, as its coefficients are 0.</summary>
    public ChosenRoot[] Roots()
    {
        var roots = Factors.SelectMany(factor => factor.Roots(Unit)
                .SelectMany(root => root.Imaginary == 0 ? [root] : new[] { root, Complex.Conjugate(root) })
                .SelectMany(root => Enumerable.Repeat(root, factor.Times)))
            .GroupBy(root => root)
            .Select(group => (Value: group.Key, Times: group.Count()))
            .ToArray();

        var p = Polynomial();
        return
        [
            .. roots.Select(root =>
            {
                // rounding can hide a height of 2 * (n + 1) epsilons of the terms: half of it from adding them up, and
                // half because a root is accepted there. Beside a root r that occurs m times, the height is
                // |x - r|^m * the distances to all others
                var hidden = 2 * (p.Degree + 1) * Rounding.MachineEpsilon<double>();
                var terms = 0.0;
                for (var k = p.Degree; k >= 0; k--)
                {
                    terms = terms * root.Value.Magnitude + Math.Abs(p.Coefficients[k]);
                }

                var others = roots.Where(other => other.Value != root.Value)
                    .Aggregate(Lead, (product, other) =>
                        product * Math.Pow((root.Value - other.Value).Magnitude, other.Times));
                return new ChosenRoot(root.Value, root.Times, Math.Pow(hidden * terms / others, 1.0 / root.Times));
            })
        ];
    }

    public Polynomial Polynomial()
    {
        Fraction[] product = [(Fraction)Lead];
        foreach (var factor in Factors)
        {
            foreach (var root in factor.Roots(Unit))
            {
                // (x - a)^2 + b^2 has the roots a + bi and a - bi
                var (a, b) = ((Fraction)root.Real, (Fraction)root.Imaginary);
                Fraction[] own = factor.Height == 0 ? [-a, 1] : [a * a + b * b, -2 * a, 1];
                for (var time = 0; time < factor.Times; time++) product = Multiply(product, own);
            }
        }

        return new Polynomial([.. product.Select(coefficient => coefficient.ToDouble())]);
    }

    private static Fraction[] Multiply(Fraction[] a, Fraction[] b)
    {
        var product = new Fraction[a.Length + b.Length - 1];
        for (var i = 0; i < a.Length; i++)
        {
            for (var j = 0; j < b.Length; j++) product[i + j] += a[i] * b[j];
        }

        return product;
    }
}
