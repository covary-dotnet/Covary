namespace Covary.Numerics.Optimization;

/// <summary>
/// A sum of products, and the size of its terms: what they add up to without their signs. Rounding can move the sum by
/// the last digits of that, and not of the sum. For 1000 - 999 they are 1 and 1999.
/// </summary>
internal struct Total
{
    public DoubleDouble Sum { get; private set; }

    public double Size { get; private set; }

    public void Add(DoubleDouble a, DoubleDouble b)
    {
        if (a.High == 0 || b.High == 0) return;

        var product = a * b;
        Sum += product;
        Size += Math.Abs(product.High);
    }
}
