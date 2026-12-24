namespace Covary.Numerics.Calculus;

/// <summary>An integral with an open end: one that is infinite, or where the function has no finite value.</summary>
internal static class OpenIntegral
{
    // here x is as far out as 1e137, or as close as 1e-137 to an end at 0. Then even 1 / x^1.1 has almost no area left
    private const double LastT = 6;

    // halved at once, these are 200, with points about 0.02 apart at a distance of 1 from the finite end, and 100 apart
    // at 1000. Without a finite end, the distance is from 0, and they are 0.02 apart near 0 too
    private const int FirstStrips = 100;

    public static double Between(Func<double, double> f, double from, double to)
    {
        // integrate by substitution: the area under f(x) is the area under f(x(t)) * dx/dt
        // t from -6 to 6 covers the whole range. At an infinite end dx/dt grows, but f falls faster
        // where f is infinite, dx/dt falls faster than f grows
        double HeightAt(double t)
        {
            var (x, derivative) = PointAt(t, from, to);
            return f.FiniteValueAt(x) * derivative;
        }

        var firstT = LastPointWithValue(f, from, to, -LastT);
        var lastT = LastPointWithValue(f, from, to, LastT);
        var (area, size) = Integral.AddUpStrips(
            HeightAt, firstT, lastT, FirstStrips, t => PointAt(t, from, to).X, xIsExact: false);

        if (size == 0)
            throw new CalculationException(
                $"f is 0 at all the points tried from {from} to {to}. If it has a narrow peak, split the range " +
                "there. If it is a slice of a double integral, use a finite range");

        CheckHasFaded(HeightAt, firstT, from, size);
        CheckHasFaded(HeightAt, lastT, to, size);

        return area;
    }

    /// <summary>The double exponential change of variable: x(t) and dx/dt. From is finite if To is.</summary>
    private static (double X, double Derivative) PointAt(double t, double from, double to)
    {
        var u = Math.PI / 2 * Math.Sinh(t);
        var derivativeOfU = Math.PI / 2 * Math.Cosh(t);

        // both ends infinite: x = sinh(u)
        if (double.IsInfinity(from))
            return (Math.Sign(to) * Math.Sinh(u), Math.Sign(to) * Math.Cosh(u) * derivativeOfU);

        // one end infinite: x = from + e^u
        if (double.IsInfinity(to))
        {
            var distance = Math.Sign(to) * Math.Exp(u);
            return (from + distance, distance * derivativeOfU);
        }

        // both finite: x = from + width / (1 + e^(-2u)), which is also to - width / (1 + e^(2u))
        // measure from the nearer end, because 1 - 1e-20 would round to 1
        var fromStart = (to - from) / (1 + Math.Exp(-2 * u));
        var fromEnd = (to - from) / (1 + Math.Exp(2 * u));
        return (t < 0 ? from + fromStart : to - fromEnd, 2 * fromStart * fromEnd / (to - from) * derivativeOfU);
    }

    private static double LastPointWithValue(Func<double, double> f, double from, double to, double end)
    {
        bool HasValue(double t)
        {
            var (x, derivative) = PointAt(t, from, to);
            return double.IsFinite(f(x) * derivative);
        }

        // far out, x^7 * exp(-x) is infinity * 0, which is NaN. So step inwards to a point that has a value
        // stop at t = 2, about 300 from the start, or 1e-5 of a finite range from its end. If f still has no value,
        // the end stays, and gives an error
        return Enumerable.Range(0, 400).Select(i => end * (1 - i / 600.0)).FirstOrDefault(HasValue, end);
    }

    private static void CheckHasFaded(Func<double, double> heightAt, double lastT, double end, double size)
    {
        // what lies past the last point is left out, so the curve must be almost 0 there
        // 1 / x never fades, because dx/dt grows as fast as it falls, and its area is infinite
        if (Math.Abs(heightAt(lastT)) <= Integral.Accuracy * size) return;

        if (double.IsInfinity(end))
            throw new CalculationException(
                $"The integral does not converge towards {end}. f may fade too slowly to have an area, as 1 / x does");

        var hint = end == 0 ? "" : ". If it has one, shift x to put this end at 0, where doubles are closest together";
        throw new CalculationException(
            $"The integral does not converge near {end}. f may grow too fast to have an area, as 1 / x does at 0" +
            hint);
    }
}
