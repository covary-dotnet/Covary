using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// A density for a sampler, whose draws can be judged exactly. It is made of independent values t, each with a
/// distribution that has a simple formula: x[i] = Shift + Unit * (t[i] + Slope * t[i - 1]).
/// </summary>
/// <remarks>
/// The sampler only sees x, with any units, far from 0, and with unknowns that depend on each other. The judge turns x
/// back into t.
/// </remarks>
/// <param name="Unknowns">One for each x[i].</param>
/// <param name="Constant">
/// Added to the log density. For many readings it is easily -1e6, and only its changes should count.
/// </param>
internal sealed record KnownTarget(KnownTarget.Unknown[] Unknowns, double Constant)
{
    private const double None = double.PositiveInfinity;

    private static readonly Shape[] Shapes =
    [
        new("normal", -None, None, t => -t * t / 2, t => -t, Normal.Standard.CumulativeProbability,
            Normal.Standard.Quantile),

        // the sum of a normal around 1.5 and one around -1.5. The further one is e^(-3 * |t|) times the nearer one
        new("two peaks", -None, None,
            t => Math.Log(1 + Math.Exp(-3 * Math.Abs(t))) - Math.Pow(Math.Abs(t) - 1.5, 2) / 2,
            t => 1.5 * Math.Tanh(1.5 * t) - t,
            t => (Normal.Standard.CumulativeProbability(t - 1.5) + Normal.Standard.CumulativeProbability(t + 1.5)) / 2,
            u => u < 0.5 ? Normal.Standard.Quantile(2 * u) - 1.5 : Normal.Standard.Quantile(2 * u - 1) + 1.5),

        new("logistic", -None, None, t => -2 * LogOfBoth(t / 2), t => -Math.Tanh(t / 2),
            t => 1 / (1 + Math.Exp(-t)), u => Math.Log(u / (1 - u))),
        new("exponential", 0, None, t => -t, _ => -1, t => 1 - Math.Exp(-t), u => -Math.Log(1 - u)),
        new("exponential, turned round", -None, 0, t => t, _ => 1, Math.Exp, Math.Log),

        // these two rise without end towards a limit. A wild path can come to t = 1e-320, where 1 / t is too large
        new("e^-root(t) / root(t)", 0, None, t => -Math.Sqrt(t) - Math.Log(t) / 2,
            t => -0.5 / Math.Sqrt(t) - 0.5 / Math.Max(t, 1e-300), t => 1 - Math.Exp(-Math.Sqrt(t)),
            u => Math.Pow(Math.Log(1 - u), 2)),
        new("1 / root(1 - t)", 0, 1, t => -Math.Log(1 - t) / 2, t => 0.5 / (1 - t), t => 1 - Math.Sqrt(1 - t),
            u => 1 - u * u),
        new("uniform", 0, 1, _ => 0, _ => 0, t => t, u => u)
    ];

    /// <summary>From one to this many unknowns.</summary>
    public static Generator<KnownTarget> WithUnknowns(int most)
    {
        var unknown = Generate.Build(
            Generate.Elements(Shapes),
            HardNumbers.Unit,
            Generate.Elements(0, 1e3, -9e6),
            Generate.Between(-1, 1),
            Generate.Elements(false, false, true),
            (shape, unit, shift, slope, hasFarLimits) => new Unknown(
                shape, unit * shift, unit, shape.IsFree ? slope : 0, hasFarLimits));

        // every number of unknowns is as likely. Array(1, most) alone would nearly always be short
        return Generate.Build(
            Generate.Between(1, most).SelectMany(n => unknown.Array(n, n)),
            Generate.Elements(0, -1e6),
            (unknowns, constant) => new KnownTarget(unknowns, constant));
    }

    public double[] Lower { get; } = [.. Unknowns.Select(x => Limit(x, x.Shape.Lower, -1))];
    public double[] Upper { get; } = [.. Unknowns.Select(x => Limit(x, x.Shape.Upper, 1))];

    public bool HasLimit(int unknown) => double.IsFinite(Lower[unknown]) || double.IsFinite(Upper[unknown]);

    private static double Limit(Unknown x, double limit, int side)
    {
        // a limit that no draw comes near, in place of infinity. With two of them, doubles near the middle have to be
        // close enough. Those beyond 1e280 are in SamplerKnownFaults
        if (x.HasFarLimits && double.IsInfinity(limit))
            return x.Shape.IsFree ? x.Shift + side * 1e10 * x.Unit : side * 1e280;

        return x.Shift + x.Unit * limit;
    }

    /// <summary>Independent draws, without the sampler.</summary>
    public Vector<double> Draw(Random random)
    {
        while (true)
        {
            // NextDouble can be 0, and the middles between its values cannot
            double[] t = [.. Unknowns.Select(x => x.Shape.FromUniform(random.NextDouble() + Math.ScaleB(1, -54)))];
            var x = Vector<double>.Create(t.Length, i => Unknowns[i].Shift + Unknowns[i].Unit * (t[i] + Before(t, i)));

            // next to a limit of -9e6, 1 draw in 30,000 rounds onto it
            if (Enumerable.Range(0, t.Length).All(i => Lower[i] < x[i] && x[i] < Upper[i])) return x;
        }
    }

    public double LogDensity(Vector<double> x)
    {
        var (t, sum) = (Standard(x), Constant);

        // a wild path of Nuts can come so far that t is infinite, or so close to a limit that t rounds onto it
        if (Unknowns.Where((unknown, i) => !(unknown.Shape.Lower < t[i] && t[i] < unknown.Shape.Upper)).Any())
            return double.NegativeInfinity;

        for (var i = 0; i < t.Length; i++) sum += Unknowns[i].Shape.LogDensity(t[i]);
        return sum;
    }

    public Evaluation<double> LogDensityAndGradient(Vector<double> x)
    {
        var t = Standard(x);
        var byT = Vector<double>.Create(t.Length, i => Unknowns[i].Shape.Derivative(t[i]));

        // t[i] = (x[i] - Shift) / Unit - Slope * t[i - 1], so x[i] also moves every t after it. Begin at the last
        for (var i = t.Length - 1; i > 0; i--) byT[i - 1] -= Unknowns[i].Slope * byT[i];

        return new Evaluation<double>(LogDensity(x), Vector<double>.Create(t.Length, i => byT[i] / Unknowns[i].Unit));
    }

    /// <summary>
    /// F(t) for each unknown, with F its cumulative distribution function. Right draws make them uniform from 0 to 1.
    /// </summary>
    public double[] Uniforms(Vector<double> x) =>
        [.. Standard(x).Select((t, i) => Unknowns[i].Shape.CumulativeProbability(t))];

    private double[] Standard(Vector<double> x)
    {
        var t = new double[x.Length];
        for (var i = 0; i < t.Length; i++) t[i] = (x[i] - Unknowns[i].Shift) / Unknowns[i].Unit - Before(t, i);
        return t;
    }

    /// <summary>log(e^t + e^-t), where e^t may be too large for a double.</summary>
    private static double LogOfBoth(double t) => Math.Abs(t) + Math.Log(1 + Math.Exp(-2 * Math.Abs(t)));

    private double Before(double[] t, int i) => i == 0 ? 0 : Unknowns[i].Slope * t[i - 1];

    public sealed record Unknown(Shape Shape, double Shift, double Unit, double Slope, bool HasFarLimits);

    /// <summary>The distribution of one t, by its formulas. FromUniform turns a uniform draw into a t.</summary>
    public sealed record Shape(
        string Name,
        double Lower,
        double Upper,
        Func<double, double> LogDensity,
        Func<double, double> Derivative,
        Func<double, double> CumulativeProbability,
        Func<double, double> FromUniform)
    {
        public bool IsFree => double.IsInfinity(Lower) && double.IsInfinity(Upper);

        public override string ToString() => Name;
    }
}
