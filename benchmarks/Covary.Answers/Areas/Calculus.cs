using Covary.Numerics.Calculus;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

internal sealed class Calculus : IArea
{
    public string Name => "Derivatives and integrals";

    public IEnumerable<Question> Questions()
    {
        foreach (var question in Derivatives()) yield return question;
        foreach (var question in Integrals()) yield return question;
    }

    private static IEnumerable<Question> Derivatives()
    {
        foreach (var step in new[] { 1e-3, 0.1, 1 })
        {
            foreach (var power in new double[] { 1, 2, 3, 4, 7, 12, 20 })
                foreach (var x in new[] { 0, 0.01, 1, 3, 1e3 })
                {
                    yield return Ask(
                        new { power, x, step }, q => Derivative.At(x => Math.Pow(x, q.power), q.x, q.step),
                        known: power * Math.Pow(x, power - 1), within: 1e-6);
                }

            // a small slope beside a large value, where rounding hides more and more of it
            foreach (var value in new[] { 0, 1, 1e6 })
                for (var exponent = 0; exponent >= -14; exponent--)
                {
                    var slope = Math.Pow(10, exponent);
                    yield return Ask(
                        new { value, slope, step }, q => Derivative.At(x => q.value + q.slope * x, 0, q.step),
                        known: slope, within: 1e-3);
                }

            foreach (var x in new[] { -3, -0.1, 0.1, 1, 9 })
            {
                yield return Ask(
                    new { x, step }, q => Derivative.At(Math.Tanh, q.x, q.step),
                    known: 1 / (Math.Cosh(x) * Math.Cosh(x)), within: 1e-3);
                yield return Ask(
                    new { x, step }, q => Derivative.At(x => Math.Max(0, x), q.x, q.step), known: x < 0 ? 0.0 : 1);
                yield return Ask(
                    new { x, step }, q => Derivative.At(x => 1e6 * Math.Sin(x), q.x, q.step),
                    known: 1e6 * Math.Cos(x), within: 1e-6);
            }

            // a corner, and a jump
            yield return Ask(new { step }, q => Derivative.At(Math.Abs, 0, q.step), known: NoAnswer);
            yield return Ask(new { step }, q => Derivative.At(x => x < 0 ? 0 : 1, 0, q.step), known: NoAnswer);
        }

        foreach (var x in new[] { -2, -1e-6, 0, 1e-6, 1, 100 })
            foreach (var y in new double[] { 0, 1, 1e6 })
            {
                yield return Ask(
                    new { x, y }, q => Gradient.At(p => p[0] * p[0] * p[1] + 3 * p[1], [q.x, q.y]).Gradient,
                    known: new[] { 2 * x * y, x * x + 3 });
                yield return Ask(
                    new { x, y },
                    q => Hessian.At(p => p[0] * p[0] * p[0] + p[0] * p[1] * p[1], [q.x, q.y], 0.1),
                    known: new[] { 6 * x, 2 * y, 2 * y, 2 * x }, within: 1e-5);
            }
    }

    private static IEnumerable<Question> Integrals()
    {
        foreach (var from in new[] { -1, 0, 1e-3, 2 })
            foreach (var length in new[] { 1e-6, 1, 10, 1000 })
            {
                var to = from + length;
                yield return Ask(
                    new { from, to }, q => Integral.Between(x => x * x, q.from, q.to),
                    known: length * (from * from + from * to + to * to) / 3);
                yield return Ask(
                    new { from, to }, q => Integral.Between(x => Math.Exp(-x), q.from, q.to),
                    known: 2 * Math.Exp(-from) / (1 / Math.Tanh(length / 2) + 1));
                yield return Ask(
                    new { from, to }, q => Integral.Between(x => Math.Abs(x - 1), q.from, q.to),
                    known: (to - 1) * Math.Abs(to - 1) / 2 - (from - 1) * Math.Abs(from - 1) / 2, within: 1e-7);
                yield return Ask(
                    new { from, to }, q => Integral.Between(x => x < 0.7 ? 0 : 1, q.from, q.to),
                    known: Math.Max(to - 0.7, 0) - Math.Max(from - 0.7, 0), within: 1e-6);
            }

        foreach (var width in new[] { 1e-3, 0.1, 1, 10, 1e3 })
            foreach (var centre in new[] { 0, 1, 100 })
            {
                // a bell has the area width * sqrt(pi), and is easily missed if it is narrow and far away
                var known = width * Math.Sqrt(Math.PI);
                yield return Ask(
                    new { width, centre },
                    q => Integral.Between(
                        x => Math.Exp(-Math.Pow((x - q.centre) / q.width, 2)),
                        double.NegativeInfinity, double.PositiveInfinity),
                    known);
                yield return Ask(
                    new { width, centre },
                    q => Integral.Between(
                        x => Math.Exp(-Math.Pow((x - q.centre) / q.width, 2)), q.centre, double.PositiveInfinity),
                    known / 2);
                yield return Ask(
                    new { width, centre },
                    q => Integral.Between(
                        x => 1 / (1 + Math.Pow((x - q.centre) / q.width, 2)),
                        double.NegativeInfinity, double.PositiveInfinity),
                    known: Math.PI * width);
            }

        // powers that are infinite at 0: the area up to 1 is 1 / (1 - power), if that is above 0
        foreach (var power in new[] { 0.1, 0.5, 0.9, 1, 1.5 })
        {
            yield return Ask(
                new { power }, q => Integral.Between(x => Math.Pow(x, -q.power), 0, 1),
                known: power < 1 ? 1 / (1 - power) : NoAnswer, within: 1e-6);
            yield return Ask(
                new { power }, q => Integral.Between(x => Math.Pow(x, -q.power), 1, double.PositiveInfinity),
                known: power > 1 ? 1 / (power - 1) : NoAnswer, within: 1e-6);
        }
    }
}
