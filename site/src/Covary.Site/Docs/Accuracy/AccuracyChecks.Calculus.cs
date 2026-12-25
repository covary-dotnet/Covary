using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Site.Docs.Accuracy;

public sealed partial class AccuracyChecks
{
    private const string Mpmath = "mpmath, 60 digits";
    private const string MpmathUrl = "https://mpmath.org";
    private const double Infinity = double.PositiveInfinity;

    private IEnumerable<AccuracyCheck> CheckCalculus()
    {
        const string Area = "Calculus";

        yield return new(Area, "Definite integrals", ManyDigits, Mpmath, MpmathUrl, CheckIntegrals())
        {
            Note = "7 smooth curves, 5 with a peak or a corner, 8 with an infinite end, and 7 where the function has " +
                   "no value at an end. Covary aims for 10 digits, and has no setting for it. The other libraries " +
                   "got the tolerance that did best.",
        };
        yield return new(
            Area, "Gradients, by automatic differentiation", ManyDigits, Mpmath, MpmathUrl, CheckGradients())
        {
            Note = "12 functions of 1 to 13 inputs, such as a small neural network, each at 4 random places. The " +
                   "largest error counts, as a share of the largest entry of the gradient. The logistic map makes " +
                   "every rounding larger, for each library alike.",
        };
        yield return new(
            Area,
            "Differential equations, with a tolerance of 1e-10",
            ManyDigits,
            "Arb, in FLINT 3.6.0, and mpmath",
            "https://flintlib.org",
            CheckEquations())
        {
            Note = "9 ordinary equations and 6 stiff ones, with up to 20 values. Covary and every library got the " +
                   "same tolerance, so the digits say how well each keeps to it. The errors of the steps add " +
                   "up, and one 100 times smaller gives about 2 digits more. The largest error at the end counts, " +
                   "as a share of the largest value.",
        };
    }

    private IReadOnlyList<AccuracyCase> CheckIntegrals() => Use("calculus/integrals.txt", lines =>
    {
        (string Name, Func<double> Covary)[] integrals =
        [
            ("exp(-x^2) from 0 to 1", () => Integral.Between(x => Math.Exp(-x * x), 0, 1)),
            ("exp(x) cos(x) from 0 to 3", () => Integral.Between(x => Math.Exp(x) * Math.Cos(x), 0, 3)),
            ("1 / (1 + x^2) from 0 to 1", () => Integral.Between(x => 1 / (1 + x * x), 0, 1)),
            ("x^3 - 2x + 1 from -1 to 2", () => Integral.Between(x => x * x * x - 2 * x + 1, -1, 2)),
            ("sqrt(x) from 0 to 1", () => Integral.Between(x => Math.Sqrt(x), 0, 1)),
            ("x sin(100x) from 0 to 1", () => Integral.Between(x => x * Math.Sin(100 * x), 0, 1)),
            ("1 / (1 + 25x^2) from -1 to 1", () => Integral.Between(x => 1 / (1 + 25 * x * x), -1, 1)),

            // with a peak or a corner
            ("1 / (0.0001 + (x - 0.3)^2) from 0 to 1",
                () => Integral.Between(x => 1 / (0.0001 + (x - 0.3) * (x - 0.3)), 0, 1)),
            ("exp(-(50(x - 0.7))^2 / 2) from 0 to 1",
                () => Integral.Between(x => Math.Exp(-Math.Pow(50 * (x - 0.7), 2) / 2), 0, 1)),
            ("1 / (0.00000001 + x^2) from -1 to 2", () => Integral.Between(x => 1 / (0.00000001 + x * x), -1, 2)),
            ("|3x - 1| from 0 to 1", () => Integral.Between(x => Math.Abs(3 * x - 1), 0, 1)),
            ("1 / cosh(200(x - 0.4)) from 0 to 1",
                () => Integral.Between(x => 1 / Math.Cosh(200 * (x - 0.4)), 0, 1)),

            // with an infinite end
            ("exp(-x^2 / 2) from -infinity to infinity",
                () => Integral.Between(x => Math.Exp(-x * x / 2), -Infinity, Infinity)),
            ("1 / (1 + x^2) from -infinity to infinity",
                () => Integral.Between(x => 1 / (1 + x * x), -Infinity, Infinity)),
            ("exp(-(x - 5)^2) from -infinity to infinity",
                () => Integral.Between(x => Math.Exp(-(x - 5) * (x - 5)), -Infinity, Infinity)),
            ("x^2 exp(-x) from 0 to infinity", () => Integral.Between(x => x * x * Math.Exp(-x), 0, Infinity)),
            ("exp(-x) cos(3x) from 0 to infinity",
                () => Integral.Between(x => Math.Exp(-x) * Math.Cos(3 * x), 0, Infinity)),
            ("1 / (1 + x^4) from 0 to infinity", () => Integral.Between(x => 1 / (1 + Math.Pow(x, 4)), 0, Infinity)),
            ("x^3 / (exp(x) - 1) from 0 to infinity",
                () => Integral.Between(x => Math.Pow(x, 3) / (Math.Exp(x) - 1), 0, Infinity)),
            ("1 / (x sqrt(x)) from 1 to infinity", () => Integral.Between(x => 1 / (x * Math.Sqrt(x)), 1, Infinity)),

            // infinite, or without a value, at an end
            ("1 / sqrt(x) from 0 to 1", () => Integral.Between(x => 1 / Math.Sqrt(x), 0, 1)),
            ("log(x) from 0 to 1", () => Integral.Between(x => Math.Log(x), 0, 1)),
            ("log(x) / sqrt(x) from 0 to 1", () => Integral.Between(x => Math.Log(x) / Math.Sqrt(x), 0, 1)),
            ("1 / x^0.9 from 0 to 1", () => Integral.Between(x => Math.Pow(x, -0.9), 0, 1)),
            ("1 / sqrt(1 - x) from 0 to 1", () => Integral.Between(x => 1 / Math.Sqrt(1 - x), 0, 1)),
            ("exp(-1 / x) / x^2 from 0 to 1", () => Integral.Between(x => Math.Exp(-1 / x) / (x * x), 0, 1)),
            ("1 / (sqrt(x) (1 + x)) from 0 to infinity",
                () => Integral.Between(x => 1 / (Math.Sqrt(x) * (1 + x)), 0, Infinity)),
        ];
        var answers = ReadBlocks(lines).Single();
        Expect(integrals.Length, answers.Count, "integrals");

        return integrals.Select(one => one.Name == "1 / sqrt(1 - x) from 0 to 1"
            ? ExpectRefusal(
                one.Name,
                "x close to 1 is rounded too much, and it asks for the same curve with that end at 0",
                () => [one.Covary()])
            : new AccuracyCase(
                one.Name, CountLowest(Ask(one.Name, () => [one.Covary()]), ExpectWhole(answers[one.Name])))).ToList();
    });

    // ----- gradients -----

    /// <summary>With few inputs, forwards is the quick way, and with more it is backwards.</summary>
    private static readonly Dictionary<string, Func<double[], Evaluation<double>>> Gradients = new()
    {
        ["exp(sin(x)) cos(x^2)"] = at => Gradient.At(x => Dual.Exp(Dual.Sin(x[0])) * Dual.Cos(x[0] * x[0]), at),
        ["x^x"] = at => Gradient.At(x => Dual.Exp(x[0] * Dual.Log(x[0])), at),
        ["(exp(x) - 1) / x near 0"] = at => Gradient.At(x => (Dual.Exp(x[0]) - 1) / x[0], at),
        ["Rosenbrock, 10 inputs"] = at => Gradient.ByReverseMode(
            x => Add(Enumerable.Range(0, 9).Select(i =>
                100 * (x[i + 1] - x[i] * x[i]) * (x[i + 1] - x[i] * x[i]) + (1 - x[i]) * (1 - x[i]))),
            at),
        ["a product of 6 inputs"] = at => Gradient.ByReverseMode(x => x[0] * x[1] * x[2] * x[3] * x[4] * x[5], at),
        ["a small neural network"] = at => Gradient.ByReverseMode(NetworkError, at),
        ["the loss of a logistic regression"] = at => Gradient.At(LogisticLoss, at),
        ["the log likelihood of a normal distribution"] = at => Gradient.At(
            x => new[] { 0.5, 1.25, -0.75, 2 }.Aggregate(
                (Dual)0, (sum, y) => sum + Dual.Log(x[1]) + (y - x[0]) * (y - x[0]) / (2 * x[1] * x[1])),
            at),
        ["log(sum(exp(x))), 8 inputs"] = at => Gradient.ByReverseMode(
            x => Variable.Log(Add(Enumerable.Range(0, 8).Select(i => Variable.Exp(x[i])))), at),
        ["the energy of 3 bodies"] = at => Gradient.ByReverseMode(
            x => Add(new[] { (1, 0), (2, 0), (2, 1) }.Select(pair => -1 / Variable.Sqrt(Add(
                Enumerable.Range(0, 3)
                    .Select(k => x[3 * pair.Item1 + k] - x[3 * pair.Item2 + k])
                    .Select(gap => gap * gap))))),
            at),
        ["20 steps of the logistic map"] = at => Gradient.At(
            x => Enumerable.Range(0, 20).Aggregate(x[0], (y, _) => x[1] * y * (1 - y)), at),
        ["a root by Newton's method"] = at => Gradient.At(
            x => Enumerable.Range(0, 8).Aggregate(x[0], (y, _) => (y + x[0] / y) / 2), at),
    };

    private static Variable Add(IEnumerable<Variable> values) => values.Aggregate((sum, value) => sum + value);

    /// <summary>The squared error of 2 inputs, 3 hidden values and 1 output, for 3 examples and 13 weights.</summary>
    private static Variable NetworkError(VariableVector x) => Add(
        new[] { (0.5, -1.25), (2, 0.75), (-1.5, 1) }.Select(example =>
        {
            var (a, b) = example;
            var hidden = Enumerable.Range(0, 3)
                .Select(k => Variable.Tanh(x[3 * k] * a + x[3 * k + 1] * b + x[3 * k + 2]))
                .ToArray();
            var error = x[9] * hidden[0] + x[10] * hidden[1] + x[11] * hidden[2] + x[12] - a * b;

            return error * error;
        }));

    private static Dual LogisticLoss(Vector<Dual> x) =>
        new[] { (1, 2, 1), (2, -1, 0), (-1.5, 0.5, 1), (0.25, -2, 0), (3, 1, 1) }.Aggregate((Dual)0, (sum, example) =>
        {
            var (a, b, y) = example;
            return sum + Dual.Log(1 + Dual.Exp(-(2 * y - 1) * (x[0] + x[1] * a + x[2] * b)));
        });

    private IReadOnlyList<AccuracyCase> CheckGradients() => Use("calculus/gradients.txt", lines =>
    {
        var problems = ReadBlocks(lines);
        Expect(4 * Gradients.Count, problems.Count, "gradients");

        return problems.Select(problem =>
        {
            var name = string.Join(" ", problem["about"]);
            var gradient = Gradients[string.Join(" ", problem["function"])];
            var ours = Ask(name, () => gradient(ReadNumbers(problem["at"])).Gradient.ToArray());

            return new AccuracyCase(name, AgreeingDigits.CountTogether(ours, ExpectWholeOrZero(problem["answer"])));
        }).ToList();
    });

    // ----- differential equations -----

    private IReadOnlyList<AccuracyCase> CheckEquations() => Use("calculus/differential-equations.txt", lines =>
    {
        const double Tolerance = 1e-10;
        (string Name, Func<double, Vector<double>, Vector<double>> Slope, double[] Start, double End)[] ordinary =
        [
            ("y' = y, to 10", (_, y) => [y[0]], [1], 10),
            ("y' = y(1 - y), to 5", (_, y) => [y[0] * (1 - y[0])], [0.125], 5),
            ("y' = y cos(t), to 20", (t, y) => [y[0] * Math.Cos(t)], [1], 20),
            ("y'' = -y, to 60", (_, y) => [y[1], -y[0]], [1, 0], 60),
            ("a pendulum, to 20", (_, y) => [y[1], -Math.Sin(y[0])], [2, 0], 20),
            ("Lotka and Volterra, to 10",
                (_, y) => [1.5 * y[0] - y[0] * y[1], y[0] * y[1] - 3 * y[1]], [10, 5], 10),
            ("Kepler, eccentricity 0.5, to 20", FollowPlanet, [0.5, 0, 0, Math.Sqrt(3)], 20),
            ("Lorenz, to 10",
                (_, y) => [10 * (y[1] - y[0]), y[0] * (28 - y[2]) - y[1], y[0] * y[1] - 8 * y[2] / 3], [1, 1, 1], 10),
            ("Arenstorf's orbit, to 17", FollowMoonship, [0.994, 0, 0, -2.0015851063790825], 17),
        ];
        (string Name, Func<double, Vector<double>, Vector<double>> Slope, double[] Start, double End)[] stiff =
        [
            ("y' = -1000(y - cos(t)) - sin(t), to 10",
                (t, y) => [-1000 * (y[0] - Math.Cos(t)) - Math.Sin(t)], [1], 10),
            ("y' = -1000000(y - cos(t)), to 2", (t, y) => [-1000000 * (y[0] - Math.Cos(t))], [0], 2),
            ("Robertson, to 40", ReactQuickly, [1, 0, 0], 40),
            ("van der Pol, mu = 1000, to 1000",
                (_, y) => [y[1], 1000 * (1 - y[0] * y[0]) * y[1] - y[0]], [2, 0], 1000),
            ("HIRES, to 321.8122", GrowInLight, [1, 0, 0, 0, 0, 0, 0, 0.0057], 321.8122),
            ("heat in a rod at 20 places, to 0.1", CoolRod, [.. Enumerable.Repeat(1.0, 20)], 0.1),
        ];
        var answers = ReadBlocks(lines).ToDictionary(
            block => string.Join(" ", block["about"]), block => ExpectWholeOrZero(block["answer"]));
        Expect(ordinary.Length + stiff.Length, answers.Count, "equations");

        List<AccuracyCase> cases =
        [
            .. ordinary.Select(one => Count(one.Name, () =>
                DifferentialEquation.SolveAdaptively(one.Slope, one.Start, (0, one.End), Tolerance))),
            .. stiff.Select(one => Count(one.Name, () =>
                DifferentialEquation.SolveStiff(one.Slope, one.Start, (0, one.End), Tolerance))),
        ];
        return cases;

        AccuracyCase Count(string name, Func<Trajectory<Vector<double>>> solve) => new(
            name, AgreeingDigits.CountTogether(Ask(name, () => solve().Values[^1].ToArray()), answers[name]));
    });

    private static Vector<double> FollowPlanet(double t, Vector<double> y)
    {
        var cube = Math.Pow(y[0] * y[0] + y[1] * y[1], 1.5);
        return [y[2], y[3], -y[0] / cube, -y[1] / cube];
    }

    /// <summary>A path between the Earth and the Moon, which turn around each other.</summary>
    private static Vector<double> FollowMoonship(double t, Vector<double> y)
    {
        const double Moon = 0.012277471;
        const double Earth = 1 - Moon;
        var a = Math.Pow((y[0] + Moon) * (y[0] + Moon) + y[1] * y[1], 1.5);
        var b = Math.Pow((y[0] - Earth) * (y[0] - Earth) + y[1] * y[1], 1.5);

        return
        [
            y[2],
            y[3],
            y[0] + 2 * y[3] - Earth * (y[0] + Moon) / a - Moon * (y[0] - Earth) / b,
            y[1] - 2 * y[2] - Earth * y[1] / a - Moon * y[1] / b,
        ];
    }

    /// <summary>Three substances, where one reaction is a billion times as fast as another.</summary>
    private static Vector<double> ReactQuickly(double t, Vector<double> y)
    {
        var (slow, back, fast) = (0.04 * y[0], 10000 * y[1] * y[2], 30000000 * y[1] * y[1]);
        return [back - slow, slow - back - fast, fast];
    }

    /// <summary>HIRES, the high irradiance response of a plant, from the usual set of stiff test problems.</summary>
    private static Vector<double> GrowInLight(double t, Vector<double> y)
    {
        var pair = 280 * y[5] * y[7];
        return
        [
            -1.71 * y[0] + 0.43 * y[1] + 8.32 * y[2] + 0.0007,
            1.71 * y[0] - 8.75 * y[1],
            -10.03 * y[2] + 0.43 * y[3] + 0.035 * y[4],
            8.32 * y[1] + 1.71 * y[2] - 1.12 * y[3],
            -1.745 * y[4] + 0.43 * y[5] + 0.43 * y[6],
            -pair + 0.69 * y[3] + 1.71 * y[4] - 0.43 * y[5] + 0.69 * y[6],
            pair - 1.81 * y[6],
            -pair + 1.81 * y[6],
        ];
    }

    /// <summary>A warm rod with both ends at 0. 441 is 21^2, for the 21 gaps between its places and the ends.</summary>
    private static Vector<double> CoolRod(double t, Vector<double> y) => Vector<double>.Create(
        y.Length,
        i => 441 * ((i > 0 ? y[i - 1] : 0) - 2 * y[i] + (i < y.Length - 1 ? y[i + 1] : 0)));
}
