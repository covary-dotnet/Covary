using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Calculus;

/// <summary>
/// Equations with a known answer that Covary still gets wrong, or refuses. The remarks warn of most of them.
/// </summary>
/// <remarks>
/// In most of these y dies away as exp(-Rate * t), and z' is a function of y. Once y is only rounding, the function
/// gives far more than rounding, and the error of z has no exception.
/// </remarks>
public class DifferentialEquationKnownFaults
{
    private static Generator<double> Tolerance { get; } =
        Generate.Between(5, 13).Select(digits => 1 / Math.Pow(10, digits));

    private static Generator<Bend> Tank { get; } =
        Generate.Elements(Bend.SquareRootTank, Bend.CubeRootTank, Bend.FifthRootTank);

    [Fact]
    public void SolveStiff_WhenALogHasAVeryLowLimit_GivesTheAreaUnderIt() =>
        Property.ForAll(HardNumbers.Positive(1, 6), Generate.Between(24, 300), Tolerance, (rate, digits, tolerance) =>
        {
            // log(y) falls on a straight line to its lowest value, and stays there
            var limit = Math.Pow(10, -digits);
            var lowest = Math.Log(limit);
            var falling = Math.Min(1, -lowest / rate);
            var area = lowest * (1 - falling) - rate * falling * falling / 2;
            var path = DifferentialEquation.SolveStiff(
                (_, y) => [-rate * y[0], Math.Log(Math.Max(limit, y[0]))], [1, 0], (0, 1), tolerance);

            Assert.InRange(path.Values[^1][1] / area, 1 - 1e-3, 1 + 1e-3);
        }).CountAtNight(usual: 0.18);

    [Fact]
    public void SolveStiff_WhenSlopeJumpsAtZero_StaysOnTheSideOfADyingValue() =>
        Property.ForAll(HardNumbers.Positive(3, 6), Tolerance, (rate, tolerance) =>
        {
            // y stays above 0, so z' = 41 - z
            var path = DifferentialEquation.SolveStiff(
                (_, y) => [-rate * y[0], 50 - 9 * Math.Sign(y[0]) - y[1]], [1, 0], (0, 10), tolerance);

            Assert.InRange(path.Values[^1][1] / (41 * (1 - Math.Exp(-10))), 1 - 1e-3, 1 + 1e-3);
        }).CountAtNight(usual: 1);

    [Fact]
    public void SolveStiff_WhenASmallPowerOfYDiesAway_GivesTheAreaUnderIt() =>
        Property.ForAll(HardNumbers.Positive(3, 6), Generate.Elements(0.05, 0.1), Tolerance, (rate, power, tolerance) =>
        {
            // y^power is exp(-power * Rate * t)
            var path = DifferentialEquation.SolveStiff(
                (_, y) => [-rate * y[0], power * rate * Math.Pow(Math.Max(0, y[0]), power)], [1, 0], (0, 1), tolerance);

            Assert.InRange(path.Values[^1][1], 1 - 1e-3, 1 + 1e-3);
        }).CountAtNight(usual: 0.14);

    [Fact]
    public void SolveStiff_WhenRoundingIsLeftUnderARoot_GivesTheAreaUnderIt() =>
        Property.ForAll(HardNumbers.Positive(3, 6), Generate.Between(1, 1000), Tolerance, (rate, c, tolerance) =>
        {
            // y moves from the first value to the second, so c minus the second is y, and then only rounding
            var path = DifferentialEquation.SolveStiff(
                (_, y) => [-rate * y[0], rate * y[0], Math.Sqrt(Math.Max(0, c - y[1]))], [c, 0, 0], (0, 1), tolerance);

            Assert.InRange(path.Values[^1][2] * rate / 2 / Math.Sqrt(c), 1 - 1e-3, 1 + 1e-3);
        }).CountAtNight(usual: 0.42);

    [Fact]
    public void SolveStiff_WhenAnEnzymeUsesUpY_EndsAtZero() =>
        Property.ForAll(HardNumbers.Positive(-9, -5), HardNumbers.Positive(-1, 1), Tolerance, (k, speed, tolerance) =>
        {
            // y + k * log(y) = 1 - speed * t, so by t = 2 / speed there is less than exp(-1 / k) left
            var path = DifferentialEquation.SolveStiff((_, y) => -speed * y / (k + y), 1, (0, 2 / speed), tolerance);

            Assert.InRange(path.Values[^1], -10 * tolerance, 10 * tolerance);
        }).CountAtNight(usual: 0.29);

    [Fact]
    public void SolveBoundaryValues_FromAGuessOfZeroUnderARoot_FindsTheCurve() =>
        Property.ForAll(HardNumbers.Positive(-2, 2), Generate.Between(4, 8), (end, digits) =>
        {
            // y = end * t^4 has y'' = 12 * end * t^2, which is 12 * root(end * y)
            var tolerance = Math.Min(1, end) / Math.Pow(10, digits);
            var path = DifferentialEquation.SolveBoundaryValues(
                (_, y) => [y[1], 12 * Math.Sqrt(end * Math.Max(0, y[0]))],
                (first, last) => [first[0], last[0] - end],
                _ => [0, 0],
                (0, 1),
                tolerance);

            Assert.InRange(Math.Abs(path.At(0.5)[0] - end / 16), 0, 10 * tolerance * Math.Max(1, end));
        }).CountAtNight(usual: 0.92);

    [Fact]
    public void SolveBoundaryValues_WhenYIsAMillion_FindsALineFromAGuessOfZero() =>
        Property.ForAll(Generate.Between(-9, 9), Generate.Between(1, 9), Generate.Between(4, 8), (y0, tilt, digits) =>
        {
            // y = 1e6 * (y0 + tilt * t) on a spring that pushes. It is linear in y, so any guess should do
            var tolerance = 1 / Math.Pow(10, digits);
            double Exact(double t) => 1e6 * (y0 + tilt * t);
            var path = DifferentialEquation.SolveBoundaryValues(
                (t, y) => [y[1], -9.8 * y[0] + 9.8 * Exact(t)],
                (start, end) => [start[0] - Exact(0), end[0] - Exact(1)],
                _ => [0, 0],
                (0, 1),
                tolerance);

            Assert.InRange(Math.Abs(path.At(0.5)[0] - Exact(0.5)), 0, 10 * tolerance * 2e7);
        }).CountAtNight(usual: 0.017);

    [Fact]
    public void SolveAdaptively_OverAJump_StaysWithinAHundredTolerances() =>
        Property.ForAll(HardNumbers.Positive(0, 1), Generate.Between(1, 999), Tolerance, (rate, place, tolerance) =>
        {
            // a heater goes on at jump, and then y = 1 - exp(-Rate * (t - jump))
            var jump = place / 1000.0;
            var path = DifferentialEquation.SolveAdaptively(
                (t, y) => -rate * (y - (t > jump ? 1 : 0)), 0, (0, 1), tolerance);

            foreach (var (t, y) in path.Times.Zip(path.Values))
            {
                var exact = t > jump ? -double.ExpM1(-rate * (t - jump)) : 0;
                Assert.InRange(Math.Abs(y - exact), 0, 100 * tolerance);
            }
        }).CountAtNight(usual: 0.24);

    [Fact]
    public void SolveAdaptively_WhenALeakingTankFillsFromZero_StaysWithinThirtyTolerances() =>
        Property.ForAll(Tank, HardNumbers.Positive(-2, 1), Tolerance, (bend, rate, tolerance) =>
        {
            // a root of y rises straight up at 0, where y starts. The rule for the other curves allows 30 too
            var curve = new KnownCurve(bend, rate, Start: 0, WrittenOut: false, Length: 1, Unit: 1, tolerance);
            var path = DifferentialEquation.SolveAdaptively((_, y) => curve.Slope(y), 0, (0, 1), tolerance);

            foreach (var (t, y) in path.Times.Zip(path.Values))
            {
                Assert.InRange(Math.Abs(y - curve.ValueAt(t)), 0, 30 * tolerance);
            }
        }).CountAtNight(usual: 0.82);
}
