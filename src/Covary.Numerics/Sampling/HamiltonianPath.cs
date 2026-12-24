using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.SpecialFunctions.Exponentials;

namespace Covary.Numerics.Sampling;

/// <summary>
/// How the No-U-Turn Sampler makes its next draw: it follows a ball that rolls over the density until it turns back,
/// and chooses a place on its path. The method is that of Hoffman and Gelman (2014), with the choice of Betancourt
/// (2017).
/// </summary>
/// <param name="logDensity">The log density and its gradient.</param>
/// <param name="shape">The lower triangle L of the covariance L * L^T of the density, or of a guess at it.</param>
/// <param name="stepSize">How far to follow the ball in one step, where 1 is a standard deviation.</param>
/// <param name="random">For the push that starts the ball, and for every choice.</param>
internal sealed class HamiltonianPath(
    Func<Vector<double>, Evaluation<double>> logDensity, Matrix<double> shape, double stepSize, Random random)
{
    // a path that needs more is slow, and not wrong
    private const int MostDoublings = 10;

    /// <summary>1 + 2 + 4 + ... + 512 = 1023, for 10 doublings.</summary>
    public const int MostSteps = (1 << MostDoublings) - 1;

    // good steps change the energy by about 1, so an error of 1000 is a ball that has flown off
    private const double LargestError = 1000;

    private readonly Matrix<double> _shapeTransposed = shape.Transpose();

    private double _startEnergy;
    private double _acceptances;
    private int _steps;

    /// <summary>The probability that Metropolis would accept a step of the last path, on average.</summary>
    public double Acceptance => _acceptances / _steps;

    /// <summary>
    /// Whether the ball left the density on the last path, because the density bends too sharply for the size of the
    /// steps. The draws can then miss the part where that happened.
    /// </summary>
    public bool HasDiverged { get; private set; }

    /// <summary>Whether the last path ended at the most steps, before the ball turned back.</summary>
    public bool WasCutShort { get; private set; }

    /// <summary>The next draw and the density there, from the last ones.</summary>
    public (Vector<double> Position, Evaluation<double> Density) Next(
        Vector<double> position, Evaluation<double> density)
    {
        // the momentum p is a random push, a standard normal. The density of a position together with p is
        // density * e^(-p . p / 2), so if p is forgotten at the end, the position has the right density
        var momentum = Vector<double>.Create(position.Length, _ => Normal.Standard.Sample(random));
        var start = new State(position, momentum, density);
        (_startEnergy, _acceptances, _steps) = (start.Energy, 0, 0);
        (HasDiverged, WasCutShort) = (false, false);

        // each place weighs e^-energy, its density together with p, and is chosen in proportion to that
        // double the path each time, forwards or backwards by a coin, so that it could have begun at any of its places
        // to go on at the other end, swap the ends and turn time round
        var path = new Part(start, start, start, momentum, LogWeight: 0, HasStopped: false);
        var step = stepSize;
        for (var doublings = 0; doublings < MostDoublings && !path.HasStopped; doublings++)
        {
            if (random.NextDouble() < 0.5) (path, step) = (path with { First = path.Last, Last = path.First }, -step);

            // a part that turned back is left out whole: a path that began inside it would have stopped before this
            var added = Extend(path.Last, doublings, step);
            if (added.HasStopped) break;

            // prefer the new part, which is further away. Its probability is new weight / old weight, at most 1
            path = Join(path, added, chanceOfSecond: Math.Exp(added.LogWeight - path.LogWeight));
            WasCutShort = doublings == MostDoublings - 1 && !path.HasStopped;
        }

        return (path.Chosen.Position, path.Chosen.Density);
    }

    /// <summary>One step of the leapfrog method. The same step backwards ends where this one began.</summary>
    internal State Leap(State from, double step)
    {
        // half a kick by the gradient, a move, and half a kick. The energy p . p / 2 - log(density) hardly changes
        // for the density e^(-x^2 / 2), from x = 1 and p = 0 with a step of 1: p = -1/2, then x = 1/2, then p = -3/4,
        // and the energy goes from 1/2 to 13/32
        //
        // with x = L * u, the density of u is about as wide in every direction, and its gradient is L^T * gradient
        var halfway = from.Momentum + step / 2 * (_shapeTransposed * from.Density.Gradient);
        var position = from.Position + step * (shape * halfway);
        var density = logDensity(position);

        return new State(position, halfway + step / 2 * (_shapeTransposed * density.Gradient), density);
    }

    /// <summary>The next 2^doublings steps, made of two halves that are made in the same way.</summary>
    private Part Extend(State from, int doublings, double step)
    {
        if (doublings == 0) return OneStep(from, step);

        var near = Extend(from, doublings - 1, step);
        if (near.HasStopped) return near;

        var far = Extend(near.Last, doublings - 1, step);
        if (far.HasStopped) return far;

        // no preference here: the chance is far / (near + far), so each place is chosen in proportion to its weight
        return Join(near, far, chanceOfSecond: 1 / (1 + Math.Exp(near.LogWeight - far.LogWeight)));
    }

    private Part OneStep(State from, double step)
    {
        // the weight is e^-energy, compared with the start. Without errors all places would weigh the same
        var state = Leap(from, step);
        var logWeight = _startEnergy - state.Energy;
        if (double.IsNaN(logWeight)) logWeight = double.NegativeInfinity; // too far away for a double

        _steps++;
        _acceptances += Math.Min(1, Math.Exp(logWeight));
        var hasDiverged = logWeight < -LargestError;
        HasDiverged |= hasDiverged;

        return new Part(state, state, state, state.Momentum, logWeight, hasDiverged);
    }

    private Part Join(Part a, Part b, double chanceOfSecond)
    {
        // the sum of the momenta points from one end towards the other. An end whose momentum is against it comes back
        // a path that goes round a whole circle between two doublings can look straight, so also check each half
        // together with the first place beyond it
        var momenta = a.Momenta + b.Momenta;
        var hasTurned = HasTurned(momenta, a.First, b.Last)
            || HasTurned(a.Momenta + b.First.Momentum, a.First, b.First)
            || HasTurned(a.Last.Momentum + b.Momenta, a.Last, b.Last);

        var chosen = random.NextDouble() < chanceOfSecond ? b.Chosen : a.Chosen;

        return new Part(a.First, b.Last, chosen, momenta, LogOfSum(a.LogWeight, b.LogWeight), hasTurned);
    }

    private static bool HasTurned(Vector<double> momenta, State first, State last) =>
        momenta.Dot(first.Momentum) <= 0 || momenta.Dot(last.Momentum) <= 0;

    /// <summary>The ball at one moment. Its momentum is in the scale of u, where x = L * u.</summary>
    internal readonly record struct State(
        Vector<double> Position, Vector<double> Momentum, Evaluation<double> Density)
    {
        public double Energy => Momentum.Dot(Momentum) / 2 - Density.Value;
    }

    /// <summary>A part of the path, with one place chosen from it, and the sums of its momenta and weights.</summary>
    private sealed record Part(
        State First, State Last, State Chosen, Vector<double> Momenta, double LogWeight, bool HasStopped);
}
