using Covary.Numerics.SpecialFunctions;

namespace Covary.GaussianProcesses;

/// <summary>
/// A Matern curve as a state that moves along x: its value, and also its first derivative for Matern32, and the second
/// for Matern52. Once the state is known at a point, the curve before it says nothing more about the curve after it.
/// </summary>
internal sealed class MaternStateSpace
{
    // let z = root(2 * nu) * x / l. A Matern curve then follows (d/dz + 1)^size f = white noise:
    //   Matern12:   f' = -f + noise
    //   Matern32:  f'' = -f - 2f' + noise
    //   Matern52: f''' = -f - 3f' - 3f'' + noise
    // so with the state s = (f, f', f'') it is s' = A * s + noise, and the last row of A has these numbers
    private static readonly double[][] LastRows = [[-1], [-1, -2], [-1, -3, -3]];

    private static readonly double[] Factorials = [1, 1, 2, 6, 24];

    private readonly double _lengthScale;
    private readonly double _root;
    private readonly StateMatrix _a;
    private readonly StateMatrix[] _powers;
    private readonly StateMatrix[] _noises;
    private readonly double _q;

    /// <param name="size">How many numbers the state has: 1 for Matern12, 2 for Matern32 and 3 for Matern52.</param>
    /// <param name="lengthScale">That of the kernel.</param>
    /// <param name="variance">That of the kernel.</param>
    public MaternStateSpace(int size, double lengthScale, double variance)
    {
        Size = size;
        _lengthScale = lengthScale;
        _root = Math.Sqrt(2 * size - 1);
        _a = new StateMatrix(size, size);
        for (var i = 0; i < size; i++)
        {
            if (i > 0) _a[i - 1, i] = 1;
            _a[size - 1, i] = LastRows[size - 1][i];
        }

        // without noise, s(z) = exp(A * z) * s(0). Let N = A + I, so exp(A * z) = exp(-z) * exp(N * z)
        // N^size = 0, so the series ends: exp(N * z) = I + z * N + z^2 / 2 * N^2
        var n = _a + StateMatrix.Identity(size);
        _powers = new StateMatrix[size];
        _powers[0] = StateMatrix.Identity(size);
        for (var j = 1; j < size; j++) _powers[j] = 1.0 / j * (n * _powers[j - 1]);

        // noise enters the last number of the state, and at a distance u it has become g(u) = exp(A * u) * (0, 0, 1),
        // which is exp(-u) * sum_j(u^j * c_j), where c_j is the last column of N^j / j!. So a step of z collects
        // Q = q * integral_0^z(g(u) * g(u)^T du)
        // start with a step without end, where the integral of u^k * exp(-2u) is k! / 2^(k + 1)
        _noises = new StateMatrix[2 * size - 1];
        Array.Fill(_noises, new StateMatrix(size, size));
        for (var i = 0; i < size; i++)
        {
            for (var j = 0; j < size; j++)
            {
                var (ci, cj) = (_powers[i].Column(size - 1), _powers[j].Column(size - 1));
                var integral = Factorials[i + j] / Math.Pow(2, i + j + 1);
                _noises[i + j] += integral * (ci * cj.Transpose());
            }
        }

        // after such a step nothing is left of the state before, so Q is the prior covariance. Its first entry is the
        // variance of the kernel, which gives q
        var sum = _noises.Aggregate((left, right) => left + right);
        _q = variance / sum[0, 0];
        _noises = [.. _noises.Select(noise => _q * noise)];
        Prior = _q * sum;
    }

    /// <summary>How many numbers the state has.</summary>
    public int Size { get; }

    /// <summary>The covariance of the state before any observation, the same at every x.</summary>
    public StateMatrix Prior { get; }

    /// <summary>A step of dx takes the state to F * state + noise, and Q is the covariance of that noise.</summary>
    public (StateMatrix F, StateMatrix Q) Step(double dx)
    {
        // for Matern12, F = exp(-z) and Q = v * (1 - exp(-2z)), so F^2 * v + Q is the variance v again
        // Prior - F * Prior * F^T is Q for every Matern, but for close observations those two are nearly equal, and a
        // subtraction leaves only rounding: for Matern52 and z = 0.001, Q starts with 3e-16 * v. So take the integral
        //
        // the share of the integral of u^k * exp(-2u) below z is P(k + 1, 2z), the incomplete gamma function, and
        // P(k, w) = P(k + 1, w) + w^k * exp(-w) / k!, so start at the last one and add
        var z = Distance(dx);
        var last = _noises.Length;
        var share = GammaFunction.RegularizedLower(last, 2 * z);
        var q = share * _noises[last - 1];
        for (var k = last - 1; k > 0; k--)
        {
            share += Math.Pow(2 * z, k) * Math.Exp(-2 * z) / Factorials[k];
            q += share * _noises[k - 1];
        }

        return (Transition(z), q);
    }

    /// <summary>
    /// The derivatives of F and Q by the log of the length scale. By the log of the variance they are 0 and Q.
    /// </summary>
    public (StateMatrix F, StateMatrix Q) LengthScaleDerivative(double dx)
    {
        // z is proportional to 1 / l, so dz / d log(l) = -z
        // dF/dz = A * F, and dQ/dz = q * g(z) * g(z)^T, where g(z) is the last column of F
        var z = Distance(dx);
        var f = Transition(z);
        var g = f.Column(Size - 1);

        return (-z * (_a * f), -z * _q * (g * g.Transpose()));
    }

    /// <summary>
    /// dx in the units of z. At 700 nothing is left of the state, as exp(-700) is 1e-304. A long step of training can
    /// make the length scale so short that z^2 would be infinite.
    /// </summary>
    private double Distance(double dx) => Math.Min(_root * (dx / _lengthScale), 700);

    private StateMatrix Transition(double z)
    {
        var f = _powers[^1];
        for (var j = Size - 2; j >= 0; j--) f = z * f + _powers[j];

        return Math.Exp(-z) * f;
    }
}
