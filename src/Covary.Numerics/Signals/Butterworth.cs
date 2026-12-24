using static Covary.Numerics.ValueChecks;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Signals;

/// <summary>
/// A Butterworth filter, which keeps the waves of a signal below a frequency (low pass), above one (high pass) or
/// between two (band pass). Prefer it to <see cref="Filter"/> for a live signal, for a short recording, or to repeat a
/// published result.
/// </summary>
/// <remarks>
/// It treats the waves that it keeps as equally as it can, without ripples. With a cutoff $f_c$ and an order $n$, a low
/// pass keeps about the share $1 / \sqrt{1 + (f / f_c)^{2n}}$ of the amplitude of a wave with the frequency $f$, and
/// exactly $1 / \sqrt{2}$, or 71% (-3 dB), at the cutoff. A high pass has $f_c / f$ in place of $f / f_c$. A higher
/// order falls faster beyond the cutoff, but rings for longer after a jump. An order of 2 to 4 is common.
/// </remarks>
public sealed class Butterworth
{
    private readonly Section[] _sections;
    private readonly State[] _states;
    private readonly double _fewestSamples;
    private bool _hasStarted;

    private Butterworth(Section[] sections, double period)
    {
        _sections = sections;
        _states = new State[sections.Length];

        // in less than a period, a wave at the cutoff looks like a drift. And what lies beyond the ends is a guess, so
        // its effect has to fade. In a section it falls by a factor of e in (1 + rate^2) / (rate * damping) samples,
        // as its poles have |z|^2 = (1 + rate^2 - rate * damping) / (1 + rate^2 + rate * damping)
        // the slowest section of a low pass takes about order / 10 periods for that
        var slowest = sections.Max(section => (1 + section.Rate * section.Rate) / (section.Rate * section.Damping));
        _fewestSamples = Math.Max(period, slowest);
    }

    /// <summary>Keeps the waves below the cutoff, and the mean.</summary>
    /// <param name="order">
    /// The $n$ of the formula, from 1 to 20. Far beyond the cutoff, the share falls by a factor of $2^n$ when the
    /// frequency doubles.
    /// </param>
    /// <param name="sampleRate">Samples per second, for a cutoff in hertz. Per day is fine too, for both.</param>
    /// <param name="cutoff">Below half the sample rate, the Nyquist frequency.</param>
    public static Butterworth LowPass(int order, double sampleRate, double cutoff) =>
        OneSided(order, sampleRate, cutoff, low: 1, high: 0);

    /// <summary>Keeps the waves above the cutoff, and removes the mean.</summary>
    /// <inheritdoc cref="LowPass" path="/param" />
    public static Butterworth HighPass(int order, double sampleRate, double cutoff) =>
        OneSided(order, sampleRate, cutoff, low: 0, high: 1);

    /// <summary>Keeps the waves between two frequencies. At both of them it keeps 71% of an amplitude.</summary>
    /// <param name="order">As for a low pass and a high pass, one on each side.</param>
    /// <param name="sampleRate">Samples per second, for frequencies in hertz. Per day is fine too, for both.</param>
    /// <param name="low">The lower frequency, above 0.</param>
    /// <param name="high">The upper frequency, below half the sample rate.</param>
    public static Butterworth BandPass(int order, double sampleRate, double low, double high)
    {
        var (lowRate, highRate) = (Rate(low, sampleRate, nameof(low)), Rate(high, sampleRate, nameof(high)));
        if (low >= high) throw new ArgumentException($"low is {low}, but must be below high, {high}", nameof(low));

        // a low pass becomes a band pass with (s^2 + center^2) / (width * s) in place of s. So each of its poles p
        // becomes two, the roots of s^2 - width * p * s + center^2 = 0
        // a pole s belongs to a section with the rate |s| and the damping -2 * Re(s) / |s|
        var width = highRate - lowRate;
        var center = Math.Sqrt(lowRate * highRate);
        var gain = width / center;
        var sections = new List<Section>();
        foreach (var k in Dampings(order))
        {
            // p = -1 has no partner, and its two roots share a section
            if (k == 2)
            {
                sections.Add(new Section(center, gain, Low: 0, Band: gain, High: 0));
                continue;
            }

            // the two roots multiply to center^2. So take the larger one, where nothing cancels, and divide
            var half = width / 2 * new Complex(-k / 2, Math.Sqrt(1 - k * k / 4));
            var root = Complex.Sqrt(half * half - center * center);
            var s = (half + root).Magnitude > (half - root).Magnitude ? half + root : half - root;
            var damping = -2 * s.Real / s.Magnitude;
            sections.Add(new Section(s.Magnitude, damping, Low: 0, Band: gain, High: 0));
            sections.Add(new Section(center * center / s.Magnitude, damping, Low: 0, Band: gain, High: 0));
        }

        return new Butterworth([.. sections], sampleRate / Math.Min(low, high - low));
    }

    /// <summary>
    /// Filters the next sample of a live signal. The first one counts as having always been there, so make a new filter
    /// for another signal.
    /// </summary>
    /// <remarks>
    /// The result comes late, because it cannot use later samples: for slow waves through a low pass, by about
    /// $n / (10 f_c)$ seconds, or $0.16 / f_c$ for order 1, and by more near the cutoff.
    /// </remarks>
    public double Next(double sample)
    {
        CheckFinite(sample, nameof(sample));

        if (!_hasStarted) Settle(_states, sample);
        _hasStarted = true;

        return Step(_states, sample);
    }

    /// <summary>
    /// Filters a whole recording, forwards and then backwards, so that nothing comes late and peaks stay where they
    /// are. It does not change what <see cref="Next"/> gives.
    /// </summary>
    /// <remarks>
    /// Going twice squares the share that it keeps, so a wave at the cutoff keeps half of its amplitude.
    /// <para>
    /// Beyond each end, the recording counts as turned around its last sample, so that a drift goes straight on. There
    /// a low pass gives nearly that sample itself, noise and all, and the others nearly 0. Within about a period of an
    /// end, the values are less certain. For a band pass that is $1 / (f_2 - f_1)$, for a band from $f_1$ to $f_2$, so
    /// a narrow band needs a recording of many periods.
    /// </para>
    /// </remarks>
    /// <param name="samples">
    /// Taken at equal intervals, for at least a period of the cutoff. A high order needs more, and so does a cutoff
    /// just below half the sample rate.
    /// </param>
    public double[] FilterBothWays(ReadOnlySpan<double> samples)
    {
        CheckValues(samples, nameof(samples));
        if (samples.Length < _fewestSamples)
            throw new ArgumentException(
                $"This filter needs at least {Math.Ceiling(_fewestSamples)} samples, but there are {samples.Length}. " +
                "Use a longer recording or a lower order, or fit a line instead", nameof(samples));

        // turned around the last sample, [1, 2, 4] goes on with 6 and 7
        var last = samples.Length - 1;
        var signal = new double[3 * last + 1];
        for (var t = 0; t <= last; t++)
        {
            signal[last - t] = 2 * samples[0] - samples[t];
            signal[2 * last + t] = 2 * samples[last] - samples[last - t];
        }

        samples.CopyTo(signal.AsSpan(last));

        FilterInPlace(signal);
        Array.Reverse(signal);
        FilterInPlace(signal);
        Array.Reverse(signal);

        return signal[last..^last];
    }

    private static Butterworth OneSided(int order, double sampleRate, double cutoff, double low, double high)
    {
        var rate = Rate(cutoff, sampleRate, nameof(cutoff));

        // the section of the pole at -1 has a first order, 1 / (1 + s) for a low pass. That is (1 + s) / (1 + s)^2, so
        // it has a damping of 2 too, and adds the speed
        var sections = Dampings(order).Select(k => new Section(rate, k, low, Band: k == 2 ? 1 : 0, high));

        return new Butterworth([.. sections], sampleRate / cutoff);
    }

    private void FilterInPlace(double[] signal)
    {
        var states = new State[_sections.Length];
        Settle(states, signal[0]);
        for (var t = 0; t < signal.Length; t++)
        {
            signal[t] = Step(states, signal[t]);
        }
    }

    /// <summary>The states after a signal that has always been x: each section is at rest where its input is.</summary>
    private void Settle(State[] states, double x)
    {
        for (var i = 0; i < states.Length; i++)
        {
            states[i] = new State(Position: x, Speed: 0);
            x *= _sections[i].Low;
        }
    }

    /// <summary>One sample through every section, each of which filters what the one before it gives.</summary>
    private double Step(State[] states, double x)
    {
        for (var i = 0; i < states.Length; i++)
        {
            x = _sections[i].Next(ref states[i], x);
        }

        return x;
    }

    /// <summary>
    /// The dampings of the sections of a low pass with a rate of 1. The last is 2 if the order is odd, and never
    /// otherwise.
    /// </summary>
    private static IEnumerable<double> Dampings(int order)
    {
        // far above 20, the sections make some waves so much larger on the way that rounding decides what is left
        ArgumentOutOfRangeException.ThrowIfLessThan(order, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(order, 20);

        // the share 1 / root(1 + f^(2n)) needs n poles at equal angles on the left half of the unit circle
        // two that mirror each other, -cos(a) +- i * sin(a), make 1 / (s^2 + 2 * cos(a) * s + 1), so the damping is
        // 2 * cos(a): root(2) for n = 2, and 1 for n = 3. The 2 is for the pole at -1, which is its own mirror image
        return Enumerable.Range(0, (order + 1) / 2).Select(i => 2 * double.SinPi((2 * i + 1) / (2.0 * order)));
    }

    /// <summary>What a frequency becomes when time goes in steps.</summary>
    private static double Rate(double frequency, double sampleRate, string name)
    {
        CheckCutoff(frequency, sampleRate, name);

        // half a step at this frequency is pi * frequency / sampleRate. The midpoint rule makes fast waves too slow,
        // and the tangent makes up for that, so that the cutoff is exact (the bilinear transform, with prewarping)
        return double.TanPi(frequency / sampleRate);
    }

    private record struct State(double Position, double Speed);

    /// <summary>
    /// A weight on a damped spring, whose other end is moved by the signal. Slow waves carry it along, and fast ones
    /// hardly move it. The filter adds up its position, speed and acceleration with the factors Low, Band and High.
    /// </summary>
    private readonly record struct Section(double Rate, double Damping, double Low, double Band, double High)
    {
        public double Next(ref State state, double x)
        {
            // position' = rate * speed, and speed' = rate * acceleration
            // acceleration = x - position - damping * speed
            //
            // the midpoint rule takes all of these in the middle of the step, half a step from the state, so
            // speed = before + rate * (x - position - damping * speed), and position = before + rate * speed
            var (position, speed) = state;
            var middleSpeed = (speed + Rate * (x - position)) / (1 + Rate * (Rate + Damping));
            var middlePosition = position + Rate * middleSpeed;
            var acceleration = x - middlePosition - Damping * middleSpeed;

            // the other half of the step changes them by as much again
            state = new State(2 * middlePosition - position, 2 * middleSpeed - speed);

            return Low * middlePosition + Band * middleSpeed + High * acceleration;
        }
    }
}
