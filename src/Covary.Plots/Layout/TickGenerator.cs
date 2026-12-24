using System.Globalization;

namespace Covary.Plots.Layout;

/// <summary>Chooses the values to mark along an axis.</summary>
internal static class TickGenerator
{
    // six steps are easy to read. Padding makes an axis 8% wider than its data, and 6 * 1.08 = 6.48
    // so with 6 here, a die with outcomes from 1 to 6 would only just miss a label for each one
    private const double MostSteps = 6.5;

    // dividing doubles can miss a whole number by a little: 0.6 / 0.1 gives 5.999...
    // so a value this close to one counts as reaching it
    private const double Rounding = 1e-9;

    /// <summary>Marks round values across the range. There are 2 to 7 of them.</summary>
    public static Tick[] Between(AxisRange range)
    {
        // a tick is a whole multiple of the step, so with a step of 0.5 they are 1, 1.5, 2 and never 1.13, 1.63, 2.13
        // this also lands on 0 whenever 0 is in range
        var (multiple, exponent) = ChooseStep(range.Width / MostSteps);
        var step = multiple * Math.Pow(10, exponent);

        // a tick on the very end of the range counts, even if rounding puts it just outside
        var tolerance = range.Tolerance(step);
        var first = Math.Ceiling((range.Min - tolerance) / step);
        var last = Math.Floor((range.Max + tolerance) / step);

        // multiply for each tick. Adding the step again and again would build up its rounding error
        var ticks = new Tick[(int)(last - first) + 1];
        for (var i = 0; i < ticks.Length; i++)
        {
            var value = (first + i) * step;
            ticks[i] = new Tick(value, Format(value, range.Size, exponent));
        }

        return ticks;
    }

    /// <summary>
    /// Marks powers of ten, given the logarithms to base 10 of the two ends. A short range has 2 and 5 between them.
    /// </summary>
    public static Tick[] BetweenLogs(AxisRange logs)
    {
        // from 3 to 8 there is no power of ten at all, so mark round values as on a linear axis
        if (logs.Width < 1 - Rounding)
            return Between(new AxisRange(Math.Pow(10, logs.Min), Math.Pow(10, logs.Max)));

        // 1, 2, 5 and 10 are about equally far apart, as their logarithms are 0, 0.30, 0.70 and 1
        int[] multiples = 3 * logs.Width <= MostSteps ? [1, 2, 5] : [1];

        // a long range skips powers: from 10^-12 to 1 the step is 2, which marks 10^-12, 10^-10 and so on
        var (multiple, exponent) = ChooseStep(Math.Max(1, logs.Width / MostSteps));
        var step = multiple * (int)Math.Pow(10, exponent);

        var marks = new List<(int Multiple, int Power)>();
        for (var power = step * (int)Math.Floor(logs.Min / step); power <= logs.Max + Rounding; power += step)
        {
            foreach (var m in multiples)
            {
                var log = power + Math.Log10(m);
                if (log < logs.Min - Rounding || log > logs.Max + Rounding) continue;

                marks.Add((m, power));
            }
        }

        // more zeros than in 0.0001 or 1000000 are hard to count, and one such label gives them all an exponent
        var useExponents = marks.Any(mark => mark.Power is < -4 or > 6);

        return [.. marks.Select(mark => PowerTick(mark.Multiple, mark.Power, useExponents))];
    }

    /// <summary>Rounds a step up to 1, 2 or 5 times a power of ten.</summary>
    private static (int Multiple, int Exponent) ChooseStep(double rough)
    {
        // people count easily in 1s, 2s and 5s, because each divides 10
        // write rough = m * 10^e with 1 <= m < 10, then round m up to 1, 2, 5 or 10
        // for example 0.13 = 1.3 * 10^-1, so the step is 2 * 10^-1 = 0.2
        var exponent = Exponent(rough);
        var m = rough / Math.Pow(10, exponent);

        return m switch
        {
            <= 1 + Rounding => (1, exponent),
            <= 2 + Rounding => (2, exponent),
            <= 5 + Rounding => (5, exponent),
            _ => (1, exponent + 1), // 10 * 10^e
        };
    }

    private static string Format(double value, double size, int stepExponent)
    {
        // the step decides the decimals: 0.2 = 2 * 10^-1 needs one, and 20 needs none
        // choosing them from the size of the values instead would give every tick near 1700000000 the label 1.7E+9
        var decimals = Math.Max(0, -stepExponent);

        // a double holds every whole number up to about 9e15, so 1e15 is safe. Below 1e-4 the label is mostly zeros
        if (size is >= 1e-4 and < 1e15) return value.ToString($"F{decimals}", CultureInfo.InvariantCulture);
        if (value == 0) return "0";

        // written as d.ddd * 10^n, a value needs one digit for each power of ten between its size and the step
        var digits = new string('0', Math.Max(0, Exponent(size) - stepExponent));

        return value.ToString($"0.{digits}E+0", CultureInfo.InvariantCulture);
    }

    private static Tick PowerTick(int multiple, int power, bool useExponent)
    {
        var value = multiple * Math.Pow(10, power);
        var label = useExponent
            ? $"{multiple}E{power:+0;-0}"
            : value.ToString($"F{Math.Max(0, -power)}", CultureInfo.InvariantCulture);

        return new Tick(value, label, IsMinor: multiple > 1);
    }

    /// <summary>The power of ten in scientific notation. 1700 is 1.7 * 10^3, so it gives 3.</summary>
    private static int Exponent(double value) => (int)Math.Floor(Math.Log10(value));
}
