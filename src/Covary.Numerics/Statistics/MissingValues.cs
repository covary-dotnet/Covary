using System.Numerics;
using System.Runtime.InteropServices;
using Covary.Numerics.Calculus;

namespace Covary.Numerics.Statistics;

/// <summary>Leaves out records with missing values, for a calculation that needs every value.</summary>
public static class MissingValues
{
    /// <summary>
    /// Splits records into those that have all of these values, and those that miss at least one. A value is missing if
    /// it is null, DBNull, a blank text, or a number that is NaN, as a Complex is if either part of it is.
    /// </summary>
    /// <param name="records">
    /// For two lists, pass <c>x.Zip(y)</c> in one call, because skipped one by one they no longer match. Check first
    /// that they are equally long, as Zip does not.
    /// </param>
    /// <param name="value">A value that the calculation uses, as in <c>h => h.Area</c>, and not a condition.</param>
    /// <param name="more">The other values that it uses. A record is kept or skipped as a whole.</param>
    /// <returns>Both parts in the order of the records.</returns>
    /// <remarks>
    /// Any other value counts as there. SkipMissing does not look inside a tuple, an array or a type of your own, so
    /// give it their parts, as in <c>pair => pair.First</c>.
    /// <para>
    /// If large results are missing more often than small ones, the rest misleads, so look at the skipped ones.
    /// </para>
    /// <para>
    /// Do not skip before a forecast, a signal filter or a Fourier transform. They take equal steps of time, and
    /// every later value would count for the wrong time.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// A value is an option of F#, which could hide a NaN. Use Option.toNullable or ValueOption.toNullable, or
    /// Option.toObj for text.
    /// </exception>
    public static (T[] Kept, T[] Skipped) SkipMissing<T>(
        this IEnumerable<T> records, Func<T, object?> value, params ReadOnlySpan<Func<T, object?>> more)
    {
        ArgumentNullException.ThrowIfNull(records);
        ArgumentNullException.ThrowIfNull(value);
        foreach (var other in more) ArgumentNullException.ThrowIfNull(other, nameof(more));

        var others = more.ToArray();
        var parts = records.ToLookup(record =>
            IsMissing(value(record), nameof(value)) || others.Any(read => IsMissing(read(record), nameof(more))));

        return ([.. parts[false]], [.. parts[true]]);
    }

    private static bool IsMissing(object? value, string name) => value switch
    {
        null or DBNull => true,
        string text => string.IsNullOrWhiteSpace(text),
        double number => double.IsNaN(number),
        float number => float.IsNaN(number),
        Half number => Half.IsNaN(number),
        NFloat number => NFloat.IsNaN(number),
        Complex number => double.IsNaN(number.Real) || double.IsNaN(number.Imaginary),
        Dual number => double.IsNaN(number.Value),
        _ when IsOptionOfFSharp(value.GetType()) => throw new ArgumentException(
            $"{name} gives an option of F#, and SkipMissing does not look inside one. End it with Option.toNullable " +
            "or ValueOption.toNullable, or with Option.toObj for text", name),
        _ => false
    };

    // by name, as Covary does not depend on FSharp.Core. Few types are generic, so the names are seldom read
    private static bool IsOptionOfFSharp(Type type) => type is
        { IsGenericType: true, Namespace: "Microsoft.FSharp.Core", Name: "FSharpOption`1" or "FSharpValueOption`1" };
}
