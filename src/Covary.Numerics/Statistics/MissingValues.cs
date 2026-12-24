namespace Covary.Numerics.Statistics;

/// <summary>Leaves out records with missing values, for a calculation that needs every value.</summary>
public static class MissingValues
{
    /// <summary>
    /// Splits records into those that have all of these values, and those that miss at least one. A value is missing if
    /// it is null, NaN or a blank text.
    /// </summary>
    /// <param name="records">
    /// For two lists, pass <c>x.Zip(y)</c> in one call, because skipped one by one they no longer match. Check first
    /// that they are equally long, as Zip does not.
    /// </param>
    /// <param name="value">A value that the calculation uses, as in <c>h => h.Area</c>, and not a condition.</param>
    /// <param name="more">The other values that it uses. A record is kept or skipped as a whole.</param>
    /// <returns>Both parts in the order of the records.</returns>
    /// <remarks>
    /// If large results are missing more often than small ones, the rest misleads, so look at the skipped ones.
    /// <para>
    /// Do not skip before a forecast, a signal filter or a Fourier transform. They take equal steps of time, and
    /// every later value would count for the wrong time.
    /// </para>
    /// </remarks>
    public static (T[] Kept, T[] Skipped) SkipMissing<T>(
        this IEnumerable<T> records, Func<T, object?> value, params ReadOnlySpan<Func<T, object?>> more)
    {
        ArgumentNullException.ThrowIfNull(records);
        ArgumentNullException.ThrowIfNull(value);
        foreach (var other in more) ArgumentNullException.ThrowIfNull(other, nameof(more));

        Func<T, object?>[] values = [value, .. more];
        var parts = records.ToLookup(record => values.Any(read => IsMissing(read(record))));

        return ([.. parts[false]], [.. parts[true]]);
    }

    private static bool IsMissing(object? value) => value switch
    {
        null or DBNull or double.NaN or float.NaN => true,
        Half half => Half.IsNaN(half),
        string text => string.IsNullOrWhiteSpace(text),
        _ => false
    };
}
