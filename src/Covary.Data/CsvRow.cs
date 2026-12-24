using System.Globalization;

namespace Covary.Data;

/// <summary>
/// One record of a CSV file. Each method reads a column by its exact name in the header. A missing value is an error,
/// unless the method ends in OrNull.
/// </summary>
public readonly struct CsvRow
{
    // Z means UTC and zzz is an offset such as +01:00. The F digits are optional fractions of a second
    private static readonly string[] TimestampFormats =
    [
        "yyyy-MM-ddTHH:mm:ss.FFFFFFFZ",
        "yyyy-MM-ddTHH:mm:ss.FFFFFFFzzz"
    ];

    private readonly int _recordNumber;
    private readonly string[] _header;
    private readonly Dictionary<string, int> _columns;
    private readonly string?[] _fields;
    private readonly HashSet<string> _missing;

    internal CsvRow(
        int recordNumber,
        string[] header,
        Dictionary<string, int> columns,
        string?[] fields,
        HashSet<string> missing)
    {
        _recordNumber = recordNumber;
        _header = header;
        _columns = columns;
        _fields = fields;
        _missing = missing;
    }

    /// <summary>Returns the text of the field, with any spaces but without the quotes around a quoted field.</summary>
    public string String(string column) =>
        StringOrNull(column) ?? throw Error(column, "is a missing value. Only the OrNull methods allow one");

    /// <summary>The same as <see cref="String"/>, but a missing value gives null.</summary>
    public string? StringOrNull(string column) =>
        Field(column) is { } text && !_missing.Contains(text) ? text : null;

    /// <summary>Reads a finite number such as -1.5 or $2 \times 10^{-3}$. Thousands separators are an error.</summary>
    public double Double(string column)
    {
        // Float allows a sign, a decimal point, an exponent and spaces around the number, but no thousands separators.
        // 1,000 is a thousand in some countries and one in others, so it is an error instead of a guess
        if (!TryParseFinite(String(column), NumberStyles.Float, out var value))
            throw Error(column, "is not a finite number");

        return value;
    }

    /// <summary>The same as <see cref="Double"/>, but a missing value gives null.</summary>
    public double? DoubleOrNull(string column) => StringOrNull(column) is null ? null : Double(column);

    /// <summary>
    /// Reads a finite number that can have a comma before every three digits, such as 1,234,567.5 or 1250. A comma
    /// anywhere else is an error. Do not use it for a file with decimal commas, where 1,250 means 1.25.
    /// </summary>
    public double GroupedDouble(string column)
    {
        var text = String(column);

        // AllowThousands takes a comma anywhere before the decimal point, so on its own it would read 1,5 as 15
        const NumberStyles styles = NumberStyles.Float | NumberStyles.AllowThousands;
        if ((text.Contains(',') && !HasGroupsOfThree(text)) || !TryParseFinite(text, styles, out var value))
            throw Error(column, "is not a finite number such as 1250.5 or 1,250.5");

        return value;
    }

    /// <summary>The same as <see cref="GroupedDouble"/>, but a missing value gives null.</summary>
    public double? GroupedDoubleOrNull(string column) => StringOrNull(column) is null ? null : GroupedDouble(column);

    /// <summary>Reads a whole number such as -3. A decimal point is an error, even in 3.0.</summary>
    public int Int(string column)
    {
        if (!int.TryParse(String(column), NumberStyles.Integer, CultureInfo.InvariantCulture, out var value))
            throw Error(column, "is not a whole number from -2147483648 to 2147483647");

        return value;
    }

    /// <summary>The same as <see cref="Int"/>, but a missing value gives null.</summary>
    public int? IntOrNull(string column) => StringOrNull(column) is null ? null : Int(column);

    /// <summary>Reads an ISO 8601 date such as 2026-03-31. Use Convert for a date in another format.</summary>
    public DateOnly Date(string column)
    {
        // 01/03/2026 is in January in some countries and in March in others, so only one format is accepted
        if (!DateOnly.TryParseExact(
                String(column),
                "yyyy-MM-dd",
                CultureInfo.InvariantCulture,
                DateTimeStyles.None,
                out var value))
        {
            throw Error(column, "is not a year, month and day such as 2026-03-31");
        }

        return value;
    }

    /// <summary>The same as <see cref="Date"/>, but a missing value gives null.</summary>
    public DateOnly? DateOrNull(string column) => StringOrNull(column) is null ? null : Date(column);

    /// <summary>
    /// Reads an ISO 8601 date and time with Z or an offset, such as 2026-03-01T09:30:00Z or
    /// 2026-03-01T09:30:00.25+01:00. Seconds are required, and can have at most 7 decimals because that is all a
    /// DateTimeOffset holds.
    /// </summary>
    public DateTimeOffset Timestamp(string column)
    {
        // without Z or an offset, .NET would assume the time zone of the machine
        // the same file would then give different times on different machines, so both formats demand one
        if (!DateTimeOffset.TryParseExact(
                String(column),
                TimestampFormats,
                CultureInfo.InvariantCulture,
                DateTimeStyles.None,
                out var value))
        {
            throw Error(
                column,
                "is not a date and time with seconds (at most 7 decimals) and Z or an offset, " +
                "such as 2026-03-01T09:30:00Z");
        }

        return value;
    }

    /// <summary>The same as <see cref="Timestamp"/>, but a missing value gives null.</summary>
    public DateTimeOffset? TimestampOrNull(string column) => StringOrNull(column) is null ? null : Timestamp(column);

    /// <summary>
    /// Reads the text of the field with your own function. If the function throws, the error names the record and the
    /// column, and has the original exception inside.
    /// </summary>
    public T Convert<T>(string column, Func<string, T> convert)
    {
        ArgumentNullException.ThrowIfNull(convert);

        var text = String(column);
        try
        {
            return convert(text);
        }
        catch (Exception error)
        {
            throw Error(column, "could not be converted", error);
        }
    }

    /// <summary>For value types only. For a class, call Convert if StringOrNull is not null.</summary>
    public T? ConvertOrNull<T>(string column, Func<string, T> convert) where T : struct =>
        StringOrNull(column) is null ? null : Convert(column, convert);

    private string? Field(string column) =>
        _columns.TryGetValue(column, out var index) ? _fields[index] : throw HeaderError(column);

    /// <summary>Whether the commas are where they belong. The rest of the text does not have to be a number.</summary>
    private static bool HasGroupsOfThree(string text)
    {
        // -1,234,567.5 has the groups 1, 234 and 567
        var groups = text.Trim().TrimStart('-', '+').Split('.')[0].Split(',');

        // the first cannot start with 0, because 0,125 is an eighth written with a decimal comma, and not 125
        return groups[0] is [>= '1' and <= '9', ..] and { Length: <= 3 }
            && groups.Skip(1).All(group => group.Length == 3 && group.All(char.IsAsciiDigit));
    }

    private static bool TryParseFinite(string text, NumberStyles styles, out double value) =>
        // numbers too large for a double parse as infinity, so the finite check catches them as well
        double.TryParse(text, styles, CultureInfo.InvariantCulture, out value) && double.IsFinite(value);

    /// <summary>The problem follows the text of the field, as in 'high' is not a finite number.</summary>
    private InvalidDataException Error(string column, string problem, Exception? inner = null) =>
        new($"Record {_recordNumber}, '{column}': '{Field(column)}' {problem}", inner);

    /// <summary>A name cannot be looked up if no column has it, or more than one.</summary>
    private InvalidDataException HeaderError(string name)
    {
        var numbers = _header
            .Index()
            .Where(column => column.Item == name)
            .Select(column => column.Index + 1)
            .ToArray();

        if (numbers.Length > 0)
            return new InvalidDataException(
                $"Record 1: columns {string.Join(" and ", numbers)} have the same name '{name}'");

        // quotes around each name, because a name can have a comma in it or a space at the end
        var names = string.Join(", ", _header.Select(other => $"'{other}'"));
        return new InvalidDataException($"Record 1: there is no column '{name}'. The columns are {names}");
    }
}
