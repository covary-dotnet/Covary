using System.Text;
using Covary.Data.Parsing;

namespace Covary.Data;

/// <summary>
/// Reads comma-separated values (CSV), such as a table saved from a spreadsheet, into a type that you choose. A missing
/// or badly written value is an error, and never a silent 0.
/// </summary>
public static class Csv
{
    // .NET's own UTF-8 puts a question mark in place of what it cannot read, without a word
    private static readonly UTF8Encoding Utf8 = new(
        encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);

    /// <summary>
    /// Reads each record of a file into your own type. Columns are found by name, so their order does not matter and
    /// the file can have others. The file is opened when you enumerate, and closed when you reach the end or stop.
    /// </summary>
    /// <param name="path">Such as "readings.csv". The text has to be UTF-8.</param>
    /// <param name="map">Makes your type from a record, such as <c>row => row.Double("time")</c>.</param>
    /// <param name="missing">Texts that stand for a missing field, such as n/a.</param>
    /// <remarks>
    /// Each time you enumerate, the file is read again, so call ToList() if you need the records more than once. For
    /// text in another encoding or in memory, pass a TextReader. That overload also says what counts as missing.
    /// </remarks>
    /// <exception cref="InvalidDataException">
    /// Thrown while enumerating, if the text is not UTF-8 or not valid CSV, does not have the columns, fields and
    /// values asked for, or has two columns with a name asked for.
    /// </exception>
    /// <exception cref="FileNotFoundException">There is no file at the path.</exception>
    public static IEnumerable<T> Read<T>(string path, Func<CsvRow, T> map, params string[] missing)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(map);
        ArgumentNullException.ThrowIfNull(missing);

        // a wrong path should fail here too, and not where the records are used
        var file = Path.GetFullPath(path);
        if (!File.Exists(file)) throw new FileNotFoundException($"There is no file {file}", file);

        return ReadFile(file, map, [.. missing]);
    }

    /// <summary>
    /// Reads each record into your own type. Columns are found by name, so their order does not matter and the file can
    /// have others. Records are read as you enumerate, and only once, so call ToList() if you need them again. Close
    /// the reader yourself afterwards.
    /// </summary>
    /// <remarks>
    /// A field is missing if it is empty, or if its whole text is in missing, such as n/a. An empty field in quotes is
    /// an empty string, unless "" is in missing.
    /// A blank line is an error, but in a file with one column it is a record with a missing field.
    /// Errors count the header as record 1. A line break inside quotes does not start a new record.
    /// A column is looked up when a record asks for it, so a file with no records gives no error for one it lacks.
    /// </remarks>
    /// <exception cref="InvalidDataException">
    /// Thrown while enumerating, if the file is not valid CSV, does not have the columns, fields and values asked for,
    /// or has two columns with a name asked for.
    /// </exception>
    /// <exception cref="InvalidOperationException">Thrown if the records are enumerated a second time.</exception>
    public static IEnumerable<T> Read<T>(TextReader input, Func<CsvRow, T> map, params string[] missing)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(map);
        ArgumentNullException.ThrowIfNull(missing);

        // a bad argument should fail at Read, even if nobody asks for the first record
        return ReadRecords(new CsvParser(input), map, [.. missing]);
    }

    private static IEnumerable<T> ReadFile<T>(string file, Func<CsvRow, T> map, HashSet<string> missing)
    {
        // the parser skips a byte order mark. A StreamReader that finds one changes to .NET's own UTF-8
        using var input = new StreamReader(file, Utf8, detectEncodingFromByteOrderMarks: false);
        using var records = ReadRecords(new CsvParser(input), map, missing).GetEnumerator();

        while (MoveNext()) yield return records.Current;

        bool MoveNext()
        {
            try
            {
                return records.MoveNext();
            }
            catch (DecoderFallbackException error)
            {
                throw new InvalidDataException(
                    $"{file} is not UTF-8. Save it as UTF-8, or pass a TextReader with its encoding", error);
            }
        }
    }

    private static IEnumerable<T> ReadRecords<T>(CsvParser parser, Func<CsvRow, T> map, HashSet<string> missing)
    {
        // a second pass would take the next record for the header
        if (parser.RecordNumber > 0)
            throw new InvalidOperationException("These records can be read only once. Call ToList() first");

        var header = ReadHeader(parser);
        var columns = IndexByName(header);

        while (parser.ReadRecord() is { } fields)
        {
            if (fields.Length != header.Length)
            {
                // a blank line reads as one field with nothing in it
                var got = fields is [null] ? "a blank line" : $"{fields.Length}";
                throw new InvalidDataException(
                    $"Record {parser.RecordNumber}: expected {header.Length} fields, but got {got}");
            }

            yield return map(new CsvRow(parser.RecordNumber, header, columns, fields, missing));
        }
    }

    private static string[] ReadHeader(CsvParser parser)
    {
        var fields = parser.ReadRecord()
            ?? throw new InvalidDataException("Expected a header, but there is nothing to read");

        // some programs leave the name of an index column empty
        return [.. fields.Select(name => name ?? "")];
    }

    private static Dictionary<string, int> IndexByName(string[] header) =>
        // a repeated name is left out, because picking one of its columns would be a guess
        header
            .Index()
            .GroupBy(column => column.Item)
            .Where(sameName => sameName.Count() == 1)
            .ToDictionary(sameName => sameName.Key, sameName => sameName.Single().Index);
}
