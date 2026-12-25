using System.Globalization;
using System.Text;
using Covary.Tests;
using QuickCheck;

namespace Covary.Data.Tests;

public class CsvRules
{
    // the characters that mean something in a file, and some that do not. The last is a byte order mark
    private static Generator<string> Text { get; } =
        Generate.String(Generate.Elements(',', '"', '\n', '\r', ' ', 'a', '7', '\t', ';', '\u00E9', '\uFEFF'), 0, 6);

    private static Generator<Table> Tables { get; } =
        from names in Generate.HashSet(Text, 1, 5)
        from count in Generate.Between(0, 8)
        from fields in Text.OrNull(0.2).Array(names.Count, names.Count).Array(count, count)
        from quotes in Generate.Boolean().Array(1, 7)
        from lineBreak in Generate.Elements("\n", "\r\n")
        from endsWithBreak in Generate.Boolean()
        select new Table([.. names], fields, quotes, lineBreak, endsWithBreak);

    [Fact]
    public void Read_ForAnyTable_GivesEveryFieldBack() =>
        Property.ForAll(Tables, table =>
        {
            var fields = table.Records.SelectMany(record => record).ToArray();
            Property.Cover(table.Names.Length == 1, 5, "a single column");
            Property.Cover(fields.Contains(null) && fields.Contains(""), 5, "a missing field and an empty text");
            Property.Cover(fields.Any(text => text?.Contains('\n') == true), 30, "a line break in a field");

            using var file = new StringReader(table.Written());
            var records = Csv.Read(file, row => table.Names.Select(row.StringOrNull).ToArray());

            Assert.Equal(table.Records, records);
        }).CheckOn(300);

    [Fact]
    public void EveryMethod_ForAnyValue_ReadsItAndRefusesItWithALetterInside() =>
        Property.ForAll(
            Generate.Tuple(Generate.FloatingPoint<double>(), Generate.Integer<int>()),
            Generate.Tuple(Generate.DateTimeOffset(), Generate.Between(0, 7)),
            Generate.Tuple(Generate.Integer<long>(), Generate.Between(0, 6), Generate.Between(0, 100)),
            (numbers, time, grouped) =>
            {
                var ((number, whole), (drawnMoment, decimals)) = (numbers, time);
                var (digits, places, damaged) = grouped;
                if (!double.IsFinite(number)) number = 0.1;

                // as many decimals of a second as are written
                var ticksPerStep = (long)Math.Pow(10, 7 - decimals);
                var moment = drawnMoment.AddTicks(-(drawnMoment.Ticks % ticksPerStep));
                var fraction = decimals == 0 ? "" : "." + new string('f', decimals);
                var zone = moment.Offset == TimeSpan.Zero && whole % 2 == 0 ? "'Z'" : "zzz";
                var timestamp = Write(moment, $"yyyy-MM-ddTHH:mm:ss{fraction}{zone}");
                var amount = digits / (decimal)Math.Pow(10, places);
                var day = DateOnly.FromDateTime(moment.Date);
                var nearest = double.Parse(Write(amount, "0.######"), CultureInfo.InvariantCulture);

                // 17 digits settle every double. The 16 that .NET writes for 2^-25 belong to the double below it
                AssertReads(number, Write(number, "E16"), (row, name) => row.Double(name));
                AssertReads(whole, Write(whole, "D"), (row, name) => row.Int(name));
                AssertReads(moment, timestamp, (row, name) => row.Timestamp(name));
                AssertReads(moment.Offset, timestamp, (row, name) => row.Timestamp(name).Offset);
                AssertReads(day, Write(day, "yyyy-MM-dd"), (row, name) => row.Date(name));
                AssertReads(nearest, Write(amount, "#,0.######"), (row, name) => row.GroupedDouble(name));

                void AssertReads<T>(T expected, string text, Func<CsvRow, string, T> read)
                {
                    Assert.Equal(expected, ReadOne(text));

                    var place = damaged % (text.Length + 1);
                    var error = Assert.Throws<InvalidDataException>(() => ReadOne(text.Insert(place, "x")));
                    Assert.StartsWith("Record 2, 'value':", error.Message);

                    T ReadOne(string field) =>
                        Csv.Read(new StringReader($"value\n\"{field}\""), row => read(row, "value")).Single();
                }
            }).CheckOn(300);

    private static string Write(IFormattable value, string format) =>
        value.ToString(format, CultureInfo.InvariantCulture);

    /// <summary>A table and the choices that the program that writes it has. Null is a missing field.</summary>
    private sealed record Table(
        string[] Names, string?[][] Records, bool[] Quotes, string LineBreak, bool EndsWithBreak)
    {
        public string Written()
        {
            var text = new StringBuilder();
            var count = 0;
            string?[][] records = [Names, .. Records];
            foreach (var record in records)
            {
                if (text.Length > 0) text.Append(LineBreak);
                text.AppendJoin(',', record.Select(WriteField));
            }

            // a single missing field at the end is an empty line, and without its line break it would not be there
            if (EndsWithBreak || records[^1] is [null]) text.Append(LineBreak);

            return text.ToString();

            string WriteField(string? field)
            {
                if (field is null) return "";

                // quotes tell an empty text from a missing one, and a byte order mark from one that belongs to the file
                var needsQuotes = field is "" or ['\uFEFF', ..] || field.AsSpan().ContainsAny(",\"\r\n");

                return needsQuotes || Quotes[count++ % Quotes.Length] ? $"\"{field.Replace("\"", "\"\"")}\"" : field;
            }
        }
    }
}
