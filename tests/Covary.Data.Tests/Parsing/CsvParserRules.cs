using System.Text.RegularExpressions;
using Covary.Data.Parsing;
using Covary.Tests;
using QuickCheck;

namespace Covary.Data.Tests.Parsing;

public class CsvParserRules
{
    // a field is in quotes, where two mean one, or has none at all. \z is the end of the text
    private static readonly Regex Grammar = new(
        """
        ^\uFEFF?((?!\z)(?<record>(?<field>"([^"]|"")*"|[^",\r\n]*)(,(?<field>"([^"]|"")*"|[^",\r\n]*))*)(\r?\n|\z))*\z
        """, RegexOptions.ExplicitCapture);

    private static Generator<string> Text { get; } =
        Generate.Elements(",", "\n", "\r\n", "\"\"", "\"a\"", "\"", "\r", "a", "a", " ", "\uFEFF", "\"a,\n\"")
            .Array(0, 12)
            .Select(string.Concat);

    [Fact]
    public void ReadRecord_ForAnyText_SplitsItByTheGrammarOrThrows() =>
        Property.ForAll(Text, text =>
        {
            var match = Grammar.Match(text);
            Property.Cover(match.Success && text.Contains('"'), 10, "quotes in their places");
            Property.Cover(!match.Success, 20, "a text that is not CSV");

            if (!match.Success)
            {
                Assert.Throws<InvalidDataException>(() => ReadAll(text));
                return;
            }

            var fields = match.Groups["field"].Captures;
            var expected = match.Groups["record"].Captures.Select(record => fields
                .Where(field => field.Index >= record.Index && EndOf(field) <= EndOf(record))
                .Select(field => field.Value switch
                {
                    "" => null,
                    ['"', .. var quoted, '"'] => quoted.Replace("\"\"", "\""),
                    var plain => plain,
                })
                .ToArray());

            Assert.Equal(expected, ReadAll(text));
        }).CheckOn(500);

    private static int EndOf(Capture capture) => capture.Index + capture.Length;

    private static List<string?[]> ReadAll(string text)
    {
        var parser = new CsvParser(new StringReader(text));
        var records = new List<string?[]>();
        while (parser.ReadRecord() is { } record) records.Add(record);

        return records;
    }
}
