using System.Globalization;

namespace Covary.Data.Tests;

/// <summary>Numbers as files hold them: with exponents, quotes and groups, up to the ends of a double.</summary>
public class CsvNumberTests
{
    // a comma for the decimal point, a minus sign that is not "-", and digits that are not 0 to 9
    [Theory]
    [InlineData("")]
    [InlineData("de-DE")]
    [InlineData("sv-SE")]
    [InlineData("ar-SA")]
    [InlineData("fa-IR")]
    public void Double_WhateverTheCulture_GivesTheNearestDouble(string culture)
    {
        (string Text, double Value)[] numbers =
        [
            ("0", 0), ("-1.5", -1.5), ("+2", 2), (".5", 0.5), ("5.", 5), ("007", 7), (" 1.5 ", 1.5),
            ("1E5", 100_000), ("1e+05", 100_000), ("1e-05", 0.00001), ("2.5e-3", 0.0025),
            ("1.7976931348623157e308", double.MaxValue), ("-1.7976931348623157e308", double.MinValue),
            ("5e-324", double.Epsilon), ("2.2250738585072014e-308", 2.2250738585072014e-308),
            ("0.30000000000000004", 0.1 + 0.2),
            ("9007199254740993", 9007199254740992), // 2^53 + 1 is halfway, and goes to the even one
            ("1.00000000000000011102230246251565404236316680908203125", 1), // halfway to the next double
            ("1.00000000000000011102230246251565404236316680908203126", 1.0000000000000002) // and just above that
        ];

        InCulture(culture, () =>
        {
            foreach (var (text, value) in numbers)
            {
                Assert.Equal(value, Read(text).Double("a"));
                Assert.Equal(value, Read($"\"{text}\"").Double("a"));
                Assert.Equal(value, Read(text).GroupedDouble("a"));
            }
        });
    }

    [Fact]
    public void Double_WhenAnyDoubleIsWrittenAndReadAgain_IsTheSame()
    {
        var random = new Random(1);
        for (var i = 0; i < 1000; i++)
        {
            // every pattern of 64 bits is as likely, so the exponents go from -308 to 308
            var value = BitConverter.Int64BitsToDouble(random.NextInt64(long.MinValue, long.MaxValue));
            if (!double.IsFinite(value)) continue;

            Assert.Equal(value, Read(value.ToString(CultureInfo.InvariantCulture)).Double("a"));
        }
    }

    [Theory]
    [InlineData("")]
    [InlineData("de-DE")]
    [InlineData("sv-SE")]
    [InlineData("ar-SA")]
    public void Double_WhenTheTextIsNotAPlainNumber_IsAnErrorInEveryCulture(string culture)
    {
        string[] texts =
        [
            "1,5", "1,2345", "12,34", ",123", "1,,234", "1234,567", "0,125", "1,234,56", "1.5,000", "1.234.567",
            "1 000", "1_000", "NaN", "Infinity", "1.8e308", "1e309", "-", "1e", "0x10", "--5", "(5)", "5%", "$5", "1/2",
            "\u22125", "\u0661\u0662" // a typographic minus, and 12 in Arabic digits
        ];

        InCulture(culture, () =>
        {
            foreach (var text in texts)
            {
                Assert.Throws<InvalidDataException>(() => Read($"\"{text}\"").Double("a"));
                Assert.Throws<InvalidDataException>(() => Read($"\"{text}\"").GroupedDouble("a"));
            }
        });
    }

    [Theory]
    [InlineData("1,234,567.5", 1_234_567.5)]
    [InlineData("-1,250", -1250)]
    [InlineData("+1,000", 1000)]
    [InlineData(" 1,234 ", 1234)]
    [InlineData("1,234.5e3", 1_234_500)]
    [InlineData("999,999,999,999,999", 999_999_999_999_999)]
    public void GroupedDouble_WhenEveryGroupHasThreeDigits_ReadsIt(string text, double value)
    {
        Assert.Equal(value, Read($"\"{text}\"").GroupedDouble("a"));
        Assert.Throws<InvalidDataException>(() => Read($"\"{text}\"").Double("a"));
    }

    [Theory]
    [InlineData("2147483647", int.MaxValue)]
    [InlineData("-2147483648", int.MinValue)]
    [InlineData("2147483648", null)]
    [InlineData("-2147483649", null)]
    [InlineData("3.0", null)]
    [InlineData("1e3", null)]
    [InlineData("1,000", null)]
    public void Int_AtTheEndsOfItsRange_ReadsItOrThrows(string text, int? value)
    {
        if (value is { } expected) Assert.Equal(expected, Read(text).Int("a"));
        else Assert.Throws<InvalidDataException>(() => Read($"\"{text}\"").Int("a"));
    }

    [Fact]
    public void String_WhenAnyTextIsQuotedAndReadAgain_IsTheSame()
    {
        // every text of up to 3 of the characters that mean something in a file
        const string characters = ",\"\n\r a";
        var texts = new List<string> { "" };
        for (var start = 0; start < 1 + 6 + 36; start++) texts.AddRange(characters.Select(c => texts[start] + c));

        var lines = texts.Select(text => $"\"{text.Replace("\"", "\"\"")}\",1");
        var read = Csv.Read(new StringReader("a,b\n" + string.Join("\r\n", lines)), row => row.String("a"));

        Assert.Equal(texts, read);
    }

    private static CsvRow Read(string field) => Csv.Read(new StringReader($"a,b\n{field},1\n"), row => row).Single();

    private static void InCulture(string name, Action check)
    {
        var before = CultureInfo.CurrentCulture;
        CultureInfo.CurrentCulture = new CultureInfo(name);
        try
        {
            check();
        }
        finally
        {
            CultureInfo.CurrentCulture = before;
        }
    }
}
