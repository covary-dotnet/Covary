using System.Globalization;

namespace Covary.Data.Tests;

public class CsvRowTests
{
    [Theory]
    [InlineData("Leeds", "Leeds")]
    [InlineData(" Leeds ", " Leeds ")]
    [InlineData("\"Leeds, UK\"", "Leeds, UK")]
    [InlineData("\"two\nlines\"", "two\nlines")]
    [InlineData("\"\"", "")]
    public void String_WhenFieldHasText_ReturnsItExactly(string field, string expected)
    {
        Assert.Equal(expected, ReadValue(field, row => row.String("value")));
        Assert.Equal(expected, ReadValue(field, row => row.StringOrNull("value")));
    }

    [Theory]
    [InlineData("1.5", 1.5)]
    [InlineData("-2e-3", -0.002)]
    [InlineData("\"4\"", 4)]
    [InlineData(" 7 ", 7)]
    public void Double_WhenTextIsANumber_ReturnsIt(string field, double expected)
    {
        Assert.Equal(expected, ReadValue(field, row => row.Double("value")));
        Assert.Equal(expected, ReadValue(field, row => row.DoubleOrNull("value")));
    }

    [Theory]
    [InlineData("NaN", "NaN")]
    [InlineData("Infinity", "Infinity")]
    [InlineData("1e999", "1e999")]
    [InlineData("\"1,000\"", "1,000")]
    [InlineData("high", "high")]
    [InlineData("\"\"", "")]
    public void Double_WhenTextIsNotAFiniteNumber_ThrowsNamingRecordColumnAndText(string field, string text)
    {
        var expected = $"Record 2, 'value': '{text}' is not a finite number";

        Assert.Equal(expected, ReadError(field, row => row.Double("value")).Message);
        Assert.Equal(expected, ReadError(field, row => row.DoubleOrNull("value")).Message);
    }

    [Theory]
    [InlineData("1,250", 1250)]
    [InlineData("1,234,567.5", 1234567.5)]
    [InlineData("-12,345", -12345)]
    [InlineData("+1,250", 1250)]
    [InlineData(" 100,000 ", 100000)]
    [InlineData("1250", 1250)]
    [InlineData("0.125", 0.125)]
    [InlineData("2e3", 2000)]
    [InlineData("1,234.5e3", 1_234_500)]
    [InlineData("999,999,999,999,999", 999_999_999_999_999)]
    public void GroupedDouble_WhenCommasAreEveryThreeDigits_ReturnsTheNumber(string text, double expected)
    {
        Assert.Equal(expected, ReadValue($"\"{text}\"", row => row.GroupedDouble("value")));
        Assert.Equal(expected, ReadValue($"\"{text}\"", row => row.GroupedDoubleOrNull("value")));
    }

    [Theory]
    [InlineData("1,5")]
    [InlineData("12,50")]
    [InlineData("0,125")]
    [InlineData("-0,125")]
    [InlineData("1,2500")]
    [InlineData("1250,000")]
    [InlineData("12,34,567")]
    [InlineData("1,,250")]
    [InlineData(",250")]
    [InlineData("1,250,")]
    [InlineData("1.250,5")]
    [InlineData("1.250,500")]
    [InlineData("1,0e3")]
    [InlineData("1, 250")]
    [InlineData("1 250")]
    [InlineData("1,250.5.5")]
    [InlineData("a,250")]
    [InlineData("NaN")]
    [InlineData("")]
    public void GroupedDouble_WhenCommasAreAnywhereElse_Throws(string text)
    {
        var expected = $"Record 2, 'value': '{text}' is not a finite number such as 1250.5 or 1,250.5";

        Assert.Equal(expected, ReadError($"\"{text}\"", row => row.GroupedDouble("value")).Message);
        Assert.Equal(expected, ReadError($"\"{text}\"", row => row.GroupedDoubleOrNull("value")).Message);
    }

    [Theory]
    [InlineData("3", 3)]
    [InlineData("-2147483648", int.MinValue)]
    [InlineData("2147483647", int.MaxValue)]
    [InlineData(" 007 ", 7)]
    public void Int_WhenTextIsAWholeNumber_ReturnsIt(string field, int expected)
    {
        Assert.Equal(expected, ReadValue(field, row => row.Int("value")));
        Assert.Equal(expected, ReadValue(field, row => row.IntOrNull("value")));
    }

    [Theory]
    [InlineData("3.0")]
    [InlineData("2.5")]
    [InlineData("1e3")]
    [InlineData("1,250")]
    [InlineData("2147483648")]
    [InlineData("-2147483649")]
    [InlineData("three")]
    public void Int_WhenTextIsNotAWholeNumber_Throws(string text)
    {
        var expected = $"Record 2, 'value': '{text}' is not a whole number from -2147483648 to 2147483647";

        Assert.Equal(expected, ReadError($"\"{text}\"", row => row.Int("value")).Message);
        Assert.Equal(expected, ReadError($"\"{text}\"", row => row.IntOrNull("value")).Message);
    }

    [Fact]
    public void Date_WhenFormatIsIso_ReturnsTheDay()
    {
        // 2024 is a leap year
        var expected = new DateOnly(2024, 2, 29);

        Assert.Equal(expected, ReadValue("2024-02-29", row => row.Date("value")));
        Assert.Equal(expected, ReadValue("2024-02-29", row => row.DateOrNull("value")));
    }

    [Theory]
    [InlineData("01/03/2026")]
    [InlineData("01-03-2026")]
    [InlineData("26-03-01")]
    [InlineData("2026/03/01")]
    [InlineData("2026-3-1")]
    [InlineData("20260301")]
    [InlineData("1 March 2026")]
    [InlineData("2026-02-29")]
    [InlineData("2026-13-01")]
    [InlineData("2026-03-01T09:30:00Z")]
    [InlineData(" 2026-03-01")]
    public void Date_WhenFormatIsNotIso_Throws(string field)
    {
        var expected = $"Record 2, 'value': '{field}' is not a year, month and day such as 2026-03-31";

        Assert.Equal(expected, ReadError(field, row => row.Date("value")).Message);
        Assert.Equal(expected, ReadError(field, row => row.DateOrNull("value")).Message);
    }

    [Theory]
    [InlineData("2026-03-01T09:30:00Z", 0, 0)]
    [InlineData("2026-03-01T09:30:00.25Z", 250, 0)]
    [InlineData("2026-03-01T09:30:00+01:00", 0, 60)]
    [InlineData("2026-03-01T09:30:00-03:30", 0, -210)]
    public void Timestamp_WhenOffsetIsGiven_KeepsIt(string field, int milliseconds, int offsetMinutes)
    {
        var expected = new DateTimeOffset(2026, 3, 1, 9, 30, 0, milliseconds, TimeSpan.FromMinutes(offsetMinutes));

        var timestamp = ReadValue(field, row => row.Timestamp("value"));

        // two timestamps are equal if they are the same instant, so compare the offsets as well
        Assert.Equal(expected, timestamp);
        Assert.Equal(expected.Offset, timestamp.Offset);
        Assert.Equal(expected, ReadValue(field, row => row.TimestampOrNull("value")));
    }

    [Theory]
    [InlineData("2026-03-01T09:30Z")]
    [InlineData("2026-03-01T09:30:00.123456789Z")]
    [InlineData("2026-03-01T09:30:00")]
    [InlineData("2026-03-01")]
    [InlineData("01/03/2026 09:30:00 +00:00")]
    [InlineData("2026-02-30T09:30:00Z")]
    public void Timestamp_WhenFormatIsNotAccepted_ThrowsDescribingIt(string field)
    {
        Assert.Equal(
            $"Record 2, 'value': '{field}' is not a date and time with seconds (at most 7 decimals) " +
            "and Z or an offset, such as 2026-03-01T09:30:00Z",
            ReadError(field, row => row.Timestamp("value")).Message);
    }

    [Fact]
    public void Convert_WhenFunctionSucceeds_ReturnsItsResult()
    {
        static DateOnly DayFirst(string text) =>
            DateOnly.ParseExact(text, "dd/MM/yyyy", CultureInfo.InvariantCulture);

        Assert.Equal(new DateOnly(2026, 3, 1), ReadValue("01/03/2026", row => row.Convert("value", DayFirst)));
        Assert.Equal(new DateOnly(2026, 3, 1), ReadValue("01/03/2026", row => row.ConvertOrNull("value", DayFirst)));
    }

    [Fact]
    public void Convert_WhenFunctionThrows_NamesTheFieldAndKeepsTheOriginalException()
    {
        var original = new KeyNotFoundException("No such district");
        int Throw(string text) => throw original;

        var error = ReadError("Bramley", row => row.Convert("value", Throw));
        var errorOrNull = ReadError("Bramley", row => row.ConvertOrNull("value", Throw));

        Assert.Equal("Record 2, 'value': 'Bramley' could not be converted", error.Message);
        Assert.Equal(error.Message, errorOrNull.Message);
        Assert.Same(original, error.InnerException);
        Assert.Same(original, errorOrNull.InnerException);
    }

    [Fact]
    public void Convert_WhenFunctionIsNull_ThrowsArgumentNullException()
    {
        Assert.Throws<ArgumentNullException>("convert", () => ReadValue("1", row => row.Convert<int>("value", null!)));
    }

    [Theory]
    [InlineData("")]
    [InlineData("n/a")]
    [InlineData("\"n/a\"")]
    public void EveryMethod_WhenValueIsMissing_ThrowsUnlessItEndsInOrNull(string field)
    {
        Assert.Null(ReadValue(field, row => row.StringOrNull("value")));
        Assert.Null(ReadValue(field, row => row.DoubleOrNull("value")));
        Assert.Null(ReadValue(field, row => row.GroupedDoubleOrNull("value")));
        Assert.Null(ReadValue(field, row => row.IntOrNull("value")));
        Assert.Null(ReadValue(field, row => row.DateOrNull("value")));
        Assert.Null(ReadValue(field, row => row.TimestampOrNull("value")));
        Assert.Null(ReadValue(field, row => row.ConvertOrNull("value", text => text.Length)));

        var expected = $"Record 2, 'value': '{field.Trim('"')}' is a missing value. Only the OrNull methods allow one";
        Assert.Equal(expected, ReadError(field, row => row.String("value")).Message);
        Assert.Equal(expected, ReadError(field, row => row.Double("value")).Message);
        Assert.Equal(expected, ReadError(field, row => row.GroupedDouble("value")).Message);
        Assert.Equal(expected, ReadError(field, row => row.Int("value")).Message);
        Assert.Equal(expected, ReadError(field, row => row.Date("value")).Message);
        Assert.Equal(expected, ReadError(field, row => row.Timestamp("value")).Message);
        Assert.Equal(expected, ReadError(field, row => row.Convert("value", text => text.Length)).Message);
    }

    [Fact]
    public void EveryMethod_WhenMachineUsesAnotherCulture_ReadsTheSameValues()
    {
        var culture = CultureInfo.CurrentCulture;
        try
        {
            // the Thai calendar is 543 years ahead, so it would read 2026 as 1483
            // with these separators, double.Parse("1.5") alone would return 15
            CultureInfo.CurrentCulture = new CultureInfo("th-TH")
            {
                NumberFormat = { NumberDecimalSeparator = ",", NumberGroupSeparator = ".", NegativeSign = "~" }
            };

            Assert.Equal(-1.5, ReadValue("-1.5", row => row.Double("value")));
            Assert.Equal(-1250.5, ReadValue("\"-1,250.5\"", row => row.GroupedDouble("value")));
            Assert.Equal(-3, ReadValue("-3", row => row.Int("value")));
            Assert.Equal(new DateOnly(2026, 3, 1), ReadValue("2026-03-01", row => row.Date("value")));
            Assert.Equal(2026, ReadValue("2026-03-01T09:30:00Z", row => row.Timestamp("value")).Year);
            Assert.EndsWith(
                "from -2147483648 to 2147483647",
                ReadError("three", row => row.Int("value")).Message);
        }
        finally
        {
            CultureInfo.CurrentCulture = culture;
        }
    }

    /// <summary>Reads one field from the second column of a small file, where n/a means a missing value.</summary>
    private static T ReadValue<T>(string field, Func<CsvRow, T> read) =>
        Csv.Read(new StringReader($"time,value\n0,{field}\n"), read, missing: "n/a").Single();

    private static InvalidDataException ReadError<T>(string field, Func<CsvRow, T> read) =>
        Assert.Throws<InvalidDataException>(() => ReadValue(field, read));
}
