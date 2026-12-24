using System.Text;

namespace Covary.Data.Tests;

public class CsvTests
{
    private sealed record Reading(double Time, double? Value);

    [Fact]
    public void Read_WhenAReadingIsMissing_ReturnsEveryRecordInFileOrder()
    {
        const string file = """
            time,value
            2,1.5
            0,1.1
            1,
            3,1.7
            """;

        var readings = ReadReadings(file);

        Assert.Equal([new(2, 1.5), new(0, 1.1), new(1, null), new(3, 1.7)], readings);
    }

    [Theory]
    [InlineData("value,time\n1.5,2\n")]
    [InlineData("time,value,unit\n2,1.5,V\n")]
    [InlineData("station,value,note,time\n\"Leeds, UK\",1.5,\"two\nlines\",2\n")]
    public void Read_WhenColumnsAreMovedOrAdded_FindsThemByName(string file)
    {
        Assert.Equal([new(2, 1.5)], ReadReadings(file));
    }

    [Theory]
    [InlineData("time\n2\n", "'time'")]
    [InlineData("time,Value\n2,1.5\n", "'time', 'Value'")]
    [InlineData("time, value\n2,1.5\n", "'time', ' value'")]
    [InlineData("time,\"value, V\"\n2,1.5\n", "'time', 'value, V'")]
    [InlineData("time,\n2,1.5\n", "'time', ''")]
    public void Read_WhenColumnIsNotThere_ThrowsListingTheNamesThatAre(string file, string names)
    {
        var error = Assert.Throws<InvalidDataException>(() => ReadReadings(file));

        Assert.Equal($"Record 1: there is no column 'value'. The columns are {names}", error.Message);
    }

    [Theory]
    [InlineData("time,value,,\n2,1.5,,\n")]
    [InlineData("note,time,note,value\na,2,b,1.5\n")]
    public void Read_WhenRepeatedNameIsNotAskedFor_IgnoresItsColumns(string file)
    {
        // Excel can leave commas at the end of every line, which are columns with an empty name
        Assert.Equal([new(2, 1.5)], ReadReadings(file));
    }

    [Theory]
    [InlineData("time,value,time\n2,1.5,2\n", "time", "1 and 3")]
    [InlineData("time,value,,\n2,1.5,,\n", "", "3 and 4")]
    [InlineData("time,time,time\n2,1.5,3\n", "time", "1 and 2 and 3")]
    public void Read_WhenRepeatedNameIsAskedFor_ThrowsNamingItsColumns(string file, string name, string columns)
    {
        var texts = Csv.Read(new StringReader(file), row => row.StringOrNull(name));

        var error = Assert.Throws<InvalidDataException>(() => texts.ToArray());

        Assert.Equal($"Record 1: columns {columns} have the same name '{name}'", error.Message);
    }

    [Theory]
    [InlineData("time,value\n")]
    [InlineData("time,value")]
    [InlineData("time\n")]
    public void Read_WhenThereAreNoRecords_ReturnsNothing(string file)
    {
        Assert.Empty(ReadReadings(file));
    }

    [Theory]
    [InlineData("")]
    [InlineData("\uFEFF")]
    public void Read_WhenInputIsEmpty_ThrowsAskingForAHeader(string file)
    {
        var error = Assert.Throws<InvalidDataException>(() => ReadReadings(file));

        Assert.Equal("Expected a header, but there is nothing to read", error.Message);
    }

    [Theory]
    [InlineData("time,value\n2,1.5\n0\n", "Record 3: expected 2 fields, but got 1")]
    [InlineData("time,value\n2,1.5,\n", "Record 2: expected 2 fields, but got 3")]
    [InlineData("time,value\n2,1.5\n\n", "Record 3: expected 2 fields, but got a blank line")]
    public void Read_WhenFieldCountDiffers_ThrowsNamingTheRecord(string file, string message)
    {
        var error = Assert.Throws<InvalidDataException>(() => ReadReadings(file));

        Assert.Equal(message, error.Message);
    }

    [Fact]
    public void Read_WhenAnEarlierRecordHasALineBreak_CountsItOnce()
    {
        const string file = "note,value\n\"two\nlines\",1\nshort,NaN\n";
        var values = Csv.Read(new StringReader(file), row => row.Double("value"));

        var error = Assert.Throws<InvalidDataException>(() => values.ToArray());

        Assert.Equal("Record 3, 'value': 'NaN' is not a finite number", error.Message);
    }

    [Fact]
    public void Read_WhenHeaderHasAnEmptyName_FindsItByAnEmptyString()
    {
        var index = Csv.Read(new StringReader(",value\n7,1.5\n"), row => row.Double(""));

        Assert.Equal([7], index);
    }

    [Fact]
    public void Read_WhenFileStartsWithAByteOrderMark_StillFindsTheFirstColumn()
    {
        byte[] file = [.. Encoding.UTF8.Preamble, .. "time,value\n2,1.5\n"u8];
        using var input = new StreamReader(new MemoryStream(file));

        // StreamReader removes the mark, and GetString keeps it
        var text = Encoding.UTF8.GetString(file);

        Assert.Equal('\uFEFF', text[0]);
        Assert.Equal([2], Csv.Read(input, row => row.Double("time")));
        Assert.Equal([2], Csv.Read(new StringReader(text), row => row.Double("time")));
    }

    [Fact]
    public void Read_WhenTheRecordsAreReadTwice_ThrowsAskingForAList()
    {
        var times = Csv.Read(new StringReader("time\n5\n6\n"), row => row.Double("time"));

        Assert.Equal(5, times.First());
        var error = Assert.Throws<InvalidOperationException>(() => times.Sum());

        Assert.Equal("These records can be read only once. Call ToList() first", error.Message);
    }

    [Fact]
    public void Read_WhenALaterRecordIsBad_ReturnsTheRecordsBeforeIt()
    {
        var times = Csv.Read(new StringReader("time\n5\nbad\n"), row => row.Double("time"));

        Assert.Equal(5, times.First());
    }

    [Fact]
    public void Read_WhenArgumentsAreBad_ThrowsBeforeEnumerating()
    {
        var input = new StringReader("time\n5\n");
        TextReader none = null!;

        Assert.Throws<ArgumentNullException>("input", () => { Csv.Read(none, row => row.Double("time")); });
        Assert.Throws<ArgumentNullException>("map", () => { Csv.Read<double>(input, null!); });
        Assert.Throws<ArgumentNullException>("missing", () => { Csv.Read(input, row => row.Double("time"), null!); });
    }

    [Fact]
    public void Read_WhenMissingTextsAreNamed_ReadsEachAsNull()
    {
        const string file = "time,value\n0,n/a\n1,\"n/a\"\n2,-999\n3,\n4,1.5\n";

        var values = Csv.Read(new StringReader(file), row => row.DoubleOrNull("value"), missing: ["n/a", "-999"]);

        Assert.Equal([null, null, null, null, 1.5], values);
    }

    [Theory]
    [InlineData("N/A")]
    [InlineData(" n/a")]
    [InlineData("\"\"")]
    public void Read_WhenTextIsNotExactlyAMissingOne_IsStillAnError(string field)
    {
        var values = Csv.Read(new StringReader($"value\n{field}\n"), row => row.DoubleOrNull("value"), missing: "n/a");

        var error = Assert.Throws<InvalidDataException>(() => values.ToArray());

        Assert.Equal($"Record 2, 'value': '{field.Trim('"')}' is not a finite number", error.Message);
    }

    [Fact]
    public void Read_WhenEmptyTextMeansMissing_ReadsQuotedEmptyFieldsAsNull()
    {
        // some programs put quotes around every field, empty or not
        const string file = "\"time\",\"value\"\n\"0\",\"\"\n";

        Assert.Equal([null], Csv.Read(new StringReader(file), row => row.DoubleOrNull("value"), missing: ""));
    }

    [Fact]
    public void Read_WhenMissingArrayChangesAfterTheCall_UsesTheOriginalTexts()
    {
        string[] missing = ["n/a"];
        var values = Csv.Read(new StringReader("value\nn/a\n"), row => row.DoubleOrNull("value"), missing);

        missing[0] = "-";

        Assert.Equal([null], values);
    }

    [Fact]
    public void Read_WhenFinished_LeavesTheReaderOpen()
    {
        using var input = new StringReader("time\n5\n");

        Assert.Equal([5], Csv.Read(input, row => row.Double("time")));

        // a closed reader would throw here
        Assert.Equal(-1, input.Read());
    }

    [Fact]
    public void Read_WhenGivenAPath_ReadsTheFileEachTimeAndClosesIt()
    {
        WithFile("time\n5\n6\n"u8, path =>
        {
            var times = Csv.Read(path, row => row.Double("time"));

            Assert.Equal(5, times.First());
            Assert.Equal([5, 6], times);

            // this fails if the file is still open, after stopping early or at the end
            using var file = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        });
    }

    [Fact]
    public void Read_WhenThereIsNoFile_ThrowsAtOnceNamingIt()
    {
        var error = Assert.Throws<FileNotFoundException>(() => Csv.Read("nothing.csv", row => row.Double("time")));

        Assert.Equal(Path.GetFullPath("nothing.csv"), error.FileName);
    }

    [Theory]
    [InlineData("")]
    [InlineData("\ufeff")] // the byte order mark that Excel puts first
    public void Read_WhenAFileIsNotUtf8_ThrowsInsteadOfChangingTheText(string mark)
    {
        // e9 is an e with an accent in Western European files, and no letter on its own in UTF-8
        WithFile([.. Encoding.UTF8.GetBytes($"{mark}name\ncaf"), 0xe9, .. "\n"u8], path =>
        {
            var error = Assert.Throws<InvalidDataException>(() => Csv.Read(path, row => row.String("name")).ToList());

            Assert.Contains("readings.csv is not UTF-8", error.Message);
        });
    }

    [Fact]
    public void Read_WhenAFileStartsWithAByteOrderMark_FindsTheFirstColumn()
    {
        WithFile(Encoding.UTF8.GetBytes("\ufeffname\ncaf\u00e9\n"), path =>
            Assert.Equal(["caf\u00e9"], Csv.Read(path, row => row.String("name"))));
    }

    private static void WithFile(ReadOnlySpan<byte> content, Action<string> test)
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            var path = Path.Combine(folder.FullName, "readings.csv");
            File.WriteAllBytes(path, content);
            test(path);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    private static Reading[] ReadReadings(string file) =>
        Csv.Read(new StringReader(file), row => new Reading(row.Double("time"), row.DoubleOrNull("value"))).ToArray();
}
