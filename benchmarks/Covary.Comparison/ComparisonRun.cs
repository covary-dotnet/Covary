using System.Text.Encodings.Web;
using System.Text.Json;

namespace Covary.Comparison;

/// <summary>A full run of the comparison. The last one is kept in benchmarks/comparison.json.</summary>
/// <param name="Versions">Of each library. For Covary it ends with the commit.</param>
public sealed record ComparisonRun(
    DateOnly Date,
    string Processor,
    int Cores,
    string System,
    string Runtime,
    IReadOnlyDictionary<string, string> Versions,
    IReadOnlyList<ComparisonRow> Rows)
{
    private static readonly JsonSerializerOptions Options = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping, // or the + in a version becomes \u002B

        // a value that is missing is an error, and not null or 0
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true,
    };

    /// <exception cref="InvalidDataException">The file does not hold a run, or one without rows.</exception>
    public static ComparisonRun Read(string file)
    {
        try
        {
            var run = JsonSerializer.Deserialize<ComparisonRun>(File.ReadAllText(file), Options);

            return run is { Rows.Count: > 0 } ? run : throw new InvalidDataException($"{file} has no rows");
        }
        catch (JsonException problem)
        {
            throw new InvalidDataException($"{file}: {problem.Message}", problem);
        }
    }

    public void Write(string file) =>
        File.WriteAllText(file, JsonSerializer.Serialize(this, Options) + Environment.NewLine);
}

/// <summary>The same work for every library that can do it, such as the Cholesky factorisation of 512 rows.</summary>
/// <param name="SizeUnit">What the size counts: rows, points or values.</param>
public sealed record ComparisonRow(
    string Subject, string Work, int Size, string SizeUnit, IReadOnlyList<LibraryTime> Times);

/// <summary>Nanoseconds for one call: the median of 10 runs, the shortest and the longest.</summary>
public sealed record LibraryTime(string Library, double Median, double Shortest, double Longest);
