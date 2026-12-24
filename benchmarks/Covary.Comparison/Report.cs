using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using BenchmarkDotNet.Parameters;
using BenchmarkDotNet.Reports;
using BenchmarkDotNet.Running;

namespace Covary.Comparison;

/// <summary>Turns what BenchmarkDotNet measured into a <see cref="ComparisonRun"/>, and that into a table.</summary>
internal static class Report
{
    private const string Mkl = "MathNet.Numerics.MKL.Win";

    /// <summary>What is worked out and how large it is, without the library: "Cholesky, 512 rows".</summary>
    public static string RowName(BenchmarkCase benchmark) =>
        RowName(Work(benchmark), (int)Size(benchmark).Value!, SizeUnit(benchmark));

    /// <summary>The parameter beside the library. Its name is what it counts, such as Rows.</summary>
    public static ParameterInstance Size(BenchmarkCase benchmark) =>
        benchmark.Parameters.Items.Single(parameter => parameter.Name != nameof(Comparison.Library));

    public static string LibraryName(BenchmarkCase benchmark) => $"{benchmark.Parameters[nameof(Comparison.Library)]}";

    /// <summary>Everything that was timed. A library that failed is not in its row.</summary>
    public static ComparisonRun ToRun(IReadOnlyList<Summary> summaries)
    {
        var rows = summaries
            .SelectMany(summary => summary.Reports)
            .Where(report => report.ResultStatistics is not null)
            .GroupBy(report => RowName(report.BenchmarkCase));

        var versions = new Dictionary<string, string>
        {
            ["Covary"] = Version("Covary.Numerics"),
            ["Math.NET Numerics"] = Version("MathNet.Numerics"),
            ["Tuna"] = Version("Tuna"),
        };

        // native code has no assembly to ask, so this is the version in the project file
        if (Environment.GetEnvironmentVariable("COVARY_COMPARE_MKL") == "true") versions[Mkl] = "3.0.0";

        var processor = summaries[0].HostEnvironmentInfo.Cpu.Value;

        return new ComparisonRun(
            DateOnly.FromDateTime(DateTime.Now),
            processor?.ProcessorName ?? "Unknown processor",
            processor?.PhysicalCoreCount ?? Environment.ProcessorCount,
            RuntimeInformation.OSDescription,
            RuntimeInformation.FrameworkDescription,
            versions,
            [.. rows.Select(ToRow)]);
    }

    /// <summary>The run in Markdown, with a row for each piece of work and a column for each library.</summary>
    public static string Table(ComparisonRun run)
    {
        var libraries = run.Rows.SelectMany(row => row.Times).Select(time => time.Library).Distinct().ToList();
        var versions = run.Versions.Select(version => $"{version.Key} {version.Value}");

        var text = new StringBuilder();
        text.Append(CultureInfo.InvariantCulture, $"{run.Date:d MMMM yyyy}, {run.Processor} with {run.Cores} cores, ");
        text.AppendLine($"{run.System}, {run.Runtime}, {string.Join(", ", versions)}.").AppendLine();
        text.AppendLine("Each time is the median for one call, with the shortest and the longest in brackets.");
        text.AppendLine("benchmarks/README.md says what is not equal.");
        if (!run.Versions.ContainsKey(Mkl))
            text.AppendLine("Math.NET runs its own C# code here. With MKL, a native library, it can be much faster.");
        text.AppendLine();

        text.AppendLine($"| Work and size | {string.Join(" | ", libraries)} |");
        text.AppendLine($"| --- |{string.Concat(libraries.Select(_ => " ---: |"))}");
        foreach (var row in run.Rows)
        {
            var cells = libraries.Select(library => Cell(row.Times.SingleOrDefault(time => time.Library == library)));
            text.AppendLine($"| {RowName(row.Work, row.Size, row.SizeUnit)} | {string.Join(" | ", cells)} |");
        }

        return text.ToString();
    }

    private static ComparisonRow ToRow(IEnumerable<BenchmarkReport> reports)
    {
        var benchmark = reports.First().BenchmarkCase;
        var times = reports.Select(report => new LibraryTime(
            LibraryName(report.BenchmarkCase),
            Math.Round(report.ResultStatistics!.Median),
            Math.Round(report.ResultStatistics.Min),
            Math.Round(report.ResultStatistics.Max)));

        return new ComparisonRow(
            benchmark.Descriptor.Categories.Single(),
            Work(benchmark),
            (int)Size(benchmark).Value!,
            SizeUnit(benchmark),
            [.. times]);
    }

    private static string RowName(string work, int size, string sizeUnit) =>
        string.Create(CultureInfo.InvariantCulture, $"{work}, {size:N0} {sizeUnit}");

    private static string Work(BenchmarkCase benchmark) => benchmark.Descriptor.WorkloadMethodDisplayInfo.Trim('\'');

    private static string SizeUnit(BenchmarkCase benchmark) => Size(benchmark).Name.ToLowerInvariant();

    /// <summary>Such as "4.12 ms (4.08 to 4.39)", or a dash for a library that is not in the row.</summary>
    private static string Cell(LibraryTime? time)
    {
        if (time is null) return "-";

        var (nanoseconds, unit) = time.Median switch
        {
            < 1e3 => (1, "ns"),
            < 1e6 => (1e3, "us"),
            < 1e9 => (1e6, "ms"),
            _ => (1e9, "s"),
        };
        string Format(double value) => ThreeDigits(value / nanoseconds);

        return $"{Format(time.Median)} {unit} ({Format(time.Shortest)} to {Format(time.Longest)})";
    }

    private static string ThreeDigits(double value) =>
        value.ToString(value < 10 ? "F2" : value < 100 ? "F1" : "N0", CultureInfo.InvariantCulture);

    /// <summary>The version in the assembly. For Covary it ends with the commit.</summary>
    private static string Version(string assembly) =>
        Assembly.Load(assembly).GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion;
}
