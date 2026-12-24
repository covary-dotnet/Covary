// Times benchmarks of this branch against main, in turns on one machine:
//     dotnet run benchmarks/CompareWithMain.cs -- Matrix Fourier
// Commit first: main is timed with the benchmarks of the last commit, and the branch with those on disk
using System.Diagnostics;
using System.Text.Json;

const int rounds = 8;
var branch = Directory.GetCurrentDirectory();
var main = Path.Combine(branch, "benchmarks/bin/main");
var results = Path.Combine(branch, "benchmarks/bin/results");
var processor = "";

// a copy of the branch, but with the library from where it left main, so nothing else differs
if (Directory.Exists(main)) Directory.Delete(main, recursive: true);
Run("git", "clone", "--quiet", branch, main);
var start = Run("git", "merge-base", "origin/main", "HEAD").Trim();
Run("git", "-C", main, "checkout", "--no-overlay", start, "--", "src");
var times = new Dictionary<string, List<Dictionary<string, double>>> { [main] = [], [branch] = [] };

Build(branch);
foreach (var name in args)
{
    if (Run("dotnet", ProgramIn(branch), "--list", "flat", "--filter", FilterFor(name)) == "")
        throw new ArgumentException($"No benchmark matches {name}");
}

try
{
    Build(main);
}
catch (InvalidOperationException)
{
    // a benchmark that is new on the branch can call what main does not have, and then there is nothing to compare
    var newFiles = Run(
        "git", "diff", "--name-only", "--diff-filter=A", start, "HEAD", "--", "benchmarks/Covary.Benchmarks");
    foreach (var file in newFiles.Split('\n', StringSplitOptions.RemoveEmptyEntries))
    {
        Console.WriteLine($"Left out, because main cannot build the new benchmarks: {file}");
        File.Delete(Path.Combine(main, file));
    }

    Build(main);
}

for (var round = 0; round < rounds; round++)
{
    // take turns to go first, which is fair to both on a machine that gets slower
    foreach (var folder in round % 2 == 0 ? new[] { main, branch } : [branch, main]) times[folder].Add(Time(folder));
}

// if nothing changed, a ratio is as often above 1 as below, so all 8 are on one side for 1 benchmark in 128
// a table of 12 has such a row in 1 run of 11, so a small difference needs a second run
Console.WriteLine($"{processor}. Below 1 the branch is faster.");
Console.WriteLine($"Trust it if all {rounds} rounds agree and the ratio is more than a few percent from 1.\n");
Console.WriteLine("| Benchmark | before, ns | branch, ns | ratio | lowest to highest |");
Console.WriteLine("| --- | ---: | ---: | ---: | --- |");
foreach (var name in times[main][0].Keys)
{
    var before = times[main].Select(round => round[name]).ToArray();
    var after = times[branch].Select(round => round[name]).ToArray();
    var ratios = after.Zip(before, (a, b) => a / b).Order().ToArray();
    Console.WriteLine($"| {name} | {Median(before):N0} | {Median(after):N0} "
        + $"| {Median(ratios):F2} | {ratios[0]:F2} to {ratios[^1]:F2} |");
}

// the shortest of 3 times of each benchmark in nanoseconds, because other programs can only add time
Dictionary<string, double> Time(string folder)
{
    string[] options = ["--inProcess", "--warmupCount", "1", "--iterationCount", "3", "--iterationTime", "50"];
    Run("dotnet", [
        ProgramIn(folder), .. options,
        "--exporters", "briefjson", "--artifacts", results, "--filter", .. args.Select(FilterFor)]);

    if (!Directory.Exists(results)) throw new ArgumentException("No benchmark matches " + string.Join(" or ", args));
    var reports = Directory.GetFiles(results, "*.json", SearchOption.AllDirectories)
        .Select(file => JsonDocument.Parse(File.ReadAllText(file)).RootElement).ToArray();
    Directory.Delete(results, recursive: true);
    processor = reports[0].GetProperty("HostEnvironmentInfo").GetProperty("ProcessorName").GetString();

    return reports.SelectMany(report => report.GetProperty("Benchmarks").EnumerateArray()).ToDictionary(
        benchmark => benchmark.GetProperty("FullName").GetString()!.Split('.', 4)[^1],
        benchmark => benchmark.GetProperty("Statistics").GetProperty("Min").GetDouble());
}

static string ProgramIn(string folder) =>
    folder + "/benchmarks/Covary.Benchmarks/bin/Release/net10.0/Covary.Benchmarks.dll";

static string FilterFor(string name) => $"*.{name}*";

static void Build(string folder) =>
    Run("dotnet", "build", folder + "/benchmarks/Covary.Benchmarks", "-c", "Release");

static double Median(double[] values) => values.Order().Skip(rounds / 2 - 1).Take(2).Average();

static string Run(string program, params string[] arguments)
{
    using var process = Process.Start(new ProcessStartInfo(program, arguments) { RedirectStandardOutput = true })!;
    var output = process.StandardOutput.ReadToEnd();
    process.WaitForExit();
    return process.ExitCode == 0 ? output : throw new InvalidOperationException($"{program} failed:\n{output}");
}
