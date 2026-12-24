using System.Diagnostics;
using BenchmarkDotNet.Running;
using Covary.Comparison;
using Covary.Comparison.LinearAlgebra;

// no arguments: check the answers, time everything, and write the results to a file
// check: only check the answers
// check quick: the same, without the matrices above 128 rows
// anything else goes to BenchmarkDotNet, such as --filter '*Fourier*' --job Dry, and checks what it timed
const string resultsFile = "benchmarks/comparison.json";
if (args is [] && FindProblem() is { } problem)
{
    Console.Error.WriteLine(problem);
    return 1;
}

var all = typeof(Comparison).Assembly.GetTypes()
    .Where(type => type.BaseType == typeof(Comparison))
    .SelectMany(type => BenchmarkConverter.TypeToBenchmarks(type).BenchmarksCases);
if (args is ["check", "quick"])
{
    Agreement.Check(all.Where(
        benchmark => Report.Size(benchmark) is not { Name: nameof(MatrixComparison.Rows), Value: > 128 }));
    return 0;
}

if (args is [] or ["check"]) Agreement.Check(all);
if (args is ["check"]) return 0;

// 10 runs of a quarter of a second, or of one call if that takes longer
// BenchmarkDotNet would do up to 100 of half a second, and leave out the slow ones
string[] everything =
[
    "--filter", "*", "--warmupCount", "3", "--iterationCount", "10", "--iterationTime", "250",
    "--outliers", "DontRemove",
];
var summaries = BenchmarkSwitcher.FromAssembly(typeof(Comparison).Assembly)
    .Run(args is [] ? everything : args)
    .ToList();
var reports = summaries.SelectMany(summary => summary.Reports).ToList();
if (reports.Count == 0) return 0;

var benchmarks = reports.Select(report => report.BenchmarkCase).ToList();
var failed = reports.Where(report => report.ResultStatistics is null).Select(report => report.BenchmarkCase).ToList();
if (args is not []) Agreement.Check(benchmarks.Except(failed));

// a run has one time for each library and size, so it cannot hold two jobs
if (benchmarks.DistinctBy(benchmark => benchmark.Job.DisplayInfo).Count() == 1)
{
    var run = Report.ToRun(summaries);
    Console.WriteLine();
    Console.WriteLine(Report.Table(run));
    if (args is [] && failed.Count == 0)
    {
        run.Write(resultsFile);
        Console.WriteLine($"The results are in {resultsFile}");
    }
}

foreach (var benchmark in failed)
{
    Console.WriteLine($"Failed: {Report.RowName(benchmark)}, {Report.LibraryName(benchmark)}");
}

return failed.Count == 0 ? 0 : 1;

// the results name the commit that was timed, so everybody has to be able to find it
static string? FindProblem()
{
    if (!File.Exists("Covary.slnx")) return "Run this from the top of the repository";

    var (_, changes) = Git(
        "status", "--porcelain", "--", "src", "benchmarks", "Directory.Build.props", $":!{resultsFile}");
    if (changes != "") return $"Commit these changes first:\n{changes.TrimEnd()}";

    var (exitCode, _) = Git("merge-base", "--is-ancestor", "HEAD", "origin/main");
    return exitCode == 0 ? null : "This commit is not on main. Run git fetch, and then time a commit of main";
}

static (int ExitCode, string Output) Git(params string[] arguments)
{
    using var process = Process.Start(new ProcessStartInfo("git", arguments) { RedirectStandardOutput = true })!;
    var output = process.StandardOutput.ReadToEnd();
    process.WaitForExit();

    return (process.ExitCode, output);
}
