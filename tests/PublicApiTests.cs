using System.Reflection;
using System.Runtime.CompilerServices;
using PublicApiGenerator;

namespace Covary.Tests;

/// <summary>
/// Every test project beside this file compiles it, and compares the public API of its package with the list in
/// PublicApi.txt, so that a pull request shows each change to it.
/// </summary>
public class PublicApiTests
{
    [Fact]
    public void PublicApi_IsTheOneInTheList()
    {
        var package = Assembly.GetExecutingAssembly().GetName().Name!.Replace(".Tests", "");
        var file = Path.Combine(FindTests(), "..", "src", package, "PublicApi.txt");
        var listed = File.Exists(file) ? File.ReadAllLines(file) : [];

        var options = new ApiGeneratorOptions { IncludeAssemblyAttributes = false };
        var actual = Assembly.Load(package).GeneratePublicApi(options).ReplaceLineEndings("\n").Split('\n');
        if (listed.SequenceEqual(actual)) return;

        // the list is right after this, so all that is left is to look at the change
        File.WriteAllText(file, string.Join('\n', actual) + "\n");
        var changes = LinesOnlyIn(listed, actual).Select(line => "- " + line.Trim())
            .Concat(LinesOnlyIn(actual, listed).Select(line => "+ " + line.Trim()));
        Assert.Fail($"""
            The public API of {package} has changed. If you meant that, please commit src/{package}/PublicApi.txt too.
            Running this test on your own computer brings the file up to date:
            dotnet test --project tests/{package}.Tests --filter-class "*PublicApiTests"

            {string.Join('\n', changes)}
            """);
    }

    // many types have a line such as "public double Mean { get; }", so one that is there less often counts too
    private static IEnumerable<string> LinesOnlyIn(string[] lines, string[] others) =>
        lines.GroupBy(line => line).SelectMany(same => same.Skip(others.Count(line => line == same.Key)));

    private static string FindTests([CallerFilePath] string thisFile = "") => Path.GetDirectoryName(thisFile)!;
}
