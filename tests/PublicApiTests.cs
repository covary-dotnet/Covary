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
        var changes = listed.Except(actual).Select(line => "- " + line.Trim())
            .Concat(actual.Except(listed).Select(line => "+ " + line.Trim()));
        Assert.Fail($"The public API of {package} changed. If it should, commit src/{package}/PublicApi.txt. " +
            $"This test has just brought it up to date:\n{string.Join('\n', changes)}");
    }

    private static string FindTests([CallerFilePath] string thisFile = "") => Path.GetDirectoryName(thisFile)!;
}
