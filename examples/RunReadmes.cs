// Runs each C# block of the READMEs as a program. From the top folder: dotnet run examples/RunReadmes.cs
// Each Console.WriteLine is on one line and prints one line, which is the comment beside it. Without a comment, the
// README must have that line between backticks.
// With a folder of built packages, such as dotnet run examples/RunReadmes.cs packages, it does this as a user would: in
// new projects outside of the repository that install only the package of their README. It then also publishes one
// program with all five packages, trimmed and with Native AOT.

using System.Diagnostics;
using System.Text.RegularExpressions;

var packages = args.Length > 0 ? Path.GetFullPath(args[0]) : null;
var folder = packages is null ? "out/readmes" : Directory.CreateTempSubdirectory("covary-").FullName;
var names = Directory.GetDirectories("src").Select(path => Path.GetFileName(path)).Order().ToArray();
var versions = new Dictionary<string, string>();
if (packages is not null)
{
    foreach (var name in names)
    {
        // a digit after the name, or Covary.Data would also find a Covary.Data.Something
        var found = Directory.GetFiles(packages, $"{name}.*.nupkg").Select(path => Path.GetFileName(path))
            .Where(file => char.IsDigit(file[name.Length + 1])).ToArray();
        if (found.Length != 1)
            throw new FileNotFoundException($"{packages} must have one package {name}, and has {found.Length}");
        versions[name] = found[0][(name.Length + 1)..^".nupkg".Length];
    }

    // Covary comes from this folder alone, so a package that is missing here cannot come from nuget.org instead. The
    // cache is a new one, because NuGet would use a 0.1.0 that it has seen before, whatever is in it
    File.WriteAllText($"{folder}/nuget.config", $"""
        <configuration>
          <packageSources>
            <clear />
            <add key="built" value="{packages}" />
            <add key="nuget.org" value="https://api.nuget.org/v3/index.json" />
          </packageSources>
          <packageSourceMapping>
            <packageSource key="built"><package pattern="Covary.*" /></packageSource>
            <packageSource key="nuget.org"><package pattern="*" /></packageSource>
          </packageSourceMapping>
        </configuration>
        """);
    Environment.SetEnvironmentVariable("NUGET_PACKAGES", $"{folder}/cache");
}

var blocks = new List<(string Name, string Place, string Readme, string Code)>();
foreach (var path in Directory.GetFiles("src", "README.md", SearchOption.AllDirectories).Prepend("README.md"))
{
    var readme = File.ReadAllText(path).ReplaceLineEndings("\n");
    var matches = Regex.Matches(readme, "(?ms)(?<=^```csharp\n).*?(?=^```$)");

    // a block that is written in another way, such as ~~~cs, would be left out without a word
    if (matches.Count != Regex.Count(readme, @"(?i)(```|~~~)[ \t]*(csharp|cs\b|c#)"))
        throw new FormatException($"{path} has a C# block that does not begin with ```csharp and end with ```");

    foreach (Match block in matches)
    {
        var name = $"Block{blocks.Count}";
        var line = readme[..block.Index].Count(character => character == '\n') + 1;
        blocks.Add((name, $"{path}:{line}", readme, block.Value));

        // with #line, the compiler and a stack trace name the README and its line
        var package = Path.GetFileName(Path.GetDirectoryName(path))!;
        WriteProject(name, $"#line {line} \"{Path.GetFullPath(path)}\"\n{block.Value}",
            install: names.Contains(package) ? [package] : names);
    }
}

const string AllFive = """
    using Covary.BayesianOptimization;
    using Covary.Data;
    using Covary.GaussianProcesses;
    using Covary.GaussianProcesses.Kernels;
    using Covary.Numerics.Regression;
    using Covary.Plots;

    using var file = new StringReader("x,y\n0,0.1\n1,0.9\n2,0.8\n3,0.2\n");
    var rows = Csv.Read(file, row => (X: row.Double("x"), Y: row.Double("y"))).ToArray();
    double[] x = [.. rows.Select(row => row.X)];
    double[] y = [.. rows.Select(row => row.Y)];
    Console.WriteLine($"{LinearRegression.Fit(x, y).Slopes[0]:F3}");

    var model = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.01);
    Console.WriteLine($"{model.Fit(x, y).Predict(1.5).Mean:F3}");

    var search = new BayesianOptimizer(lower: [-5], upper: [5], Goal.Minimize, new Random(1));
    search.Observe(search.Suggest().X, score: 1);
    Console.WriteLine($"{search.Suggest().X[0]:F3}");

    var plot = new Plot { Title = "Readings" };
    plot.Scatter(x, y);
    Console.WriteLine(plot.ToSvg());
    """;
if (packages is not null) WriteProject("AllFive", AllFive, names);

// one solution builds them side by side
var projects = blocks.Select(block => block.Name).Concat(packages is null ? [] : ["AllFive"])
    .Select(name => $"<Project Path='{name}/{name}.csproj' />");
File.WriteAllText($"{folder}/Readmes.slnx", $"<Solution>{string.Concat(projects)}</Solution>");
var (failed, output) = Run(folder, "build", "-c", "Release", "-v", "quiet", "--nologo");
if (failed)
{
    Console.WriteLine(output);
    return 1;
}

foreach (var (name, place, readme, code) in blocks)
{
    (var threw, output) = Run($"{folder}/{name}", $"bin/Release/net10.0/{name}.dll");
    var printed = output.Split('\n', StringSplitOptions.RemoveEmptyEntries);
    var comments = Regex.Matches(code, @"Console\.WriteLine\(.*\);(?: *// (.*))?").Select(call => call.Groups[1].Value);
    var agrees = printed.Length == comments.Count() && printed.Zip(comments).All(pair =>
        pair.Second == "" ? readme.Contains($"`{pair.First}`") : pair.Second == pair.First);
    if (agrees && !threw) continue;
    Console.WriteLine($"{place} {(threw ? "throws" : "does not print what its comments say")}. It prints:\n{output}");
    failed = true;
}

Console.WriteLine($"Tried {blocks.Count} blocks");
if (packages is not null) failed |= !PublishesTheSame("PublishTrimmed") | !PublishesTheSame("PublishAot");
failed |= blocks.Count == 0;
if (packages is not null && !failed) Directory.Delete(folder, recursive: true); // the cache alone is hundreds of MB
return failed ? 1 : 0;

void WriteProject(string name, string code, string[] install, string properties = "")
{
    var references = packages is null
        ? $"<ProjectReference Include='{Path.GetFullPath("src")}/*/*.csproj' />"
        : string.Concat(install.Select(id => $"<PackageReference Include='{id}' Version='[{versions[id]}]' />"));
    Directory.CreateDirectory($"{folder}/{name}");
    File.WriteAllText($"{folder}/{name}/{name}.cs", code);
    File.WriteAllText($"{folder}/{name}/{name}.csproj",
        "<Project Sdk='Microsoft.NET.Sdk'><PropertyGroup><OutputType>Exe</OutputType>" +
        "<TargetFramework>net10.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>" +
        "<Nullable>enable</Nullable><InvariantGlobalization>true</InvariantGlobalization>" +
        $"{properties}</PropertyGroup><ItemGroup>{references}</ItemGroup></Project>");
}

// publishes the program with all five packages, and compares what it prints with the ordinary build of it
bool PublishesTheSame(string way)
{
    // a warning of the trimmer is about code that may be missing when the program runs, so none is let through
    WriteProject(way, AllFive, names, $"<{way}>true</{way}><SelfContained>true</SelfContained>" +
        "<UseCurrentRuntimeIdentifier>true</UseCurrentRuntimeIdentifier>" +
        "<TrimmerSingleWarn>false</TrimmerSingleWarn>" +
        "<ILLinkTreatWarningsAsErrors>true</ILLinkTreatWarningsAsErrors>" +
        "<IlcTreatWarningsAsErrors>true</IlcTreatWarningsAsErrors>");
    var (_, expected) = Run($"{folder}/AllFive", "bin/Release/net10.0/AllFive.dll");
    var (stopped, printed) = Run($"{folder}/{way}", "publish", "-o", "published", "-v", "quiet", "--nologo");
    if (!stopped) (stopped, printed) = Start($"{folder}/{way}", $"{folder}/{way}/published/{way}");

    var works = !stopped && printed == expected && printed.Contains("</svg>");
    Console.WriteLine(works ? $"{way} works" : $"{way} fails, or prints something else:\n{printed}");
    return works;
}

static (bool Failed, string Output) Run(string folder, params string[] arguments) =>
    Start(folder, "dotnet", arguments);

static (bool Failed, string Output) Start(string folder, string program, params string[] arguments)
{
    var start = new ProcessStartInfo(program, arguments) { WorkingDirectory = folder, RedirectStandardOutput = true };
    using var process = Process.Start(start)!;
    var output = process.StandardOutput.ReadToEnd().ReplaceLineEndings("\n");
    process.WaitForExit();
    return (process.ExitCode != 0, output);
}
