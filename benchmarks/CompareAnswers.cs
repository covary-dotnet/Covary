// Asks main and this branch the same questions, and shows which answers differ:
//     dotnet run benchmarks/CompareAnswers.cs
// Commit first. It takes the library of the last commit, and of the point where the branch left main. The questions are
// those on disk, in Covary.Answers/Areas. To compare two other commits, name them, such as -- 1a2b3c4 HEAD
#:property PublishAot=false

using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

const string questions = "benchmarks/Covary.Answers";
const int mostRows = 20;
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var branch = Directory.GetCurrentDirectory();
var work = Path.Combine(branch, "benchmarks/bin/answers");
if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
Directory.CreateDirectory(work);

var start = args.Length > 0 ? args[0] : Run("git", "merge-base", "origin/main", "HEAD").Trim();
var end = args.Length > 1 ? args[1] : "HEAD";
var notes = new List<string>();
var before = Ask("main", start);
var after = Ask("the branch", end);

// matched by what went in, as the member can have another name
var asked = before.Keys.Where(after.ContainsKey).ToArray();
if (asked.Length < Math.Max(before.Count, after.Count))
{
    notes.Add(
        $"Asked on one side only: {before.Count - asked.Length} on main, {after.Count - asked.Length} on the branch");
}

var changes = new List<Change>();
var (rounding, otherErrors) = (0, 0);
foreach (var key in asked)
{
    var (old, now) = (before[key], after[key]);
    if (old.Error is not null && now.Error is not null)
    {
        if (old.Error != now.Error) otherErrors++;
        continue;
    }

    var size = old.Error is null && now.Error is null ? Distance(old.Numbers, now.Numbers) : double.PositiveInfinity;
    if (size == 0) continue;
    if (size <= now.Within || (old.IsRight == true && now.IsRight == true))
    {
        rounding++;
        continue;
    }

    var kind = now.Error is not null ? Kind.Refused : old.Error is not null ? Kind.Answered : Kind.Changed;
    var right = (old.IsRight, now.IsRight) switch
    {
        (null, _) or (_, null) => "not known",
        (true, true) => "both",
        (true, _) => "main",
        (_, true) => "branch",
        _ => "neither",
    };
    double? shown = kind == Kind.Changed ? size : null;
    changes.Add(new(kind, now.Area, now.Question, Show(old), Show(now), right, shown, now.Known));
}

// what got worse comes first, and one of each area before the second of any
string[] worstFirst = ["main", "neither", "not known", "both", "branch"];
var ranked = changes
    .GroupBy(change => (change.Kind, change.Right, change.Area))
    .SelectMany(group => group.OrderByDescending(change => change.Size).Select((change, place) => (change, place)))
    .OrderBy(pair => Array.IndexOf(worstFirst, pair.change.Right))
    .ThenBy(pair => pair.place)
    .Select(pair => pair.change).ToArray();

// comment-on-answers.yml makes the comment from the first file, and the second has everything
var report = new
{
    asked = asked.Length,
    refused = changes.Count(change => change.Kind == Kind.Refused),
    answered = changes.Count(change => change.Kind == Kind.Answered),
    changed = changes.Count(change => change.Kind == Kind.Changed),
    rightOnMain = changes.Count(change => change.Right == "main"),
    rightOnBranch = changes.Count(change => change.Right == "branch"),
    rounding,
    notes,
    rows = ranked.Take(mostRows).OrderBy(change => change.Kind).Select(change => new
    {
        kind = change.Kind.ToString(), area = change.Area, input = change.Input, main = change.Main,
        branch = change.Branch, right = change.Right, size = change.Size is null ? "" : Percent(change.Size.Value),
    }),
};
var options = new JsonSerializerOptions { WriteIndented = true };
File.WriteAllText(Path.Combine(work, "changes.json"), JsonSerializer.Serialize(report, options));

var text = new StringBuilder($"{changes.Count} answers changed out of {asked.Length:N0}. "
    + $"main was right in {report.rightOnMain:N0} and the branch in {report.rightOnBranch:N0}. ");
text.AppendLine($"{rounding:N0} more differ by rounding or are as right as before. "
    + $"{otherErrors:N0} errors have another message.");
foreach (var note in notes) text.AppendLine(note);
foreach (var group in ranked.GroupBy(change => change.Kind).OrderBy(group => group.Key))
{
    var title = group.Key switch
    {
        Kind.Refused => "Solved on main, an error on the branch",
        Kind.Answered => "An error on main, a number on the branch",
        _ => "Another number",
    };
    text.AppendLine($"\n{title}: {group.Count():N0}");
    foreach (var change in group)
    {
        text.AppendLine($"\n{change.Area}. Right: {change.Right}{(change.Known == "" ? "" : $", {change.Known}")}");
        text.AppendLine($"    {change.Input}");
        text.AppendLine($"    main:   {change.Main}");
        text.AppendLine($"    branch: {change.Branch}" + (change.Size is { } size ? $"  ({Percent(size)} apart)" : ""));
    }
}

File.WriteAllText(Path.Combine(work, "changes.txt"), text.ToString());
Console.WriteLine(string.Join('\n', text.ToString().Split('\n').Take(120)));
Console.WriteLine($"\nAll of it is in {Path.Combine(work, "changes.txt")}");

// the answers of one version of the library, by area and input
Dictionary<(string Area, string Inputs, int Time), Answer> Ask(string name, string commit)
{
    var folder = Path.Combine(work, name.Split(' ')[^1]);
    Run("git", "clone", "--quiet", "--no-checkout", branch, folder);
    Run("git", "-C", folder, "checkout", "--quiet", "--detach", Run("git", "rev-parse", commit).Trim());

    // the same questions for both
    var project = Path.Combine(folder, questions);
    if (Directory.Exists(project)) Directory.Delete(project, recursive: true);
    foreach (var file in Directory.GetFiles(questions, "*.cs*", SearchOption.AllDirectories))
    {
        var path = Path.GetRelativePath(questions, file);
        if (path.StartsWith("bin") || path.StartsWith("obj")) continue;
        Directory.CreateDirectory(Path.GetDirectoryName(Path.Combine(project, path))!);
        File.Copy(file, Path.Combine(project, path));
    }

    Build(name, project);
    var output = folder + ".json";
    var program = Path.Combine(project, "bin/Release/net10.0/Covary.Answers.dll");
    var hasEnded = TryRun(120, out var error, "dotnet", program, output);

    var numbers = new JsonSerializerOptions { NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals };
    var answers = new Dictionary<(string, string, int), Answer>();
    var times = new Dictionary<(string, string), int>();
    foreach (var line in File.ReadLines(output).Where(line => line.EndsWith('}')))
    {
        var answer = JsonSerializer.Deserialize<Answer>(line, numbers)!;
        var time = times[(answer.Area, answer.Inputs)] = times.GetValueOrDefault((answer.Area, answer.Inputs)) + 1;
        answers.Add((answer.Area, answer.Inputs, time), answer);
    }

    // a crash or a loop without end, which leaves out all the questions after it
    if (!hasEnded) notes.Add($"{name} stopped after {answers.LastOrDefault().Value?.Question}: {FirstLine(error)}");

    return answers;
}

// an area that calls what this version does not have is asked as main had it, or is left out
void Build(string name, string project)
{
    var replaced = new HashSet<string>();
    while (!TryRun(300, out var output, "dotnet", "build", project, "-c", "Release", "-m:2"))
    {
        var errors = Regex.Matches(output, @"Areas[/\\](\w+\.cs)\(\d+,\d+\): error (CS\d+: [^\[\r\n]*)");
        if (errors.Count == 0) throw new InvalidOperationException($"{name} does not build:\n{output}");

        foreach (var file in errors.GroupBy(error => error.Groups[1].Value))
        {
            var path = Path.Combine(project, "Areas", file.Key);
            var isOnMain = TryRun(60, out var older, "git", "show", $"{start}:{questions}/Areas/{file.Key}");
            if (isOnMain && replaced.Add(file.Key))
            {
                File.WriteAllText(path, older);
                continue;
            }

            File.Delete(path);
            var reason = file.First().Groups[2].Value.Trim();
            notes.Add($"{file.Key} was left out, because {name} cannot build it: {reason}");
        }
    }
}

// the largest change of a number, as a share of that number. Next to 1e10, only 1e-4 or more is a change
static double Distance(double[] old, double[] now)
{
    if (old.Length != now.Length) return double.PositiveInfinity;

    var rounding = 1e-14 * old.Concat(now).Select(Math.Abs).Where(double.IsFinite).DefaultIfEmpty().Max();
    return old.Zip(now, (a, b) =>
        a.Equals(b) || Math.Abs(a - b) <= rounding ? 0
        : double.IsFinite(a) && double.IsFinite(b) ? Math.Abs(a - b) / Math.Max(Math.Abs(a), Math.Abs(b))
        : double.PositiveInfinity).DefaultIfEmpty().Max();
}

static string Percent(double size) =>
    !double.IsFinite(size) ? "" : size >= 0.01 ? $"{100 * size:F0}%" : $"{100 * size:G2}%";

static string Show(Answer answer) => answer.Error is not null ? FirstLine(answer.Error)
    : answer.Numbers.Length == 1 ? $"{answer.Numbers[0]}"
    : $"[{string.Join(", ", answer.Numbers)}]";

static string FirstLine(string text)
{
    var line = text.Split('\n')[0].Trim();
    return line.Length > 200 ? line[..200] + "..." : line;
}

static string Run(string program, params string[] arguments) =>
    TryRun(120, out var output, program, arguments) ? output
        : throw new InvalidOperationException($"{program} {string.Join(' ', arguments)} failed:\n{output}");

static bool TryRun(int seconds, out string output, string program, params string[] arguments)
{
    var text = new StringBuilder();
    using var process = Process.Start(new ProcessStartInfo(program, arguments)
    {
        RedirectStandardOutput = true, RedirectStandardError = true,
    })!;
    process.OutputDataReceived += (_, line) => Add(line.Data);
    process.ErrorDataReceived += (_, line) => Add(line.Data);
    process.BeginOutputReadLine();
    process.BeginErrorReadLine();
    var ended = process.WaitForExit(TimeSpan.FromSeconds(seconds));
    if (ended) process.WaitForExit(); // for the last lines of the output
    else process.Kill(entireProcessTree: true);

    lock (text) output = ended ? text.ToString() : $"it took over {seconds} seconds\n{text}";
    return ended && process.ExitCode == 0;

    // both streams end with a null
    void Add(string? line)
    {
        lock (text)
        {
            if (line is not null) text.AppendLine(line);
        }
    }
}

internal enum Kind
{
    Refused,
    Answered,
    Changed,
}

internal sealed record Change(
    Kind Kind, string Area, string Input, string Main, string Branch, string Right, double? Size, string Known);

// as Covary.Answers writes it
internal sealed record Answer(
    string Area, string Inputs, string Question, double[] Numbers, string? Error, bool? IsRight, string Known,
    double Within);
