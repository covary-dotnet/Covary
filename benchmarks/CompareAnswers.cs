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
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var branch = Directory.GetCurrentDirectory();
var work = Path.Combine(branch, "benchmarks/bin/answers");
if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
Directory.CreateDirectory(work);

var start = args.Length > 0 ? args[0] : Run("git", "merge-base", "origin/main", "HEAD").Trim();
var end = args.Length > 1 ? args[1] : "HEAD";
var missing = new List<string>();
var main = Ask("main", start);
var here = Ask("the branch", end);

// a member with a new name makes another question of the same inputs. Match those by the inputs, if only one has them
var pairs = main.Keys.Where(here.ContainsKey).Select(key => (Old: main[key], Now: here[key])).ToList();
pairs.AddRange(OnlyIn(main, here).Join(
    OnlyIn(here, main), old => (old.Area, old.Inputs), now => (now.Area, now.Inputs), (old, now) => (old, now)));
var compared = pairs.SelectMany(pair => new[] { pair.Old, pair.Now }).ToHashSet();
foreach (var (name, answers) in new[] { ("main", main), ("the branch", here) })
{
    var alone = answers.Values.Where(answer => !compared.Contains(answer)).GroupBy(answer => answer.Area)
        .Select(area => $"{area.Count():N0} about {area.Key}").ToArray();
    if (alone.Length > 0) missing.Add($"Only {name} answered {string.Join(", ", alone)}.");
}

var changes = new List<Change>();
var (small, messages) = (0, 0);
foreach (var (old, now) in pairs)
{
    // another message is no change, but an IndexOutOfRangeException in place of a CalculationException is one
    if (old.Error is not null && now.Error is not null)
    {
        if (old.Error != now.Error) messages++;
        if (old.Error.Split(':')[0] == now.Error.Split(':')[0]) continue;
    }

    var size = old.Error is null && now.Error is null ? Distance(old.Numbers, now.Numbers) : double.PositiveInfinity;
    if (size > now.Within || old.IsRight != now.IsRight) changes.Add(new(Kind(old, now), old, now, size));
    else if (size > 0) small++;
}

string[] kinds =
[
    "Was right, now an error", "Was right, now wrong", "Was an error, now wrong", "Another error", "Now an error",
    "Was an error", "Another number", "Wrong before and now", "Right before and now", "Now right",
];
var groups = changes.OrderByDescending(change => change.Size).GroupBy(change => (change.Kind, change.Now.Area))
    .OrderBy(group => Array.IndexOf(kinds, group.Key.Kind)).ToArray();
var lost = changes.Where(change => change.Old.IsRight == true && change.Now.IsRight == false).ToArray();
var refused = lost.Count(change => change.Old.Error is null && change.Now.Error is not null);
var gained = changes.Count(change => change.Old.IsRight == false && change.Now.IsRight == true);
var counts = new[]
{
    (refused, "right answers are now errors"), (lost.Length - refused, "right answers are now wrong"),
    (gained, "wrong answers are now right"),
    (changes.Count - lost.Length - gained, lost.Length + gained > 0 ? "other answers changed"
        : "answers changed, and no right answer became wrong"),
}.Where(count => count.Item1 > 0).Select(count => count.Item1 > 1 ? $"{count.Item1:N0} {count.Item2}"
    : $"1 {count.Item2.Replace("s are", " is").Replace(" errors", " an error")
        .Replace("answers changed", "answer changed")}").ToArray();
var nothing = missing.Count > 0 ? "No other answers changed" : "No answers changed";
var comment = new StringBuilder("## Does this change any answers?\n\n");
comment.AppendLine($"**{(counts.Length > 0 ? string.Join(", ", counts) : nothing)}.**");
if (small > 0) comment.AppendLine($"\nMoved slightly, within the allowed error: {small:N0}.");
if (missing.Count > 0) comment.AppendLine($"\n### Not compared\n\n{string.Join("\n\n", missing)}");
if (changes.Count > 0)
{
    // the first of each group before the second of any, so that one fault cannot hide another
    var rows = groups.SelectMany(group => group.Take(3).Select((change, place) => (change, place, group)))
        .OrderBy(row => row.place).Take(20).OrderBy(row => Array.IndexOf(groups, row.group));
    comment.AppendLine("\n### What changed\n\n| | Input | main | This pull request |\n| --- | --- | --- | --- |");
    foreach (var (change, _, group) in rows)
    {
        comment.AppendLine($"| {change.Kind}{Apart(change)} (1 of {group.Count():N0} in {change.Now.Area}) "
            + $"| {Code(change.Now.Question, 500)} | {Code(Show(change.Old), 120)} | {Code(Show(change.Now), 120)} |");
    }

    comment.AppendLine("\nThe full list, with complete inputs, is in changes.txt, attached to the run.");
}

comment.AppendLine($"\n### How this was checked\n\nThe same {pairs.Count:N0} calculations were run on main and on this "
    + "pull request, and each pair of answers was compared. Anything outside those calculations is not checked.");
if (Run("git", "diff", "--name-only", start, "--", questions) != "")
{
    comment.AppendLine(
        "\nThis pull request also changes the calculations. Both versions ran the new ones where they could.");
}

var areas = pairs.GroupBy(pair => pair.Now.Area).Select(area => $"- {area.Key}: {area.Count():N0}");
comment.AppendLine($"\n<details><summary>What was covered</summary>\n\n{string.Join('\n', areas)}\n\n</details>");

var all = new StringBuilder();
foreach (var group in groups)
{
    all.AppendLine($"\n{group.Key.Kind}: {group.Count():N0} in {group.Key.Area}");
    foreach (var change in group)
    {
        var known = change.Now.Known == "" ? "" : $"\n    right:  {change.Now.Known}";
        all.AppendLine($"\n    {change.Now.Question}{known}");
        all.AppendLine($"    main:   {Show(change.Old)}\n    branch: {Show(change.Now)}{Apart(change)}");
    }
}

all.AppendLine($"\n{messages:N0} errors have another message.");
File.WriteAllText(Path.Combine(work, "comment.md"), comment.ToString());
File.WriteAllText(Path.Combine(work, "changes.txt"), all.ToString());
Console.WriteLine($"{comment}\nAll of it is in {work}");

// the answers of one version of the library. A question that is asked twice has two
Dictionary<(string Area, string Question, int Time), Answer> Ask(string name, string commit)
{
    var folder = Path.Combine(work, name.Split(' ')[^1]);
    Run("git", "clone", "--quiet", "--no-checkout", branch, folder);
    Run("git", "-C", folder, "checkout", "--quiet", "--detach", Run("git", "rev-parse", commit).Trim());

    // the same questions for both
    var project = Path.Combine(folder, questions);
    if (Directory.Exists(project)) Directory.Delete(project, recursive: true);
    Directory.CreateDirectory(Path.Combine(project, "Areas"));
    foreach (var file in Directory.GetFiles(questions, "*.cs*").Concat(Directory.GetFiles(questions + "/Areas")))
    {
        File.Copy(file, Path.Combine(folder, file));
    }

    Build(name, project);
    var program = Path.Combine(project, "bin/Release/net10.0/Covary.Answers.dll");
    var hasEnded = TryRun(120, out var error, "dotnet", program, folder + ".txt");

    // the question is on one line, and its answer on the next. After a crash or an endless loop, the last has none
    var options = new JsonSerializerOptions { NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals };
    var lines = File.ReadAllLines(folder + ".txt").Chunk(2).ToArray();
    if (!hasEnded) missing.Add(
        $"The run on {name} stopped at {Code(lines[^1][0], 300)} ({Code(FirstLine(error), 200)}).");
    return lines.Where(line => line.Length == 2)
        .Select(line => JsonSerializer.Deserialize<Answer>(line[1], options)! with { Question = line[0] })
        .GroupBy(answer => (answer.Area, answer.Question))
        .SelectMany(same => same.Select((answer, time) => (Key: (same.Key.Area, same.Key.Question, time), answer)))
        .ToDictionary(pair => pair.Key, pair => pair.answer);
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
            missing.Add($"On {name}, {file.Key} does not build ({Code(file.First().Groups[2].Value.Trim(), 200)}).");
        }
    }
}

static IEnumerable<Answer> OnlyIn(
    Dictionary<(string, string, int), Answer> these, Dictionary<(string, string, int), Answer> those) =>
    these.Where(pair => !those.ContainsKey(pair.Key)).Select(pair => pair.Value)
        .GroupBy(answer => (answer.Area, answer.Inputs)).Where(same => same.Count() == 1).Select(same => same.First());

static string Kind(Answer old, Answer now) => (old.Error, now.Error) switch
{
    (not null, not null) => "Another error",
    _ when now.IsRight == true => old.IsRight == true ? "Right before and now" : "Now right",
    (_, not null) => old.IsRight == true ? "Was right, now an error" : "Now an error",
    _ when old.IsRight == true => "Was right, now wrong",
    (not null, _) => now.IsRight == false ? "Was an error, now wrong" : "Was an error",
    _ => now.IsRight == false ? "Wrong before and now" : "Another number",
};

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

static string Apart(Change change) => !double.IsFinite(change.Size) ? ""
    : change.Size >= 0.01 ? $", differs by {100 * change.Size:F0}%" : $", differs by {100 * change.Size:G2}%";

static string Show(Answer answer) => answer.Error is not null ? FirstLine(answer.Error)
    : answer.Numbers.Length == 1 ? $"{answer.Numbers[0]}" : $"[{string.Join(", ", answer.Numbers)}]";

static string FirstLine(string text) => text.Trim().Split('\n')[0].Trim();

// between backticks nothing is a link or a mention. A | would end the cell of the table
static string Code(string text, int most) =>
    $"`{Regex.Replace(text.Length > most ? text[..most] : text, @"[`\\\s]+", " ").Replace("|", "\\|")}`"
    + (text.Length > most ? "..." : "");

static string Run(string program, params string[] arguments) =>
    TryRun(120, out var output, program, arguments) ? output
        : throw new InvalidOperationException($"{program} {string.Join(' ', arguments)} failed:\n{output}");

static bool TryRun(int seconds, out string output, string program, params string[] arguments)
{
    using var process = Process.Start(new ProcessStartInfo(program, arguments)
    {
        RedirectStandardOutput = true, RedirectStandardError = true,
    })!;
    var text = Task.WhenAll(process.StandardOutput.ReadToEndAsync(), process.StandardError.ReadToEndAsync());
    var hasEnded = process.WaitForExit(TimeSpan.FromSeconds(seconds));
    if (!hasEnded) process.Kill(entireProcessTree: true);

    output = hasEnded ? string.Concat(text.Result) : $"it took over {seconds} seconds";
    return hasEnded && process.ExitCode == 0;
}

internal sealed record Change(string Kind, Answer Old, Answer Now, double Size);

// as Covary.Answers writes it, with the question from the line before
internal sealed record Answer(
    string Area, string Inputs, double[] Numbers, string? Error, bool? IsRight, string Known, double Within,
    string Question = "");
