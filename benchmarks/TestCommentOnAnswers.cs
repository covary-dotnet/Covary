// Gives the script of .github/workflows/comment-on-answers.yml files that a stranger could send, and checks that only
// text between backticks comes from them: dotnet run benchmarks/TestCommentOnAnswers.cs
// It writes the comments to a folder and posts nothing.
#:property PublishAot=false

using System.Diagnostics;
using System.IO.Compression;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

const string RunUrl = "https://github.com/covary-dotnet/Covary/actions/runs/1";
var workflow = File.ReadAllText(".github/workflows/comment-on-answers.yml").ReplaceLineEndings("\n");
var script = Regex.Match(workflow, "(?s)<<'PYTHON'\n(.*?)\n *PYTHON\n").Groups[1].Value;
script = Regex.Replace(script, "(?m)^ {10}", "");

var folder = Path.GetFullPath("benchmarks/bin/comments");
if (Directory.Exists(folder)) Directory.Delete(folder, recursive: true);
Directory.CreateDirectory(folder);
var failed = 0;

const string CannotCompare = "The answers could not be compared.";
Check("ordinary", Zip(Report("QuadraticProgram.Minimize([[1, 0], [0, 1]]).Position")), "**3 of 12,400 answers changed: "
    + "1 is now an error, 2 are other numbers.**");
Check("nothing changed", Zip(Report("1", rows: 0)), "None of 12,400 answers changed.");

string[] hostile =
[
    // people and places
    "@adambuckley12 @covary-dotnet/owners", "`@adambuckley12`", "``` \n@adambuckley12\n```", "\\`@adambuckley12\\`",
    "a | b | @adambuckley12 |\n| c |", "a \\| b \\\\| `c`", "&#96;&#64;adambuckley12&#96;",
    "\u2028@adambuckley12\u2029",
    "\u202Eevil\u202C \u200B@\u200Badambuckley12", "\uFF40@adambuckley12\uFF40", "#1 GH-1 covary-dotnet/Covary#1",
    "[click](https://example.com)", "![x](https://example.com/x.png)", "https://example.com",

    // HTML and Markdown
    "<img src=x onerror=alert(1)>", "</code></td></table><a href=https://example.com>x</a>", "<!-- answers -->",
    "--> x <!--", "\r\n\r\n# Title\r\n", "$`x`$",

    // commands of the shell, the log and the script
    "::set-output name=x::y", "::add-mask::x\n::stop-commands::x", "$(id) ${{ github.token }}", "PYTHON\nimport os",

    // nothing, odd signs and long ones
    "", " ", "`", "|", "\\", "\0\u0007\u001B[31m", "\ud83d\ude00",
    new string('`', 1000), new string('|', 5000), new string('a', 5000),
];
foreach (var (text, i) in hostile.Select((text, i) => (text, i))) Check($"text {i}", Zip(Report(text)), "**3 of");

// other shapes than the comparison writes
var deep = new string('[', 200_000) + new string(']', 200_000);
var whole = Report("1");
string[] broken =
[
    "", "null", "[]", "{}", "1", "\"@adambuckley12\"", "{", deep, whole.Replace("\"rows\":", "\"rows\":5,\"x\":"),
    whole.Replace("\"notes\":", "\"notes\":null,\"x\":"), whole + new string(' ', 2_000_000),
    whole.Replace("12400", new string('9', 5000)), whole.Replace("\"kind\":\"Refused\"", "\"kind\":[\"Refused\"]"),
];
foreach (var (content, i) in broken.Select((content, i) => (content, i)))
{
    Check($"broken {i}", Zip(content), CannotCompare);
}

Check("counts that are text", Zip(whole.Replace("12400", "\"@adambuckley12\"")), "**3 of 0 answers");
Check("counts that are huge", Zip(whole.Replace("12400", "1e999")), "**3 of 0 answers");
Check("text that is a list", Zip(whole.Replace("\"Roots\"", "[\"`@adambuckley12`\", {\"a\": 1}]")), "**3 of");
Check("another encoding", Zip(Encoding.Unicode.GetBytes(whole)), "**3 of");
Check("bytes of no encoding", Zip(new byte[] { 0xff, 0xfe, 0x00, 0xd8, 0xc0, 0x80 }), CannotCompare);

// other files than a zip with changes.json
Check("no file", null, CannotCompare);
Check("no zip", Encoding.UTF8.GetBytes("@adambuckley12"), CannotCompare);
Check("another name", Zip(whole, "other.json"), CannotCompare);
Check("a name outside the folder", Zip(whole, "../../changes.json"), CannotCompare);
Check("100 MB of spaces", Zip(new string(' ', 100_000_000)), CannotCompare);

Console.WriteLine(failed == 0 ? "The comment held against all of them" : $"{failed} went wrong");
return failed == 0 ? 0 : 1;

void Check(string name, byte[]? zip, string expected)
{
    var place = Path.Combine(folder, name);
    Directory.CreateDirectory(place);
    if (zip is not null) File.WriteAllBytes(Path.Combine(place, "answers.zip"), zip);

    var start = new ProcessStartInfo("python3", ["-I", "-"])
    {
        WorkingDirectory = place,
        RedirectStandardInput = true,
        RedirectStandardOutput = true,
        RedirectStandardError = true,
        Environment = { ["RUN_URL"] = RunUrl, ["SHA"] = "0123456789abcdef" },
    };
    using var process = Process.Start(start)!;
    process.StandardInput.Write(script);
    process.StandardInput.Close();
    var printed = process.StandardOutput.ReadToEnd() + process.StandardError.ReadToEnd();
    process.WaitForExit();

    var file = Path.Combine(place, "comment.md");
    var comment = File.Exists(file) ? File.ReadAllText(file) : "";
    var isRight = process.ExitCode == 0 && printed == "" && comment.Contains(expected) && comment.Length < 65_536
        && comment.StartsWith("<!-- answers -->\n") && comment.Split('\n').All(IsOwn)
        && !comment.Contains('@')
        && Directory.GetFiles(place).All(path => Path.GetFileName(path) is "answers.zip" or "comment.md");
    if (isRight) return;

    failed++;
    Console.WriteLine($"{name}: exit {process.ExitCode}, printed '{printed}', and wrote");
    Console.WriteLine(comment[..Math.Min(2000, comment.Length)]);
}

// a line is one that the script can write, if each piece between backticks is left out. In such a piece, a table still
// ends its cell at a | without a \ before it
static bool IsOwn(string line)
{
    const string Cell = @"`(?:[ -\[\]^_a-{}~]|\\\|)+`";
    string[] lines =
    [
        "", "<!-- answers -->", "None of [0-9,]+ answers changed\\.", Cell,
        @"\*\*[0-9,]+ of [0-9,]+ answers changed: [0-9a-z, ]+\.\*\*"
            + " Where the right answer is known, main had it [0-9,]+ times and this branch [0-9,]+ times\\.",
        @"\| \| Area \| Input \| main \| This branch \| Right \|", @"\|( --- \|){6}",
        $@"\| (Now an error|Was an error|Another number|\?)(, {Cell} apart)? \|( {Cell} \|){{4}} "
            + @"(main|branch|both|neither|not known) \|",
        @"[0-9,]+ more differ by rounding or are as right as before\. \[This run\]\(" + Regex.Escape(RunUrl)
            + @"#artifacts\) has all of them in changes\.txt\.",
        @"The answers could not be compared\. \[This run\]\(" + Regex.Escape(RunUrl) + @"\) says why\.",
        @"For 01234567, by the code of this pull request\.",
    ];
    return lines.Any(pattern => Regex.IsMatch(line, $"^(?:{pattern})\\z"));
}

static string Report(string text, int rows = 25)
{
    var row = new Row("Refused", text, text, text, text, text, text);
    var plain = new Row("Changed", "Roots", "1", "1", "2", "main", "50%");
    return JsonSerializer.Serialize(new
    {
        asked = 12400,
        refused = rows == 0 ? 0 : 1,
        answered = 0,
        changed = rows == 0 ? 0 : 2,
        rightOnMain = 2,
        rightOnBranch = 0,
        rounding = 214,
        notes = rows == 0 ? [] : new[] { text },
        rows = Enumerable.Repeat(row, rows).Prepend(plain).Take(rows),
    });
}

static byte[] Zip(object content, string name = "changes.json")
{
    using var bytes = new MemoryStream();
    using (var zip = new ZipArchive(bytes, ZipArchiveMode.Create))
    using (var entry = zip.CreateEntry(name).Open())
    {
        entry.Write(content as byte[] ?? Encoding.UTF8.GetBytes((string)content));
    }

    return bytes.ToArray();
}

// as CompareAnswers.cs writes it
internal sealed record Row(
    string kind, string area, string input, string main, string branch, string right, string size);
