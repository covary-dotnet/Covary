using System.Net;
using System.Text;
using System.Text.RegularExpressions;
using Covary.Site.Docs.Accuracy;
using Covary.Site.Docs.Guides;
using Covary.Site.Docs.Library;
using Covary.Site.Shared;
using Covary.Site.Shared.Code;

namespace Covary.Site.Docs;

/// <summary>
/// The library as Markdown, for a program that reads it, such as a coding assistant. /llms.txt lists the pages. The
/// format is from llmstxt.org.
/// </summary>
public static class TextPages
{
    /// <summary>The text of each page, by its address.</summary>
    public static IReadOnlyDictionary<string, string> Write(
        IReadOnlyList<LibraryPackage> library, AccuracyReport accuracy)
    {
        var pages = new Dictionary<string, string>
        {
            ["/llms.txt"] = WriteContents(library),
            [Addresses.TextOf(Addresses.Accuracy)] = WriteAccuracy(accuracy),
        };
        foreach (var package in library)
        {
            pages.Add(Addresses.TextOf(package.Address), WritePackage(package));
            foreach (var type in package.Types)
            {
                pages.Add(Addresses.TextOf(type.Address), WriteType(type));
            }
        }

        // a link leads to the text of a page, if it has one. An area and a picture have none
        var withText = pages.Keys.Concat(Guide.All.Select(guide => Addresses.TextOf(guide.Address))).ToHashSet();
        foreach (var guide in Guide.All)
        {
            pages.Add(Addresses.TextOf(guide.Address), Regex.Replace(
                guide.Text,
                @"\]\((/[^)]*)\)",
                link => link.Groups[1].Value is var page && withText.Contains(Addresses.TextOf(page))
                    ? $"]({LinkTo(page)})"
                    : $"]({SiteSetup.Home}{page})"));
        }

        return pages;
    }

    private static string WriteContents(IReadOnlyList<LibraryPackage> library)
    {
        var text = new StringBuilder($"""
            # Covary

            > {LibraryWords.Opening}

            Covary is free to use, with the MIT licence, and needs .NET 10 or 11. It is not on NuGet yet, so add it from
            source, with the name of the package that you need at the end:

            ```
            {string.Join('\n', LibraryWords.CommandsToAdd(library[0].Name))}
            ```

            The page of a package has a program to start from. The page of a type has all of its members.
            [Accuracy]({LinkTo(Addresses.Accuracy)}) says how many digits of the answers agree with other sources.

            ## Guide


            """);
        text.Append(string.Concat(Guide.All.Select(guide =>
            $"- [{guide.Title}]({LinkTo(guide.Address)}): {guide.Opening}\n")));
        foreach (var package in library)
        {
            text.Append($"\n## {package.Name}\n\n{package.Description}\n\n");
            text.Append($"- [{package.Name}]({LinkTo(package.Address)}): an example, and every type\n");
            text.Append(ListTypes(package));
        }

        return text.ToString();
    }

    private static string WriteAccuracy(AccuracyReport accuracy)
    {
        var text = new StringBuilder($"""
            # Accuracy

            {AccuracyChecks.Introduction} {accuracy.ComparedWords}
            {AccuracyChecks.Meaning}

            {AccuracyChecks.References} {AccuracyChecks.OwnFormulas}
            {AccuracyChecks.WithoutDigits}
            {AccuracyChecks.Minimisers}

            Covary was measured on {accuracy.Date:yyyy-MM-dd} with {accuracy.System}, {accuracy.Runtime} and commit
            {accuracy.Version.Commit}{accuracy.Version.Remark}. {AccuracyChecks.Computers}

            | Area | What | Source | Cases | Typical digits | Worst digits | Worst case |
            | --- | --- | --- | ---: | ---: | ---: | --- |

            """);
        foreach (var check in accuracy.Checks)
        {
            text.Append(Row(
                check.Area,
                check.What,
                check.From,
                $"{check.Cases.Count}",
                AccuracyCheck.Format(check.Typical),
                AccuracyCheck.Format(check.Worst.Digits),
                WorstOf(check)));
        }

        text.Append("\n## What the cases are, and what limits the worst\n\n");
        foreach (var check in accuracy.Checks)
        {
            var answer = check.Worst.Answer is { } value ? $", where the answer is about {value}" : "";
            var lowest = check.Worst.Digits == AgreeingDigits.Most
                ? check.NothingLost
                : $"The lowest is for {WorstOf(check)}{answer}.";
            string?[] parts = [check.Note, check.RefusedWords, lowest, check.LimitWords];
            var words = string.Join(" ", parts.Where(part => part is not null));
            text.Append($"- {check.What}, against {check.From}: {words}\n");
        }

        text.Append("\n## Other libraries on the same cases\n\n");
        text.Append($"{AccuracyChecks.LibraryRule} They used double precision, without tracking gradients, and ");
        text.Append("GPyTorch none of its fast approximations. ");
        text.Append("The worst case is named as Covary is asked for it. The last column is what was called. ");
        text.Append("An answer counts also where a solver says that it stopped early.\n");
        text.Append($"{accuracy.LibraryChoiceWords}\n\n");
        text.Append("| What | Library | Typical digits | Worst digits | Worst case | No answer for | Called |\n");
        text.Append("| --- | --- | ---: | ---: | --- | ---: | --- |\n");
        foreach (var check in accuracy.Checks)
        {
            foreach (var library in check.Others)
            {
                text.Append(Row(
                    check.What,
                    library.Name,
                    AccuracyCheck.Format(library.Typical),
                    AccuracyCheck.Format(library.Worst),
                    check.Worst.Answer is null ? library.WorstCase : $"`{library.WorstCase}`",
                    $"{library.Missing}",
                    $"`{library.Calls}`"));
            }
        }

        text.Append('\n');
        foreach (var check in accuracy.Checks)
        {
            var notes = check.Others.Select(library => library.Note).Append(check.OthersNote);
            foreach (var note in notes.Where(note => note is not null))
            {
                text.Append($"- {check.What}. {note}\n");
            }
        }

        return text.ToString();

        static string WorstOf(AccuracyCheck check) =>
            check.Worst.Answer is null ? check.Worst.Name : $"`{check.Worst.Name}`";

        // in a table, | starts a column even inside code, as in |rfft(d)|
        static string Row(params string[] cells) =>
            $"| {string.Join(" | ", cells.Select(cell => cell.Replace("|", @"\|")))} |\n";
    }

    private static string WritePackage(LibraryPackage package) =>
        $"# {package.Name}\n\n{package.Description}\n\n{Code(package.Example)}{InFSharp(package.Name)}" +
        $"\n\n## Types\n\n{ListTypes(package)}";

    private static string ListTypes(LibraryPackage package) => string.Concat(package.Areas
        .SelectMany(area => area.Types)
        .Select(type => $"- [{type.Name}]({LinkTo(type.Address)}): {type.Comment.Description}\n"));

    private static string WriteType(LibraryType type)
    {
        var text = new StringBuilder($"# {type.Name}\n\n");
        text.Append(Code($"using {type.Namespace};\n\n{Join(type.Declaration)}"));
        text.Append(WriteComment(type.Comment, type.PlainName));
        foreach (var group in type.Groups)
        {
            foreach (var member in group.Members)
            {
                text.Append($"\n\n## {NameOf(member)}\n\n");
                if (group.Receiver is not null) text.Append($"Called on `{Join(group.Receiver)}`.\n\n");
                text.Append(Code(Join(member.Signature)));
                text.Append(WriteComment(member.Comment, FSharpExamples.NameOf(type, member)));
            }
        }

        return text.Append('\n').ToString();
    }

    /// <summary>Solve for Vector&lt;T&gt; Solve(Vector&lt;T&gt; b), and operator * for an operator.</summary>
    private static string NameOf(LibraryMember member) =>
        Regex.Split(Join(member.Signature.Skip(member.NameAt)), @"[(\[]| \{")[0];

    /// <param name="name">Such as Integral.Between, to find its example in F#.</param>
    private static string WriteComment(LibraryComment comment, string name)
    {
        var parts = new[] { comment.Summary, comment.Remarks }
            .Append(comment.Example == "" ? "" : comment.Example + WebUtility.HtmlEncode(InFSharp(name)))
            .Append(comment.Returns == "" ? "" : $"Returns: {comment.Returns}")
            .Append(string.Join("\n", comment.Parameters.Select(part => $"- `{part.Name}`: {part.Text}")))
            .Append(string.Join("\n", comment.Exceptions.Select(part => $"- Throws {part.Type}: {part.Text}")));

        return string.Concat(parts.Where(part => part != "").Select(part => $"\n\n{ToMarkdown(part)}"));
    }

    /// <summary>CommentReader writes only these elements. The equations stay TeX between dollars.</summary>
    private static string ToMarkdown(string html)
    {
        html = Regex.Replace(
            html, "<pre><code>(.*?)</code></pre>", "\n\n```csharp\n$1\n```\n\n", RegexOptions.Singleline);
        html = Regex.Replace(html, "</?code[^>]*>", "`");
        html = Regex.Replace(html, "<a href=\"([^\"#]*)(#[^\"]*)?\">(.*?)</a>", link =>
            $"[{link.Groups[3].Value}]({LinkTo(link.Groups[1].Value)})");
        html = Regex.Replace(html, "\\s*</?p>\\s*", "\n\n");

        // a line of a comment starts where the code around it does, and in Markdown that would mean something
        html = string.Concat(Regex.Split(html, "(```[cf]sharp.*?```)", RegexOptions.Singleline)
            .Select((part, i) => i % 2 == 0 ? Regex.Replace(part, "\n +", "\n") : part));

        return Regex.Replace(WebUtility.HtmlDecode(html), "\n{3,}", "\n\n").Trim();
    }

    private static string InFSharp(string name) =>
        FSharpExamples.Find(name) is { } code ? $"\n\nIn F#:\n\n```fsharp\n{code}\n```" : "";

    private static string LinkTo(string page) => SiteSetup.Home + Addresses.TextOf(page);

    private static string Code(string code) => $"```csharp\n{code}\n```";

    private static string Join(IEnumerable<CodePart> parts) => string.Concat(parts.Select(part => part.Text));
}
