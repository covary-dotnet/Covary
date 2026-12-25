using System.Text.RegularExpressions;

namespace Covary.Site.Shared.Code;

/// <summary>Colours F#, by the look of each word, as Roslyn reads only C#.</summary>
public static partial class FSharpColors
{
    public static IEnumerable<CodePart> Split(string code)
    {
        var end = 0;
        foreach (Match word in Word().Matches(code))
        {
            if (word.Index > end) yield return new CodePart(code[end..word.Index], "");
            end = word.Index + word.Length;

            if (word.Groups["text"].Success)
            {
                foreach (var part in SplitText(word.Value)) yield return part;
            }
            else yield return new CodePart(word.Value, ColorOf(word));
        }

        if (end < code.Length) yield return new CodePart(code[end..], "");
    }

    private static string ColorOf(Match word) =>
        word.Groups["comment"].Success ? "text-quiet"
        : word.Groups["keyword"].Success ? "text-keyword"
        : word.Groups["number"].Success ? "text-literal"
        : word.Groups["namespace"].Success ? ""
        : "text-type";

    /// <summary>In $"{x:F2} m", x is code, and the rest is text.</summary>
    private static IEnumerable<CodePart> SplitText(string text) => text.StartsWith('$')
        ? Regex.Split(text, @"((?<=\{)[^{}:]+(?=[:}]))")
            .SelectMany((part, i) => i % 2 == 0 ? [new CodePart(part, "text-literal")] : Split(part))
        : [new CodePart(text, "text-literal")];

    // a type is a name with a capital letter that is not after a dot, where something follows it as after a type
    [GeneratedRegex("""
        (?<comment>//.*)
        |(?<text>\$?"(?:\\.|[^"\\])*")
        |(?<keyword>\b(?:open|let|in|fun|for|do|static|member|type|struct|new|not|if|then|else|use|module)\b)
        |(?<namespace>(?<=^open[ ])[\w.]+)
        |(?<number>(?<![\w.])[0-9]+(?:\.[0-9]+)?(?:e-?[0-9]+)?)
        |(?<type>(?<![\w.])[A-Z]\w*(?=[.(<])|(?<=:[ ])\w+|(?<=<)(?:float|double)(?=>))
        """, RegexOptions.IgnorePatternWhitespace | RegexOptions.Multiline)]
    private static partial Regex Word();
}
