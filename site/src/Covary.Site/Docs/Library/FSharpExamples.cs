using System.Text.RegularExpressions;

namespace Covary.Site.Docs.Library;

/// <summary>
/// The examples of the site in F#, from site/fsharp. Each file is a whole program, which RunExamples.cs runs. What only
/// the program needs is before the line "// ----- example" or after "// ----- end", and is not on the page.
/// </summary>
public static class FSharpExamples
{
    /// <summary>By name, such as Covary.Numerics for a package or Integral.Between for a method.</summary>
    public static readonly IReadOnlyDictionary<string, string> All = Directory
        .GetFiles(Path.Combine(AppContext.BaseDirectory, "fsharp"), "*.fs")
        .ToDictionary(path => Path.GetFileNameWithoutExtension(path), path => ReadExample(File.ReadAllText(path)));

    /// <summary>The name of the example of a member. Two overloads share it.</summary>
    /// <param name="type">Such as Vector&lt;T&gt;.</param>
    public static string NameOf(string type, LibraryMember member) =>
        $"{type.Split('<')[0]}.{Regex.Replace(member.Id, "-[0-9]+$", "")}";

    public static string? Find(string name) => All.GetValueOrDefault(name);

    private static string ReadExample(string program)
    {
        var parts = program.ReplaceLineEndings("\n").Split("// ----- example\n");
        return parts[^1].Split("// ----- end\n")[0].Trim('\n');
    }
}
