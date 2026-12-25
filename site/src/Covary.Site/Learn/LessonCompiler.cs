using System.Reflection;
using System.Text;
using Covary.Lessons;
using Covary.Site.Generator;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Emit;
using Microsoft.CodeAnalysis.Text;

namespace Covary.Site.Learn;

/// <summary>
/// Compiles lessons while this program runs, for the preview and the tests. A build of the site does not need it,
/// because Covary.Lessons has the content folder in it.
/// </summary>
public static class LessonCompiler
{
    // what ImplicitUsings adds to every project
    private const string ImplicitUsings = """
        global using System;
        global using System.Collections.Generic;
        global using System.IO;
        global using System.Linq;
        global using System.Net.Http;
        global using System.Threading;
        global using System.Threading.Tasks;
        """;

    private static readonly MetadataReference[] References =
    [
        .. ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!)
            .Split(Path.PathSeparator)
            .Select(path => MetadataReference.CreateFromFile(path)),
    ];

    /// <param name="files">
    /// Markdown files, and C# files that lessons share, by their path in the content folder. A type in a shared file
    /// has to be internal, because Covary.Lessons.dll is a reference here and has the public ones already.
    /// </param>
    /// <returns>
    /// The method that gives the compiled code of a file, by the name of the file. If there are errors, it is null, and
    /// an error reads as /content/Learn/Flips.md(4,5): error CS1002: ; expected.
    /// </returns>
    public static (Func<string, Lesson>? CreateLesson, IReadOnlyList<Diagnostic> Errors) Compile(
        IReadOnlyList<(string Name, string Text)> files)
    {
        var shared = files.Where(file => file.Name.EndsWith(".cs"));
        var compilation = CSharpCompilation.Create(
            "Lessons",
            [Parse("ImplicitUsings.cs", ImplicitUsings), .. shared.Select(file => Parse(file.Name, file.Text))],
            References,
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary, nullableContextOptions: NullableContextOptions.Enable));

        var lessons = files.Where(file => file.Name.EndsWith(".md")).Select(file => new Markdown(file.Name, file.Text));
        CSharpGeneratorDriver.Create(new LessonGenerator())
            .AddAdditionalTexts([.. lessons])
            .RunGeneratorsAndUpdateCompilation(compilation, out var withLessons, out var syntaxErrors);

        using var assembly = new MemoryStream();
        using var symbols = new MemoryStream(); // they hold the line numbers for a stack trace
        var options = new EmitOptions(debugInformationFormat: DebugInformationFormat.PortablePdb);
        var result = withLessons.Emit(assembly, symbols, options: options);

        var errors = syntaxErrors.Concat(result.Diagnostics)
            .Where(problem => problem.Severity == DiagnosticSeverity.Error)
            .ToList();
        if (errors.Count > 0) return (null, errors);

        var createLesson = Assembly.Load(assembly.ToArray(), symbols.ToArray())
            .GetType("Covary.Lessons.Content")!
            .GetMethod("Create")!
            .CreateDelegate<Func<string, Lesson>>();

        return (createLesson, []);
    }

    private static SyntaxTree Parse(string name, string text) =>
        CSharpSyntaxTree.ParseText(text, path: $"/content/{name}", encoding: Encoding.UTF8);

    private sealed class Markdown(string name, string text) : AdditionalText
    {
        public override string Path => $"/content/{name}";

        public override SourceText GetText(CancellationToken cancellationToken = default) => SourceText.From(text);
    }
}
