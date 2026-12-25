using System.Net;
using Acornima.Ast;
using Jint;
using Jint.Runtime;
using Markdig.Extensions.Mathematics;
using Markdig.Renderers.Html;
using Markdig.Syntax;

namespace Covary.Site.Shared.Maths;

/// <summary>
/// Writes an equation as HTML, with MathML for a screen reader. KaTeX does the work. It is JavaScript, and Jint runs it
/// here, while the site is built, so that a browser does not have to.
/// </summary>
public sealed class EquationWriter
{
    // KaTeX warns about some mistakes in a console or in red on the page, where nobody would look. Here they throw
    private const string RenderScript = """
        katex.renderToString(tex, {
            displayMode,
            strict: (code, message, token) => {
                // LaTeX ignores a \\ outside aligned, but between $$ an author means a new line
                if (code === 'newLineInDisplayMode') return 'ignore';
                throw new katex.ParseError(message, token);
            },
            // asked about commands that load or link to something, such as \href and \includegraphics
            trust: ({ command }) => { throw new katex.ParseError(command + ' does not work here'); }
        })
        """;

    // reading the script takes longer than running it, so every engine shares the result
    private static readonly Prepared<Script> Katex =
        Engine.PrepareScript(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "katex.min.js")));

    private readonly Engine _engine = new Engine().Execute(Katex);

    /// <exception cref="EquationException">KaTeX cannot read the equation.</exception>
    public string Write(MathInline equation) => WithName(
        equation,
        Write(equation.Content.ToString(), onItsOwn: equation.DelimiterCount == 2, line: equation.Line + 1));

    /// <inheritdoc cref="Write(MathInline)" />
    public string Write(MathBlock equation) => WithName(
        equation,
        Write(equation.Lines.ToString(), onItsOwn: true, line: equation.Line + 2));

    /// <param name="tex">The equation without its dollars, such as \sigma^2.</param>
    /// <param name="onItsOwn">Whether it is in the middle of a line of its own.</param>
    /// <param name="line">Where the TeX starts in its file, for a mistake. That is below the $$ of a block.</param>
    public string Write(string tex, bool onItsOwn, int line = 1)
    {
        try
        {
            return _engine.SetValue("tex", tex).SetValue("displayMode", onItsOwn).Evaluate(RenderScript).AsString();
        }
        catch (JavaScriptException problem)
        {
            // a few problems have no position, and ToInt32 makes that 0
            var position = TypeConverter.ToInt32(problem.Error.Get("position"));
            var linesBefore = tex[..position].Count(character => character == '\n');

            throw new EquationException(problem.Error.Get("rawMessage").ToString(), line + linesBefore);
        }
    }

    /// <summary>Adds the name that a link can point to, from {#name} after $$.</summary>
    private static string WithName(MarkdownObject equation, string html) =>
        equation.TryGetAttributes()?.Id is { } id
            ? html.Insert("<span".Length, $" id=\"{WebUtility.HtmlEncode(id)}\"")
            : html;
}

/// <param name="line">The line of the Markdown, counted from 1.</param>
internal sealed class EquationException(string message, int line) : Exception(message)
{
    public int Line => line;
}
