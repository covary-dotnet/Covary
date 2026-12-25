using System.Text.RegularExpressions;
using Covary.Site.Shared.Maths;
using Markdig;
using Markdig.Extensions.AutoIdentifiers;
using Markdig.Extensions.Mathematics;
using Markdig.Helpers;
using Markdig.Renderers;
using Markdig.Renderers.Html;
using Markdig.Syntax;
using Markdig.Syntax.Inlines;

namespace Covary.Site.Shared.Prose;

/// <summary>One Markdown file and its place on the site.</summary>
public sealed class MarkdownFile
{
    /// <summary>The file of the home page, which lists the lessons.</summary>
    public const string HomeName = "Index.md";

    private static readonly MarkdownPipeline Pipeline = new MarkdownPipelineBuilder()
        .UseMathematics()
        .UsePipeTables()
        .UseAutoIdentifiers(AutoIdentifierOptions.GitHub)
        .UseGenericAttributes()
        .Build();

    private readonly string _text;

    /// <summary>The path inside the content folder, such as Learn/Probability/BinomialDistribution.md.</summary>
    public string Name { get; }

    public string Title { get; }

    /// <summary>What breaks the rules for writing Markdown.</summary>
    public IReadOnlyList<Mistake> Mistakes { get; }

    /// <summary>Everything below the title.</summary>
    public MarkdownDocument Document { get; }

    /// <summary>The names that a link can point to, such as shape in #shape.</summary>
    public IReadOnlySet<string> Ids { get; }

    /// <summary>The ## headings, for the list beside the page.</summary>
    public IReadOnlyList<(string Id, string Title)> Sections { get; }

    /// <summary>The words for a search. Its equations are as they were typed, and not yet HTML.</summary>
    public string Text { get; }

    /// <summary>Each is a MathInline, or a MathBlock if its $$ are on lines of their own.</summary>
    public IReadOnlyList<MarkdownObject> Equations { get; }

    /// <summary>The address on the site, such as /probability/binomial-distribution/.</summary>
    public string Address
    {
        get
        {
            if (Name == HomeName) return "/";

            return $"/{Names.ToAddress(Regex.Replace(Name, @"^Learn/|\.md$", ""))}/";
        }
    }

    public MarkdownFile(string name, string text)
    {
        _text = text;
        Name = name;
        Document = Markdown.Parse(text, Pipeline);

        Mistakes = [.. MarkdownRules.Check(name, Document)];

        // the page writes the title itself, because the prerequisites go between it and the text
        var title = Document.FirstOrDefault() as HeadingBlock;
        Title = title is null ? name : TextOf(title.Inline!);
        if (title is not null) Document.Remove(title);

        Ids = Document.Descendants().Select(node => node.TryGetAttributes()?.Id).OfType<string>().ToHashSet();
        Sections =
        [
            .. Document.OfType<HeadingBlock>()
                .Where(heading => heading.Level == 2)
                .Select(heading => (heading.GetAttributes().Id!, TextOf(heading.Inline!))),
        ];
        Text = string.Join(
            " ",
            Document.Descendants<LeafBlock>().Select(block => block.Inline).OfType<Inline>().Select(TextOf));
        Equations = [.. Document.Descendants().Where(node => node is MathBlock or MathInline)];
    }

    /// <summary>Puts the HTML of each equation in its place.</summary>
    /// <returns>The equations that KaTeX cannot read, which stay as they are.</returns>
    public IReadOnlyList<Mistake> WriteEquations(EquationWriter writer)
    {
        var mistakes = new List<Mistake>();
        foreach (var equation in Equations)
        {
            try
            {
                if (equation is MathBlock block && MarkdownRules.IsClosed(block)) Replace(block, writer.Write(block));
                if (equation is MathInline inline) inline.ReplaceBy(new HtmlInline(writer.Write(inline)));
            }
            catch (EquationException problem)
            {
                mistakes.Add(new Mistake(Name, problem.Line, problem.Message));
            }
        }

        return mistakes;
    }

    /// <summary>Puts HTML where a block was.</summary>
    public static void Replace(Block block, string html)
    {
        var parent = block.Parent!;
        parent[parent.IndexOf(block)] = new HtmlBlock(null) { Lines = new StringLineGroup(html) };
    }

    public string ToHtml() => ToHtml(Document);

    /// <summary>A wide table scrolls in a box of its own, so that the page does not.</summary>
    public static string ToHtml(IEnumerable<Block> blocks)
    {
        var html = new StringWriter();
        var renderer = new HtmlRenderer(html);
        Pipeline.Setup(renderer);

        foreach (var block in blocks)
        {
            renderer.Write(block);
        }

        return Regex.Replace(
            html.ToString(),
            "<table.*?</table>",
            """<div class="overflow-x-auto">$0</div>""",
            RegexOptions.Singleline);
    }

    /// <summary>The words without their formatting.</summary>
    public static string TextOf(Inline inline) => inline switch
    {
        LiteralInline literal => literal.Content.ToString(),
        CodeInline code => code.Content,
        HtmlEntityInline entity => entity.Transcoded.ToString(),
        MathInline math => math.Content.ToString(),
        LineBreakInline => " ",
        ContainerInline container => string.Concat(container.Select(TextOf)),
        _ => "", // HTML or an address in angle brackets, which MarkdownRules reports
    };

    public static string TextOf(IEnumerable<ParagraphBlock> blocks) =>
        string.Join(" ", blocks.Select(block => TextOf(block.Inline!)));

    public IEnumerable<Mistake> FindPlaceholders() => _text
        .Split('\n')
        .Index()
        .Where(line => line.Item.Contains("PLACEHOLDER"))
        .Select(line => new Mistake(Name, line.Index + 1, "replace the PLACEHOLDER text"));
}
