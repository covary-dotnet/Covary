using System.Text.RegularExpressions;
using System.Xml.Linq;
using Covary.Site.Shared.Maths;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Covary.Site.Docs.Library;

/// <summary>Turns XML comments into HTML.</summary>
/// <param name="addresses">The pages that a comment can link to.</param>
internal sealed class CommentReader(Compilation compilation, IReadOnlyDictionary<ISymbol, string> addresses)
{
    private static readonly string[] Parts =
        ["summary", "remarks", "example", "returns", "typeparam", "param", "exception"];

    /// <param name="type">The type whose page the comment is on.</param>
    public LibraryComment Read(ISymbol symbol, INamedTypeSymbol type)
    {
        var comment = ReadXml(symbol);

        // the comment of class Vector<T>(int length) belongs to the class, but its parameters to the constructor
        // a positional record says the same on its properties, so there the constructor needs nothing
        if (symbol is INamedTypeSymbol)
            comment.Elements("param").Remove();
        else if (IsPrimaryConstructor(symbol))
            comment.Elements().Where(part => part.Name != "param" || symbol.ContainingType.IsRecord).Remove();

        if (comment.Elements().FirstOrDefault(part => !Parts.Contains(part.Name.LocalName)) is { } unknown)
            throw new InvalidOperationException($"{symbol}: a page has no place for {unknown}");

        foreach (var part in comment.Elements().Descendants().ToList())
        {
            WriteAsHtml(part, type);
        }

        return new LibraryComment(
            HtmlOf(comment.Element("summary")),
            TextOf(comment.Element("summary")),
            HtmlOf(comment.Element("remarks")),
            HtmlOf(comment.Element("example")),
            HtmlOf(comment.Element("returns")),
            [
                .. comment.Elements()
                    .Where(part => part.Name == "typeparam" || part.Name == "param")
                    .Select(part => (part.Attribute("name")!.Value, HtmlOf(part))),
            ],
            [
                .. comment.Elements("exception")
                    .Select(part => (WriteLink(part, type).ToString(SaveOptions.DisableFormatting), HtmlOf(part))),
            ]);
    }

    private static bool IsPrimaryConstructor(ISymbol symbol) =>
        symbol is IMethodSymbol { DeclaringSyntaxReferences: [var place] }
        && place.GetSyntax() is TypeDeclarationSyntax;

    /// <summary>
    /// The comment, with what it inherits in the place of inheritdoc. A member without a comment has the one of the
    /// member that it overrides or implements.
    /// </summary>
    private XElement ReadXml(ISymbol symbol)
    {
        var xml = symbol.GetDocumentationCommentXml();
        if (string.IsNullOrEmpty(xml))
            return FindOriginal(symbol) is { } original ? ReadXml(original) : new XElement("member");

        var comment = XElement.Parse(xml, LoadOptions.PreserveWhitespace);
        foreach (var inherited in comment.Elements("inheritdoc").ToList())
        {
            var source = inherited.Attribute("cref") is null ? FindOriginal(symbol) : Find(inherited);
            var path = inherited.Attribute("path")?.Value; // such as /remarks, for only that part

            var parts = (source is null ? [] : ReadXml(source).Elements())
                .Where(part => path is null || path == $"/{part.Name}")
                .Where(part => part.Name != "param" || HasParameter(symbol, part.Attribute("name")!.Value))
                .ToList();
            if (parts.Count == 0) throw new InvalidOperationException($"{symbol} inherits nothing from {inherited}");

            inherited.ReplaceWith(parts);
        }

        return comment;
    }

    /// <summary>An overload can inherit the comments of one that takes more.</summary>
    private static bool HasParameter(ISymbol symbol, string name) =>
        symbol is not IMethodSymbol method || method.Parameters.Any(parameter => parameter.Name == name);

    private static ISymbol? FindOriginal(ISymbol member) => member switch
    {
        IMethodSymbol { OverriddenMethod: { } method } => method,
        IPropertySymbol { OverriddenProperty: { } property } => property,
        _ => member.ContainingType?.AllInterfaces
            .SelectMany(parent => parent.GetMembers())
            .FirstOrDefault(original => SymbolEqualityComparer.Default.Equals(
                member.ContainingType.FindImplementationForInterfaceMember(original),
                member)),
    };

    /// <summary>What the cref of an element names.</summary>
    private ISymbol Find(XElement element) =>
        DocumentationCommentId.GetFirstSymbolForDeclarationId(element.Attribute("cref")?.Value ?? "", compilation)
        ?? throw new InvalidOperationException($"There is nothing to link to for {element}");

    private void WriteAsHtml(XElement part, INamedTypeSymbol type)
    {
        switch (part.Name.LocalName)
        {
            case "c":
                part.Name = "code";
                part.SetAttributeValue("class", "whole");
                break;
            case "para":
                part.Name = "p";
                break;
            case "code":
                part.ReplaceWith(new XElement("pre", new XElement("code", WithoutIndent(part.Value))));
                break;
            case "see" when part.IsEmpty:
                part.ReplaceWith(WriteLink(part, type));
                break;
            default:
                throw new InvalidOperationException($"{type}: a page cannot show {part} yet");
        }
    }

    /// <summary>The compiler indents a comment as far as its member, and the code inside it too.</summary>
    private static string WithoutIndent(string code)
    {
        var lines = code.Trim('\r', '\n', ' ').Split('\n');
        var indent = lines
            .Skip(1) // Trim took what was before the first
            .Where(line => line.Trim() != "")
            .Select(line => line.Length - line.TrimStart(' ').Length)
            .DefaultIfEmpty(0)
            .Min();

        return string.Join('\n', lines.Select((line, i) => i == 0 || line.Trim() == "" ? line.Trim() : line[indent..]));
    }

    /// <summary>The name in a cref, as a link if it is in the library.</summary>
    private XElement WriteLink(XElement part, INamedTypeSymbol type)
    {
        var target = Find(part);
        var name = new XElement("code", NameOf(target, type));

        return addresses.TryGetValue(target, out var address)
            ? new XElement("a", new XAttribute("href", address), name)
            : name;
    }

    /// <summary>Solve on the page of Cholesky, and Cholesky&lt;T&gt;.Solve on any other.</summary>
    private static string NameOf(ISymbol target, INamedTypeSymbol type)
    {
        if (target is INamedTypeSymbol) return target.ToDisplayString(LibraryReader.NameFormat);

        var owner = target.ContainingType;
        return SymbolEqualityComparer.Default.Equals(owner, type)
            ? target.Name
            : $"{owner.ToDisplayString(LibraryReader.NameFormat)}.{target.Name}";
    }

    private static string HtmlOf(XElement? part) => part is null
        ? ""
        : string.Concat(part.Nodes().Select(node => node.ToString(SaveOptions.DisableFormatting)))
            .Trim()
            .ReplaceLineEndings("\n"); // on Windows, XML is written with \r\n

    /// <summary>The words on one line, without their links.</summary>
    private static string TextOf(XElement? part) =>
        CommentMaths.ToText(Regex.Replace(part?.Value ?? "", @"\s+", " ").Trim());
}
