using System.Net;
using System.Threading.Channels;
using Covary.Lessons;
using Covary.Site.Docs.Accuracy;
using Covary.Site.Docs.Library;
using Covary.Site.Learn;
using Covary.Site.Shared;
using Covary.Site.Shared.Prose;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.FileProviders;
using Microsoft.Extensions.Logging;

namespace Covary.Site.Build;

/// <summary>
/// Shows the site on this computer, to somebody who is writing it. When they save a lesson, every open page loads
/// again. The guide, the library and the look are read once, so a change to them needs a restart.
/// </summary>
public sealed class Preview
{
    /// <summary>
    /// Takes the place of .NET in the browser, which takes long to build. It asks this program to run the lesson.
    /// </summary>
    private const string Runtime = """
        async function Run(lesson, chosen) {
            const query = new URLSearchParams([["lesson", lesson], ...chosen.map(value => ["chosen", value])]);
            const response = await fetch(`/run?${query}`);
            if (!response.ok) throw new Error("The terminal says why");
            return response.json();
        }

        const getAssemblyExports = () => ({ Covary: { Site: { Browser: { Program: { Run } } } } });
        export const dotnet = { create: () => ({ getAssemblyExports }) };
        """;

    private readonly string _content;
    private readonly IReadOnlyList<LibraryPackage> _library;
    private readonly AccuracyReport? _accuracy;
    private readonly string _output;
    private readonly bool _withLessons;

    // one place is enough for any number of changes, because every file is read again
    private readonly Channel<bool> _changes = Channel.CreateBounded<bool>(1);

    private Built _built = new("", "", new Dictionary<string, string>(), Content.Create);

    /// <param name="content">The folder of the lessons. Their code is compiled here after each change.</param>
    /// <param name="library">The packages, whose types get a page each.</param>
    /// <param name="accuracy">
    /// What the accuracy page shows. It does not change while the preview runs. If it is null, the page says that it
    /// could not be measured.
    /// </param>
    /// <param name="output">A folder with the style sheets and scripts. The pages stay in memory.</param>
    public Preview(
        string content,
        IReadOnlyList<LibraryPackage> library,
        AccuracyReport? accuracy,
        string output,
        bool withLessons = true)
    {
        _content = content;
        _library = library;
        _accuracy = accuracy;
        _output = output;
        _withLessons = withLessons;
    }

    /// <summary>Runs until somebody stops it.</summary>
    /// <param name="address">Such as http://127.0.0.1:5188.</param>
    /// <param name="started">Called with the address, once the pages are there.</param>
    public async Task Serve(string address, Action<string> started, CancellationToken stop = default)
    {
        Directory.CreateDirectory(Path.Combine(_output, "_framework"));
        File.WriteAllText(Path.Combine(_output, "_framework/dotnet.js"), Runtime);

        // every kind of file, because an event about a folder has no .md in its name
        using var watcher = new FileSystemWatcher(_content) { IncludeSubdirectories = true };
        watcher.Changed += (_, _) => Change();
        watcher.Created += (_, _) => Change();
        watcher.Renamed += (_, _) => Change();
        watcher.Deleted += (_, _) => Change();
        watcher.EnableRaisingEvents = true;
        Show(Build());

        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging
            .SetMinimumLevel(LogLevel.Warning)
            .AddFilter("Microsoft.Extensions.Hosting", LogLevel.None); // it throws the same as well
        await using var server = builder.Build();
        server.Urls.Add(address);
        server.UseStaticFiles(new StaticFileOptions
        {
            FileProvider = new PhysicalFileProvider(Path.GetFullPath(_output)),
        });
        server.MapGet("/version", () => _built.Version);
        server.MapGet("/run", Run);
        server.MapFallback(WritePage);

        await server.StartAsync(stop);
        started(server.Urls.First());

        // the server hears Ctrl+C
        using var end = CancellationTokenSource.CreateLinkedTokenSource(stop, server.Lifetime.ApplicationStopping);
        try
        {
            await FollowChanges(end.Token);
        }
        catch (OperationCanceledException)
        {
            // this is how it stops
        }
    }

    private void Change() => _changes.Writer.TryWrite(true);

    private async Task FollowChanges(CancellationToken stop)
    {
        await foreach (var _ in _changes.Reader.ReadAllAsync(stop))
        {
            // an editor can save a file in several steps
            await Task.Delay(50, stop);
            _changes.Reader.TryRead(out var _);

            // a lesson can have a loop that never ends, and Ctrl+C must work then too
            Show(await Task.Run(Build, stop).WaitAsync(stop));
        }
    }

    private Built Build()
    {
        var site = new Built(Guid.NewGuid().ToString(), "", new Dictionary<string, string>(), Content.Create);
        try
        {
            var pages = ContentFolder.ReadFiles(_content, "*.md");
            var shared = ContentFolder.ReadFiles(_content, "*.cs");

            var (createLesson, errors) = LessonCompiler.Compile([.. pages, .. shared]);
            if (createLesson is null)
            {
                var lines = errors.Select(error => error.ToString().TrimStart('/'));
                return site with { Mistakes = string.Join("\n", lines) };
            }

            var content = new ContentFolder(pages.Select(file => new MarkdownFile(file.Name, file.Text)));
            var result = SiteBuilder.Build(
                content, createLesson, _library, _accuracy, withDrafts: true, _withLessons);

            return site with
            {
                Mistakes = string.Join("\n", result.Mistakes),
                Pages = result.Pages,
                CreateLesson = createLesson,
            };
        }
        catch (Exception problem)
        {
            // such as no Index.md. The next save tries again
            return site with { Mistakes = problem.Message };
        }
    }

    /// <summary>A mistake appears above the last pages that had none.</summary>
    private void Show(Built site) => _built = site.Mistakes == ""
        ? site
        : _built with { Version = site.Version, Mistakes = site.Mistakes };

    /// <summary>What the browser of a reader does by itself, in Covary.Site.Browser.</summary>
    private string[] Run(string lesson, double[] chosen)
    {
        var code = _built.CreateLesson(lesson);
        code.Run(chosen);

        return [.. code.Steps.Select(step => step.Html)];
    }

    private IResult WritePage(HttpRequest request)
    {
        var (version, mistakes, pages, _) = _built;

        var isFound = pages.TryGetValue(request.Path, out var html);
        html ??= pages.GetValueOrDefault(Addresses.NotFound, "<!doctype html><title>Preview</title><body></body>");

        if (_accuracy is null && request.Path == Addresses.Accuracy)
            mistakes = "The accuracy page could not be measured. The terminal says why";

        var box = mistakes == "" ? "" : $"""
            <pre role="alert" style="position: fixed; inset: 0 0 auto; z-index: 9; max-height: 50vh; overflow: auto;
                margin: 0; padding: 1rem; background: #8b1a1a; color: white; white-space: pre-wrap"
            >{WebUtility.HtmlEncode(mistakes)}</pre>
            """;

        // it goes on asking if this program stops, so a page also loads again after a restart
        var script = $$"""
            <script>
                setInterval(async () => {
                    const version = await fetch("/version").then(response => response.text(), () => "{{version}}");
                    if (version !== "{{version}}") location.reload();
                }, 300);
            </script>
            """;

        return Results.Content(
            SiteAssets.AddVersions(html, _output).Replace("</body>", $"{box}{script}</body>"),
            "text/html; charset=utf-8",
            statusCode: isFound ? 200 : 404);
    }

    /// <param name="Version">Another one for each build, and after a restart.</param>
    /// <param name="Mistakes">One on each line, or empty.</param>
    private sealed record Built(
        string Version,
        string Mistakes,
        IReadOnlyDictionary<string, string> Pages,
        Func<string, Lesson> CreateLesson);
}
