using System.Diagnostics;
using System.Net;
using System.Net.Http.Json;
using Covary.Site.Build;
using Covary.Site.Shared;

namespace Covary.Site.Tests.Build;

/// <summary>Each test serves a small content folder of its own, and changes a file in it.</summary>
public sealed class PreviewTests : IAsyncLifetime
{
    private const string Page = "/probability/coin-flips/";
    private const string Lesson = """
        # Coin flips

        Flip twice.

        ```csharp
        var flips = Slider("Flips", from: 1, to: 9, step: 1, start: 2);
        Show($"{flips} flips");
        ```
        """;

    private readonly DirectoryInfo _folder = Directory.CreateTempSubdirectory("covary-preview");
    private readonly CancellationTokenSource _stop = new();
    private readonly HttpClient _browser = new();
    private Task _preview = Task.CompletedTask;

    /// <summary>Asks a test to stop waiting, because the whole run has been cancelled.</summary>
    private static CancellationToken Cancelled => TestContext.Current.CancellationToken;

    private string LessonFile => Path.Combine(_folder.FullName, "content/Learn/Probability/CoinFlips.md");

    public async ValueTask InitializeAsync()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(LessonFile)!);
        File.WriteAllText(LessonFile, Lesson);
        File.WriteAllText(Path.Combine(_folder.FullName, "content/Index.md"), """
            # Learn maths

            ## Probability

            - [Coin flips](Learn/Probability/CoinFlips.md) Heads or tails.
            """);

        var output = Path.Combine(_folder.FullName, "output");
        SiteAssets.CopyTo(output);
        File.WriteAllText(Path.Combine(output, "site.css"), "");

        var started = new TaskCompletionSource<string>();
        // without the accuracy page, as when Covary has no answer to one of its problems. The rest has to work then too
        var preview = new Preview(
            Path.Combine(_folder.FullName, "content"), [TestSite.Package], accuracy: null, output);
        _preview = preview.Serve("http://127.0.0.1:0", started.SetResult, _stop.Token);
        await await Task.WhenAny(started.Task, _preview); // the preview only ends first if it fails
        _browser.BaseAddress = new Uri(await started.Task);
    }

    public async ValueTask DisposeAsync()
    {
        _stop.Cancel();
        await _preview;
        _browser.Dispose();
        _folder.Delete(recursive: true);
    }

    [Fact]
    public async Task Serve_WhenALessonIsSaved_ShowsItsTextAndRunsItsCode()
    {
        Assert.Contains("<samp>2 flips</samp>", await _browser.GetStringAsync(Page, Cancelled));

        File.WriteAllText(LessonFile, Lesson.Replace("Flip twice", "Flip often").Replace("} flips", "} throws"));

        var html = await WaitFor("Flip often");
        Assert.Contains("<samp>2 throws</samp>", html);
    }

    [Fact]
    public async Task Serve_WhenAnEditorSwapsTheFile_NoticesIt()
    {
        // some editors write a new file, and then give it the name of the old one
        File.WriteAllText($"{LessonFile}.tmp", Lesson.Replace("Flip twice", "Flip often"));
        File.Move($"{LessonFile}.tmp", LessonFile, overwrite: true);

        await WaitFor("Flip often");
    }

    [Fact]
    public async Task Serve_WhenTheCodeDoesNotCompile_NamesTheLineAboveTheOldPage()
    {
        File.WriteAllText(LessonFile, Lesson.Replace("Show(", "Shw("));

        var html = await WaitFor("role=\"alert\"");
        Assert.Contains("content/Learn/Probability/CoinFlips.md(7,1): error CS0103", html);
        Assert.Contains("<samp>2 flips</samp>", html);

        File.WriteAllText(LessonFile, Lesson.Replace("Flip twice", "Flip often"));
        Assert.DoesNotContain("role=\"alert\"", await WaitFor("Flip often"));
    }

    [Fact]
    public async Task Serve_WhenALessonUsesASharedFile_CompilesBoth()
    {
        File.WriteAllText(Path.Combine(_folder.FullName, "content/Coins.cs"), """
            namespace Covary.Lessons;

            internal static class Coins
            {
                public static string Name(double count) => count == 1 ? "coin" : "coins";
            }
            """);
        File.WriteAllText(LessonFile, Lesson.Replace("} flips", "} {Coins.Name(flips)}"));

        await WaitFor("<samp>2 coins</samp>");
    }

    [Fact]
    public async Task Serve_WhenAFolderGetsAnotherName_MovesItsLessons()
    {
        // Index.md still has the old name, so its link has nowhere to go
        Directory.Move(Path.GetDirectoryName(LessonFile)!, Path.Combine(_folder.FullName, "content/Learn/Chance"));

        await WaitFor("there is no page at Learn/Probability/CoinFlips.md");
    }

    [Fact]
    public async Task Serve_WhenALessonNeverEnds_CanStillBeStopped()
    {
        File.WriteAllText(LessonFile, Lesson.Replace("Show(", "Thread.Sleep(Timeout.Infinite); Show("));
        await Task.Delay(TimeSpan.FromSeconds(3), Cancelled); // long enough for the preview to run it

        _stop.Cancel();

        await _preview.WaitAsync(TimeSpan.FromSeconds(10), Cancelled);
    }

    [Fact]
    public async Task Run_WhenASliderHasMoved_GivesTheResultsForItsValue()
    {
        var results = await _browser.GetFromJsonAsync<string[]>(
            "/run?lesson=Learn/Probability/CoinFlips.md&chosen=7", Cancelled);

        Assert.Equal(["<pre><samp>7 flips</samp></pre>"], results!);
    }

    [Fact]
    public async Task Serve_WhenThereIsNoSuchPage_SaysSo()
    {
        var response = await _browser.GetAsync("/nothing/", Cancelled);

        Assert.Equal(HttpStatusCode.NotFound, response.StatusCode);
    }

    [Fact]
    public async Task Serve_WhenTheAccuracyPageCouldNotBeMeasured_SaysSoOnlyThere()
    {
        var response = await _browser.GetAsync("/library/accuracy/", Cancelled);

        Assert.Contains(
            "The accuracy page could not be measured. The terminal says why",
            await response.Content.ReadAsStringAsync(Cancelled));
        Assert.DoesNotContain("role=\"alert\"", await _browser.GetStringAsync(Page, Cancelled));
    }

    /// <summary>The page, as soon as it has this text.</summary>
    private async Task<string> WaitFor(string text)
    {
        var watch = Stopwatch.StartNew();
        while (true)
        {
            var html = await _browser.GetStringAsync(Page, Cancelled);
            if (html.Contains(text)) return html;

            Assert.True(watch.Elapsed < TimeSpan.FromSeconds(30), $"The page still says {html}");
            await Task.Delay(50, Cancelled);
        }
    }
}
