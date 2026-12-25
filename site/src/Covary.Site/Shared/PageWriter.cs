using Microsoft.AspNetCore.Components;
using Microsoft.AspNetCore.Components.Web;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace Covary.Site.Shared;

/// <summary>
/// Writes a Razor component as HTML, while the site is built. Nothing of Razor or Blazor goes to the browser.
/// </summary>
internal sealed class PageWriter : IDisposable
{
    private readonly ServiceProvider _services;
    private readonly HtmlRenderer _renderer;

    public PageWriter(SiteSetup setup)
    {
        _services = new ServiceCollection().AddLogging().AddCascadingValue(_ => setup).BuildServiceProvider();
        _renderer = new HtmlRenderer(_services, _services.GetRequiredService<ILoggerFactory>());
    }

    /// <param name="parameters">The [Parameter] properties of the component, by name.</param>
    public string Write<TComponent>(params (string Name, object Value)[] parameters)
        where TComponent : IComponent
    {
        var values = parameters.ToDictionary(pair => pair.Name, object? (pair) => pair.Value);

        // a renderer does its work on a dispatcher of its own. These components wait for nothing, so this is immediate
        return _renderer.Dispatcher.InvokeAsync(async () =>
        {
            var html = await _renderer.RenderComponentAsync<TComponent>(ParameterView.FromDictionary(values));
            return html.ToHtmlString();
        }).GetAwaiter().GetResult();
    }

    public void Dispose()
    {
        _renderer.Dispose();
        _services.Dispose();
    }
}
