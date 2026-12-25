using Covary.Site.Docs.Accuracy;
using Covary.Site.Docs.Guides;
using Covary.Site.Docs.Library;
using Covary.Site.Shared;

namespace Covary.Site.Docs;

/// <summary>Every page of the docs, but for the one at / of a site without lessons.</summary>
internal static class DocsPages
{
    /// <summary>Adds the HTML of each page, by its address.</summary>
    public static void Write(
        Dictionary<string, string> pages,
        PageWriter writer,
        IReadOnlyList<LibraryPackage> library,
        AccuracyReport? accuracy)
    {
        pages.Add(Addresses.GettingStarted, writer.Write<GettingStartedPage>(
            (nameof(GettingStartedPage.Library), library)));
        pages.Add(Addresses.Guide, writer.Write<GuidesPage>());
        foreach (var guide in Guide.All)
        {
            pages.Add(guide.Address, writer.Write<GuidePage>((nameof(GuidePage.Guide), guide)));
        }

        pages.Add(Addresses.Library, writer.Write<LibraryPage>((nameof(LibraryPage.Library), library)));
        if (accuracy is not null)
            pages.Add(Addresses.Accuracy, writer.Write<AccuracyPage>(
                (nameof(AccuracyPage.Library), library),
                (nameof(AccuracyPage.Report), accuracy)));

        foreach (var package in library)
        {
            pages.Add(package.Address, writer.Write<PackagePage>((nameof(PackagePage.Package), package)));

            foreach (var area in package.Areas)
            {
                if (area.Name != "")
                    pages.Add(area.Address, writer.Write<AreaPage>((nameof(AreaPage.Area), area)));

                foreach (var type in area.Types)
                {
                    pages.Add(type.Address, writer.Write<TypePage>(
                        (nameof(TypePage.Type), type),
                        (nameof(TypePage.Area), area)));
                }
            }
        }
    }
}
