using Covary.Site.Shared;
using Covary.Site.Shared.Maths;
using Covary.Site.Shared.Prose;

namespace Covary.Site.Learn;

/// <summary>Every page of the lessons.</summary>
internal static class LearnPages
{
    /// <summary>Adds the HTML of each page, by its address.</summary>
    public static void Write(
        Dictionary<string, string> pages,
        PageWriter writer,
        MarkdownFile home,
        Contents contents,
        EquationWriter equations,
        IEnumerable<MarkdownFile> lessons)
    {
        var withContents = (nameof(Contents), contents);
        pages.Add(home.Address, writer.Write<HomePage>(
            (nameof(HomePage.Home), home),
            (nameof(HomePage.Equations), equations),
            withContents));
        pages.Add(Addresses.Learn, writer.Write<LearnPage>(withContents));

        foreach (var subject in contents.Subjects)
        {
            pages.Add(
                subject.Address,
                writer.Write<SubjectPage>((nameof(SubjectPage.Subject), subject), withContents));
        }

        foreach (var lesson in lessons)
        {
            pages.Add(lesson.Address, writer.Write<LessonPage>((nameof(LessonPage.Lesson), lesson), withContents));
        }
    }
}
