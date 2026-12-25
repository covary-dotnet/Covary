using Covary.Numerics.Statistics;

namespace Covary.Site.Docs.Accuracy;

public sealed partial class AccuracyChecks
{
    private IEnumerable<AccuracyCheck> CheckStatistics()
    {
        var cases = ReadSamples((name, about, values, file) =>
        {
            // all at once, and one value after the other
            var answers = Ask($"the statistics of {name}", () =>
            {
                var running = new RunningStatistics();
                foreach (var value in values)
                {
                    running.Add(value);
                }

                return [values.Mean(), running.Mean, values.SampleStandardDeviation(), running.SampleStandardDeviation];
            });

            var certified = file["standard deviation"];
            return (
                Mean: new AccuracyCase(about, CountLowest(answers[..2], file["mean"])),
                Deviation: new AccuracyCase(
                    about,
                    CountLowest(answers[2..], certified),
                    Limit: CountBetween(ExpectWhole(file["standard deviation of the doubles"]), certified)));
        });

        yield return new("Statistics", "Mean", Certified, "NIST", Samples, [.. cases.Select(one => one.Mean)]);
        yield return new(
            "Statistics", "Standard deviation", Certified, "NIST", Samples, [.. cases.Select(one => one.Deviation)])
        {
            Note = "In some of the sets, values such as 10000000.2 differ only in the last digit. Rounding them to " +
                   "doubles already changes the standard deviation.",
        };

        (string Name, int Groups, int Count)[] sets =
        [
            ("SiRstv", 5, 25), ("AtmWtAg", 2, 48),
            ("SmLs01", 9, 189), ("SmLs02", 9, 1809), ("SmLs03", 9, 18009),
            ("SmLs04", 9, 189), ("SmLs05", 9, 1809), ("SmLs06", 9, 18009),
            ("SmLs07", 9, 189), ("SmLs08", 9, 1809), ("SmLs09", 9, 18009),
        ];
        var tables = sets.Select(set => Use($"nist/{set.Name}.txt", lines =>
        {
            var file = ReadBlocks(lines).Single();
            double[][] groups =
                [.. file.Where(part => part.Key.StartsWith("group")).Select(part => ReadNumbers(part.Value))];
            Expect(set.Groups, groups.Length, "groups");
            Expect(set.Count, groups.Sum(group => group.Length), "values");

            return new AccuracyCase(
                string.Join(" ", file["about"]),
                CountLowest(Ask($"F of {set.Name}", () => [HypothesisTest.OneWayAnova(groups).Statistic]), file["F"]),
                Limit: CountBetween(ExpectWhole(file["F of the doubles"]), file["F"]));
        }));

        yield return new("Statistics", "One-way analysis of variance, F", Certified, "NIST", Tables, [.. tables])
        {
            Note = "In some of the sets, values such as 1000000000000.4 differ only after the decimal point. " +
                   "Rounding them to doubles already changes F.",
        };
    }
}
