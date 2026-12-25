using Covary.Numerics.Signals;

namespace Covary.Site.Docs.Accuracy;

public sealed partial class AccuracyChecks
{
    private IEnumerable<AccuracyCheck> CheckSignals()
    {
        // the values start at lag -(n - 1), so lag 1 is entry n
        var cases = ReadSamples((name, about, values, file) =>
        {
            var answer = Ask(
                $"the autocorrelation of {name}",
                () => [CrossCorrelation.Between(values, values).Values[values.Length]]);

            return new AccuracyCase(about, CountLowest(answer, file["autocorrelation"]));
        });

        yield return new(
            "Signals", "Autocorrelation, of each value with the next", Certified, "NIST", Samples, cases);
    }
}
