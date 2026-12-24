using Covary.Data;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;
using Covary.Plots;

// how fast is carbon dioxide in the air rising? These are the means of each year at Mauna Loa, in parts per million
var file = Path.Combine(AppContext.BaseDirectory, "co2.csv");
var rows = Csv.Read(file, row => (Year: row.Double("year"), Level: row.Double("mean"))).ToArray();
double[] years = [.. rows.Select(row => row.Year)];
double[] levels = [.. rows.Select(row => row.Level)];

// the first idea is a line through the levels, because its slope is the rise in a year
var line = LinearRegression.Fit(years, levels);
var slope = line.ConfidenceIntervalForSlope(0, confidence: 0.95);
Console.WriteLine($"Line through the levels: rising by {slope.Lower:F2} to {slope.Upper:F2} ppm a year");

// that interval is right only if the line leaves nothing but noise, where a p-value this small almost never happens
var leftByLine = HypothesisTest.LjungBox(line.Residuals, lags: 10);
Console.WriteLine($"  p = {leftByLine.PValue:G1} for what is left over: not noise, so do not trust the interval");

// the levels bend, so the rise is not the same every year. Fit a line to the rises instead
double[] riseYears = years[1..];
double[] rises = [.. levels.Skip(1).Zip(levels, (level, before) => level - before)];
var trend = LinearRegression.Fit(riseYears, rises);
var intervals = riseYears.Select(year => trend.ConfidenceIntervalAt(year, confidence: 0.95)).ToArray();
// this is for the line. A single year can be further away: 2024 rose by 3.53
var last = intervals[^1];
Console.WriteLine($"Line through the rises: by 2025, {last.Lower:F2} to {last.Upper:F2} ppm a year on average");

// this p-value is on the border, so take the interval as approximate
var leftByTrend = HypothesisTest.LjungBox(trend.Residuals, lags: 10);
Console.WriteLine($"  p = {leftByTrend.PValue:F2} for what is left over: close to noise, but not clearly");

var top = new Plot { Title = "Carbon dioxide at Mauna Loa", YLabel = "ppm" };
top.Function(line.Predict, years[0], years[^1], label: "Line through the levels", color: PlotColor.Rust);
top.Scatter(years, levels, label: "Mean of the year", color: PlotColor.Blue);

double[] lower = [.. intervals.Select(interval => interval.Lower)];
double[] upper = [.. intervals.Select(interval => interval.Upper)];
var bottom = new Plot { Title = "The rise in each year", XLabel = "Year", YLabel = "ppm a year" };
bottom.FillBetween(riseYears, lower, upper, label: "95% interval for the line", color: PlotColor.Green);
bottom.Function(trend.Predict, years[1], years[^1], label: "Line through the rises", color: PlotColor.Green);
bottom.Scatter(riseYears, rises, label: "Rise since the year before", color: PlotColor.Blue);
bottom.LineAtY(line.Slopes[0], label: "Slope of the line above", color: PlotColor.Rust);
new Figure([top], [bottom]).Save("co2.svg");
