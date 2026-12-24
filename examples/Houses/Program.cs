using System.Globalization;
using Covary.Data;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;
using Covary.Plots;

// write 1,250.5 on every computer. In German it would be 1.250,5
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

// house sales, with prices in pounds. They are made up, and untidy on purpose: Roundhay is also ROUNDHAY
var file = Path.Combine(AppContext.BaseDirectory, "houses.csv");
var sales = Csv
    .Read(
        file,
        row => new House(
            CultureInfo.InvariantCulture.TextInfo.ToTitleCase(row.String("district").ToLowerInvariant()),
            row.GroupedDoubleOrNull("area_sqft"),
            row.GroupedDoubleOrNull("price"),
            row.Date("sold")),
        missing: "n/a")
    .ToList();

// leaving out the gaps is fair if, among houses of the same area and district, they say nothing about the price
var (houses, skipped) = sales.SkipMissing(house => house.Area, house => house.Price);
Console.WriteLine($"Left out {skipped.Length} of {sales.Count} sales, which have no area or no price");
Console.WriteLine($"The rest are from {houses.Min(house => house.Sold):O} to {houses.Max(house => house.Sold):O}");

// price = intercept + slope of area * area + slope of the district, which is an amount to add and not a rate
// with one for every district, adding 5 to each and taking 5 from the intercept would change nothing, so Headingley is
// left out and counts as 0. The slope of Morley is how much more a house costs there, on average, than one of the same
// area in Headingley, and it is negative if Morley is cheaper
var inputs = new Inputs<House>(houses)
    .Number("area", house => house.Area)
    .Category("district", house => house.District, leaveOut: "Headingley");
var fit = LinearRegression.Fit(inputs.ToMatrix(), [.. houses.Select(house => house.Price!.Value)]);

Console.WriteLine("Pounds for each square foot, and for each district compared with Headingley:");

// about 95% of the intervals made in this way contain the true slope. These prices were made from slopes of 160,
// -50,000 and 70,000, plus noise, so here we can check
foreach (var (i, name) in inputs.ColumnNames.Index())
{
    var slope = fit.ConfidenceIntervalForSlope(i, confidence: 0.95);
    Console.WriteLine($"{name,-19} {fit.Slopes[i],7:N0}, 95% interval {slope.Lower:N0} to {slope.Upper:N0}");
}

// houses of the same area and district still differ in price, so more sales would not make this interval narrow
var newHouse = inputs.Row(new House("Roundhay", 1200));
var price = fit.PredictionIntervalAt(newHouse, probability: 0.95);
Console.WriteLine(
    $"1,200 square feet in Roundhay: {fit.Predict(newHouse):N0} pounds, " +
    $"95% interval {price.Lower:N0} to {price.Upper:N0}");

// the lines are parallel, and the distance up from the line of Headingley to another is the slope of that district
var plot = new Plot
{
    Title = "Made-up house prices, with a line for each district",
    XLabel = "Area in square feet",
    YLabel = "Price in pounds"
};
(string, PlotColor)[] districts =
[
    ("Roundhay", PlotColor.Blue), ("Headingley", PlotColor.Rust), ("Morley", PlotColor.Green)
];
foreach (var (district, color) in districts)
{
    var sold = houses.Where(house => house.District == district).ToList();
    plot.Function(area => fit.Predict(inputs.Row(new House(district, area))), 600, 2000, color: color);
    plot.Scatter(
        [.. sold.Select(house => house.Area!.Value)],
        [.. sold.Select(house => house.Price!.Value)],
        district,
        color);
}
plot.Line([1200, 1200], [price.Lower, price.Upper], label: "New house in Roundhay, 95% interval", color: PlotColor.Ink);
plot.Save("houses.svg");

// a house that is not sold yet has no price and no date
record House(string District, double? Area, double? Price = null, DateOnly? Sold = null);
