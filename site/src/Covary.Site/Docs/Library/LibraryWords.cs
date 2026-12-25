using Covary.Site.Shared;

namespace Covary.Site.Docs.Library;

/// <summary>What the site says about the library in its own words, beside what comes from the source.</summary>
public static class LibraryWords
{
    public const string Headline = "Maths for .NET";

    /// <summary>What the front page says under the headline.</summary>
    public const string Purpose = "Solve equations, fit models, test data and draw charts, all in plain C#.";

    /// <summary>Both in one sentence, for a search engine or a program.</summary>
    public static readonly string Opening = $"{Headline}: {char.ToLowerInvariant(Purpose[0])}{Purpose[1..]}";

    /// <summary>Things that a reader comes to do, and the type to start from for each.</summary>
    public static readonly IReadOnlyList<(string Task, string Type)> Tasks =
    [
        ("Solve a system of equations", "Lu<T>"),
        ("Fit a line to data", "LinearRegression"),
        ("See whether two groups differ", "HypothesisTest"),
        ("Work with a normal distribution", "Normal"),
        ("Find the lowest point of a function", "NelderMead<T>"),
        ("Forecast monthly figures", "ExponentialSmoothing"),
        ("Fit a curve and see how sure it is", "GaussianProcess"),
        ("Draw a chart", "Plot"),
        ("Read a CSV file", "Csv"),
    ];

    private static readonly Dictionary<string, string> Sentences = new()
    {
        ["Covary.Numerics"] = "Linear algebra, calculus, statistics, probability and optimisation.",
        ["Covary.Numerics.Algebra"] = "Work with polynomials, and find where a function is zero.",
        ["Covary.Numerics.Arithmetic"] = "Exact fractions, primes, factorials and counting.",
        ["Covary.Numerics.Calculus"] = "Find derivatives, gradients and integrals, and solve differential equations.",
        ["Covary.Numerics.Distributions"] = "Probabilities and random values: normal, binomial, Poisson and more.",
        ["Covary.Numerics.Interpolation"] = "Estimate the values between your data points, on a line or a surface.",
        ["Covary.Numerics.LinearAlgebra"] = "Solve systems of equations, factorise matrices and find eigenvalues.",
        ["Covary.Numerics.Optimization"] = "Find the lowest or highest value of a function, with or without limits.",
        ["Covary.Numerics.Regression"] = "Fit a line or a curve to data, or model yes-or-no answers and counts.",
        ["Covary.Numerics.Sampling"] = "Draw from a distribution, and make random or evenly spread points.",
        ["Covary.Numerics.Signals"] = "Filter and smooth a signal, and see which frequencies are in it.",
        ["Covary.Numerics.SpecialFunctions"] = "Gamma, beta, Bessel, error, zeta and other named functions.",
        ["Covary.Numerics.Statistics"] = "Summarise data, test a hypothesis and put a range on an estimate.",
        ["Covary.Numerics.TimeSeries"] = "Forecast a series, and follow a moving thing from noisy readings.",
        ["Covary.GaussianProcesses"] = "Fit a curve through noisy data, and see how unsure it is at each point.",
        ["Covary.GaussianProcesses.Kernels"] = "Choose what kind of curve a Gaussian process expects.",
        ["Covary.BayesianOptimization"] = "Tune an experiment or a model when every try is expensive.",
        ["Covary.Plots"] = "Line, scatter, bar and contour charts, saved as SVG.",
        ["Covary.Data"] = "Read CSV files straight into your own types.",
    };

    private static readonly Dictionary<string, string> Drawings = new()
    {
        ["Covary.Numerics"] = "linear-algebra",
        ["Covary.GaussianProcesses"] = "gaussian-processes",
        ["Covary.BayesianOptimization"] = "optimisation",
        ["Covary.Plots"] = "calculus",
        ["Covary.Data"] = "data",
    };

    // types that a reader meets through another one, so the page names them after the rest
    private static readonly HashSet<string> Helpers =
    [
        "CalculationException", "ConstantMean", "CsvRow", "Draws", "Evaluation", "Goal", "HypothesisTestResult",
        "IContinuousDistribution", "IGradientOptimizer", "IMeanFunction", "LinearConstraint", "LinearMean",
        "LinearSolution", "NonparametricTestResult", "OptimizationResult", "PlotColor", "Posterior", "Prediction",
        "PValueMethod", "SmoothedState", "Spectrum", "StationaryKernel", "Suggestion", "TerminationReason",
        "TrainingResult", "TrainingStart", "Trajectory", "Trial", "Variable", "VariableCholesky", "VariableMatrix",
        "VariableVector", "Window", "ZeroMean",
    ];

    /// <summary>The commands that add a package from its source, until the packages are on NuGet.</summary>
    public static string[] CommandsToAdd(string package) =>
        [$"git clone {SiteSetup.Repository} ../Covary", $"dotnet add reference ../Covary/src/{package}"];

    /// <param name="name">A package, or a namespace inside one.</param>
    public static string Sentence(string name) => Sentences.GetValueOrDefault(name, "");

    /// <summary>The name of a file in assets/drawings, or "".</summary>
    public static string Drawing(string package) => Drawings.GetValueOrDefault(package, "");

    public static bool IsHelper(LibraryType type) => Helpers.Contains(type.PlainName);
}
