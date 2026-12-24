<img src=".github/images/covary.svg" width="72" alt="Covary logo">

# Covary

Covary is a maths and statistics library for C# and .NET. Use it to fit data, solve equations, run simulations and draw the results, without leaving C#.

<table>
<tr>
<td width="70"><img src=".github/images/fit.svg" width="44" alt=""></td>
<td><b>Fit data</b><br>Lines, curves, yes or no answers, counts and readings in groups, all with intervals</td>
<td width="70"><img src=".github/images/test.svg" width="44" alt=""></td>
<td><b>Test an idea</b><br>Compare groups, estimate a range, or work with probability distributions</td>
</tr>
<tr>
<td width="70"><img src=".github/images/forecast.svg" width="44" alt=""></td>
<td><b>Predict</b><br>Forecast sales with a season, track something that moves, or fill gaps in readings</td>
<td width="70"><img src=".github/images/simulate.svg" width="44" alt=""></td>
<td><b>Simulate</b><br>Solve differential equations, take derivatives and integrals, or draw random samples</td>
</tr>
<tr>
<td width="70"><img src=".github/images/algebra.svg" width="44" alt=""></td>
<td><b>Solve equations</b><br>Matrices, eigenvalues, large sparse systems, polynomials and exact fractions</td>
<td width="70"><img src=".github/images/best.svg" width="44" alt=""></td>
<td><b>Find the best</b><br>Minimise a function, plan within limits, or tune an experiment that is slow to run</td>
</tr>
<tr>
<td width="70"><img src=".github/images/signals.svg" width="44" alt=""></td>
<td><b>Clean up signals</b><br>Fourier transforms, filters, smoothing, and the delay between two recordings</td>
<td width="70"><img src=".github/images/charts.svg" width="44" alt=""></td>
<td><b>Draw charts</b><br>Lines, points, bars, histograms, heat maps and contours, saved as SVG</td>
</tr>
</table>

## Install

Covary needs .NET 10 or 11. It is not on NuGet yet, so for now clone it beside your project and add the parts you want:

```sh
git clone https://github.com/covary-dotnet/Covary ../Covary
dotnet add reference ../Covary/src/Covary.Numerics
dotnet add reference ../Covary/src/Covary.Plots
```

| Package | Use it for |
| --- | --- |
| [Covary.Numerics](src/Covary.Numerics) | The maths: statistics, regression, linear algebra, calculus, optimisation, signals and more |
| [Covary.Plots](src/Covary.Plots) | Charts |
| [Covary.Data](src/Covary.Data) | Reading CSV files into your own types |
| [Covary.GaussianProcesses](src/Covary.GaussianProcesses) | Smooth curves through noisy readings, when you don't know the formula |
| [Covary.BayesianOptimization](src/Covary.BayesianOptimization) | Choosing the next experiment when each one is slow or expensive |

Coming from Math.NET, NumPy or SciPy? Here is [what everything is called](src/Covary.Numerics/ComingFrom.md).

See [how accurate the answers are](https://covary.org/library/accuracy/), measured against NIST's certified values and calculations with many more digits.

## Examples

<table>
<tr>
<td width="300"><img src="examples/Throw/throw.svg" width="280" alt="Paths of a ball with and without air"></td>
<td><b><a href="examples/Throw/Program.cs">A throw with air resistance</a></b><br>Solves the flight as a differential equation, and searches for the angle that goes furthest.</td>
</tr>
<tr>
<td width="300"><img src="examples/Co2/co2.svg" width="280" alt="Carbon dioxide by year, and its rise"></td>
<td><b><a href="examples/Co2/Program.cs">Carbon dioxide at Mauna Loa</a></b><br>Fits a trend to the yearly measurements from NOAA, and checks whether a straight line is good enough.</td>
</tr>
<tr>
<td width="300"><img src="examples/Houses/houses.svg" width="280" alt="House prices against area for three districts"></td>
<td><b><a href="examples/Houses/Program.cs">House prices</a></b><br>Reads an untidy CSV file, and fits the price to the area and the district. The sales are made up.</td>
</tr>
<tr>
<td width="300"><img src="examples/Tide/tide.svg" width="280" alt="Tide readings with a gap, and a band that widens there"></td>
<td><b><a href="examples/Tide/Program.cs">A gap in tide readings</a></b><br>Fills the gap with a Gaussian process, with a 95% band. The readings are made up.</td>
</tr>
</table>

## Good to know

- This is version 0.1.0. Names can still change before 1.0.0, and the [change log](CHANGELOG.md) will say what to do.
- Everything runs on the CPU, and charts are SVG only.
- A Gaussian process gets slow with thousands of readings: twice as many take about eight times as long.

## Working on Covary

You need the .NET 10 SDK. Run the tests with `dotnet test Covary.slnx`.

The code is meant to be read, with the formulas next to the lines that use them. [Derivative.cs](src/Covary.Numerics/Calculus/Derivative.cs) is a good place to start.

Lessons and the website live in [content](content) and [site](site). `dotnet run --project site/src/Covary.Site -- --lessons` shows them in your browser and updates as you write. That needs a Mac with Apple silicon, or Linux on x86-64.

Found a mistake? [Open an issue](https://github.com/covary-dotnet/Covary/issues). For a security problem, please [report it privately](https://github.com/covary-dotnet/Covary/security/advisories/new).

[MIT licence](LICENSE)
