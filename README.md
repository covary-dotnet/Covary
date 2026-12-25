<img src=".github/images/covary.svg" width="72" alt="Covary logo">

# Covary

Covary is a maths and statistics library for C# and .NET. Use it to fit data, solve equations, run simulations and draw the results. It is written entirely in C#, with no third-party dependencies. Supports .NET 10 and 11.

<table>
<tr>
<td width="70"><img src=".github/images/fit.svg" width="44" alt=""></td>
<td><b>Fit data</b><br>Linear, logistic and Poisson regression, curve fitting and mixed-effects models, with confidence intervals</td>
<td width="70"><img src=".github/images/test.svg" width="44" alt=""></td>
<td><b>Test an idea</b><br>t-tests, ANOVA, chi-squared and rank tests, the bootstrap, and over 30 probability distributions</td>
</tr>
<tr>
<td width="70"><img src=".github/images/forecast.svg" width="44" alt=""></td>
<td><b>Predict</b><br>Time series forecasting, Kalman filters, and Gaussian processes to fill gaps in readings</td>
<td width="70"><img src=".github/images/simulate.svg" width="44" alt=""></td>
<td><b>Simulate</b><br>Differential equations (ODEs), automatic differentiation, integrals, and Monte Carlo sampling (MCMC)</td>
</tr>
<tr>
<td width="70"><img src=".github/images/algebra.svg" width="44" alt=""></td>
<td><b>Solve equations</b><br>Linear algebra: LU, QR, Cholesky, SVD, eigenvalues and sparse matrices. Also polynomials and exact fractions</td>
<td width="70"><img src=".github/images/best.svg" width="44" alt=""></td>
<td><b>Find the best</b><br>Optimisation, linear and quadratic programming, and Bayesian optimisation for slow experiments</td>
</tr>
<tr>
<td width="70"><img src=".github/images/signals.svg" width="44" alt=""></td>
<td><b>Clean up signals</b><br>Fourier transforms (FFT), Butterworth filters, smoothing and cross-correlation</td>
<td width="70"><img src=".github/images/charts.svg" width="44" alt=""></td>
<td><b>Draw charts</b><br>Line, scatter and bar charts, histograms, heat maps and contour plots, saved as SVG</td>
</tr>
</table>

## Install

Covary needs .NET 10 or 11, and is [on NuGet](https://www.nuget.org/packages/Covary.Numerics) as a preview. Add the packages you want:

```sh
dotnet add package Covary.Numerics --prerelease
dotnet add package Covary.Plots --prerelease
```

[Getting started](https://covary.org/getting-started/) has a first program.

| Package | Use it for |
| --- | --- |
| [Covary.Numerics](src/Covary.Numerics) | The maths: statistics, regression, linear algebra, calculus, optimisation, signals and more |
| [Covary.GaussianProcesses](src/Covary.GaussianProcesses) | Gaussian process regression (kriging): smooth curves through noisy readings, when you don't know the formula |
| [Covary.BayesianOptimization](src/Covary.BayesianOptimization) | Choosing the next experiment, or tuning hyperparameters, when each try is slow or expensive |
| [Covary.Plots](src/Covary.Plots) | Charts |
| [Covary.Data](src/Covary.Data) | Reading CSV files into your own types |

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
<td><b><a href="examples/Co2/Program.cs">Carbon dioxide at Mauna Loa</a></b><br>Fits a trend to the yearly measurements from <a href="examples/Co2/co2.txt">NOAA and the Scripps Institution of Oceanography</a>, and checks whether a straight line is good enough.</td>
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

The code is meant to be read, with the formulas next to the lines that use them. [Root.cs](src/Covary.Numerics/Algebra/Root.cs) is a good place to start.

Website code lives in [content](content) and [site](site).

Found a mistake? [Open an issue](https://github.com/covary-org/Covary/issues). For a security problem, please [report it privately](https://github.com/covary-org/Covary/security/advisories/new).

[MIT licence](LICENSE)
