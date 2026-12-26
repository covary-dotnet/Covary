# Change log

What changes for somebody who uses the packages. They all share one version. Until 1.0.0, a new middle number, such as 0.2.0, can break code that uses them, and the change log says where.

## 0.1.0

The first version, for .NET 10 and 11.

**Covary.Numerics**

- Exact fractions, primes, combinations, polynomials, and the roots of one equation or several.
- Derivatives, integrals and differential equations, from a known start or with conditions at both ends. `Gradient` gives the exact derivatives of a function that you write, by forward mode with `Dual` for a few inputs, or by reverse mode (backpropagation) for many, with whole vectors and matrices, and through a Cholesky factorisation.
- Gamma, beta, error, Bessel, Airy and zeta functions, exponential, logarithmic, sine, cosine, Fresnel, Dawson and elliptic integrals, the elliptic functions of Jacobi, and the polynomials of Legendre, Chebyshev, Hermite and Laguerre.
- Curves through points: straight lines, splines and polynomials. Surfaces through values on a grid, or at scattered points.
- Vectors and matrices, with LU, QR, Cholesky, singular values and eigenvalues, also of two symmetric matrices, as in vibrations. Least squares, also with no answer below 0. LU also takes complex numbers. Sparse matrices for large ones that are mostly 0, solved directly by Cholesky or LU, or in steps by conjugate gradients or GMRES, and banded ones, solved by an LU that skips the zeros. The matrix exponential.
- Normal, Student's t, binomial, Poisson, Dirichlet and many more distributions, all with samples. The log density of those that are common as a prior also comes with its derivative, for a gradient. `PhiloxRandom` gives random numbers that never change for a seed.
- Draws from any density that you can write, such as a Bayesian posterior: `Metropolis` needs only the density, and `Nuts`, the No-U-Turn Sampler, follows its gradient and suits many unknowns.
- Averages, quantiles, correlations, confidence intervals and principal components.
- Hypothesis tests for means, ranks, variances, shapes and counts, from Welch's t-test to Fisher's exact test.
- Regression with a line or any curve, for the probability of a yes or no, for counts, and for readings that belong to groups, such as pupils in schools. Also a line with a prior for each slope, whose answers are distributions (Bayesian linear regression).
- Cross-validation of any model, to see how well it predicts points that it has not seen, also with the points of a group kept together.
- Records with missing values skipped before a calculation, on purpose, with those that were left out handed back.
- Records turned into the inputs of a regression or a Gaussian process, with a column for each category.
- Fourier, cosine and sine transforms, windows, convolution, filters, smoothing and the delay between two signals.
- Forecasts with a season, such as monthly sales, each with a range.
- A Kalman filter, to follow something that moves as readings come in, also by rules that are not linear, and a smoother, to find where it was once all are in.
- Optimisers with and without gradients, a global search for a function with many valleys, linear and quadratic programs, and linear programs whose answer must be in whole numbers.

**Covary.GaussianProcesses**

- Fit a curve through noisy readings, each with its own standard error if you know it, and see how uncertain it is at each point.
- With a Matern kernel or a sum of them, and one input, fit tens of thousands of readings exactly in less than a second.
- Smooth, rough, repeating and straight-line kernels, that you can add and multiply, for one input or several.
- Training that finds the settings from the data, from one start or several, and a check of whether the curve misses a pattern.

**Covary.BayesianOptimization**

- Find good settings in few tries, when each try is slow or costly. It says what to try next, you run it, and you report the score, also with noisy scores and tries that fail.

**Covary.Plots**

- Lines, points with error bars, bars, histograms, box plots, bands, heat maps, contours, fields of arrows and shapes, as SVG, on their own or saved to a file.
- Linear, log and date axes, and several plots in one figure.

**Covary.Data**

- Read a CSV file into your own type. A missing or badly written value is an error that names the record and the column, unless you allow a missing one.
