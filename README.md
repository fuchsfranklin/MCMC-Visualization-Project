# Metropolis-Hastings, animated

A Shiny app I built in spring 2020 alongside Deena Schmidt's Stochastic Models and Simulation course at the University of Nevada, Reno. It's meant for someone meeting MCMC for the first time: you set a proposal and a target, press start, and watch the chain wander and the histogram fill in.

Live version: https://franklinfuchs.shinyapps.io/MCMC_Visual_Project/ (shinyapps.io free tier, so the first load can take a while; the animations render on the server and take a minute or so each).

## What's in it

- An introduction to Markov chains, MCMC and the Metropolis-Hastings algorithm, with the maths written out.
- Three animated samplers: a uniform random-walk proposal with a normal target, a normal proposal with a normal target, and a normal proposal with a gamma target. Each one shows the sample path next to the histogram.
- Burn-in: a chain started far from the target next to one started at the mean, plus 30 running means converging.
- Thinning: autocorrelation plots, with a slider for the thinning interval.

## A bug I fixed in Nov 2026

The two normal-proposal samplers let you set the proposal mean. Any value other than 0 makes the random walk asymmetric, and Metropolis-Hastings then needs the Hastings correction q(x | x\*) / q(x\* | x) in the acceptance ratio. The original code left it out, so the chain settled on the wrong distribution. With a proposal mean of 0.5 and a standard normal target, it centred near 1.0 instead of 0. With the default proposal mean of 0 nothing changes, which is why I never noticed. Both samplers now include the correction. I checked the fix by running the app's own sampler functions in R 4.6.2 (60,000 draws, first 10% dropped). With a proposal mean of 0.5, the normal target now comes back at mean 0.03 and SD 1.00, and the gamma(2.3, 2.7) target at mean 0.85 and SD 0.55, against true values of 0.85 and 0.56.

## Running it

You need R and these packages:

```r
install.packages(c("shiny", "shinythemes", "ggplot2", "gganimate", "shinycustomloader",
                   "transformr", "tidyr", "gifski"))
shiny::runApp("MCMC_Visual_Project.R")
```

The three GIFs in the repo are the pre-rendered burn-in animations. The app writes the other animations to the working directory while it runs. The app file loads and builds cleanly on R 4.6.2, but I haven't clicked through the animations since the fix. The live version still runs the old code until it's redeployed (`rsconnect::deployApp()`).

## References

The References tab in the app has the full list. The main ones:

- Andrieu, C. et al. (2003). An introduction to MCMC for machine learning. Machine Learning 50: 5-43.
- Link, W.A. and Eaton, M.J. (2012). On thinning of chains in MCMC. Methods in Ecology and Evolution 3: 112-115.
- Geyer, C. Burn-in is unnecessary. http://users.stat.umn.edu/~geyer/mcmc/burn.html
