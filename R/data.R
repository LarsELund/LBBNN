#' Raisins Dataset
#'
#' @description Ilkay Cinar, Murat Kokl and Sakir Tasdemi(2020)
#' provide a dataset consisting of 2 varieties of Turkish raisins, with 450
#' samples of each type. The dataset contains 7 morphological features,
#' extracted from images taken of the Raisins. The goal is to classify to one of
#' the two types of Raisins.
#' @format this data frame has 900 rows and the following 8 columns:
#' \describe{
#'   \item{Area}{Number of pixels within the boundary}
#'   \item{MajorAxisLength}{Length of the main axis}
#'   \item{MinorAxisLength}{Length of the small axis}
#'   \item{Eccentricity}{Measure of the eccentricity of the ellipse}
#'   \item{ConvexArea}{The number of pixels of the
#'   smallest convex shell of the region formed by the raisin grain}
#'   \item{Extent}{Ratio of the region formed by the
#'   raisin grain to the total pixels in the bounding box}
#'   \item{Perimeter}{distance between the boundaries of the
#'   raisin grain and the pixels around it}
#'   \item{Class}{Kecimen or Besni raisin.}
#' }
#' @source \url{https://archive.ics.uci.edu/dataset/850/raisin}
"raisin_dataset"

#' Gallstone Dataset
#' @description Taken from the UCI machine learning repository. The task is
#' to classify whether the patient had gallstones or not. It contains a mix
#' of demographic data and bioimpedance data.
#' @format  This dataset has 319 rows and  38 columns.
#' @source \url{https://pmc.ncbi.nlm.nih.gov/articles/PMC11309733/#T2}
"gallstone_dataset"

#' Open Exoplanet Catalogue Dataset
#' @description Excerpt from the Open Exoplanet Catalogue dataset used in the
#' BGNLM paper (Hubin et al., 2021, JAIR) for discovering Kepler's Third Law.
#' @format A data frame with 939 rows and 10 variables:
#' \describe{
#'   \item{semimajoraxis}{Semi-major axis of the planetary orbit in AU}
#'   \item{mass}{Planetary mass in Jupiter masses}
#'   \item{radius}{Planetary radius in Jupiter radii}
#'   \item{period}{Orbital period in days}
#'   \item{eccentricity}{Orbital eccentricity}
#'   \item{hoststar_mass}{Host star mass in solar masses}
#'   \item{hoststar_radius}{Host star radius in solar radii}
#'   \item{hoststar_metallicity}{Host star metallicity}
#'   \item{hoststar_temperature}{Host star effective temperature in Kelvin}
#'   \item{binaryflag}{Planetary system binary flag}
#' }
#' @source \url{https://github.com/OpenExoplanetCatalogue/oec_tables/}
"exoplanet"

#' Synthetic Kepler's Third Law Benchmark Dataset (Seed 1)
#'
#' @description Canonical seed-1 synthetic dataset from Benchmark 1 of the
#' \code{Symbolic-LBBNN} paper, generated from Kepler's third law
#' \eqn{a = M_*^{1/3} T^{2/3} + \varepsilon} with \eqn{\varepsilon \sim \mathcal{N}(0, 0.005^2)}
#' and eight independent continuous noise covariates drawn uniformly on \eqn{[0.5, 2.5]}.
#' @format A data frame with 600 rows (400 train, 200 test) and 13 columns:
#' \describe{
#'   \item{M_star}{Host stellar mass (solar masses)}
#'   \item{T_period}{Orbital period (Earth years)}
#'   \item{x3,x4,x5,x6,x7,x8,x9,x10}{Independent continuous noise covariates}
#'   \item{a}{Noisy semi-major axis response (AU)}
#'   \item{a_clean}{Noiseless semi-major axis \eqn{M_*^{1/3} T^{2/3}}}
#'   \item{split}{Character partition indicator (\code{"train"} or \code{"test"})}
#' }
#' @source Simulated via \code{data-raw/build_symbolic_datasets.R} (seed 1).
"kepler_synthetic"

#' Friedman #1 Nonlinear Regression Benchmark Dataset (Seed 1)
#'
#' @description Canonical seed-1 synthetic dataset from Benchmark 3 of the
#' \code{Symbolic-LBBNN} paper, generated from Friedman's (1991) nonlinear
#' regression function \eqn{y = 10 \sin(\pi x_1 x_2) + 20 (x_3 - 0.5)^2 + 10 x_4 + 5 x_5 + \varepsilon}
#' with \eqn{\varepsilon \sim \mathcal{N}(0, 1)} and covariates on \eqn{[0.05, 1.0]}.
#' @format A data frame with 800 rows (500 train, 300 test) and 13 columns:
#' \describe{
#'   \item{x1,x2,x3,x4,x5}{Active signal covariates}
#'   \item{x6,x7,x8,x9,x10}{Inactive noise covariates}
#'   \item{y}{Noisy continuous response}
#'   \item{y_clean}{Noiseless true response}
#'   \item{split}{Character partition indicator (\code{"train"} or \code{"test"})}
#' }
#' @source Simulated via \code{data-raw/build_symbolic_datasets.R} (seed 1).
"friedman1_synthetic"

#' Multivariate 3D Rossler-Lorenz SINDy Benchmark Dataset (Seed 1)
#'
#' @description Canonical seed-1 synthetic dataset from Benchmark 4 of the
#' \code{Symbolic-LBBNN} paper, representing a coupled 3D dynamical system
#' embedded in six covariates drawn uniformly on \eqn{[-\pi, \pi]} with additive
#' Gaussian derivative noise (\eqn{\sigma = 0.05}).
#' @format A data frame with 750 rows (500 train, 250 test) and 13 columns:
#' \describe{
#'   \item{x1,x2,x3}{Active 3D state-space coordinates}
#'   \item{x4,x5,x6}{Inactive noise covariates}
#'   \item{dx1,dx2,dx3}{Noisy observed time derivatives}
#'   \item{dx1_clean,dx2_clean,dx3_clean}{Noiseless true derivatives}
#'   \item{split}{Character partition indicator (\code{"train"} or \code{"test"})}
#' }
#' @source Simulated via \code{data-raw/build_symbolic_datasets.R} (seed 1).
"sindy3d_synthetic"

#' Abalone Age Regression Dataset (UCI)
#'
#' @description Standard UCI Abalone benchmark used in the regression
#' evaluations of the \code{Symbolic-LBBNN} paper. Contains physical shell
#' measurements and binary sex indicators for predicting shell rings.
#' @format A data frame with 4,177 rows and 10 columns:
#' \describe{
#'   \item{Sex_I}{Binary indicator for infant abalone}
#'   \item{Sex_M}{Binary indicator for male abalone}
#'   \item{Length}{Longest shell measurement (mm)}
#'   \item{Diameter}{Diameter perpendicular to length (mm)}
#'   \item{Height}{Height with meat in shell (mm)}
#'   \item{Weight_W}{Whole abalone weight (g)}
#'   \item{Weight_S}{Shucked meat weight (g)}
#'   \item{Weight_V}{Viscera weight after bleeding (g)}
#'   \item{Weight_Sh}{Dried shell weight (g)}
#'   \item{Rings}{Number of shell rings (continuous target)}
#' }
#' @source \url{https://archive.ics.uci.edu/dataset/1/abalone}
"abalone_dataset"

#' Concrete Compressive Strength Dataset (UCI)
#'
#' @description Standard UCI Concrete Compressive Strength benchmark used in
#' the regression evaluations of the \code{Symbolic-LBBNN} paper.
#' @format A data frame with 1,030 rows and 9 columns:
#' \describe{
#'   \item{cement}{Cement (\eqn{\text{kg/m}^3})}
#'   \item{slag}{Blast furnace slag (\eqn{\text{kg/m}^3})}
#'   \item{fly_ash}{Fly ash (\eqn{\text{kg/m}^3})}
#'   \item{water}{Water (\eqn{\text{kg/m}^3})}
#'   \item{superplast}{Superplasticizer (\eqn{\text{kg/m}^3})}
#'   \item{coarse_agg}{Coarse aggregate (\eqn{\text{kg/m}^3})}
#'   \item{fine_agg}{Fine aggregate (\eqn{\text{kg/m}^3})}
#'   \item{age}{Curing age (days)}
#'   \item{strength}{Compressive strength (MPa, target)}
#' }
#' @source \url{https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength}
"concrete_dataset"

#' Airfoil Self-Noise Dataset (UCI)
#'
#' @description NASA/UCI Airfoil Self-Noise benchmark used in the regression
#' evaluations of the \code{Symbolic-LBBNN} paper.
#' @format A data frame with 1,503 rows and 6 columns:
#' \describe{
#'   \item{freq_hz}{Frequency (Hz)}
#'   \item{angle_deg}{Angle of attack (degrees)}
#'   \item{chord_m}{Chord length (m)}
#'   \item{vel_ms}{Free-stream velocity (m/s)}
#'   \item{displacement_m}{Suction side displacement thickness (m)}
#'   \item{sound_pressure_db}{Scaled sound pressure level (dB, target)}
#' }
#' @source \url{https://archive.ics.uci.edu/dataset/291/airfoil+self+noise}
"airfoil_dataset"

#' Energy Efficiency Heating Load Dataset (UCI)
#'
#' @description Standard UCI Energy Efficiency benchmark (heating load target)
#' used in the regression evaluations of the \code{Symbolic-LBBNN} paper.
#' @format A data frame with 768 rows and 9 columns:
#' \describe{
#'   \item{rel_compact}{Relative compactness}
#'   \item{surf_area}{Surface area}
#'   \item{wall_area}{Wall area}
#'   \item{roof_area}{Roof area}
#'   \item{height}{Overall building height}
#'   \item{orient}{Orientation}
#'   \item{glaz_area}{Glazing area}
#'   \item{glaz_dist}{Glazing area distribution}
#'   \item{heating_load}{Heating load (target)}
#' }
#' @source \url{https://archive.ics.uci.edu/dataset/242/energy+efficiency}
"energy_dataset"

#' Wisconsin Breast Cancer Diagnostic Dataset (UCI)
#'
#' @description Standard UCI Wisconsin Diagnostic Breast Cancer dataset used in
#' the binary classification evaluations of the \code{Symbolic-LBBNN} paper.
#' @format A data frame with 569 rows and 31 columns: 30 numeric cell-nucleus
#' morphology features (mean, standard error, and worst radius, texture,
#' perimeter, area, smoothness, compactness, concavity, concave points,
#' symmetry, and fractal dimension) plus the binary target \code{diagnosis}
#' (\code{0} = malignant, \code{1} = benign, matching scikit-learn encoding).
#' @source \url{https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic}
"breast_cancer_dataset"

#' Pima Indians Diabetes Dataset (OpenML 37 / UCI)
#'
#' @description Standard Pima Indians Diabetes binary classification benchmark
#' used in the \code{Symbolic-LBBNN} paper (OpenML data ID 37).
#' @format A data frame with 768 rows and 9 columns:
#' \describe{
#'   \item{preg}{Number of pregnancies}
#'   \item{plas}{Plasma glucose concentration}
#'   \item{pres}{Diastolic blood pressure (mm Hg)}
#'   \item{skin}{Triceps skin fold thickness (mm)}
#'   \item{insu}{Two-hour serum insulin (mu U/ml)}
#'   \item{mass}{Body mass index (\eqn{\text{kg/m}^2})}
#'   \item{pedi}{Diabetes pedigree function}
#'   \item{age}{Age (years)}
#'   \item{diabetes}{Binary indicator (\code{1} = positive, \code{0} = negative)}
#' }
#' @source \url{https://www.openml.org/d/37}
"pima_diabetes_dataset"

