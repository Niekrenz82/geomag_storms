# Forecasting geomagnetic storms: data, target and why extremes matter

*Project primer. Numbers come from `explore_omni.ipynb` (OMNI2 hourly data, 1995 to November 2026).*

## 1. What is a geomagnetic storm?

The Sun constantly blows out charged particles, the **solar wind** (300–800 km/s). The wind carries the Sun's
magnetic field with it, the **interplanetary magnetic field (IMF)**. Earth's magnetosphere usually shields us.
**Coronal mass ejections (CMEs)**, huge clouds of plasma that reach Earth in 1–4 days, cause almost all the largest
storms. Fast wind from coronal holes causes moderate storms that recur every 27 days.

The key ingredient is the **north–south component of the IMF, Bz**. When Bz points south (negative), it is opposite
to Earth's field at the dayside magnetopause. The two fields then reconnect and solar-wind energy flows into the
magnetosphere. The energy builds up the **ring current**, a belt of energetic ions circling Earth at 3–8 Earth radii.
That current creates a magnetic field opposite to Earth's own, so the field measured at the ground gets *weaker*.
A geomagnetic storm is this weakening.

## 2. Why storms matter on Earth, and why we forecast them

**How a storm reaches the ground.** The energy that fills the ring current also drives strong electric currents in
the ionosphere (100–1000 km up) and heats the upper atmosphere. Anything that uses long conductors, radio signals
through the ionosphere or satellites in low orbit feels this:

| System | What the storm does | What can go wrong |
|---|---|---|
| Power grids | The fast-changing ground field induces an electric field in the Earth (up to several V/km). Long lines carry an almost direct current, the *geomagnetically induced current* (GIC). | Transformer cores saturate, overheat and draw extra power; protection trips and can cascade into a blackout. Large transformers can be damaged and take months to replace. |
| Satellites in low orbit | The heated upper atmosphere expands; density at 200–600 km rises by tens of percent, or a factor of two or more in a large storm. | More drag: orbits decay, collision warnings become unreliable, newly launched satellites can re-enter. |
| Satellite electronics | More energetic electrons in the radiation belts. | Charging, discharges, electronics errors. |
| GPS and radio | The ionosphere becomes patchy and turbulent. | GPS errors and loss of signal; HF radio fades out at high latitudes, polar flights are rerouted. |
| Pipelines, railways | The same induced electric field. | Faster corrosion, false railway signals; in 1859 telegraph lines failed. |

Dst measures the *global* size of a storm, while local damage depends on how fast the *local* field changes. They go
together: in a large storm the aurora and its currents move from the polar regions to the mid-latitudes, where most
people and infrastructure are.

**Storms that did damage.**
- **1859, Carrington storm** (Dst estimated −850 to −1760 nT): aurora at tropical latitudes, telegraph systems
  failed in Europe and North America.
- **March 1989** (−589 nT): the Hydro-Québec grid collapsed in about 90 seconds, six million people without power
  for nine hours; a large transformer at the Salem nuclear plant (USA) was damaged.
- **October 2003, "Halloween" storms**: GIC caused a blackout for about 50,000 customers in Malmö, Sweden.
- **July 2012, near miss**: a Carrington-class CME left the Sun on the far side; a week earlier and it would have hit Earth.
- **February 2022**: a moderate storm destroyed 38 newly launched Starlink satellites through extra drag.
- **May 2024, Gannon storm** (−406 nT): drag rose across low Earth orbit, and the storm's size and duration were
  poorly predicted even one day ahead.

The damage comes from the **few largest storms**, and exposure is growing: many more satellites in low orbit, and
grids, payments and mobile networks all rely on GPS timing. Cost estimates for a Carrington-sized storm today reach
hundreds of billions of dollars or more. Using a power-law tail, Riley (2012) put the chance of one within a decade
at about 12%.

**Why a forecast helps.** With hours to a day of notice, grid operators can postpone maintenance, return lines to
service and start reserves; satellite operators can delay launches and plan manoeuvres; airlines can avoid the
poles. Today's warnings have a gap: L1 spacecraft give only **30–60 minutes**, and a CME seen leaving the Sun gives
**1–4 days** but with an uncertain arrival time and unknown Bz. Our target fills part of that gap with a
**one-day-ahead risk statement**: "given today, there is a 1-in-100 chance that tomorrow's storm exceeds X nT".

## 3. The data: what we measure and how

**NASA OMNI2** (Space Physics Data Facility, NASA Goddard) is a single hourly dataset that combines measurements from
several spacecraft (mainly ACE and Wind) with ground-based geomagnetic indices. The spacecraft sit near the
**L1 Lagrange point**, about 1.5 million km towards the Sun. OMNI time-shifts their measurements to the nose of
Earth's bow shock, so every row says what was hitting Earth in that hour. We use 1995 onwards, when the
solar-wind record is nearly complete (gaps are mostly below 3% per year).

| Variable | What it is | How it is measured |
|---|---|---|
| `dst` | Disturbance storm-time index (nT), the strength of the ring current | Average drop in the horizontal field at four low-latitude magnetometers (Hermanus, Kakioka, Honolulu, San Juan), computed by WDC Kyoto |
| `bz` | IMF north–south component, GSM coordinates (nT) | Magnetometer on the spacecraft at L1 |
| `v`, `density` | Solar-wind speed (km/s) and proton density (cm⁻³) | Plasma instruments at L1 |
| `v_bs` | V·Bs with Bs = max(−Bz, 0) (mV/m) | Derived: the classic "energy input" proxy of Burton et al. (1975) |
| `sunspot`, `f107` | Solar activity (11-year cycle) | Sunspot counts, 10.7 cm radio flux |

**Dst is the quantity we care about.** On quiet days it sits between about −20 and +10 nT. During a storm it
drops within hours and then recovers over one to several days. The usual classes are moderate (−50 to −100 nT),
intense (below −100 nT) and super storms (below about −250 nT). In our record the median hour is −9 nT and the
lowest is **−422 nT** (20 November 2003). For comparison, the March 1989 storm that knocked out the Hydro-Québec
grid reached −589 nT. Estimates for the 1859 Carrington event range from about −850 to beyond −1700 nT.

Two practical notes. First, recent Dst values are *provisional* and are later revised slightly. Second, the solar
wind takes only about **30–60 minutes** to travel from L1 to Earth. So L1 data gives a very short warning on its
own. The May 2024 "Gannon" storm in the notebook shows the order of events: Bz turns strongly south and V·Bs jumps
first, then Dst falls a few hours later.

## 4. What exactly we are trying to predict

We work at a daily scale. For each UT day *t*:

- **Target:** Y = −min(Dst) over day *t*+1, i.e. **tomorrow's peak storm strength** in nT. We flip the sign so
  that *large means extreme*.
- **Predictors x:** summaries of day *t*: today's storm strength, min and mean Bz, max and mean speed, density,
  max and mean V·Bs, sunspot number.

After quality filtering we have **11,588 usable days**. The target is very skewed:

| Quantile | 0.50 | 0.90 | 0.95 | 0.99 | 0.999 | max |
|---|---|---|---|---|---|---|
| Y (nT) | 19 | 51 | 67 | 119 | 295 | 422 |

The goal is **not** the mean of Y. It is the *conditional upper quantiles* Q_x(τ) = F⁻¹_{Y|X=x}(τ) for τ close to
1, for example 0.99 or 0.999. In plain terms: "given today's solar wind, what storm strength will tomorrow exceed
with only a 1-in-1000 chance?" Equivalently, we can estimate the **exceedance probability** P(Y > 250 nT | x) for
a fixed danger level. This is the same set-up Pasche & Engelke (2024) use for floods: a *conditional* return level
that changes from day to day, instead of one fixed "100-year storm" number.

Today's data does carry information about tomorrow. The Spearman correlation with Y is 0.68 for today's storm
strength (storms last more than one day), 0.59 for max V·Bs and −0.50 for min Bz. There is a hard limit, though.
Several of the biggest storm days follow a calm predictor day (for example 20 Nov 2003: max V·Bs the day before was
only 1.4 mV/m). The CME was already on its way but had not yet reached L1. So the model's spread must be honest:
on a calm day the extreme quantile should still allow for a surprise arrival.

## 5. Why we need a method that handles extremes

**The costly events are the rare ones.** Section 2 showed that the damage comes from the largest storms, and the
1989 storm (−589 nT) is already beyond anything in our 32 years. Grid operators and satellite operators need
warnings for the 1-in-100 or 1-in-1000 day, not for the typical day.

**Standard regression looks in the wrong place.** A model trained with squared error predicts the conditional
*mean*. That mean is driven by thousands of quiet days, so it shrinks storms towards ~20 nT. Classical quantile
regression or a neural network with the pinball loss can target τ = 0.99. But at τ = 0.999 the whole 32-year record has
only 12 days above that quantile. Beyond the largest storm in the data the method cannot say anything,
because it can only interpolate inside the data.

**The tail is heavy.** Fitting a generalized Pareto distribution (GPD) to the excesses above the 0.90 and 0.95
quantiles gives a shape parameter **ξ ≈ 0.31 at both thresholds**. A positive ξ means a power-law (heavy) tail: very
large storms are much more likely than a normal or exponential model would suggest, and the variance of
extreme values is large. Under a heavy tail, a model that does not extrapolate will badly underestimate the next
record storm.

**Extreme value theory supplies the extrapolation.** Above a high threshold u, the tail is well approximated by

  P(Y > y | x) ≈ P(Y > u | x) · (1 + ξ(x)(y − u)/σ(x))^(−1/ξ(x)),  y ≥ u.

**EQRN** (Extreme Quantile Regression Neural Networks, Pasche & Engelke 2024) combines two parts. A first model
estimates the intermediate quantile u(x). A neural network, which can be recurrent so it reads several past days,
then outputs the GPD parameters σ(x) and ξ(x). This keeps the flexibility of a neural network for the complex
dependence on the solar wind, and the GPD tail gives principled answers beyond the observed range.

**Few extremes make validation hard too.** A plain 70/15/15 time split puts 25 days above 200 nT in training, 8 in
test and **0 in validation**. Validation (March 2017 to January 2022) falls on a solar minimum, so early stopping
and tuning would never see a big storm. Any setup must check its splits for tail coverage, and it should
score models with tail-aware metrics: quantile loss at high τ, and calibration of the exceedance probabilities.

## References

- Baker, D. N. et al. (2013). A major solar eruptive event in July 2012: Defining extreme space weather scenarios.
  *Space Weather* 11(10), 585–591.
- Boteler, D. H. (2006). The super storms of August/September 1859 and their effects on the telegraph system.
  *Adv. Space Res.* 38(2), 159–172.
- Boteler, D. H. (2019). A 21st century view of the March 1989 magnetic storm. *Space Weather* 17(10), 1427–1441.
- Dang, T. et al. (2022). Unveiling the space weather during the Starlink satellites destruction event on
  4 February 2022. *Space Weather* 20(8).
- Eastwood, J. P. et al. (2017). The economic impact of space weather: Where do we stand? *Risk Analysis* 37(2), 206–218.
- Parker, W. E. & Linares, R. (2024). Satellite drag analysis during the May 2024 Gannon geomagnetic storm.
  *J. Spacecraft and Rockets* 61(5), 1412–1416.
- Pulkkinen, A. et al. (2005). Geomagnetic storm of 29–31 October 2003: Geomagnetically induced currents and their
  relation to problems in the Swedish high-voltage power transmission system. *Space Weather* 3, S08C03.
- Riley, P. (2012). On the probability of occurrence of extreme space weather events. *Space Weather* 10, S02012.

- Burton, R. K., McPherron, R. L. & Russell, C. T. (1975). An empirical relationship between interplanetary
  conditions and Dst. *J. Geophys. Res.* 80(31).
- Gonzalez, W. D. et al. (1994). What is a geomagnetic storm? *J. Geophys. Res.* 99(A4).
- King, J. H. & Papitashvili, N. E. (2005). Solar wind spatial scales in and comparisons of hourly Wind and ACE
  plasma and magnetic field data. *J. Geophys. Res.* 110(A2). (OMNI dataset documentation.)
- Pasche, O. C. & Engelke, S. (2024). Neural networks for extreme quantile regression with an application to
  forecasting of flood risk. *Annals of Applied Statistics* 18(4). arXiv:2208.07590. (Copy in `docs/`.)
- Data: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/ · Dst: https://wdc.kugi.kyoto-u.ac.jp/dstdir/
