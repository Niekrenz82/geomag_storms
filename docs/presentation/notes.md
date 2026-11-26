# Presentation notes

Please read the structure and substance of the presentation. Then create the presentation in the /docs/presentation folder using latex. please envoke any relevant skills for latex and presentations creation.

## Structure

1. Introduction
2. Research problem
3. Data
4. Method

Here will be a simple description of the sldies i want:

1. Intro slide

I want a introslide with my name: Chrsitan Ulrik Niekrenz, the course name: DASC4010 - Practical Artificial Intelligence in Science Announcement, and tmrs date 26/11/2026

The main title: Predicting extreme geomagnetic storms
Sub title: Using a mixture of parametric EVT- and Deep learning methods

2. Intro

Here i want the figur 1 from the primer. Where i show the setup and physics of the data.

Add note on why we are interested in predicting this.

3. Data

Here i want the data, a reference to where i can find it. Then i want the plot that shows the dst over time, with cirkles at the extrems.

I also want to show 2 of the most relevant covariates. 

We want to predict the next day stom strengt from the data.

4. The method - why we need new methods from extremes

A small slide on the fact that standard quantile regrssion is not enough. Sice we are interested in predicting quantiels with almost no data and excedens probabilities with no data. 

Include at figure here.

5. The method - sebastian enkels paper

I will use a method from sebastian enkel.

To extrapolate the tails, we use a parametric model, the GDP.

Propose the fitting steps in a diagram. We predict a lower quantile at tau_0 with a standard quantile regression, then we use a neural network to predict GPD parameteres for excedens. Use this all to predict. 

The hyper parameteres will be the models we use for the lower quantile and the parameter predictions + the hyper parameteres in each of these models.

6. The method - Extend to timeseries with LSTM

why we need this and the models

7. can be more slides

 Please here show derivate from GPD tail, to surival probalilty, pleae include suffiecient steps. Also how to expand to regression.




## Notes

- In order to predict well on extreme quantiles, a method should rely on asymptotic results from extreme
  value theory for accurate extrapolation beyond the sample.
