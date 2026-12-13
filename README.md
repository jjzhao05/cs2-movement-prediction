# Predicting Professional Counter-Strike 2 Player Movement

Nathan Madlansacay and Jonathan Zhao

The full report is available as [Report.pdf](Report.pdf). An interactive replay of the model's predictions can be viewed in the [Mirage Replay app](https://jjzhao05-cs2-movement-prediction-app-ylkptq.streamlit.app/).

## Abstract

We present a deep learning model that forecasts where each living player on a team will move over the next 10 seconds of a professional Counter-Strike 2 round. At every half second, the model observes the round from a single team's point of view, so enemy positions are available only while those players are spotted. For each teammate it outputs six candidate 10-second paths, each with an associated probability. The model was trained and evaluated on 416 professional matches played on de_mirage in October 2026, comprising 8,798 rounds and roughly 1.45 million half-second steps. Matches were split by series into 335 training, 41 validation and 44 test demos so that no series appears in more than one split.

## Methods

Demos were parsed with awpy and demoparser2 and sampled every 0.5 seconds. We compared four baselines (stay still, constant velocity, k-nearest neighbors, and a per-player GRU) against a transformer that applies causal attention over time for each player and then attention across all 27 tokens of a step: ten players, one round-state token and sixteen grenades. The transformer is trained with a winner-takes-all objective and predicts a Laplace uncertainty for every path point. A second transformer with the same architecture weights moving players three times as heavily in the loss.

## Results

Errors are mean displacement in game units on the held-out test set, 10 seconds ahead. Best of 6 is the error of the path closest to the true one, and most likely path is the error of the path the model ranked first.

| Model | Best of 6 | Most likely path |
|---|---|---|
| Stay still | 364.0 | 364.0 |
| Constant velocity | 521.9 | 521.9 |
| k-nearest neighbors | 171.9 | 318.3 |
| Per-player GRU | 113.1 | 244.3 |
| Transformer | 101.1 | 212.4 |
| Movement-weighted transformer | 101.2 | 211.8 |

The transformer reduces best-of-6 error by 10.6% relative to the GRU, and by 11.9% for running players, which met our target of 10 to 15%. Weighting moving players in the loss changed results by less than 1% and did not close the gap between still and running players. The remaining difficulty lies in ranking rather than coverage: the most likely path is roughly twice as far from the true position as the best of the six. The data cover a single map and one month of play, so generalization to other maps or game versions is untested. Further discussion and references are in the [report](Report.pdf).
