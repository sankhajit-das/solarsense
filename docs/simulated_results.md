# Simulated results, not field measurements

SolarSense simulates a hypothetical 10 MWp plant near Bhadla. Weather and air-quality inputs are modelled, and the soiling model is uncalibrated. Do not present these numbers as measured plant performance or verified savings.

## Maintenance policy comparison, 2024 simulation

| Policy | Generated GWh | Energy loss | Cleanings | Water m3 | Benefit vs no cleaning |
|---|---:|---:|---:|---:|---:|
| SolarSense | 16.407 | 0.91% | 25 | 595.2 | Rs 20.61 lakh |
| Threshold 2% | 16.386 | 1.04% | 26 | 619.0 | Rs 19.77 lakh |

In this saved run, SolarSense is about Rs 83,888 higher than Threshold 2% in modelled net benefit and uses about 23.8 m3 less water. The dashboard contains the full policy table. The SolarSense row comes from a rolling-horizon heuristic; it is not proof of global optimality.

## Forecast backtest, 2024 simulated clean-reference generation

Rolling 24-hour-ahead forecasts issued at 05:00 Asia/Kolkata. Each forecast uses only observations timestamped before the issue time.

| Method | Forecasts | MAE kWh | RMSE kWh | WAPE | Bias kWh |
|---|---:|---:|---:|---:|---:|
| Historical analogue + fallback | 364 | 3,497.9 | 5,473.8 | 7.73% | +395.4 |
| 24-hour persistence | 364 | 3,078.9 | 5,478.3 | 6.81% | +1.3 |

The analogue forecast did not beat persistence in this backtest. On the 347 analogue-mode dates, analogue MAE was 3,608.2 kWh versus persistence 3,168.6 kWh on the same dates. Report this honestly; do not claim forecast superiority.

## Limitations

- Hypothetical plant; no operating Bhadla equipment was measured.
- Modelled weather and airborne PM are not panel dust loading.
- Soiling and economics are uncalibrated assumptions.
- Forecast skill and simulated cleaning economics are separate questions.