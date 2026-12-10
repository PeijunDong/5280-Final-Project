# Speaker script — ECE5280_Final_Presentation.pptx

The same text is in each slide's speaker notes. Target about 9:30 (A 3:20, B 3:20, C 2:50) at about 130 words per minute.

## Slide 1 · Cover (Speaker A, 0:20)

Good morning. We are [A], [B] and [C]. Our project schedules a 5 MWh battery in the day-ahead market, for a lossless and a lossy version.
Our main message: the price forecast with the smallest error is not the one that earns the most money, so we trained our forecast for the decision.
On the local test months, our submission earns 97.6 and 96.6 percent of what a perfect daily forecast would earn, never violates a constraint, and needs about a millisecond per day.

**Q&A facts**

97.6% / 96.6% = Nov–Dec test revenue / daily true-price reference ($13,449 / $13,784 and $11,075 / $11,468).

## Slide 2 · Data survey → features (Speaker A, 1:05)

We looked at the data before choosing any model.
On the left: the average daily price shape by season. There is a midday valley and an evening peak, and in spring the midday valley goes below zero, with about nine negative-price hours per day.
In the middle: price against the day-ahead net-load forecast. Hour by hour the correlation is 0.75; for the average daily profile it is 0.95. Yesterday's daily mean price also predicts today's, with a lag-one correlation of 0.86.
On the right: weekends are about 5.7 dollars cheaper, and holidays look like Saturdays.
Each finding became one feature group in the table: calendar, net load, price history, load history, and a local price-on-load fit. Together that is 81 features per hour. We predict the price minus its 7-day mean level, not the raw price.

**Q&A facts**

- r = 0.75: all hours pooled. r = 0.95: correlation of the 24-hour average profiles. Quote 0.75 if asked about hour-level prediction.
- 13.3% of hours have negative prices; 151 of 366 days have at least one.
- "Mon err $28.9 vs $12.6" in panel C is a revenue shortfall ($/day vs perfect daily forecast), not a price error.
- Holidays: 13 in the data, so no statistical claim; shape r = 0.77 with Saturday.

## Slide 3 · Pipeline (Speaker A, 0:55)

This is the whole system. The top row runs every day: the evaluator gives us the nine official inputs, we build the 24-by-81 feature matrix, one linear model predicts 24 prices, an LP or MILP solver turns them into a schedule, and a repair step makes it exactly feasible.
The bottom row runs once, offline. We train three linear members: the 7-day mean, Ridge and SPO+. We choose blend weights by running the real scheduler on the validation folds, and refit on all 366 days. Because all three are linear, the blend collapses into a single weight vector, so the daily cost stays at about a millisecond.
If anything fails, we fall back to yesterday's prices, then to the LP, then to doing nothing, so the evaluator never crashes.

**Q&A facts**

- Leakage: features use only the nine official inputs; a unit test changes today's realized price and load and checks the output does not move.
- Full figure: Backup B12.

## Slide 4 · Optimization (Speaker A, 1:00)

For the lossless battery the scheduler is a linear program: 24 net charge decisions, the energy balance, the 2.5 MWh power limit and the 5 MWh capacity.
The lossy battery has 95 percent efficiency each way, so we split each hour into charging and discharging. When the predicted price is non-negative, charging and discharging in the same hour only wastes energy, so the LP is already exact. When the price is negative, the LP would buy energy and burn it, which a real battery cannot do, so we add a binary variable only in those hours.
The table checks this with the true prices of all 366 days: our selective version gives the same 110,993 dollars as the full MILP at three to four times the speed, while the plain LP loses 1,553 dollars, almost all of it in spring.
Every schedule is replayed under the exact battery dynamics, so we had zero violations. We plan one day at a time, because the terminal-value variants we tested did not help.
[B] will now explain how we trained and selected the models.

**Q&A facts**

- The E3 table uses TRUE prices. With our own forecasts (Jul–Dec) auto vs plain LP differs by only ~$10, because the forecasts went negative on only 0 / 4 / 10 days per fold. Backup B6.
- Proof of exactness: Backup B7.

## Slide 5 · Validation and screening (Speaker B, 0:55)

Thanks. We split strictly by time: models for July–August train on January to June, models for September–October train on January to August, and November–December is a test set we did not touch until the end. Scalers are fit on training days only.
We judge every candidate by the revenue it actually earns on the validation folds. In this table, the MLP clearly overfits our small data set and loses 2,900 dollars against the simple baseline. Gradient boosting has the best forecast error, but its gain is not significant, and adding it to our blend lowers revenue.
So we kept only linear models, and Method 1, the average of the 7-day mean and Ridge, is the best of this group.

**Q&A facts**

- MLP: train RMSE 7.1 vs val 23.2; early-stop epochs 24 / 21 / 4; −$23.6/day vs baseline, CI [−41.8, −10.1].
- HGB: +$2.3/day vs baseline, CI [−2.3, 7.0] (n.s.); M1 + HGB loses $49 (LL) / $31 (LY) vs M1.
- Full table with Ridge, 7-day mean and M1 + HGB: Backup B1.

## Slide 6 · Accuracy is not profit (Speaker B, 1:15)

This plot is the core finding. The x-axis is forecast error, so further left is more accurate. The y-axis is the revenue a model's schedule really earned, computed with the true prices.
If accuracy were all that mattered, the left-most model would be on top. It is not. Gradient boosting has the lowest error but sits in the middle. The 7-day mean has the largest error, yet beats Ridge by 1,105 dollars. And SPO+ and Ridge have almost the same error, 20.3, but SPO+ earns 1,111 dollars more.
The reason: the battery only cares which hours are cheapest and which are most expensive, and how far apart they are. Moving all 24 prices up by the same amount barely changes the schedule but increases the error a lot. An error in a middle hour costs nothing; getting the charge or discharge hours wrong costs real money.
So instead of training for accuracy, we train for the decision.

**Q&A facts**

- Revenue = −Σ λₜ pₜ with the REALIZED price λ; p is the plan made from the forecast (src/evaluation/evaluator.py line 89). Predicted revenue is never used.
- HGB valley hit ±1h is only 68% (worst except MLP), although its RMSE is best.
- 7-day mean vs Ridge: peak hit 93% vs 89%; the whole gap is in Jul–Aug (Ridge 92.3% vs 96.6% of reference); Sep–Oct nearly equal. Valley hit is NOT the reason (Ridge 76% vs 75%).
- SPO+ vs Ridge: bottom-4 hit 0.852 vs 0.815.
- Full metrics table: Backup B2.

## Slide 7 · Method 2 (Speaker B, 1:10)

SPO+, from Elmachtoub and Grigas, is a convex upper bound on the regret, the money we lose by planning with the forecast instead of the true prices. Its subgradient needs two calls of the same LP or MILP, so the solver sits inside the training loop. We start from Ridge, train with Adam, and stop by hold-out regret.
We tried four ways to use SPO+, shown in the table. The simplest one worked best and was the most stable: a weighted average of the 7-day mean, Ridge and SPO+. The 7-day mean gives the daily shape, Ridge reacts to the load forecast, and SPO+ corrects the decision-relevant errors.
We searched 66 weight triples on a 0.1 grid; finer grids added at most 11 dollars, so we kept it. Lossless uses 0.6, 0.1, 0.3 and lossy uses 0.5, 0.4, 0.1. This blend is our submission.
[C] will present the results.

**Q&A facts**

- Lossy: S2 is $9 higher than S1 on validation ($38,972 vs $38,963), a tie; S1 chosen for simplicity and the one-vector collapse.
- S3 row: best learned stacking per battery (LL: Mean7+Ridge+SPO+; LY: all 5 members).
- SPO+ alone: +$1,111 (LL) / +$852 (LY) over Ridge on validation, still below Method 1.
- Details: Backup B5 (schemes, weight heatmap) and B8 (loss, subgradient, settings).

## Slide 8 · Main results (Speaker C, 1:05)

Thanks. Our reference is a perfect daily forecast: planning each day with that day's true prices.
On the November–December test months, which we never used for any choice, our submission earns 97.6 percent of that reference for the lossless battery and 96.6 percent for the lossy one, compared with about 95 and 94 percent for simply using yesterday's prices.
A block bootstrap over weeks shows that Method 2 beats Method 1 on test by 1.5 and 0.9 dollars per day, and both confidence intervals are above zero. The gain is small but consistent.
To be fair, the full table in our backup shows that the plain 7-day mean is also strong on test, within about half a percent of our model; most of the value comes from getting the daily shape right.
Across all 366 days the largest violation is zero, and the whole run takes well under a second.

**Q&A facts**

- 7-day mean on test: 97.4% LL, 96.1% LY. Why not submit it: we select on validation, where Method 1 beats it by $328 / $415 (significant). On test Method 2 leads it by only $24 / $50.
- Method 2 validation gain over Method 1 (+$32 / +$22) is optimistic: weights were chosen there.
- Full table: Backup B3. Bootstrap for all methods: Backup B4.

## Slide 9 · Market conditions (Speaker C, 1:05)

When do we earn the most? We split July to December into three groups by daily price volatility. On calm days we earn about 178 dollars, on volatile days about 512, and capture rises from 96 to 98 percent; no day lost money.
Second, the 95 percent efficiency costs about 12.5 percent of revenue for every method; a controlled swap shows this is the physics of the battery, not our forecast. The lossy battery trades 21 percent less energy, and buys cheaper and sells higher.
Third, cross-day planning. Even with perfect knowledge, carrying energy overnight would add only 0.7 percent, and with forecasts a 48-hour lookahead actually lost 182 dollars. So we plan one day at a time.

**Q&A facts**

- Volatility tertiles: σ of the day's 24 true prices; thresholds 12.58 and 16.94 $/MWh over 184 days.
- Lossy M2: average buy price 28.0 → 25.3, sell 58.1 → 63.2 $/MWh; throughput −21% (M2) to −32% (baseline).
- Cross-day: window oracle +$404 (+0.69%) LL, +$236 (+0.46%) LY; 48-h lookahead −$182 LL, −$19 LY. Backup B10.

## Slide 10 · Limitations (Speaker C, 0:40)

Four limitations. One year of data, and spring, where negative prices are most common, was never tested out of sample; multi-year rolling validation would fix that. No explicit holiday feature. A myopic cross-day policy; a real day-two forecast or a value function could recover the small overnight gain. And point forecasts with fixed weights; conformal or robust methods and online updates could hedge price spikes.
Our main take-away: train the forecast for the decision, not for accuracy. Thank you, we are happy to take questions.

**Q&A facts**

- Jul 5: $51 is Method 2's revenue shortfall that day (baseline $162, 7-day mean $61). Backup B11.
- Spring numbers: Backup B9.

## Backup slides

- **Backup B0 · Index:** Jump table for Q&A. Each row names the backup slide and the question it answers.
- **Backup B1 · Full screening:** Use for: which other models did you try, why drop MLP and HGB. Key line: HGB has the best RMSE but no significant gain, and adding it to the blend lowers revenue; the MLP overfits our 182–244 training days.
- **Backup B2 · Accuracy vs decision metrics:** Use for: why lower RMSE does not give more revenue. Point at SPO+ vs Ridge (same RMSE, better bottom-4 hit, +$1,111) and at HGB (best RMSE, 68% valley hit). Revenue is always computed with true prices.
- **Backup B3 · Full revenue table:** Use for: why not just the 7-day mean. Selection was done on validation, where Method 1 beats the 7-day mean by $328 / $415; on test Method 2 leads it by only $24 / $50. The 7-day mean is the largest blend member.
- **Backup B4 · Bootstrap:** Use for: is the gain significant. Paired bootstrap with 7-day blocks. Method 2 vs Method 1 on test: +1.48 $/day [0.68, 2.18] LL, +0.88 [0.29, 1.59] LY. Be honest: the validation gain is optimistic because the weights were chosen there, and the LL validation CI includes 0.
- **Backup B5 · Method 2 schemes:** Use for: what else did you try with SPO+, how were the weights chosen. S1 = simplex blend on a 0.1 grid (66 points), chosen by realized revenue on Jul–Oct. Lossy S2 is $9 higher on validation, a tie; S1 is simpler and collapses into one linear model.
- **Backup B6 · LP vs MILP numbers:** Use for: do the binaries matter. With true prices: plain LP loses $1,553, almost all Feb–Jun. With our forecasts in Jul–Dec only about $10, because forecasts rarely go negative. The binaries cost almost nothing and guarantee exactness.
- **Backup B7 · Proof:** Use for: prove the LP is exact when the predicted price is ≥ 0. Lowering both c and d keeps the stored energy and lowers net purchase, so cost cannot rise when the price is non-negative. At a negative price the LP can buy and burn energy, which the binary forbids.
- **Backup B8 · SPO+ details:** Use for: how is SPO+ computed. Convex upper bound on regret; subgradient 2(p*(λ) − p̃) with p̃ the plan for 2λ̂ − λ; one solver call per step, p*(λ) precomputed. Adam lr 0.02, batch 16 days, start energies {0, 2.5, 5}, epochs by hold-out regret on the last 15% of training days.
- **Backup B9 · Seasons:** Use for: what about spring. Spring has 9 negative hours per day and the highest volatility, but our learned models train from January, so spring was never out of sample. Only the training-free rules can be scored over the whole year.
- **Backup B10 · Cross-day:** Use for: why not keep energy overnight. Perfect knowledge would add only 0.69% (LL); with forecasts the 48-h lookahead lost $182 because day-two morning prices are unknown and copying today's forecast mis-times the carry.
- **Backup B11 · Calendar:** Use for: weekends and holidays. Weekends −$5.7/MWh; holidays look like Saturdays (r = 0.77). Only 13 holidays, so no statistical claim. Jul 5 is the one big miss and motivates a holiday flag.
- **Backup B12 · Full pipeline:** Use for: detailed questions on inputs, the 81 features, training and export. Panel (b) is the daily inference path; panel (c) is the offline training and weight selection.
- **Backup B13 · All variants:** Use for: overview of every Method 1 / Method 2 variant on validation and test.
