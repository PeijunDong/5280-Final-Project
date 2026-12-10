# 完整讲稿 · Full Speaker Script

ECE 4800/5280 Final Project, Battery Scheduling in Day-Ahead Markets.

**How to use this script / 使用说明**

- Each slide has a short note on what is on the slide, then the script: one paragraph in English, then the same paragraph in Chinese.
- 每页先说明"这一页上有什么"，然后是讲稿，英文一段、中文一段对照。
- Paragraphs marked **（可选 / optional）** can be cut first if you run over time.
- 标了 **（可选 / optional）** 的段落是超时时最先删的。
- Read in full, the English script is about 2,600 words, which takes about 18–20 minutes at a normal pace (about 130 words per minute). The talk must be 10 minutes, about 1,250 words, so plan to cut roughly half. Start with the optional paragraphs.
- 英文讲稿全文大约 2,600 词，按正常语速（每分钟约 130 词）要讲 18–20 分钟。正式报告是 10 分钟，大约 1,250 词，所以要删掉将近一半，可以先从标了"可选"的段落删起。
- The target times in brackets are for the cut version.
- 括号里的目标时间指删减之后的版本。
- All numbers are checked against the result files in the repository.
- 所有数字都已对照仓库里的结果文件核对过。

| Speaker / 讲者 | Slides / 页 | Target / 目标时长 |
|---|---|---|
| A | 1–4: cover, data, pipeline, optimization / 封面、数据、流程、优化 | ≈ 3:20 |
| B | 5–7: validation, core finding, Method 2 / 验证、核心发现、方法二 | ≈ 3:20 |
| C | 8–10: results, market conditions, limitations / 结果、市场条件、局限 | ≈ 2:50 |

---

## Slide 1 · Cover（Speaker A，目标 0:20）

**On the slide / 页面内容：** The title, the pipeline in one line (Data Survey → Exact Lossy MILP → SPO+ Linear Blending), and three headline numbers: 97.6% / 96.6% test capture, 0 violations, about 1 ms per day.

页面上有标题、一行流程概括（数据调研 → 精确的有损 MILP → SPO+ 线性混合），以及三个核心数字：测试集捕获率 97.6% / 96.6%、0 次违规、每天约 1 毫秒。

---

Good morning, everyone. We are [A], [B] and [C]. Our project is about operating a battery in a day-ahead electricity market. Every day, before the market opens, we have to decide for each of the next 24 hours how much energy the battery should buy and store, and how much it should sell. The battery holds 5 MWh and can charge or discharge at most 2.5 MWh per hour. We solve the problem for two versions: a lossless battery and a lossy battery with 95 percent efficiency in each direction.

大家早上好，我们是 [A]、[B] 和 [C]。我们的项目是在日前电力市场里运营一块电池。每天市场开盘之前，我们要为接下来 24 个小时中的每一个小时决定：电池买多少电存起来，又卖出去多少。电池容量是 5 MWh，每小时最多充或放 2.5 MWh。我们针对两种电池求解这个问题：一种无损电池，一种充放电方向各有 95% 效率的有损电池。

The difficulty is that we must commit to the schedule before we know tomorrow's prices. So our approach is predict-then-optimize: first forecast the 24 prices, then solve an optimization problem that turns the forecast into a schedule.

难点在于，我们必须在知道明天电价之前就定下计划。所以我们的做法是"先预测、后优化"：先预测 24 个小时的电价，再解一个优化问题，把预测转换成充放电计划。

Our main message today: the forecast with the smallest error is not the forecast that makes the most money. So in the end we trained our forecast for the decision, not for accuracy.

今天我们最想传达的一点是：误差最小的预测，并不是最赚钱的预测。所以最后我们训练预测模型时，优化的目标是决策效果，而不是预测准确度。

The three numbers here summarize the outcome. On the last two months of 2024, which we kept untouched as a test set, our submission earns 97.6 percent of the revenue of a perfect daily forecast for the lossless battery and 96.6 percent for the lossy one. It never violated a battery constraint on any of the 366 days, and it needs about one millisecond per day.

这里的三个数字总结了结果。2024 年最后两个月是我们一直没有碰过的测试集。在这段时间里，我们提交的方案对无损电池拿到了"完美日预测"收益的 97.6%，对有损电池拿到了 96.6%。366 天里一次都没有违反电池约束，而且每天只需要大约 1 毫秒。

**（可选 / optional）** I will cover the data and our system design, [B] will explain how we trained and selected the models, and [C] will present the results and limitations.

**（可选）** 我先讲数据和系统设计，[B] 讲我们怎么训练和挑选模型，[C] 讲结果和局限。

---

## Slide 2 · Data Survey → Features（Speaker A，目标 1:05）

**On the slide / 页面内容：**

- Three panels:
  - A: daily price shape by season;
  - B: price versus net-load forecast;
  - C: weekday versus weekend versus holiday.
- A table mapping each finding to a feature group.
- A small heatmap of correlations.

页面上有三张小图：A 是各季节的日内电价曲线，B 是电价和净负荷预测的关系，C 是工作日、周末和节假日的对比。另外有一张表，把每个发现对应到一组特征；还有一张相关系数的小热力图。

---

Before choosing any model, we spent time understanding the data. We have hourly data for all 366 days of 2024, plus seven days of history from December 2023. The average price is about 33 dollars per MWh, but it varies a lot: the standard deviation is also about 33 dollars.

在选择任何模型之前，我们先花时间理解数据。我们有 2024 年全部 366 天的逐小时数据，外加 2023 年 12 月的 7 天历史。平均电价大约是每 MWh 33 美元，但波动很大，标准差也是大约 33 美元。

Panel A shows the average daily price shape in each season. Every season has the same basic pattern: a valley around midday, when solar generation is high, and a peak in the evening around hour 20. Averaged over the year, the cheapest hour is around 1 p.m. at about 6 dollars, and the most expensive is hour 20 at about 66 dollars. This repeating shape is exactly what a battery exploits: buy at midday, sell in the evening. The level and the depth of the valley change with the season. In summer the evening peak reaches about 95 dollars, with a daily spread of about 80 dollars. In spring the midday valley drops below zero: on average about nine hours per day have negative prices.

A 图是各个季节的平均日内电价曲线。每个季节的基本形态都一样：中午光伏发电多，电价形成低谷；晚上 20 点左右是高峰。全年平均来看，最便宜的是下午 1 点左右，大约 6 美元；最贵的是第 20 个小时，大约 66 美元。电池赚钱靠的正是这种每天重复的形态：中午买、晚上卖。电价水平和低谷深度会随季节变化：夏天晚高峰能到 95 美元左右，一天的价差大约 80 美元；春天中午的低谷会跌到零以下，平均每天大约有 9 个小时是负电价。

Panel B plots the price against the day-ahead net-load forecast, which is one of the official inputs we receive. Net load is demand minus renewable generation. The relation is clearly increasing. When we pool all hours, the correlation is 0.75. When we compare the average 24-hour profiles, the correlation is 0.95. So today's net-load forecast is the single most useful input we are given. The green points are negative prices: 13.3 percent of all hours, and they all occur when net load is low. We also found that yesterday's daily mean price predicts today's quite well, with a lag-one autocorrelation of 0.86.

B 图是电价和日前净负荷预测的关系，净负荷预测是我们拿到的官方输入之一。净负荷等于需求减去可再生能源发电。两者明显是正相关：把所有小时放在一起算，相关系数是 0.75；如果比较 24 小时的平均曲线，相关系数是 0.95。所以当天的净负荷预测是我们拿到的最有用的输入。图里绿色的点是负电价，占所有小时的 13.3%，而且全部出现在净负荷很低的时候。我们还发现，昨天的日均电价能很好地预测今天的日均电价，一阶自相关系数是 0.86。

Panel C compares weekdays, Saturdays and Sundays. Weekends have about 2.1 GW lower net load and prices about 5.7 dollars lower. US holidays look like Saturdays: their hourly price shape correlates 0.77 with the Saturday shape. This also explains a practical problem: if you simply use yesterday's prices as the forecast, Monday is your worst day, because you predict a weekday from a Sunday. That rule loses about 29 dollars per day on Mondays, compared with about 13 dollars for a 7-day average.

C 图比较了工作日、周六和周日。周末的净负荷大约低 2.1 GW，电价大约低 5.7 美元。美国的法定节假日跟周六很像：节假日的小时电价曲线和周六的相关系数是 0.77。这也解释了一个实际问题：如果直接用昨天的电价当预测，周一是表现最差的一天，因为是拿周日去预测工作日。这种做法在周一平均每天少赚大约 29 美元，而 7 天平均法只少赚大约 13 美元。

Each finding became one group of features, as the table shows. Together we build 81 features for every hour:

- **Calendar, 36 features:** month and day of year as sine and cosine, the weekday, a weekend flag, and a one-hot code for the hour. This captures the repeating daily and seasonal shape.
- **Net load, 13 features:** today's forecast, its deviation from the daily mean, the ramps to the previous and next hour, the rank of the hour within the day, and daily statistics such as the peak, the valley and the spread.
- **Price history, 20 features:** the same hour on each of the last seven days, the 7-day hourly mean and standard deviation, the recent price level and trend, and the share of negative prices.
- **Load history, 8 features:** past realized load and past forecast errors, which tell the model how reliable the forecast has been.
- **Implied price, 4 features:** a small linear fit of price on load over the past week, which tracks how the price–load relation is drifting.

如表所示，每个发现都变成了一组特征，加起来每个小时有 81 个特征：

- **日历，36 个：** 月份和一年中第几天的正弦、余弦，星期几，周末标记，以及小时的独热编码。它们刻画每天和每季重复的形态。
- **净负荷，13 个：** 当天的预测值、它和当天平均值的偏差、和前后一小时的变化量（爬坡）、这个小时在当天的排名，以及当天的峰值、谷值、价差等日统计量。
- **电价历史，20 个：** 过去 7 天同一小时的电价、7 天的小时均值和标准差、近期的价格水平和趋势，以及负电价的比例。
- **负荷历史，8 个：** 过去的实际负荷和过去的预测误差，告诉模型这个预测最近准不准。
- **隐含电价，4 个：** 用过去一周的数据拟合一条"电价对负荷"的直线，用来追踪电价和负荷关系的漂移。

One more design choice: we do not predict the raw price. We predict the price minus its 7-day mean level, and add the level back at the end. This lets the model focus on the shape of the day, which is what the battery cares about.

还有一个设计：我们预测的不是电价本身，而是电价减去过去 7 天的平均水平，最后再把这个水平加回去。这样模型可以专注于当天的曲线形状，而这正是电池关心的部分。

**（可选 / optional）** The small heatmap on the right shows that net load and the 7-day mean are strongly correlated with price in every season, between 0.72 and 0.86, while the weekend flag is consistently negative.

**（可选）** 右边的小热力图显示：在每个季节里，净负荷和 7 天均值都和电价高度相关，相关系数在 0.72 到 0.86 之间；周末标记则始终是负相关。

---

## Slide 3 · System Architecture（Speaker A，目标 0:55）

**On the slide / 页面内容：** Two boxes.

- Top box, online daily inference: inputs → feature map → linear price model → LP/MILP solver → exact repair → schedule.
- Bottom box, offline training: training split, three members, simplex weight selection, 366-day refit and export.
- Three small cards at the bottom: zero leakage, linear collapse, three-level fallback.

页面上有两个大框。上面是"在线每日推理"：输入 → 特征 → 线性价格模型 → LP/MILP 求解器 → 精确修复 → 输出计划。下面是"离线训练"：划分训练集、三个成员模型、单纯形权重选择、用 366 天重新拟合并导出。底部还有三张小卡片：零泄漏、线性折叠、三级回退。

---

This slide shows the whole system. It has two parts: what runs every day, and what runs only once, offline.

这一页是整个系统的结构，分两部分：每天运行的部分，和只在离线时运行一次的部分。

The top row is the daily pipeline. Each trading day the evaluator calls our function with the nine official inputs: the calendar date, the energy currently stored, the days remaining, today's net-load forecast, and seven days of past forecasts, past realized load and past prices. From these we build the 24-by-81 feature matrix from the previous slide. A single linear model then predicts the 24 prices. The solver, an LP for the lossless battery or a MILP for the lossy one, turns those prices into the best schedule. A repair step replays the schedule with the exact battery equations and clips any tiny numerical violation, so what we return is always feasible. The output is 24 numbers: the energy bought or sold in each hour.

上面一行是每天运行的流程。每个交易日，评测程序会用 9 个官方输入调用我们的函数：日期、电池当前存的电量、剩余天数、当天的净负荷预测，以及过去 7 天的负荷预测、实际负荷和电价。我们用这些输入构造上一页讲的 24×81 特征矩阵，然后用一个线性模型预测 24 个小时的电价。求解器把这些电价转成最优计划：无损电池用 LP，有损电池用 MILP。接着修复步骤用精确的电池公式把计划重新推演一遍，把任何微小的数值越界截掉，所以我们返回的计划一定可行。最终输出是 24 个数字，即每个小时买入或卖出的电量。

The bottom row is offline training, which happens once. On each training split we fit three linear models, which we call members:

- a fixed 7-day hourly average;
- a Ridge regression trained to minimize squared error;
- an SPO+ model trained to minimize lost revenue, which [B] will explain.

We then choose how to weight the three members by running the real scheduler on the validation months and keeping the weights that earn the most money. Finally we refit everything on all 366 days and export one file per battery.

下面一行是离线训练，只做一次。在每个训练集上，我们拟合三个线性模型，称为"成员模型"：

- 一个固定的 7 天小时平均；
- 一个以最小化平方误差为目标的 Ridge 回归；
- 一个以最小化收益损失为目标的 SPO+ 模型，[B] 会详细讲。

然后我们在验证月份上跑真实的调度器，比较不同的权重组合，留下赚钱最多的那组。最后用全部 366 天重新拟合，每种电池导出一个文件。

Because all three members are linear in the same features, their weighted average is again a single linear model. We call this the linear collapse. So at run time there is only one weight vector and one bias, and a day takes about a millisecond.

因为三个成员模型都是同一组特征上的线性模型，它们的加权平均仍然是一个线性模型，我们叫它"线性折叠"。所以实际运行时只有一个权重向量和一个偏置，每天的计算只要大约 1 毫秒。

**（可选 / optional）** Two safety properties. First, no leakage: features use only the nine official inputs, and a unit test changes today's true price and load and checks that our output does not move. Second, a three-level fallback: if the model file is missing we use yesterday's prices; if the solver fails we fall back to the LP; and if that also fails we do nothing for the day. So the evaluator can never crash on our code.

**（可选）** 还有两个安全保障。第一，没有数据泄漏：特征只用 9 个官方输入；我们写了一个单元测试，改动当天的真实电价和负荷，检查输出不变。第二，三级回退：模型文件缺失时用昨天的电价；求解器出错时退回 LP；如果还不行，就当天不操作。所以评测程序绝不会因为我们的代码而崩溃。

---

## Slide 4 · Optimization Formulation（Speaker A，目标 1:00）

**On the slide / 页面内容：** The LP for the lossless battery, the MILP for the lossy battery, a box on why binaries are needed only for negative prices, the E3 verification table with true prices, and a box on feasibility repair and terminal value.

页面上有：无损电池的 LP、有损电池的 MILP、"为什么只在负电价时加 0/1 变量"的说明框、用真实电价做的 E3 验证表，以及关于可行性修复和期末电量价值的说明框。

---

Now the optimization. For the lossless battery the problem is a linear program. The decision variables are the 24 hourly energy exchanges p_t: positive means buying and charging, negative means selling and discharging. We maximize the predicted revenue, minus the sum of predicted price times p_t. The constraints are the energy balance, where stored energy grows by exactly p_t; the power limit of plus or minus 2.5 MWh per hour; and the capacity, energy between 0 and 5 MWh. This LP has 24 variables and solves in a fraction of a millisecond.

下面讲优化。无损电池是一个线性规划。决策变量是 24 个小时的电量交换 p_t：正数表示买电充电，负数表示卖电放电。目标是让预测收益最大，也就是负的"预测电价乘以 p_t"之和最大。约束有三条：能量平衡，存储电量每小时恰好增加 p_t；功率限制，每小时 ±2.5 MWh；容量限制，电量在 0 到 5 MWh 之间。这个 LP 只有 24 个变量，不到 1 毫秒就能解出来。

The lossy battery is harder. With 95 percent efficiency, charging 1 MWh stores only 0.95, and taking 1 MWh out of storage delivers only 0.95 to the grid. As the project handout points out, this makes the feasible set non-convex. We model it by splitting each hour into charging c_t and discharging d_t, with energy balance s_{t+1} = s_t + 0.95 c_t − d_t / 0.95.

有损电池要难一些。效率是 95% 的意思是：充进去 1 MWh 只能存下 0.95；从电池里取出 1 MWh，只有 0.95 送到电网。正如项目说明里指出的，这让可行域变成非凸的。我们把每个小时拆成充电 c_t 和放电 d_t，能量平衡写成 s_{t+1} = s_t + 0.95·c_t − d_t / 0.95。

The key question is whether charging and discharging can happen in the same hour.

- **When the predicted price is non-negative:** doing both at once only wastes energy, so the optimal solution never does it. The plain LP relaxation is then already exact.
- **When the predicted price is negative:** the LP finds a trick. It charges 2.5 and discharges about 2.26 in the same hour. The stored energy stays the same, but the battery is a net buyer of about 0.24 MWh at a negative price, so it gets paid for nothing. A real battery cannot do this.

So we add a binary variable z_t, which forces "either charge or discharge", only in the hours where the predicted price is negative. From the data, those are the midday hours.

关键问题是：同一个小时能不能既充又放？

- **预测电价非负时：** 同时充放只会白白浪费电量，最优解不会这样做，所以普通的 LP 松弛本身就是精确的。
- **预测电价为负时：** LP 会钻空子。它在同一个小时充 2.5、放大约 2.26，存的电量不变，但净买入了大约 0.24 MWh。电价是负的，相当于白拿钱。真实的电池做不到这一点。

所以我们只在预测电价为负的小时加一个 0/1 变量 z_t，强制这一小时"要么充、要么放"。从数据看，这些小时就是中午。

The table checks this with the true prices of all 366 days, which include 1,169 negative-price hours. Our selective version earns 110,993 dollars, exactly the same as the full MILP with binaries in every hour, and it is three to four times faster: 0.26 to 0.33 milliseconds per day versus about 1.1. The plain LP without any binaries earns 1,553 dollars less, and almost all of that gap is in February to June, the months with many negative prices.

表格用全年 366 天的真实电价验证了这一点，其中有 1,169 个负电价小时。我们的"选择性"版本收益是 110,993 美元，和每个小时都加 0/1 变量的完整 MILP 完全一样，但速度快 3 到 4 倍：每天 0.26 到 0.33 毫秒，而完整 MILP 大约 1.1 毫秒。完全不加 0/1 变量的普通 LP 少赚 1,553 美元，差距几乎全部出现在 2 到 6 月，也就是负电价多的月份。

**（可选 / optional）** One honest remark: this table uses true prices. With our own forecasts in July to December, the forecast rarely goes negative, so the LP and the MILP differ by only about ten dollars there. The binaries matter in spring-like conditions, and they cost us almost nothing.

**（可选）** 需要说明一点：这张表用的是真实电价。用我们自己的预测时，7 到 12 月的预测很少出现负值，所以 LP 和 MILP 在这段时间只差大约 10 美元。0/1 变量真正起作用是在春季那种负电价多的情况，而它几乎不增加计算成本。

Two more design points. First, every schedule goes through an exact repair step. We replay it hour by hour with the same battery equations the evaluator uses, clip any value that would push the battery outside its limits, and keep a safety margin of 10⁻⁹ MWh. That is why we have zero violations. Second, we asked whether leftover energy at midnight should have a value for the next day. We tested four terminal-value schemes, and none beat simply valuing it at zero. So we plan one day at a time.

还有两个设计。第一，每个计划都要经过"精确修复"：用和评测程序完全相同的电池公式逐小时重放一遍，把会让电池越界的值截掉，并留 10⁻⁹ MWh 的安全余量。这就是我们能做到 0 次违规的原因。第二，我们考虑过午夜剩余的电量对第二天是否有价值。我们测试了四种"期末价值"方案，没有一种比直接设为 0 更好，所以我们每天单独规划。

*Transition / 过渡：* That is the system. Now [B] will explain how we trained and selected the models inside it.

这就是整个系统。接下来由 [B] 讲我们怎么训练和挑选里面的模型。

---

## Slide 5 · Validation and Model Screening（Speaker B，目标 0:55）

**On the slide / 页面内容：** A timeline of the expanding-window folds, a three-row table (MLP, HGB, Method 1; the full table is in Backup B1), and a card on pruning and anti-leakage.

页面上有扩展窗口验证的时间线、一张三行的表（MLP、HGB、方法一，完整表在备用页 B1），以及一张关于模型剪枝和防泄漏的卡片。

---

Thank you, [A]. Because this is a time series, we never shuffle the data. We use expanding-window validation:

- For the first validation fold, July and August, we train on January to June, which is 182 days.
- For the second fold, September and October, we train on January to August, 244 days.
- November and December, 61 days, are a test set. We trained on January to October and looked at the result only once, at the very end.

The final submission is refit on all 366 days.

谢谢 [A]。因为这是时间序列，我们从不打乱数据，而是用扩展窗口做验证：

- 第一个验证折是 7、8 月，用 1 到 6 月共 182 天训练；
- 第二个验证折是 9、10 月，用 1 到 8 月共 244 天训练；
- 11、12 月共 61 天是测试集，用 1 到 10 月训练，只在最后看了一次结果。

最终提交的模型用全部 366 天重新拟合。

Each fold is run exactly like the real evaluator: the battery starts full, and the energy left at the end of one day carries over to the next. The feature scalers are fitted on training days only.

每个折都完全按真实评测的方式运行：电池一开始是满的，每天结束时剩下的电量会带到第二天。特征的标准化参数只用训练天数来计算。

The most important rule: we compare models by the money they actually earn on the validation months, not by their forecast error.

最重要的一条规则是：我们比较模型时，看的是它们在验证月份上实际赚了多少钱，而不是预测误差。

We started from a wide search, including persistence rules, Ridge, gradient-boosted trees (HGB), a neural network (MLP), and several ensembles. The table shows the three most informative rows.

- **The MLP**, with two hidden layers of 64 and 32 units, clearly overfits our small data set: its training error is about 7 dollars, but its validation error is 23. It loses about 2,900 dollars against simply using yesterday's prices, and that loss is statistically significant. It finds the right charging hour, within one hour, only 47 percent of the time.
- **HGB** has the best forecast error of all models, but its gain over the baseline is not significant. Adding it to our ensemble actually lowers revenue, by 49 dollars for the lossless and 31 for the lossy battery.
- **Method 1**, the equal average of the 7-day mean and Ridge, is the best model trained for accuracy. It earns about 900 dollars more than the baseline for the lossless battery and about 700 more for the lossy one, both significant.

我们一开始搜索的范围很广，包括持续性规则、Ridge、梯度提升树（HGB）、神经网络（MLP）和几种集成模型。表里列出了最能说明问题的三行。

- **MLP**（两层隐藏层，分别是 64 和 32 个单元）在我们这么小的数据集上明显过拟合：训练误差大约 7 美元，验证误差却是 23 美元。它比直接用昨天的电价少赚大约 2,900 美元，而且差距显著。它找对充电时段（误差在一小时以内）的比例只有 47%。
- **HGB** 是所有模型里预测误差最小的，但它相对基线的收益提升并不显著。把它加进我们的集成模型，收益反而下降：无损电池少 49 美元，有损电池少 31 美元。
- **方法一**是 7 天均值和 Ridge 的等权平均，是以准确度为训练目标的模型里最好的。无损电池比基线多赚大约 900 美元，有损电池多赚大约 700 美元，两者都显著。

So we kept only linear models. Besides earning more, this is what allows the linear collapse into a single weight vector.

所以我们只保留线性模型。除了赚得更多之外，这也是能"线性折叠"成一个权重向量的前提。

---

## Slide 6 · Core Finding: Accuracy ≠ Profit（Speaker B，目标 1:15）

**On the slide / 页面内容：** A scatter plot of forecast RMSE against realized revenue, one panel per battery, and three cards: HGB & MLP, 7-day mean, same RMSE with different profit.

页面上有一张散点图，横轴是预测误差 RMSE，纵轴是实际收益，两种电池各一张；下面有三张卡片：HGB 和 MLP、7 天均值、"误差相同但利润不同"。

---

This plot is the most important finding of our project, so let me explain the axes first. Each point is one model. The horizontal axis is the forecast error, the root-mean-squared error in dollars per MWh, so further left means more accurate. The vertical axis is the revenue the model's schedule actually earned on July to October.

这张图是我们项目最重要的发现，我先解释一下坐标轴。每个点是一个模型。横轴是预测误差，也就是均方根误差，单位是美元每 MWh，越靠左越准。纵轴是这个模型排出的计划在 7 到 10 月实际赚到的钱。

"Earned" means: we make the schedule from the forecast, but we score it with the true prices. Revenue is minus the sum of the true price times the energy bought in each hour. We never report revenue computed with predicted prices.

这里"实际赚到"的意思是：计划是根据预测电价做的，但收益是按真实电价算的，等于负的"每小时真实电价乘以买入电量"之和。我们从来不报告用预测电价算出来的收益。

If accuracy were all that mattered, the points would line up from the top left to the bottom right, and the most accurate model would earn the most. They do not.

- **HGB**, on the far left, has the lowest error, 19.8, but sits in the middle in revenue.
- **The 7-day mean**, on the far right, has the worst error, 27.8, yet it earns 1,105 dollars more than Ridge.
- **The clearest example is SPO+ and Ridge.** Their errors are practically identical, 20.28 versus 20.29, but SPO+ earns 1,111 dollars more.

如果只有准确度重要，这些点应该从左上排到右下，最准的模型赚得最多。但事实并非如此。

- **HGB** 在最左边，误差最小，只有 19.8，收益却只排在中间。
- **7 天均值**在最右边，误差最大，有 27.8，却比 Ridge 多赚 1,105 美元。
- **最清楚的例子是 SPO+ 和 Ridge。** 两者的误差几乎完全一样，20.28 对 20.29，但 SPO+ 多赚 1,111 美元。

Why does this happen? There are three reasons.

为什么会这样？有三个原因。

First, the schedule depends on which hours are cheap and which are expensive, not on the exact price level. If you shift all 24 predicted prices up by 10 dollars, the best schedule hardly changes, but the error grows by 10 dollars in every hour. This is why the 7-day mean can be wrong about the level and still schedule well.

第一，计划取决于哪些小时便宜、哪些小时贵，而不是电价的具体水平。如果把 24 个预测电价都加 10 美元，最优计划几乎不变，但每个小时的误差都会多 10 美元。这就是为什么 7 天均值虽然对价格水平判断不准，排出来的计划依然不错。

Second, the error treats all 24 hours equally, but revenue depends on a few hours. A mistake in a middle-price hour costs nothing, while missing the cheapest or the most expensive hour costs real money. HGB is a good example: it has the best error, but it finds the cheapest hour, within one hour, only 68 percent of the time.

第二，误差对 24 个小时一视同仁，但收益只取决于少数几个小时。中间价位的小时预测错了没有损失，但错过最便宜或最贵的小时就会真金白银地亏钱。HGB 就是个好例子：它误差最小，但找对最便宜时段（误差在一小时以内）的比例只有 68%。

Third, SPO+ ranks the cheapest four hours better than Ridge: it gets 85 percent of them right, against 82 percent for Ridge. That is where its extra 1,111 dollars comes from.

第三，SPO+ 对最便宜的 4 个小时排序比 Ridge 更准：SPO+ 对了 85%，Ridge 是 82%。它多赚的 1,111 美元就来自这里。

**（可选 / optional）** For the 7-day mean against Ridge, the difference comes mainly from the peak: the 7-day mean hits the evening peak hour 93 percent of the time, Ridge 89 percent. Almost all of Ridge's loss is in July and August.

**（可选）** 7 天均值赢过 Ridge 主要是因为晚高峰：7 天均值找对晚高峰时段的比例是 93%，Ridge 是 89%。Ridge 的损失几乎全部发生在 7、8 月。

So the lesson is: if what we care about is revenue, we should train the forecast for revenue. That is our Method 2.

所以结论是：既然我们在意的是收益，就应该以收益为目标来训练预测模型。这就是我们的方法二。

---

## Slide 7 · Method 2: SPO+ and Blending（Speaker B，目标 1:10）

**On the slide / 页面内容：** The SPO+ loss formula and training settings, the blend formula, a table comparing four Method 2 schemes, a figure, and a card explaining why prediction-level blending wins.

页面上有 SPO+ 损失函数和训练设置、混合模型的公式、一张比较方法二四种方案的表、一张图，以及一张解释"为什么在预测层面做混合效果最好"的卡片。

---

Method 2 uses the SPO+ loss from Elmachtoub and Grigas, 2022. The idea is to measure the regret: how much money we lose by planning with the forecast instead of with the true prices. Regret is what we really want to minimize, but it is not differentiable, because a small change in the forecast can suddenly flip the schedule.

方法二用的是 Elmachtoub 和 Grigas 在 2022 年提出的 SPO+ 损失。它的思路是衡量"遗憾"（regret）：用预测电价而不是真实电价做计划，会少赚多少钱。遗憾才是我们真正想最小化的东西，但它不可微，因为预测稍微一变，计划可能就突然跳到另一个解。

SPO+ is a convex upper bound on the regret that we can optimize. To compute its gradient, we solve the same battery LP or MILP twice: once with the true prices, which we precompute, and once with a modified price vector, two times the forecast minus the truth. The gradient is twice the difference between the two optimal plans. So the scheduler itself sits inside the training loop, and the model learns directly which errors change the decision.

SPO+ 是遗憾的一个凸上界，可以直接拿来优化。计算它的梯度时，要把同一个电池 LP 或 MILP 解两次：一次用真实电价（可以提前算好），一次用一个修改过的电价向量，即两倍预测值减去真实值。梯度等于这两个最优计划之差的两倍。所以调度器本身就在训练循环里面，模型直接学到的是：哪些误差会改变决策。

**（可选 / optional）** Training details:

- We start from the Ridge weights and train with Adam, learning rate 0.02, in batches of 16 days.
- Because the evaluator carries energy over, we compute oracle plans for three starting energies: 0, 2.5 and 5 MWh.
- We choose the number of epochs by the realized regret on the last 15 percent of the training days, then refit.

**（可选）** 训练细节：

- 从 Ridge 的权重开始，用 Adam 优化器训练，学习率 0.02，每批 16 天。
- 因为评测时电量会带到第二天，我们针对三种初始电量（0、2.5 和 5 MWh）计算最优计划。
- 训练轮数根据训练集最后 15% 天数上的实际遗憾来选，选定后再重新拟合。

On its own, SPO+ earns 1,111 dollars more than Ridge for the lossless battery and 852 dollars more for the lossy one. But it still does not beat Method 1, so we tried four ways to combine it with the other models. The table compares them on validation and test:

- **Scheme 1:** a weighted average of the three members' predictions;
- **Scheme 2:** SPO+ started from the Method 1 ensemble;
- **Scheme 3:** stacking weights learned on a hold-out;
- **Scheme 4:** a combined loss, squared error plus β times SPO+.

单独使用时，SPO+ 在无损电池上比 Ridge 多赚 1,111 美元，在有损电池上多赚 852 美元。但它仍然比不过方法一，所以我们试了四种把它和其他模型结合的方式。表里比较了它们在验证集和测试集上的表现：

- **方案一：** 对三个成员模型的预测做加权平均；
- **方案二：** 以方法一的集成模型为起点训练 SPO+；
- **方案三：** 在留出集上学习 stacking 权重；
- **方案四：** 组合损失，即平方误差加上 β 倍的 SPO+。

The simplest one, Scheme 1, was the best and the most stable. The three members play complementary roles:

- the 7-day mean gives a robust daily shape;
- Ridge reacts to today's load forecast;
- SPO+ corrects exactly the errors that change the decision.

最简单的方案一效果最好，也最稳定。三个成员模型各有分工：

- 7 天均值提供稳健的日内形状；
- Ridge 对当天的负荷预测做出反应；
- SPO+ 专门修正那些会改变决策的误差。

We searched the weights on a grid with step 0.1. That gives 66 combinations, and we evaluated each one by running the real scheduler on the two validation folds. The best weights are:

- lossless battery: 0.6 for the 7-day mean, 0.1 for Ridge and 0.3 for SPO+;
- lossy battery: 0.5, 0.4 and 0.1.

A finer grid added at most 11 dollars on validation and was less stable on test, so we kept the coarse grid. And because all three members are linear, the blend collapses into one linear model with zero extra runtime. This blend is our submitted method.

我们以 0.1 为步长搜索权重，一共 66 种组合，每一种都在两个验证折上跑真实的调度器来评估。最优权重是：

- 无损电池：7 天均值 0.6、Ridge 0.1、SPO+ 0.3；
- 有损电池：0.5、0.4、0.1。

更细的网格在验证集上最多只多赚 11 美元，在测试集上反而更不稳定，所以我们保留了较粗的网格。又因为三个成员模型都是线性的，混合之后仍是一个线性模型，运行时间不会增加。这个混合模型就是我们最终提交的方法。

**（可选 / optional）** For the lossy battery, Scheme 2 was 9 dollars higher on validation, which is effectively a tie. We chose Scheme 1 because it is simpler and collapses into one model.

**（可选）** 在有损电池上，方案二在验证集上高 9 美元，基本算打平。我们选方案一，是因为它更简单，并且能折叠成一个模型。

*Transition / 过渡：* Now [C] will show how well it works.

下面由 [C] 介绍实际效果。

---

## Slide 8 · Main Results（Speaker C，目标 1:05）

**On the slide / 页面内容：** Four stat cards (97.6%, 96.6%, 0.0 MWh, about 1 ms per day), a three-row revenue table (full table in Backup B3), and a bootstrap result line.

页面上有四张数字卡片（97.6%、96.6%、0.0 MWh、每天约 1 毫秒）、一张三行的收益表（完整表在备用页 B3），以及一行 bootstrap 检验结果。

---

Thank you, [B]. First, our reference point. We compare against a perfect daily forecast: plan each day with that day's true prices, while still carrying energy over between days. No forecast-based method can beat it day by day, so we report results as a percentage of it.

谢谢 [B]。先说比较的基准：我们和"完美日预测"比较，也就是每天用当天的真实电价做计划，同时电量照常带到第二天。任何基于预测的方法，单日来看都不可能超过它，所以我们把结果表示成它的百分比。

On the November–December test months, which were never used to choose anything, the submitted blend earns 13,449 dollars against 13,784 for the reference with the lossless battery, which is 97.6 percent. With the lossy battery it earns 11,075 against 11,468, 96.6 percent. For comparison, simply using yesterday's prices reaches 95.4 and 93.7 percent, and Method 1 reaches 96.9 and 96.1 percent.

在从未用于任何选择的 11、12 月测试集上，无损电池的提交方案赚了 13,449 美元，基准是 13,784 美元，达到 97.6%；有损电池赚了 11,075 美元，基准是 11,468 美元，达到 96.6%。作为对比，直接用昨天的电价只能达到 95.4% 和 93.7%，方法一是 96.9% 和 96.1%。

Is the improvement over Method 1 real? We used a paired block bootstrap, resampling whole weeks so that correlation between nearby days is kept. On the test set, Method 2 beats Method 1 by 1.5 dollars per day for the lossless battery, with a 95 percent confidence interval from 0.68 to 2.18, and by 0.9 dollars per day for the lossy battery, interval 0.29 to 1.59. Both intervals exclude zero. The gain is small in dollars, but it is consistent.

相对方法一的提升是真的吗？我们用了配对的分块 bootstrap，以整周为单位重抽样，保留相邻日子之间的相关性。在测试集上，方法二对无损电池每天比方法一多赚 1.5 美元，95% 置信区间是 0.68 到 2.18；对有损电池每天多赚 0.9 美元，区间是 0.29 到 1.59。两个区间都不包含 0。提升的金额不大，但很稳定。

**（可选 / optional）** To be transparent: the full table in our backup shows that the plain 7-day mean is also strong on test, 97.4 percent for the lossless battery. We did not pick it because on the validation months, where we make our choices, Method 1 beat it by 328 and 415 dollars. On test our blend is still ahead of it, by 24 and 50 dollars. This tells us that most of the value comes from getting the daily shape right, and the learned parts add a smaller but real improvement.

**（可选）** 坦白地说，备用页的完整表格显示，单纯的 7 天均值在测试集上也很强，无损电池达到 97.4%。我们没有选它，是因为在用来做选择的验证月份上，方法一比它多赚 328 和 415 美元。在测试集上，我们的混合模型仍然领先它 24 和 50 美元。这说明大部分价值来自把日内形状预测对，学习出来的部分带来的提升较小，但是真实存在。

Finally, reliability. Over all 366 days the largest constraint violation is zero, and the full run takes about 0.3 to 0.4 seconds, against a time limit of about three hours.

最后是可靠性。366 天里最大的约束违规是 0，完整跑一遍大约 0.3 到 0.4 秒，而时间上限大约是 3 小时。

---

## Slide 9 · Market Condition Analysis（Speaker C，目标 1:05）

**On the slide / 页面内容：** Three figures (volatility tertiles, efficiency, cross-day carryover) and a card with the key numbers.

页面上有三张图（按波动率分三组、效率影响、跨天保留电量）和一张列出关键数字的卡片。

---

Next we asked under which market conditions our method works well. We ran it continuously from July to December, 184 days, and analyzed the results in three ways.

接下来我们分析方法在什么市场条件下表现好。我们从 7 月到 12 月连续运行了 184 天，从三个角度分析结果。

First, volatility. We split the days into three equal groups by how much the true price moved within the day, using the standard deviation of the 24 prices. The thresholds are about 12.6 and 16.9 dollars. On calm days we earn about 178 dollars per day; on volatile days about 512. More importantly, the capture rate also rises, from 96.1 to 97.1 to 98.0 percent for the lossless battery. When the price swings are large, the cheap and expensive hours are easier to identify, so the forecast's ranking is more reliable. And across all 184 days, no single day lost money.

第一，波动率。我们按当天真实电价的波动程度（24 个电价的标准差）把所有天数平均分成三组，分界点大约是 12.6 和 16.9 美元。平稳的日子每天赚大约 178 美元，波动大的日子大约 512 美元。更重要的是，捕获率也随之上升：无损电池从 96.1% 升到 97.1%，再到 98.0%。电价起伏大的时候，便宜和贵的时段更容易分辨，预测的排序也更可靠。而且 184 天里没有一天是亏钱的。

Second, efficiency. The 95 percent efficiency costs about 12.5 percent of revenue, or 7,080 dollars for our method over the six months, and the reduction is between 12.2 and 12.8 percent for every method we tried. We ran a controlled experiment, swapping the forecasts between the two battery types, and it showed that more than 99 percent of this loss is the physics of the battery, not a forecasting problem. The lossy battery trades about 21 percent less energy, and it only trades when the spread is wide enough: it buys at 25.3 dollars on average and sells at 63.2.

第二，效率。95% 的效率让收益减少了大约 12.5%，对我们的方法来说，六个月少了 7,080 美元；我们试过的所有方法，减少幅度都在 12.2% 到 12.8% 之间。我们做了一个对照实验，在两种电池之间交换预测，结果显示超过 99% 的损失来自电池本身的物理特性，而不是预测问题。有损电池的交易量少了大约 21%，而且只在价差足够大时才交易：平均买入价 25.3 美元，卖出价 63.2 美元。

Third, cross-day planning. Should the battery keep energy overnight for tomorrow? Even with perfect knowledge of every future price, carrying energy across days would add only 0.69 percent, about 404 dollars. With forecasts, a 48-hour lookahead actually lost 182 dollars for the lossless battery, because we do not know tomorrow morning's prices and reusing today's forecast mis-times the carry. That is why our submission plans one day at a time.

第三，跨天规划。电池要不要把电留过夜给第二天用？即使提前知道未来所有的真实电价，跨天保留电量也只能多赚 0.69%，大约 404 美元。如果用预测，往前看 48 小时的方案在无损电池上反而少赚 182 美元，因为我们不知道明天早上的电价，拿今天的预测去推，保留电量的时机就会错。这就是我们的提交方案每天单独规划的原因。

---

## Slide 10 · Limitations and Next Steps（Speaker C，目标 0:40）

**On the slide / 页面内容：** Four limitations on the left, each paired with an improvement on the right.

页面左边是四条局限，右边是每条对应的改进方向。

---

Finally, we want to be honest about the limitations of our work.

最后，我们想坦率地说明这项工作的局限。

**One, a single year of data.** Spring is the season with the most negative prices, about nine hours per day, and our learned models never saw it out of sample, because training starts in January. With multi-year data, a rolling validation across several springs would tell us how well the method generalizes.

**第一，只有一年的数据。** 春季是负电价最多的季节，每天大约 9 个小时。但训练从 1 月开始，所以我们学习出来的模型从来没有在样本外的春季上测试过。如果有多年数据，可以跨多个春季做滚动验证，检验方法的泛化能力。

**Two, holidays.** Holidays behave like Saturdays, but we have no explicit holiday feature. The day after July 4th, for example, our method fell 51 dollars short of the reference. A holiday flag is an easy improvement.

**第二，节假日。** 节假日的表现像周六，但我们没有专门的节假日特征。比如 7 月 4 日的第二天，我们的方法比基准少赚了 51 美元。加一个节假日标记是很容易做的改进。

**Three, a myopic cross-day policy.** We plan one day at a time. To capture the small overnight value, we would need a real forecast for the next morning, or a learned value function for the energy left at midnight.

**第三，跨天策略比较短视。** 我们每天单独规划。如果想拿到那一点点过夜保留电量的价值，需要一个真正针对第二天早上的预测，或者学习一个"午夜剩余电量值多少钱"的价值函数。

**Four, point forecasts with fixed weights.** We do not model uncertainty, so we cannot hedge against extreme price spikes. Conformal prediction or robust optimization could add that, and the weights could be updated online using the evaluator's rolling seven-day feedback.

**第四，点预测加固定权重。** 我们没有对不确定性建模，所以无法对冲极端的价格尖峰。可以加入共形预测（conformal prediction）或鲁棒优化，并利用评测时滚动的 7 天反馈在线更新权重。

To conclude: we built a fast and always-feasible scheduler, and we found that for battery arbitrage the forecast should be trained for the decision, not for accuracy. Thank you, and we are happy to take your questions.

总结一下：我们构建了一个快速、而且始终可行的调度器；我们发现，对电池套利来说，预测模型应该以决策效果为目标来训练，而不是以准确度为目标。谢谢大家，欢迎提问。

---

# Q&A 准备 · Likely Questions

### Q1. Is "profit" computed with true prices or predicted prices? / 收益是用真实电价还是预测电价算的？

True prices. The schedule is made from the forecast, but revenue is minus the sum of the realized price times p_t (`src/evaluation/evaluator.py`, line 89). Predicted revenue is never reported.

用真实电价。计划是根据预测做的，但收益等于负的"真实电价乘以 p_t"之和（见 `src/evaluation/evaluator.py` 第 89 行）。我们从来不报告用预测电价算出来的收益。

### Q2. Why not just submit the 7-day mean? It reaches 97.4% on test. / 为什么不直接提交 7 天均值？它在测试集上也有 97.4%。

We choose on validation, not on test. On validation Method 1 beat the 7-day mean by $328 (lossless) and $415 (lossy), both significant. On the 61 test days our blend is still ahead, by $24 and $50. The 7-day mean is also our largest blend member, with weight 0.6 or 0.5. (Backup B3)

我们根据验证集做选择，而不是测试集。在验证集上，方法一比 7 天均值多赚 328 美元（无损）和 415 美元（有损），都显著。在 61 天的测试集上，我们的混合模型仍然领先 24 和 50 美元。而且 7 天均值本身就是混合模型里权重最大的成员，权重是 0.6 或 0.5。（备用页 B3）

### Q3. Why does lower RMSE not mean more revenue? / 为什么 RMSE 更低不代表收益更高？

The schedule depends on the ranking and timing of cheap and expensive hours, not on the price level. A constant shift barely changes the plan but raises the RMSE. Errors in middle hours cost nothing. Evidence: SPO+ and Ridge have the same RMSE (20.3), but SPO+ earns $1,111 more because it ranks the cheapest hours better. (Backup B2)

计划取决于便宜和贵的时段的排序和时间，而不是电价水平。所有电价整体平移几乎不改变计划，却会让 RMSE 变大；中间时段的误差也没有代价。证据是：SPO+ 和 Ridge 的 RMSE 一样（20.3），但 SPO+ 对最便宜时段排得更准，多赚 1,111 美元。（备用页 B2）

### Q4. Do the binaries matter with your forecasts? / 用你们自己的预测时，0/1 变量有用吗？

Little in July–December, about $10, because our forecasts went negative on only 0, 4 and 10 days in the three folds. With true prices the plain LP loses $1,553, mostly February–June. The binaries cost almost nothing and guarantee exactness. (Backup B6)

在 7–12 月作用不大，只差大约 10 美元，因为我们的预测在三个折里分别只有 0、4、10 天出现负值。用真实电价时，普通 LP 少赚 1,553 美元，主要在 2–6 月。0/1 变量几乎不增加计算成本，却能保证结果精确。（备用页 B6）

### Q5. Why only add binaries where the predicted price is negative? / 为什么只在预测电价为负时加 0/1 变量？

If c_t and d_t are both positive, replace them with c_t − δ and d_t − 0.95²δ. The stored energy stays the same and the net purchase falls by (1 − 0.95²)δ. So with a non-negative price the cost cannot rise, and an optimum without simultaneous charging and discharging exists. With a negative price the LP "buys and burns" energy, and the binary forbids that. (Backup B7)

如果 c_t 和 d_t 都大于 0，就把它们换成 c_t − δ 和 d_t − 0.95²δ。存储电量不变，净买入减少 (1 − 0.95²)δ。所以电价非负时成本不会上升，一定存在一个不同时充放的最优解。电价为负时，LP 会"买电再烧掉"，0/1 变量就是为了禁止这种情况。（备用页 B7）

### Q6. How exactly is SPO+ computed? / SPO+ 具体怎么计算？

ℓ_SPO+ = max over feasible p of (λ − 2λ̂)ᵀp, plus 2λ̂ᵀp*(λ), minus λᵀp*(λ). It is convex in λ̂ and an upper bound on the regret. A subgradient is 2(p*(λ) − p*(2λ̂ − λ)), which needs one solver call per sample per step. The plans with true prices are precomputed for starting energies 0, 2.5 and 5. (Backup B8)

ℓ_SPO+ = 对所有可行 p 取 (λ − 2λ̂)ᵀp 的最大值，加上 2λ̂ᵀp*(λ)，减去 λᵀp*(λ)。它对 λ̂ 是凸的，并且是遗憾的上界。次梯度是 2(p*(λ) − p*(2λ̂ − λ))，每个样本每一步只需要调用一次求解器。真实电价下的最优计划针对初始电量 0、2.5、5 提前算好。（备用页 B8）

### Q7. Is the Method 2 gain statistically significant? / 方法二的提升统计上显著吗？

On test, yes: +$1.48/day [0.68, 2.18] for the lossless battery and +$0.88/day [0.29, 1.59] for the lossy one. The validation gains are optimistic, because the weights were chosen there among 66 grid points. For the lossless battery the validation interval even includes 0. That is why we rely on the untouched test fold. (Backup B4)

在测试集上是显著的：无损电池每天 +1.48 美元 [0.68, 2.18]，有损电池每天 +0.88 美元 [0.29, 1.59]。验证集上的提升偏乐观，因为权重就是在验证集上从 66 个网格点里选出来的；无损电池在验证集上的区间甚至包含 0。所以我们依据的是从未碰过的测试集。（备用页 B4）

### Q8. How did you avoid data leakage? / 你们怎么避免数据泄漏？

- Features use only the nine official inputs.
- A unit test changes today's realized price and load and checks that the output is identical.
- Scalers are fitted on training days only.
- Folds are chronological, and November–December was evaluated only once.

- 特征只用 9 个官方输入。
- 有单元测试：改动当天的真实电价和负荷，检查输出完全不变。
- 标准化参数只用训练天数计算。
- 验证折严格按时间顺序划分，11–12 月只评估过一次。

### Q9. Why did the MLP do so badly? / 为什么 MLP 表现这么差？

There are only 182–244 training days. Its training RMSE is 7.1 against 23.2 on validation, and its early-stopping epochs were unstable (24, 21, 4). It loses $23.6/day against the baseline [−41.8, −10.1], and finds the valley hour only 47% of the time. (Backup B1)

训练只有 182–244 天。它的训练 RMSE 是 7.1，验证集却是 23.2；早停时的训练轮数也很不稳定（24、21、4）。它每天比基线少赚 23.6 美元 [−41.8, −10.1]，找对电价最低时段的比例只有 47%。（备用页 B1）

### Q10. What about spring? / 春季怎么样？

It has never been tested out of sample, because training starts in January. Spring has the lowest mean price ($12.2), the highest volatility (σ = 27.5) and about 9 negative hours per day. Only training-free rules can be scored over the full year. This is our first limitation. (Backup B9)

春季从来没有在样本外测试过，因为训练从 1 月开始。春季平均电价最低（12.2 美元），波动最大（σ = 27.5），每天大约有 9 个小时是负电价。只有不需要训练的规则能在全年数据上打分。这是我们列出的第一条局限。（备用页 B9）
