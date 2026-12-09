"""Collect every evaluated predictor / training variant into one table (no new experiments).

    python scripts/build_all_experiments_table.py

Sources (all already computed, same folds / evaluator / battery models):
  results/method1/run5_full_search_logged/all_methods_comparison.csv   Method 1 predictors (TV none)
  results/method2/run1_full/{final_comparison,exp1_blend,exp2_staged_spo,exp4_loss_combo,pl_member,exp3_stacking}.csv
  results/method2/run2_blend_grid/grid_choices.csv
Output: results/ALL_EXPERIMENTS.{md,csv}. % = share of the daily true-price reference.
Validation = Jul-Aug + Sep-Oct (used for every choice); test = Nov-Dec (reported only).
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M1 = ROOT / "results/method1/run5_full_search_logged/all_methods_comparison.csv"
R2 = ROOT / "results/method2/run1_full"
G2 = ROOT / "results/method2/run2_blend_grid/grid_choices.csv"
KINDS = ("lossless", "lossy")


def rd(p):
    return list(csv.DictReader(open(p)))


def main():
    refs = json.loads((R2 / "references.json").read_text())
    truth = {k: (refs[f"{k}|val_JulAug"]["daily_true_price"] + refs[f"{k}|val_SepOct"]["daily_true_price"],
                 refs[f"{k}|test_NovDec"]["daily_true_price"]) for k in KINDS}
    rows = {}            # key -> dict(group, name, desc, lossless=(sel,test), lossy=(sel,test))
    order = []

    def add(group, key, name, desc, kind, sel, test):
        if key not in rows:
            rows[key] = dict(group=group, name=name, desc=desc)
            order.append(key)
        rows[key][kind] = (float(sel), float(test))

    # ------------------------------------------------ Method 1 (run5 full search, TV none)
    for r in rd(M1):
        m = r["method"]
        if m in ("daily_true_price", "window_oracle"):
            g = "0 参照"
        elif m.startswith("persist") or m == "ens_mean7+yesterday":
            g = "1 简单规则 (方法1)"
        elif m.startswith("ens"):
            g = "3 集成 (方法1)"
        else:
            g = "2 机器学习预测 (方法1)"
        add(g, "m1|" + m, m, r["description"].replace("  (SELECTED)", " [方法1选中]").replace(" (BASELINE)", " [baseline]"),
            r["kind"], r["selection"], r["test"])

    # ------------------------------------------------ Method 2 members
    lab = {"shape ridge": ("m2|shape", "shape_ridge", "只预测一天内的形状（去掉日均值后的岭回归），再加回7天均值水平"),
           "SPO+ (init ridge, kappa auto)": ("m2|spo_auto", "SPO+ (从岭回归开始, κ自动)",
                                             "SPO+ 决策损失训练的线性模型，κ 在训练集内部 hold-out 上按 regret 选")}
    for r in rd(R2 / "final_comparison.csv"):
        if r["label"] in lab:
            k, n, d = lab[r["label"]]
            add("4 新损失的单个模型 (方法2)", k, n, d, r["kind"], r["selection_total"], r["test_total"])
    for r in rd(R2 / "pl_member.csv"):
        add("4 新损失的单个模型 (方法2)", "m2|" + r["variant"], f"PL μ={float(r['mu']):g}",
            "MSE + μ·Plackett–Luce 排序损失（关注最贵/最便宜的4个小时排序）", r["kind"], r["selection_total"], r["test_total"])

    # ------------------------------------------------ Scheme 1
    for r in rd(R2 / "exp1_blend.csv"):
        v = r["variant"]
        if v == "blend|simplex_best":
            continue
        s = float(r["spo_share"])
        add("5 方案1 预测加权平均", "s1|" + v, f"SPO+占{s:.2f}, 其余均分",
            f"(1-s)/2·7天均值 + (1-s)/2·岭回归 + s·SPO+, s={s:.2f}", r["kind"], r["selection_total"], r["test_total"])
    for r in rd(R2 / "final_comparison.csv"):
        if r["label"] == "Scheme 1 best blend (selection)":
            w = {"lossless": ".6/.1/.3", "lossy": ".5/.4/.1"}[r["kind"]]
            add("5 方案1 预测加权平均", "s1|best0.1", "步长0.1最优 [现在提交]",
                "7天均值/岭回归/SPO+ 权重网格(步长0.1, 66组)按验证集选; 无损 .6/.1/.3, 有损 .5/.4/.1",
                r["kind"], r["selection_total"], r["test_total"])
    gname = {"G1_m7_ridge_spo_step0.05": "步长0.05", "G2_m7_ridge_spo_step0.02": "步长0.02",
             "G3_m7_ridge_shape_spo_step0.05": "加shape, 步长0.05"}
    weights_seen = {}
    for r in rd(G2):
        if r["rule"] not in ("point", "smoothed"):
            continue
        key = f"s1g|{r['grid']}|{r['rule']}"
        weights_seen.setdefault(key, {})[r["kind"]] = r["weights"].replace("mean7=", "m7=")
        rule = "单点最高" if r["rule"] == "point" else "邻域平均最高"
        add("5 方案1 预测加权平均", key, f"{gname[r['grid']]} {rule}", "", r["kind"], r["selection"], r["test"])
    for key, w in weights_seen.items():
        rows[key]["desc"] = "细分网格; 无损 " + w["lossless"] + "; 有损 " + w["lossy"]

    # ------------------------------------------------ Scheme 2
    for r in rd(R2 / "exp2_staged_spo.csv"):
        init = {"ridge": "岭回归", "ens": "7天均值+岭回归"}[r["init"]]
        e0 = {"mix": "0/2.5/5混合", "empty": "空", "full": "满", "trajectory": "按策略轨迹"}[r["e0_mode"]]
        add("6 方案2 分阶段训练 (先MSE再SPO+)", "s2|" + r["variant"], f"从{init}, κ={float(r['kappa']):g}, e0={r['e0_mode']}",
            f"初始模型={init}; SPO+ 微调, 锚定强度 κ={float(r['kappa']):g}; 训练用初始电量 {e0}",
            r["kind"], r["selection_total"], r["test_total"])

    # ------------------------------------------------ Scheme 3
    acc = {}
    for r in rd(R2 / "exp3_stacking.csv"):
        for how in ("learned", "equal"):
            key = f"s3|{r['set']}|{how}"
            a = acc.setdefault((key, r["kind"]), [0.0, 0.0, r["members"], how])
            a[1 if r["fold"] == "test_NovDec" else 0] += float(r[f"eval_revenue_{how}"])
    for (key, kind), (s, t, mem, how) in acc.items():
        add("7 方案3 Stacking", key, f"{mem} {'学习权重' if how == 'learned' else '等权重'}",
            "成员各用自己的损失训练; " + ("权重在训练集最后15%天上按收益学习" if how == "learned" else "等权重平均"),
            kind, s, t)

    # ------------------------------------------------ Scheme 4
    for r in rd(R2 / "exp4_loss_combo.csv"):
        b, mu, dn = float(r["beta"]), float(r["mu"]), r["day_norm"] == "True"
        add("8 方案4 合并loss", "s4|" + r["variant"], f"β={b:g}" + (f", μ={mu:g}" if mu else "") + (", 按天归一" if dn else ""),
            f"MSE/MSE0 + {b:g}·SPO+/SPO0" + (f" + {mu:g}·PL/PL0" if mu else "") + ("; 每天按价格波动归一化" if dn else ""),
            r["kind"], r["selection_total"], r["test_total"])

    # ------------------------------------------------ write
    out_rows = []
    for key in order:
        r = rows[key]
        d = dict(group=r["group"], name=r["name"], desc=r["desc"])
        for k in KINDS:
            s, t = r[k]
            d[f"{k}_val"], d[f"{k}_val_pct"] = s, 100 * s / truth[k][0]
            d[f"{k}_test"], d[f"{k}_test_pct"] = t, 100 * t / truth[k][1]
        out_rows.append(d)
    out_rows.sort(key=lambda d: (d["group"], -d["lossless_val"] if d["group"] != "0 参照" else 0))
    with open(ROOT / "results/ALL_EXPERIMENTS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    L = ["# 所有实验汇总（自动生成：scripts/build_all_experiments_table.py）", "",
         "验证 = 7–8月 + 9–10月（所有选择都只用验证）；测试 = 11–12月（只报告）。"
         "% = 占“每天用当天真实电价做决策”收益的比例。终端价值统一为 none。", "",
         f"参照（每日真实电价）：无损 验证 ${truth['lossless'][0]:,.0f} / 测试 ${truth['lossless'][1]:,.0f}；"
         f"有损 验证 ${truth['lossy'][0]:,.0f} / 测试 ${truth['lossy'][1]:,.0f}", "",
         "| 组 | 方法 | 无损 验证$ | 无损 验证% | 无损 测试$ | 无损 测试% | 有损 验证$ | 有损 验证% | 有损 测试$ | 有损 测试% | 说明 |",
         "|" + "---|" * 11]
    for d in out_rows:
        L.append("| " + " | ".join([d["group"], d["name"]] + [
            f"{d[f'{k}_{c}']:,.0f}" if not c.endswith("pct") else f"{d[f'{k}_{c}']:.1f}%"
            for k in KINDS for c in ("val", "val_pct", "test", "test_pct")] + [d["desc"]]) + " |")
    (ROOT / "results/ALL_EXPERIMENTS.md").write_text("\n".join(L) + "\n")
    print(f"{len(out_rows)} rows -> results/ALL_EXPERIMENTS.md / .csv")


if __name__ == "__main__":
    main()
