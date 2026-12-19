"""
06_trend_correction.py
======================
個人住民税予測モデル - Step6: 合計の補正と信頼区間

05 の予測に次の補正を順に掛け、合計の信頼区間を計算する。
  1. トレンド補正    : 過去年検証の平均の誤差を打ち消す乗率
  2. 人口の乗率      : 予測年の人数 ÷ 最新年の人数（指定したときだけ）
  3. 税制改正の補正  : 個人データでは表せない改正を合計に反映（REFORMS の macro_correction）

【実行例】（オプションの一覧は --help、補正の考え方は README を参照）
  uv run python 02_src_py/06_trend_correction.py
  uv run python 02_src_py/06_trend_correction.py --no-trend                # トレンド補正をしない
  uv run python 02_src_py/06_trend_correction.py --population-rate 0.988   # 人数が 1.2% 減る想定

【入力】
  data/05out_prediction_YYYY.csv、data/05out_prediction_summary_YYYY.csv、data/05out_forecast_backtest.csv  ← 05 の出力
  data/03out_individual_prepared.csv  ← 03 の出力

【出力】
  data/06out_prediction_adjusted_YYYY.csv          補正後の個人別の予測値
  data/06out_prediction_adjusted_summary_YYYY.csv  補正後の合計と信頼区間

【注意】
  - 人口の乗率は、前年のデータにいた人のうち翌年いなくなった割合と、新しく現れた人の割合の差から見積もれる。
  - 人口の乗率は個人別の税額にも一律に掛ける。合計を合わせるための重みで、年齢構成の変化は表せない。
  - 信頼区間は人数の想定が当たっているときの幅。--no-trend のときは、平均の偏りが残ったままの区間になる。
"""

import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats

# 02_src_py/ の中から実行したときも、data/ などの相対パスが通るようにルートへ移る
if os.path.basename(os.getcwd()) == "02_src_py":
    os.chdir("..")

from tax_reform import (
    load_reforms, print_reform_summary,
    DEPENDENT_DEDUCTION, INCOME_LEVY_RATE, get_special_relative_deduction_max,
)
from config import (
    PREPARED_DATA_PATH,
    PREDICT_YEAR, TARGET_COL, CONFORMAL_COVERAGE, POPULATION_RATE,
    CI_LABEL, CI_LOW_COL, CI_HIGH_COL,
)

BACKTEST_PATH = "data/05out_forecast_backtest.csv"   # 05 の過去年検証


# ─── トレンド補正乗率の算出 ───────────────────────────────────────────────────
def _error_column(bt_df: pd.DataFrame, per_capita: bool) -> str:
    """使う誤差率の列名を返す（人数を指定したときは、人口の分を二重に補正しないよう1人あたりの誤差率）"""
    if per_capita:
        if "1人あたり誤差率_%" in bt_df.columns:
            return "1人あたり誤差率_%"
        print("  ⚠ 過去年検証に 1人あたり誤差率_% の列がない → 誤差率_% を使う（人口の分を二重に補正する可能性あり）。05 を実行し直すこと")
    return "誤差率_%"


def compute_trend_factor(bt_df: pd.DataFrame, per_capita: bool = False) -> tuple[float, str]:
    """
    過去年検証の平均誤差率から、トレンド補正の乗率 1 / (1 + 平均誤差率) を計算する。
    例: 平均誤差率 +2%（過大予測）→ 乗率 0.980

    Returns:
        (乗率, 根拠の説明文)
    """
    if bt_df.empty:
        return 1.0, "過去年検証の結果が空 → 補正なし"
    err_col  = _error_column(bt_df, per_capita)
    mean_err = bt_df[err_col].mean()
    std_err  = bt_df[err_col].std()
    factor   = round(1.0 / (1.0 + mean_err / 100.0), 4)
    years    = f"{bt_df['予測年度'].min()}〜{bt_df['予測年度'].max()}"
    basis    = f"05方式の過去年検証 {years} 平均{err_col.removesuffix('_%')} {mean_err:+.2f}%（標準偏差 {std_err:.2f}%）"
    return factor, basis


def compute_yearly_ci(bt_df: pd.DataFrame, total_oku: float, coverage: float, per_capita: bool = False):
    """
    過去年検証の誤差率の年ごとのぶれから、合計の信頼区間を計算する。

    区間 = 予測 ×（1 ± t × 標準偏差 × √(1 + 1/年数)）。t は自由度（年数 − 1）の t 分布の係数。
    √ の中の 1/年数 は、トレンド補正に使う平均誤差率そのもののぶれの分。

    Returns:
        (下限_億円, 上限_億円, 方式の説明文)。年数が2年未満なら None
    """
    err_col = _error_column(bt_df, per_capita)
    errs    = bt_df[err_col].dropna()
    n       = len(errs)
    if n < 2:
        return None
    sd   = errs.std() / 100.0
    k    = stats.t.ppf(0.5 + coverage / 2, n - 1)
    half = k * sd * np.sqrt(1 + 1 / n)
    method = f"過去年検証の年ごとのぶれ（t分布・{n}年、標準偏差 {sd * 100:.2f}%）"
    return total_oku * (1 - half), total_oku * (1 + half), method


# ─── 税制改正マクロ補正 ───────────────────────────────────────────────────────
def apply_macro_reforms(
    pred_total_oku: float,
    n_taxable: int,
    target_year: int,
    df_prep: pd.DataFrame,
) -> tuple[float, list]:
    """
    個人データでは表せない税制改正を、対象人数の推計から合計に反映する。

    対応する改正は dependent_income_limit と special_dependent_allowance の2つ。
    tax_reform.py の REFORMS で active=True にすると有効になる（既定は無効）。
    対象人数の割合は params の new_dependent_rate・target_rate、控除額は deduction_per_person で変えられる。

    Returns:
        (補正後合計_億円, 補正明細リスト)
    """
    reforms = load_reforms(
        target_year=target_year, reform_type="macro_correction"
    )
    print_reform_summary(reforms, label="macro_correction")

    adjustments = []
    total = pred_total_oku

    for r in reforms:
        name   = r["name"]
        params = r["params"]

        if name == "dependent_income_limit":
            # 扶養親族の所得要件の引き上げ（48万→58万円）: 新しく扶養に入る人の分だけ税額が減る
            rate       = float(params.get("new_dependent_rate", 0.002))
            new_dep_n  = int(n_taxable * rate)
            deduct_pp  = float(params.get("deduction_per_person", DEPENDENT_DEDUCTION))
            tax_effect = -new_dep_n * deduct_pp * INCOME_LEVY_RATE / 1e8
            total     += tax_effect
            msg = (f"  扶養要件引き上げ: +{new_dep_n:,}人 × "
                   f"{deduct_pp/1e4:.0f}万控除 × {INCOME_LEVY_RATE:.0%} = {tax_effect:.3f}億円")
            print(msg)
            adjustments.append({"name": name, "effect_oku": round(tax_effect, 4), "memo": msg.strip()})

        elif name == "special_dependent_allowance":
            # 特定親族特別控除（19〜22歳の扶養親族）
            rate        = float(params.get("target_rate", 0.003))
            target_n    = int(n_taxable * rate)
            deduct_pp   = float(params.get("deduction_per_person", get_special_relative_deduction_max(target_year)))
            tax_effect  = -target_n * deduct_pp * INCOME_LEVY_RATE / 1e8
            total      += tax_effect
            msg = (f"  特定親族特別控除: {target_n:,}人 × "
                   f"{deduct_pp/1e4:.0f}万控除 × {INCOME_LEVY_RATE:.0%} = {tax_effect:.3f}億円")
            print(msg)
            adjustments.append({"name": name, "effect_oku": round(tax_effect, 4), "memo": msg.strip()})

        else:
            print(f"  ⚠ 未実装の macro_correction: {name}")

    return total, adjustments


def main():
    """05 の予測に補正を掛け、信頼区間を計算して保存する"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=PREDICT_YEAR,
                        help=f"予測年度（デフォルト: {PREDICT_YEAR}）")
    parser.add_argument("--no-trend", action="store_true",
                        help="トレンド補正をスキップする")
    parser.add_argument("--factor", type=float, default=None,
                        help="トレンド補正乗率を直接指定（例: 0.98）")
    # 既定を None にし、config の値は下で読む（config の値と --n-people が重ならないように）
    pop_grp = parser.add_mutually_exclusive_group()
    pop_grp.add_argument("--population-rate", type=float, default=None,
                         help="予測年の人数 ÷ 最新年の人数（例: 0.988 で1.2%%減）。省略時は config の POPULATION_RATE")
    pop_grp.add_argument("--n-people", type=int, default=None,
                         help="予測年の人数（例: 97614）。05 の予測人員との比を人口の乗率にする")
    args = parser.parse_args()

    print(f"=== 06: {args.year}年度 トレンド・マクロ補正 ===\n")

    pred_path = f"data/05out_prediction_{args.year}.csv"
    if not os.path.exists(pred_path):
        print(f"エラー: {pred_path} がありません。先に 05_predict_2026.py を実行してください。")
        return

    pred_df = pd.read_csv(pred_path, encoding="utf-8-sig")
    pred_col = "pred_tax_amount"
    pred_tax = pred_df[pred_col].values.astype(float)
    total_before_oku = pred_tax.sum() / 1e8
    n_persons = len(pred_df)

    print(f"補正前合計: {total_before_oku:.2f} 億円 ({n_persons:,}人)\n")

    # ── 人口の乗率（指定したときだけ） ─────────────────────────────────────────
    if args.n_people is not None:
        pop_rate  = args.n_people / n_persons
        pop_basis = f"人数の指定（--n-people {args.n_people:,}人 ÷ 05 の予測人員 {n_persons:,}人）"
    elif args.population_rate is not None:
        pop_rate, pop_basis = args.population_rate, "直接指定（--population-rate）"
    elif POPULATION_RATE is not None:
        pop_rate, pop_basis = POPULATION_RATE, "config の POPULATION_RATE"
    else:
        pop_rate, pop_basis = None, None
    use_pop = pop_rate is not None
    if use_pop and pop_rate <= 0:
        print(f"エラー: 人口の乗率は0より大きい値にしてください（{pop_rate}）")
        return

    # 過去年検証の誤差はその伸び率の方式の偏りなので、予測と検証の方式が同じときだけトレンド補正に使う
    sum05_path = f"data/05out_prediction_summary_{args.year}.csv"
    sum05      = pd.read_csv(sum05_path, encoding="utf-8-sig").iloc[0] if os.path.exists(sum05_path) else pd.Series(dtype=object)
    prod_mode  = str(sum05.get("伸び率の方式", "auto"))
    direct     = str(sum05.get("伸び率の直接指定", "なし")) == "あり"
    bt_df      = pd.read_csv(BACKTEST_PATH, encoding="utf-8-sig") if os.path.exists(BACKTEST_PATH) else None
    bt_mode    = (str(bt_df["伸び率の方式"].iloc[0])
                  if bt_df is not None and "伸び率の方式" in bt_df.columns and len(bt_df) else "auto")
    mode_match = bt_mode == prod_mode and not direct

    # ── A. トレンド補正 ───────────────────────────────────────────────────────
    if args.no_trend:
        trend_factor = 1.0
        trend_basis  = "スキップ（--no-trend）"
        print("トレンド補正: スキップ（--no-trend）")
    elif args.factor is not None:
        trend_factor = args.factor
        trend_basis  = "直接指定（--factor）"
        print(f"トレンド補正乗率（直接指定）: {trend_factor:.4f}")
    elif bt_df is None:
        trend_factor = 1.0
        trend_basis  = f"{BACKTEST_PATH} なし → 補正なし"
        print(f"トレンド補正: {BACKTEST_PATH} なし → 乗率 1.0（補正なし）。先に 05_predict_2026.py を実行してください")
    elif prod_mode == "none":
        # 乗率を掛けると、伸ばさなかった分を足し戻すことになる
        trend_factor = 1.0
        trend_basis  = "伸ばさない方式（none）のため自動の乗率は掛けない"
        print(f"トレンド補正: {trend_basis}")
    elif not mode_match:
        trend_factor = 1.0
        reason = ("伸び率の直接指定があり、過去年検証で偏りを測れない" if direct
                  else f"過去年検証の方式（{bt_mode}）が予測の方式（{prod_mode}）と違う。05 を --no-backtest なしで実行し直すこと")
        trend_basis  = f"自動の乗率は掛けない（{reason}）"
        print(f"トレンド補正: {trend_basis}")
    else:
        trend_factor, trend_basis = compute_trend_factor(bt_df, per_capita=use_pop)
        print(f"トレンド補正（自動算出）: {trend_basis} → 乗率 {trend_factor:.4f}")

    pred_tax_after_trend = (pred_tax * trend_factor).round(0).astype(int)
    total_after_trend    = pred_tax_after_trend.sum() / 1e8
    print(f"  補正後合計: {total_after_trend:.2f} 億円"
          f"  (差分: {(total_after_trend - total_before_oku):+.3f}億円)\n")

    # ── 人口の乗率を掛ける（指定したときだけ） ───────────────────────────────────
    pred_tax_after_pop = pred_tax_after_trend.copy()
    if use_pop:
        pred_tax_after_pop = (pred_tax_after_trend * pop_rate).round(0).astype(int)
        print(f"人口の乗率: {pop_rate:.4f}（{pop_basis}）")
        print(f"  人口補正後合計: {pred_tax_after_pop.sum() / 1e8:.2f} 億円"
              f"  (予測人員 {n_persons:,}人 → {round(n_persons * pop_rate):,}人)\n")
    total_after_pop = pred_tax_after_pop.sum() / 1e8

    # ── B. 税制改正マクロ補正 ─────────────────────────────────────────────────
    print("── 税制改正マクロ補正 ──")
    df_prep = pd.read_csv(PREPARED_DATA_PATH, encoding="utf-8-sig")
    n_taxable = int((pred_tax > 0).sum())   # 非課税者は控除が増えても税額が変わらないため除く
    if use_pop:
        n_taxable = int(round(n_taxable * pop_rate))
    total_after_macro, adjustments = apply_macro_reforms(
        total_after_pop, n_taxable, args.year, df_prep
    )
    macro_effect = total_after_macro - total_after_pop

    # 合計の補正を、個人別の税額に同じ比率で割り振る
    if total_after_pop > 0 and macro_effect != 0:
        macro_factor = total_after_macro / total_after_pop
        pred_tax_final = (pred_tax_after_pop * macro_factor).round(0).astype(int)
    else:
        pred_tax_final = pred_tax_after_pop.copy()

    total_final = pred_tax_final.sum() / 1e8

    # ── 結果表示 ─────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  補正前（05 出力）       : {total_before_oku:>8.2f} 億円")
    if trend_factor != 1.0:
        print(f"  トレンド補正後          : {total_after_trend:>8.2f} 億円  (× {trend_factor:.4f})")
    if use_pop:
        print(f"  人口補正後              : {total_after_pop:>8.2f} 億円  (× {pop_rate:.4f})")
    if adjustments:
        print(f"  税制改正マクロ補正      : {macro_effect:>+8.3f} 億円")
    print(f"  最終予測合計            : {total_final:>8.2f} 億円")
    print(f"{'='*60}")

    # ── CSV 出力 ─────────────────────────────────────────────────────────────
    out_df = pred_df.copy()
    out_df[pred_col] = pred_tax_final

    # 個人別の信頼区間にも同じ補正を掛ける
    for col in out_df.columns:
        if col.startswith("pred_tax_lower") or col.startswith("pred_tax_upper"):
            out_df[col] = (out_df[col].values * trend_factor
                           * (pop_rate if use_pop else 1.0)
                           * (macro_factor if adjustments else 1.0)).round(0).astype(int)

    out_path = f"data/06out_prediction_adjusted_{args.year}.csv"
    sum_path = f"data/06out_prediction_adjusted_summary_{args.year}.csv"

    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    # 合計の信頼区間は過去年検証から計算する。個人別の区間の合計は参考として残す
    lower_col = next((c for c in out_df.columns if c.startswith("pred_tax_lower")), None)
    upper_col = next((c for c in out_df.columns if c.startswith("pred_tax_upper")), None)
    ref_ci    = None
    if lower_col and upper_col:
        ref_ci = (out_df[lower_col].sum() / 1e8, out_df[upper_col].sum() / 1e8)

    yearly_ci = None
    if bt_df is not None:
        yearly_ci = compute_yearly_ci(bt_df, total_final, CONFORMAL_COVERAGE, per_capita=use_pop)
    if yearly_ci is not None:
        ci_low, ci_high, ci_method = yearly_ci
        if not mode_match:   # 別の方式で測ったぶれを使うので目安
            ci_method += f"。予測の方式（{prod_mode}{'・直接指定あり' if direct else ''}）と違う方式（{bt_mode}）のぶれを流用した目安"
    elif ref_ci is not None:
        ci_low, ci_high = ref_ci
        ci_method = f"個人別の区間の合計（{BACKTEST_PATH} がないか、2年未満のため）"
    else:
        ci_low = ci_high = ci_method = None

    ci_cols = {}
    if ci_method is not None:
        ci_cols = {
            CI_LOW_COL: round(ci_low, 2),
            CI_HIGH_COL: round(ci_high, 2),
            "CI方式"            : ci_method,
        }
        print(f"  {CI_LABEL}%信頼区間          : {ci_low:.2f} 〜 {ci_high:.2f} 億円（{ci_method}）")

    # 比較用に、補正なし（05 の予測のまま）の区間も計算する。人数の指定は反映しない
    raw_ci = compute_yearly_ci(bt_df, total_before_oku, CONFORMAL_COVERAGE) if bt_df is not None else None
    if raw_ci is not None:
        print(f"  補正なしの{CI_LABEL}%区間    : {raw_ci[0]:.2f} 〜 {raw_ci[1]:.2f} 億円（05 の予測 {total_before_oku:.2f} 億円に同じ方法で）")
    if ref_ci is not None:
        ci_cols["参考_個人区間合計_下限_億円"] = round(ref_ci[0], 2)
        ci_cols["参考_個人区間合計_上限_億円"] = round(ref_ci[1], 2)
    summary_rows = [{
        "予測年度"          : args.year,
        "補正前合計_億円"   : round(total_before_oku, 2),
        "トレンド補正乗率"  : trend_factor,
        "トレンド補正_根拠" : trend_basis,
        "マクロ補正効果_億円": round(macro_effect, 3),
        "最終予測合計_億円" : round(total_final, 2),
        **ci_cols,
        "予測人員"          : round(n_persons * pop_rate) if use_pop else n_persons,
    }]
    if use_pop:
        summary_rows[0]["人口の乗率"]      = round(pop_rate, 4)
        summary_rows[0]["人口の乗率_根拠"] = pop_basis
        summary_rows[0]["課税者数"]        = n_taxable
    if raw_ci is not None:   # 07 の fig5 で使う
        summary_rows[0]["補正なし_" + CI_LOW_COL] = round(raw_ci[0], 2)
        summary_rows[0]["補正なし_" + CI_HIGH_COL] = round(raw_ci[1], 2)
    for adj in adjustments:
        summary_rows[0][f"macro_{adj['name']}_億円"] = adj["effect_oku"]

    pd.DataFrame(summary_rows).to_csv(sum_path, index=False, encoding="utf-8-sig")

    print(f"\n→ {out_path} に補正後個人別予測を保存")
    print(f"→ {sum_path} に補正後サマリーを保存")
    print("\n次: python 07_visualize.py")


if __name__ == "__main__":
    main()
