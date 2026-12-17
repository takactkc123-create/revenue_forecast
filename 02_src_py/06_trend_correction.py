"""
06_trend_correction.py
個人住民税予測モデル - Step6: トレンド・税制改正マクロ補正

【補正の種類】
  A. トレンド補正（wage_trend_factor）
     - 年度別合算予測の系統的な過大・過小傾向を緩和する乗率補正
     - 05 の過去年検証（05out_forecast_backtest.csv。05 と同じ方法で過去年を予測した誤差）から自動算出（オプションで上書き可）
     - 自動の乗率は「その伸び率の方式の偏り」を打ち消す値なので、05 のサマリーの「伸び率の方式」と過去年検証の方式が一致し、
       方式が auto か table のときだけ掛ける。none（伸ばさない）・伸び率の直接指定あり・方式の不一致のときは掛けない。
     - 全く補正しない: 05 --growth none（伸ばさない）＋ 06 --no-trend ＋ REFORMS の active=False（既定）

  B. 税制改正マクロ補正（tax_reform.py の REFORMS の macro_correction）
     - 扶養要件引き上げ（2026年〜）: 扶養控除新規取得者の増加分を推計して加算
     - 特定親族特別控除（2026年〜）: 19-22歳扶養親族への追加控除を推計して減算

【合計の信頼区間】
  05 の過去年検証の年ごとのぶれ（誤差率の標準偏差）から t 分布で作る（compute_yearly_ci）。
  将来の伸び率の当て外れなど外挿の誤差を含むため、個人別の区間（split conformal）の合計より広い。
  個人別CSVの個人ごとの区間は今までどおり（モデルの個人単位の誤差）なので、その合計とサマリーの区間は一致しない。
  --no-trend のときも幅は同じ方法で作るが、平均の偏りを打ち消さないので区間の中心はずれたままになる。
  補正なし（05 の予測そのまま）の区間も同じ方法（合計の誤差率）で作り、サマリーの「補正なし_CI*」列に残す
  （07 の fig5 で補正ありと並べて比べる。2026-12-17追加）。

【import】
  data/05out_prediction_YYYY.csv      ← 05 の出力
  data/05out_forecast_backtest.csv    ← 05 の出力（過去年検証）
  data/05out_prediction_summary_YYYY.csv ← 05 の出力（伸び率の方式を読む）
  data/03out_individual_prepared.csv  ← 03 の出力

【export】
  data/06out_prediction_adjusted_YYYY.csv          ← 補正後の個人別予測値
  data/06out_prediction_adjusted_summary_YYYY.csv  ← 補正後の合計サマリー

【使い方】
  ※ 02_src_py/ の中で実行する例。プロジェクトルートからは uv run python 02_src_py/06_trend_correction.py でも実行できる。
  uv run python 06_trend_correction.py
  uv run python 06_trend_correction.py --year 2026
  uv run python 06_trend_correction.py --no-trend   # トレンド補正をスキップ
  uv run python 06_trend_correction.py --factor 0.98  # トレンド補正乗率を直接指定
  uv run python 06_trend_correction.py --population-rate 0.988  # 予測年の人数を最新年の 98.8% とする
  uv run python 06_trend_correction.py --n-people 97614         # 予測年の人数を直接指定

【予測年の人数（人口の増減）を反映したいとき → --population-rate / --n-people を使う】 2026-12-17変更
  05 は「予測年の対象者 ＝ 直近年の対象者そのまま」という前提で予測する
  （05 の estimate_next_year() が直近年のレコードをコピーして所得だけ伸ばすため、
   死亡・転出による減少も転入による増加も反映されない）。
  人数の増減は、トレンド補正とは別の「人口の乗率」として 06 で掛ける。
    - --population-rate: 予測年の人数 ÷ 最新年の人数（05 の予測人員）
    - --n-people       : 予測年の人数。05 の予測人員との比を乗率にする（2つは同時に指定できない）
    - 省略時は config の POPULATION_RATE（既定 None ＝ 人数は最新年と同じで、人口の処理を通らない）
  計算の順番: 05 の予測 × トレンド補正 × 人口の乗率 → 税制改正マクロ補正。--factor と一緒に指定できる。
  根拠値は実データなら「前年にいたIDのうち翌年消えた割合 −  新規に現れたIDの割合」
  （＝消滅率と新規率の差引き）から算出できる。

  ※ 人口の乗率は個人別CSVの税額・区間にも一律で掛ける。個人の税額そのものが変わるのではなく、
    「個人別の合計 ＝ サマリーの合計」を保つための重みである。年齢構成の変化（高齢化など）は表せない。
  ※ 人数を指定すると、自動のトレンド補正と合計の信頼区間は、過去年検証の「1人あたり誤差率」で計算する。
    過去年検証の「誤差率」（合計の誤差）には過去の人数のずれも含まれるため、そのまま使うと人口の分を
    二重に補正するから。このため --population-rate 1.0 と「指定なし」は結果が違う（意味が違うため）。
  ※ 信頼区間は、人数の想定が当たっているときの幅。人数の想定の不確かさは入らない。
  ※ tax_reform.py の REFORMS の macro_correction に人口減少の行を追加しても効かない
    （apply_macro_reforms が扱うのは dependent_income_limit /
     special_dependent_allowance の2つのみ。それ以外は「未実装」警告を出して無視する）。
"""

import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats

# data/ 等の相対パスはカレントディレクトリ基準のため、02_src_py/ の中から実行した場合は
# プロジェクトルートへ戻す（2026-09-17追加）。ルートから実行した場合は何もしない。
# import は sys.path（スクリプトの置き場所）を見るため、chdir しても config / tax_reform は読める。
if os.path.basename(os.getcwd()) == "02_src_py":
    os.chdir("..")

from tax_reform import (
    load_reforms, print_reform_summary,
    DEPENDENT_DEDUCTION, INCOME_LEVY_RATE, get_special_relative_deduction_max,
)
from config import (
    PREPARED_DATA_PATH,
    PREDICT_YEAR, TARGET_COL, CONFORMAL_COVERAGE, POPULATION_RATE,
)

BACKTEST_PATH = "data/05out_forecast_backtest.csv"   # 05 の過去年検証（トレンド補正の根拠）


# ─── トレンド補正乗率の算出 ───────────────────────────────────────────────────
def _error_column(bt_df: pd.DataFrame, per_capita: bool) -> str:
    """人口を指定したときは 1人あたり誤差率（人数の違いを除いた誤差）を使う。"""
    if per_capita:
        if "1人あたり誤差率_%" in bt_df.columns:
            return "1人あたり誤差率_%"
        print("  ⚠ 過去年検証に 1人あたり誤差率_% の列がない → 誤差率_% を使う（人口の分を二重に補正する可能性あり）。05 を実行し直すこと")
    return "誤差率_%"


def compute_trend_factor(bt_df: pd.DataFrame, per_capita: bool = False) -> tuple[float, str]:
    """
    05 の過去年検証（05out_forecast_backtest.csv）の平均誤差率からトレンド補正乗率を算出する。
    過去年検証は、05 と同じ方法（直近年をコピーして所得を伸ばす）で過去の各年を予測し、実績と比べたもの。

    誤差率 = (予測 − 実績) / 実績
    乗率   = 1 / (1 + 平均誤差率)

    例: 平均誤差率 +2% → 乗率 0.980（予測を 2% 引き下げ）
        平均誤差率 -1% → 乗率 1.010（予測を 1% 引き上げ）

    per_capita=True（予測年の人数を指定したとき）は「1人あたり誤差率_%」を使う。
    人数のずれを除いた偏りだけを補正し、人口の乗率との二重補正を防ぐため。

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
    05 の過去年検証の年ごとのぶれから、合計の信頼区間を作る。

    区間 = 最終予測 ×（1 ± t × 標準偏差 × √(1 + 1/年数)）
      - 標準偏差: 過去年検証の誤差率の標本標準偏差（将来の伸び率の当て外れなど、外挿の誤差を含む）
      - t: 自由度（年数 − 1）の t 分布の係数。年数が少ないほど大きく、年数が増えると正規分布の 1.96 に近づく
      - √(1 + 1/年数): トレンド補正に使う平均誤差率も同じ年数から推計しているため、そのぶれを含める分

    個人別の区間（split conformal）はモデルの個人単位の誤差だけを表すので、合計の区間にはこちらを使う。
    そのため、個人別の区間の合計とは一致しない。
    per_capita=True（予測年の人数を指定したとき）は「1人あたり誤差率_%」のぶれを使う（compute_trend_factor と同じ）。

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
    個人レベルで反映できない税制改正を集計レベルで補正する。
    tax_reform.py の REFORMS の macro_correction タイプを読み込んで適用する。

    対象人数は課税者数（05 の予測で0円より大きい人）に比率を掛けて推計する。
    非課税者は控除が増えても税額が変わらないため、全人数を基準にすると補正が過大になる。
    控除額・税率は tax_reform.py の表（DEPENDENT_DEDUCTION・特定親族特別控除の上限・INCOME_LEVY_RATE）から引く。

    Returns:
        (補正後合計_億円, 補正明細リスト)
    """
    reforms = load_reforms(
        target_year=target_year, reform_type="macro_correction"
    )
    print_reform_summary(reforms, label="macro_correction")

    adjustments = []
    total = pred_total_oku

    # 【有効にする場合】02_src_py/tax_reform.py の REFORMS で以下を設定する（このファイルの修正は不要）。
    # dependent_income_limit / special_dependent_allowance は reform_type=macro_correction・active=False で登録済み。
    #
    #   1. active を True に変更（変更後は uv run python 02_src_py/tax_reform.py で記録を更新）
    #   2. 必要に応じて params に下記 if/elif が参照するキーを追加する（未設定なら既定値で計算される）
    #        dependent_income_limit     : new_dependent_rate（既定0.002。課税者に対する比率）, deduction_per_person（既定は DEPENDENT_DEDUCTION）
    #        special_dependent_allowance: target_rate（既定0.003。課税者に対する比率）, deduction_per_person（既定は特定親族特別控除の上限）
    #      ※ 既存の old_limit/new_limit・age_from/age_to は改正内容の記録で、計算には使われない
    for r in reforms:
        name   = r["name"]
        params = r["params"]

        if name == "dependent_income_limit":
            # 扶養要件引き上げ（扶養可能所得上限 48万→58万円）
            # 新たに扶養に入る人数を推計し、1人あたり扶養控除額 × 所得割の税率だけ税額が減る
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
            # 特定親族特別控除（19-22歳扶養親族への追加控除）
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=PREDICT_YEAR,
                        help=f"予測年度（デフォルト: {PREDICT_YEAR}）")
    parser.add_argument("--no-trend", action="store_true",
                        help="トレンド補正をスキップする")
    parser.add_argument("--factor", type=float, default=None,
                        help="トレンド補正乗率を直接指定（例: 0.98）")
    # 予測年の人数（2026-12-17追加）。既定は None にし、config の値は下で読む
    # （default=POPULATION_RATE にすると、config に値を入れたまま --n-people を指定したとき両方が値を持つため）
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

    # 05 の伸び率の方式と、過去年検証の方式（古いファイルには列がないので auto とみなす）
    # 自動の乗率は「その方式の偏り」を打ち消す値なので、方式が一致し auto か table のときだけ掛ける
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
        # 掛けると、伸ばさなかった分を乗率で足し戻すことになり「伸ばさない」の意味がなくなる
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
    # 指定しないときは写しをそのまま使うので、今までと同じ結果になる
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
    n_taxable = int((pred_tax > 0).sum())   # 課税者数（非課税者は控除が増えても税額が変わらない）
    if use_pop:
        n_taxable = int(round(n_taxable * pop_rate))   # 人数が減れば、控除が増える人も同じ比で減る
    total_after_macro, adjustments = apply_macro_reforms(
        total_after_pop, n_taxable, args.year, df_prep
    )
    macro_effect = total_after_macro - total_after_pop

    # マクロ補正の効果を個人別に按分（比率補正）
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

    # 信頼区間列も同率で補正
    for col in out_df.columns:
        if col.startswith("pred_tax_lower") or col.startswith("pred_tax_upper"):
            out_df[col] = (out_df[col].values * trend_factor
                           * (pop_rate if use_pop else 1.0)
                           * (macro_factor if adjustments else 1.0)).round(0).astype(int)

    out_path = f"data/06out_prediction_adjusted_{args.year}.csv"
    sum_path = f"data/06out_prediction_adjusted_summary_{args.year}.csv"

    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    # 合計の信頼区間: 過去年検証の年ごとのぶれから作る（compute_yearly_ci）。
    # 個人別の区間（上で補正した列）はモデルの個人単位の誤差だけを表すので、その合計は参考として残す。
    pct       = int(round(CONFORMAL_COVERAGE * 100))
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
        if not mode_match:   # 直接指定・方式の不一致: 別の方式で測ったぶれの流用なので目安
            ci_method += f"。予測の方式（{prod_mode}{'・直接指定あり' if direct else ''}）と違う方式（{bt_mode}）のぶれを流用した目安"
    elif ref_ci is not None:
        ci_low, ci_high = ref_ci
        ci_method = f"個人別の区間の合計（{BACKTEST_PATH} がないか、2年未満のため）"
    else:
        ci_low = ci_high = ci_method = None

    ci_cols = {}
    if ci_method is not None:
        ci_cols = {
            f"CI下限_{pct}%_億円": round(ci_low, 2),
            f"CI上限_{pct}%_億円": round(ci_high, 2),
            "CI方式"            : ci_method,
        }
        print(f"  {pct}%信頼区間          : {ci_low:.2f} 〜 {ci_high:.2f} 億円（{ci_method}）")

    # 補正なし（05 の予測そのまま）の区間: 補正ありと同じ方法・同じものさし（合計の誤差率）で作る（07 の fig5 で比べる）
    # 人口の指定があっても per_capita=False（補正なしには人口の前提がないため）
    raw_ci = compute_yearly_ci(bt_df, total_before_oku, CONFORMAL_COVERAGE) if bt_df is not None else None
    if raw_ci is not None:
        print(f"  補正なしの{pct}%区間    : {raw_ci[0]:.2f} 〜 {raw_ci[1]:.2f} 億円（05 の予測 {total_before_oku:.2f} 億円に同じ方法で）")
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
    if use_pop:   # 指定しないときは列を足さない（今までと同じ列・同じ値）
        summary_rows[0]["人口の乗率"]      = round(pop_rate, 4)
        summary_rows[0]["人口の乗率_根拠"] = pop_basis
        summary_rows[0]["課税者数"]        = n_taxable   # 乗率を掛けた課税者数
    if raw_ci is not None:   # 07 の fig5 の比較用（補正なしの区間）
        summary_rows[0][f"補正なし_CI下限_{pct}%_億円"] = round(raw_ci[0], 2)
        summary_rows[0][f"補正なし_CI上限_{pct}%_億円"] = round(raw_ci[1], 2)
    for adj in adjustments:
        summary_rows[0][f"macro_{adj['name']}_億円"] = adj["effect_oku"]

    pd.DataFrame(summary_rows).to_csv(sum_path, index=False, encoding="utf-8-sig")

    print(f"\n→ {out_path} に補正後個人別予測を保存")
    print(f"→ {sum_path} に補正後サマリーを保存")
    print("\n次: python 07_visualize.py")


if __name__ == "__main__":
    main()
