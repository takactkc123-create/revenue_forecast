"""
07_visualize.py
===============
個人住民税予測モデル - Step7: 結果グラフ化

04〜06 の出力を読み込み、以下のグラフを生成して 05_results/ フォルダに保存する。
既定は保存のみ（画面には表示しない）。画面にも表示するときは --show を付ける。

【グラフ一覧】
  1. 年度別合算精度（実測 vs 予測）      ← 04 の 04out_yearly_result.csv
  2. 個人税額の誤差分布（ヒストグラム）  ← 04 の 04out_val_result.csv
  3. 予測税額の年齢区分別内訳（棒グラフ）← 05 の 05out_prediction_YYYY.csv
  4. 最終予測サマリー（補正前後の比較）  ← 05/06 の summary CSV
  5. 補正あり・なしの比較（05 の予測そのままと 06 の最終予測の区間を並べる）← 06 の summary CSV
  6. 評価指標ダッシュボード（テーブル + 年度別誤差率）← 04 の val/yearly CSV
  7. 税収時系列グラフ（実績の推移＋予測年の見込み額）← 04 の 04out_yearly_result.csv、05/06 の summary CSV
  8. ウォークフォワード検証レポート      ← 04 の 04out_walkforward_result.csv

【使い方】
  ※ 02_src_py/ の中で実行する例。プロジェクトルートからは uv run python 02_src_py/07_visualize.py でも実行できる。
  uv run python 07_visualize.py              # 保存のみ（画面には表示しない）
  uv run python 07_visualize.py --year 2026
  uv run python 07_visualize.py --show       # 保存に加えて画面にも表示する
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch

# data/ 等の相対パスはカレントディレクトリ基準のため、02_src_py/ の中から実行した場合は
# プロジェクトルートへ戻す（2026-09-17追加）。ルートから実行した場合は何もしない。
# import は sys.path（スクリプトの置き場所）を見るため、chdir しても config / tax_reform は読める。
if os.path.basename(os.getcwd()) == "02_src_py":
    os.chdir("..")

from config import (
    PREDICT_YEAR, MODEL_CONFIG_PATH, CI_LABEL, CI_LOW_COL, CI_HIGH_COL,
    WF_STABLE_STD_MAX, WF_BIAS_ABS_MAX,
)

matplotlib.rcParams["font.family"] = ["MS Gothic", "Hiragino Sans", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

RESULTS_DIR  = "05_results"
YEARLY_PATH  = "data/04out_yearly_result.csv"
VAL_PATH     = "data/04out_val_result.csv"
WF_PATH      = "data/04out_walkforward_result.csv"
MC_PATH      = MODEL_CONFIG_PATH

# 2026-09-12変更: 旧「80以上」を 80-84 / 85-89 / 90over の3区分に分割（config.py と対応）
AGE_ORDER = [
    "20-24", "25-29", "30-34", "35-39", "40-44", "45-49",
    "50-54", "55-59", "60-64", "65-69", "70-74", "75-79",
    "80-84", "85-89", "90over",
]


def _save_fig(filename: str, show: bool, rect: list | None = None) -> None:
    """図を整えて 05_results/ に保存し、show のときだけ画面にも出して閉じる（全図で共通。2026-12-17追加）
    rect: tight_layout で使う範囲。上にタイトル（suptitle）の余白を残したい図だけ渡す（fig8）"""
    plt.tight_layout(rect=rect)   # rect=None は引数なしと同じ動き
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


def fig1_yearly_accuracy(yearly_df: pd.DataFrame, show: bool):
    """年度別合算精度: 実測 vs 予測 折れ線グラフ"""
    fig, ax = plt.subplots(figsize=(9, 5))
    years = yearly_df["年度"]
    ax.plot(years, yearly_df["actual_oku"], "o-", label="実測", color="steelblue", linewidth=2)
    ax.plot(years, yearly_df["pred_oku"],   "s--", label="予測", color="coral",    linewidth=2)

    test_rows = yearly_df[yearly_df["is_test"]]
    if not test_rows.empty:
        ax.axvline(test_rows["年度"].min(), color="gray", linestyle=":", linewidth=1.2,
                   label=f"テスト年（{test_rows['年度'].min()}年）")

    for _, row in yearly_df.iterrows():
        err = f"{row['error_rate_pct']:+.1f}%"
        ax.annotate(err, (row["年度"], row["pred_oku"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}億"))
    ax.set_xlabel("年度")
    ax.set_ylabel("課税合計（億円）")
    ax.set_title("年度別合算精度: 実測 vs 予測")
    ax.legend()
    ax.grid(axis="y", alpha=0.4)
    _save_fig("fig1_年度別_実測と予測.png", show)


def fig2_error_distribution(val_df: pd.DataFrame, show: bool):
    """個人税額誤差のヒストグラム（テスト年）"""
    errors = val_df["error"].values / 1_000  # 千円単位
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.hist(errors, bins=60, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.2)
    ax.set_xlabel("予測誤差（千円）")
    ax.set_ylabel("人数")
    ax.set_title("予測誤差の分布")
    mae_k = np.abs(errors).mean()
    ax.text(0.97, 0.95, f"MAE: {mae_k:.1f}千円", transform=ax.transAxes,
            ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))
    ax.grid(axis="y", alpha=0.4)

    ax2 = axes[1]
    # MAPE の定義は 04 の mape と同じ（実績0円を除く）。変えるときは 04・fig6・README の評価指標の表も直す（2026-12-18）
    mask   = val_df["年税額"] > 0
    mape_v = ((val_df.loc[mask, "pred_tax"] - val_df.loc[mask, "年税額"])
              / val_df.loc[mask, "年税額"] * 100).values
    ax2.hist(mape_v, bins=60, color="coral", edgecolor="white", alpha=0.85)
    ax2.axvline(0, color="navy", linestyle="--", linewidth=1.2)
    ax2.set_xlabel("予測誤差率（%）")
    ax2.set_ylabel("人数")
    ax2.set_title("予測誤差率の分布（MAPE ベース）")
    mape_m = np.abs(mape_v).mean()
    ax2.text(0.97, 0.95, f"MAPE: {mape_m:.2f}%", transform=ax2.transAxes,
             ha="right", va="top", fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))
    ax2.grid(axis="y", alpha=0.4)

    _save_fig("fig2_予測誤差の分布.png", show)


def fig3_age_breakdown(pred_df: pd.DataFrame, year: int, show: bool):
    """年齢区分別 合計税額の棒グラフ"""
    if "年齢区分" not in pred_df.columns:
        print("  age_group 列なし → fig3 スキップ")
        return

    summary = (
        pred_df.groupby("年齢区分")["pred_tax_amount"]
        .agg(合計_億円=lambda x: x.sum() / 1e8, 人員="count")
        .reindex(AGE_ORDER).dropna()
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    bars = ax.bar(summary.index, summary["合計_億円"], color="steelblue", alpha=0.85)
    ax.bar_label(bars, fmt="%.2f億", padding=3, fontsize=9)
    ax.set_xlabel("年齢区分")
    ax.set_ylabel("合計税額（億円）")
    ax.set_title(f"{year}年度 年齢区分別 合計税額")
    ax.grid(axis="y", alpha=0.4)
    # 2026-09-12追加: 年齢区分が15個に増えてラベルが重なるため回転させる
    ax.tick_params(axis="x", labelrotation=45, labelsize=9)

    ax2 = axes[1]
    bars2 = ax2.bar(summary.index, summary["人員"] / 1e4, color="coral", alpha=0.85)
    ax2.bar_label(bars2, fmt="%.1f万人", padding=3, fontsize=9)
    ax2.set_xlabel("年齢区分")
    ax2.set_ylabel("納税人員（万人）")
    ax2.set_title(f"{year}年度 年齢区分別 人員")
    ax2.grid(axis="y", alpha=0.4)
    ax2.tick_params(axis="x", labelrotation=45, labelsize=9)

    _save_fig(f"fig3_年齢区分別_税額と人員_{year}.png", show)


def _load_06_summary(year: int, s05: pd.Series) -> pd.Series | None:
    """06 のサマリーを読む（なければ None）。
    06 の補正前合計が 05 の予測合計と違えば、06 が古い（05 のあとに実行し直していない）ので警告する。"""
    adj_path = f"data/06out_prediction_adjusted_summary_{year}.csv"
    if not os.path.exists(adj_path):
        return None
    a = pd.read_csv(adj_path, encoding="utf-8-sig").iloc[0]
    if "補正前合計_億円" in a.index and "予測合計_億円" in s05.index:
        before06, pred05 = float(a["補正前合計_億円"]), float(s05["予測合計_億円"])
        if abs(before06 - pred05) > 0.005:   # どちらも小数2桁で保存しているので、丸めの差は 0.005 未満
            print(f"  ⚠ 06 の補正前合計（{before06:.2f}億円）が 05 の予測合計（{pred05:.2f}億円）と違う。"
                  f"05 のあとに 06 を実行し直してください（このまま描くと 06 の古い値が混ざる）")
    return a


def _final_prediction(s: pd.Series, a: pd.Series | None) -> tuple[float, float, float, float, bool]:
    """予測年の中心・信頼区間（CONFORMAL_COVERAGE）の下限・上限・前年比（%）と、06 の値を使ったかを返す（fig4・fig7 で共通。2026-12-17追加）
    06 のサマリーに最終予測があれば 06（補正後）の値、なければ 05 の値を使う。"""
    central  = float(s["予測合計_億円"])
    ci_low   = float(s[CI_LOW_COL])
    ci_high  = float(s[CI_HIGH_COL])
    pct_chg  = float(s["前年比率_%"])
    adjusted = False
    if a is not None and "最終予測合計_億円" in a.index:
        prev_act = float(s["前年実績_億円"])
        central  = float(a["最終予測合計_億円"])
        pct_chg  = (central - prev_act) / prev_act * 100
        adjusted = True
        if CI_LOW_COL in a.index:   # 06 の合計の区間（過去年検証のぶれ）
            ci_low  = float(a[CI_LOW_COL])
            ci_high = float(a[CI_HIGH_COL])
    return central, ci_low, ci_high, pct_chg, adjusted


def fig4_prediction_summary(year: int, show: bool):
    """予測サマリー: 信頼区間つき予測値の図示（上段）+ 数値テーブル（下段）"""
    sum_path = f"data/05out_prediction_summary_{year}.csv"

    if not os.path.exists(sum_path):
        print("  summary CSV なし → fig4 スキップ")
        return

    s         = pd.read_csv(sum_path, encoding="utf-8-sig").iloc[0]
    prev_act  = float(s["前年実績_億円"])
    n_people  = int(s["予測人員"])
    n_taxable = int(s["課税者数"]) if "課税者数" in s.index else None  # 2026-09-09追加
    pre_central = float(s["予測合計_億円"])   # 05 の予測（06 補正前）。表に参考として残す
    pop_rate    = None      # 06 で予測年の人数を指定したときの人口の乗率

    # 06 のサマリーがあれば、中央値・信頼区間・前年比を 06（補正後）の値にそろえる
    a = _load_06_summary(year, s)
    central, ci_low, ci_high, pct_chg, adjusted = _final_prediction(s, a)
    if a is not None:
        # 予測年の人数を指定したとき、06 は乗率を掛けた人数を書く（指定しないときは 05 と同じ値）
        if "予測人員" in a.index:
            n_people = int(a["予測人員"])
        if "課税者数" in a.index:
            n_taxable = int(a["課税者数"])
        pop_rate = float(a["人口の乗率"]) if "人口の乗率" in a.index else None

    fig, (ax_main, ax_tbl) = plt.subplots(
        2, 1, figsize=(11, 9),
        gridspec_kw={"height_ratios": [2, 1.6]},
    )

    # ── 上段: 信頼区間の可視化 ──────────────────────────────────────────────────
    span  = ci_high - ci_low
    # 前年実績が区間から離れていても枠に入るよう、前年実績の外側にも余白をとる（2026-12-17変更）
    x_min = min(ci_low  - span * 0.65, prev_act - span * 0.25)
    x_max = max(ci_high + span * 0.65, prev_act + span * 0.25)
    y0    = 0.0

    # CI 帯
    ax_main.fill_betweenx([y0 - 0.07, y0 + 0.07], ci_low, ci_high,
                          color="steelblue", alpha=0.18)
    ax_main.hlines(y0, ci_low, ci_high, colors="steelblue", linewidth=3.5, zorder=3)

    # 下限・上限の縦棒 + 下向きラベル
    for xv, lbl in [(ci_low,  f"低い見積もり\n{ci_low:.2f} 億円"),
                    (ci_high, f"高い見積もり\n{ci_high:.2f} 億円")]:
        ax_main.plot(xv, y0, "|", color="steelblue",
                     markersize=22, markeredgewidth=2.5, zorder=4)
        ax_main.annotate(lbl,
                         xy=(xv, y0), xytext=(xv, y0 - 0.28),
                         ha="center", va="top", fontsize=10, color="steelblue",
                         arrowprops=dict(arrowstyle="-", color="steelblue", lw=1.0))

    # 前年実績（丸マーカー + 上向きラベル）。ラベルは枠の内側（予測中央値の側）へずらし、枠からはみ出さないようにする（2026-12-17変更）
    ax_main.plot(prev_act, y0, "o", color="dimgray", markersize=13, zorder=4)
    inward = 1 if prev_act <= central else -1
    ax_main.annotate(f"前年実績\n{prev_act:.2f} 億円",
                     xy=(prev_act, y0),
                     xytext=(prev_act + inward * span * 0.10, y0 + 0.45),
                     ha="center", va="bottom", fontsize=10, color="dimgray",
                     arrowprops=dict(arrowstyle="-", color="dimgray", lw=1.0))

    # 予測中央値（ひし形マーカー + 上向きラベル、右寄りにオフセット）
    ax_main.plot(central, y0, "D", color="steelblue", markersize=14, zorder=5)
    ax_main.annotate(
        f"予測中央値\n{central:.2f} 億円（前年比 {pct_chg:+.2f}%）",
        xy=(central, y0),
        xytext=(central + span * 0.28, y0 + 0.55),
        ha="center", va="bottom", fontsize=12, fontweight="bold", color="steelblue",
        arrowprops=dict(arrowstyle="-", color="steelblue", lw=1.3),
    )

    ax_main.set_xlim(x_min, x_max)
    ax_main.set_ylim(-0.65, 0.95)
    ax_main.set_yticks([])
    ax_main.set_xlabel("課税合計（億円）", fontsize=11)
    ax_main.set_title(f"{year}年度 住民税課税合計 予測結果（{CI_LABEL}%信頼区間つき）",
                      fontsize=13, fontweight="bold")
    ax_main.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.2f}億"))
    ax_main.grid(axis="x", alpha=0.4)

    # ── 下段: 数値テーブル ──────────────────────────────────────────────────────
    ax_tbl.axis("off")
    table_data = [
        ["前年実績",            f"{prev_act:.2f} 億円", f"{year - 1}年度 確定実績"],
        ["低い見積もり（下限）", f"{ci_low:.2f} 億円",  f"{CI_LABEL}%信頼区間の下限"],
        ["予測中央値",          f"{central:.2f} 億円",  f"前年比 {pct_chg:+.2f}%"],
        ["高い見積もり（上限）", f"{ci_high:.2f} 億円",  f"{CI_LABEL}%信頼区間の上限"],
        ["予測人員",            f"{n_people:,} 人",     f"{year}年度 推計"],
    ]
    if pop_rate is not None:   # 06 で予測年の人数を指定したとき
        table_data.append(["人口の乗率", f"× {pop_rate:.4f}", "06 で指定（予測人員は乗率を掛けた人数）"])
    if n_taxable is not None:  # 2026-09-09追加: 非課税者を除いた課税者数
        table_data.append(["うち課税者数（非課税除く）", f"{n_taxable:,} 人", f"{year}年度 推計"])
    # 前提の行（区間が「前提が正しいとき」の幅であることを示す。2026-12-17追加）
    if "給与の伸び率_%" in s.index:
        table_data.append([
            "伸び率",
            f"給与 {float(s['給与の伸び率_%']):+.2f}%・年金 {float(s['年金の伸び率_%']):+.2f}%",
            f"方式 {s.get('伸び率の方式', 'auto')}（給与: {s.get('給与の伸び率の出所', '-')}・年金: {s.get('年金の伸び率の出所', '-')}）",
        ])
    if a is not None and "トレンド補正乗率" in a.index:
        table_data.append(["トレンド補正", f"× {float(a['トレンド補正乗率']):.4f}", str(a.get("トレンド補正_根拠", ""))])
    if a is not None and "CI方式" in a.index:
        ci_m  = str(a["CI方式"])
        label = "過去年検証のぶれ" if ci_m.startswith("過去年検証") else "個人区間の合計"
        note  = "前提（伸び率・人口）が正しいときの幅" + ("（別方式のぶれの流用・目安）" if "目安" in ci_m else "")
        table_data.append(["区間の方式", label, note])
    if adjusted:   # 06 の補正前の値（05 の予測）を参考として残す
        table_data.insert(4, ["参考: 05の予測（06補正前）", f"{pre_central:.2f} 億円", "06 のトレンド・税制改正補正の前"])

    tbl = ax_tbl.table(
        cellText=table_data,
        colLabels=["項目", "値", "備考"],
        colWidths=[0.24, 0.24, 0.52],   # 備考にトレンド補正の根拠（約40文字）が入るため広げる
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.3, 1.9)
    for j in range(3):
        tbl[(0, j)].set_facecolor("#2c5f8a")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    for j in range(3):  # 予測中央値行をハイライト（ヘッダー=0, 前年=1, 下限=2, 中央=3）
        tbl[(3, j)].set_facecolor("#ddeeff")

    _save_fig(f"fig4_予測結果サマリー_{year}.png", show)


def fig5_correction_comparison(year: int, show: bool):
    """補正あり・なしの比較: 05 の予測そのまま（補正なし）と 06 の最終予測（補正あり）の区間を並べる（2026-12-17追加）
    どちらの区間も 06 が同じ方法（過去年検証の合計の誤差率のぶれ）で作ったもの。"""
    sum_path = f"data/05out_prediction_summary_{year}.csv"
    if not os.path.exists(sum_path):
        print("  summary CSV なし → fig5 スキップ")
        return
    s = pd.read_csv(sum_path, encoding="utf-8-sig").iloc[0]
    a = _load_06_summary(year, s)
    need = ["補正前合計_億円", "補正なし_" + CI_LOW_COL, "補正なし_" + CI_HIGH_COL,
            "最終予測合計_億円", CI_LOW_COL, CI_HIGH_COL]
    if a is None or any(c not in a.index for c in need):
        print("  06 のサマリーに補正なしの区間がない → fig5 スキップ（06 を実行し直すこと）")
        return

    prev_act = float(s["前年実績_億円"])
    c0, lo0, hi0 = float(a["補正前合計_億円"]), float(a["補正なし_" + CI_LOW_COL]), float(a["補正なし_" + CI_HIGH_COL])
    c1, lo1, hi1 = float(a["最終予測合計_億円"]), float(a[CI_LOW_COL]), float(a[CI_HIGH_COL])
    rows = [   # (y, ラベル, 中央, 下限, 上限, 色)
        (1.0, "補正なし\n（05 の予測）",     c0, lo0, hi0, "gray"),
        (0.0, "補正あり\n（06 の最終予測）", c1, lo1, hi1, "steelblue"),
    ]

    fig, (ax_main, ax_tbl) = plt.subplots(
        2, 1, figsize=(11, 8.5),
        gridspec_kw={"height_ratios": [1.3, 1.5]},
    )

    # ── 上段: 2本の区間 ─────────────────────────────────────────────────────────
    x_lo   = min(lo0, lo1, prev_act)
    x_hi   = max(hi0, hi1, prev_act)
    pad    = (x_hi - x_lo) * 0.12
    for y, _, c, lo, hi, color in rows:
        ax_main.fill_betweenx([y - 0.12, y + 0.12], lo, hi, color=color, alpha=0.18)
        ax_main.hlines(y, lo, hi, colors=color, linewidth=3.5, zorder=3)
        ax_main.plot([lo, hi], [y, y], "|", color=color, markersize=20, markeredgewidth=2.5, zorder=4)
        ax_main.plot(c, y, "D", color=color, markersize=12, zorder=5)
        ax_main.annotate(f"{c:.2f} 億円", xy=(c, y), xytext=(c, y + 0.22),
                         ha="center", va="bottom", fontsize=11, fontweight="bold", color=color)
        for xv in (lo, hi):
            ax_main.annotate(f"{xv:.2f}", xy=(xv, y), xytext=(xv, y - 0.22),
                             ha="center", va="top", fontsize=9, color=color)

    # 前年実績は縦の点線。ラベルは枠の内側（線の右）に置き、枠と重ならないようにする
    ax_main.axvline(prev_act, color="dimgray", linestyle="--", linewidth=1.2, zorder=2)
    ax_main.text(prev_act, 1.55, f" 前年実績 {prev_act:.2f} 億円", ha="left", va="center",
                 fontsize=9, color="dimgray")

    ax_main.set_xlim(x_lo - pad, x_hi + pad)
    ax_main.set_ylim(-0.6, 1.75)
    ax_main.set_yticks([y for y, *_ in rows])
    ax_main.set_yticklabels([label for _, label, *_ in rows], fontsize=10)
    ax_main.set_xlabel("課税合計（億円）", fontsize=11)
    ax_main.set_title(f"{year}年度 補正あり・なしの予測と{CI_LABEL}%区間の比較", fontsize=13, fontweight="bold")
    ax_main.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}億"))
    ax_main.grid(axis="x", alpha=0.4)

    # ── 下段: 表 ─────────────────────────────────────────────────────────────
    ax_tbl.axis("off")
    width0, width1 = hi0 - lo0, hi1 - lo1
    applied = [f"トレンド ×{float(a['トレンド補正乗率']):.4f}"] if "トレンド補正乗率" in a.index else []
    if "人口の乗率" in a.index:
        applied.append(f"人口 ×{float(a['人口の乗率']):.4f}")
    macro = float(a["マクロ補正効果_億円"]) if "マクロ補正効果_億円" in a.index else 0.0
    if macro != 0:
        applied.append(f"税制改正 {macro:+.3f}億円")
    overlap = min(hi0, hi1) - max(lo0, lo1)
    overlap_txt = f"重なる（{overlap:.2f} 億円分）" if overlap > 0 else "重ならない"
    table_data = [
        ["予測中央値",     f"{c0:.2f} 億円",  f"{c1:.2f} 億円",  f"{c1 - c0:+.2f} 億円（{(c1 / c0 - 1) * 100:+.2f}%）"],
        [f"{CI_LABEL}%区間の下限", f"{lo0:.2f} 億円", f"{lo1:.2f} 億円", f"{lo1 - lo0:+.2f} 億円"],
        [f"{CI_LABEL}%区間の上限", f"{hi0:.2f} 億円", f"{hi1:.2f} 億円", f"{hi1 - hi0:+.2f} 億円"],
        ["区間の幅",       f"{width0:.2f} 億円（±{width0 / 2 / c0 * 100:.2f}%）",
                           f"{width1:.2f} 億円（±{width1 / 2 / c1 * 100:.2f}%）", f"{width1 - width0:+.2f} 億円"],
        ["前年比",         f"{(c0 / prev_act - 1) * 100:+.2f}%", f"{(c1 / prev_act - 1) * 100:+.2f}%", "—"],
        ["掛けた補正",     "なし", "・".join(applied) if applied else "なし", "—"],
        ["区間の重なり",   "—", "—", overlap_txt],
    ]
    tbl = ax_tbl.table(
        cellText=table_data,
        colLabels=["項目", "補正なし（05）", "補正あり（06）", "差（あり − なし）"],
        colWidths=[0.16, 0.26, 0.30, 0.28],
        cellLoc="center",
        loc="upper center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.0, 1.8)
    for j in range(4):
        tbl[(0, j)].set_facecolor("#2c5f8a")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    for j in range(4):  # 予測中央値の行をハイライト
        tbl[(1, j)].set_facecolor("#ddeeff")

    ax_tbl.text(0.0, 0.02,
                "※ 区間はどちらも、06 が過去年検証の年ごとのぶれから同じ方法で作った、前提（伸び率・人口・補正）が正しいときの幅\n"
                "　（補正ありで人数を指定したときは 1人あたり誤差率、それ以外は合計の誤差率のぶれ）。\n"
                "※ 補正なしの区間は、過去年検証の平均の偏りを打ち消していないため少しずれる。区間が重ならなくても、どちらが正しいかは示さない。",
                transform=ax_tbl.transAxes, fontsize=8.5, color="dimgray", va="bottom")

    _save_fig(f"fig5_補正の有無の比較_{year}.png", show)


def fig6_metrics_dashboard(val_df: pd.DataFrame, yearly_df: pd.DataFrame, show: bool):
    """評価指標ダッシュボード: テスト年の指標テーブル + 年度別誤差率棒グラフ"""
    # テスト年を特定
    test_mask = yearly_df["is_test"] if "is_test" in yearly_df.columns else pd.Series([False] * len(yearly_df))
    test_year = int(yearly_df.loc[test_mask, "年度"].iloc[0]) if test_mask.any() else int(yearly_df["年度"].max())

    # 評価指標を計算。定義は 04 の mape・wmape・print_metrics・_agg_error と同じ（07 は円に丸めた予測で計算する）。
    # 定義を変えるときは 04・fig2・README の評価指標の表も直す（2026-12-18）
    errors = val_df["error"].values
    y_true = val_df["年税額"].values
    y_pred = val_df["pred_tax"].values
    mask   = y_true > 0

    mae   = np.abs(errors).mean()
    rmse  = np.sqrt((errors ** 2).mean())
    mape  = np.abs((y_pred[mask] - y_true[mask]) / y_true[mask]).mean() * 100 if mask.any() else float("nan")
    wmape = np.sum(np.abs(errors)) / np.sum(np.abs(y_true)) * 100 if y_true.sum() > 0 else float("nan")
    # 集計誤差率（符号付き）: error = 予測 − 実績 なので + は過大予測。個人ごとの誤差のプラス・マイナスが打ち消し合う
    agg   = errors.sum() / y_true.sum() * 100 if y_true.sum() > 0 else float("nan")
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2    = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── 左: 評価指標テーブル ──────────────────────────────────────────────────────
    ax = axes[0]
    ax.axis("off")
    table_data = [
        ["集計誤差率", f"{agg:>+9.2f} %", "税収合計の誤差率（主指標）"],
        ["WMAPE", f"{wmape:>9.2f} %",  "集計誤差率の上限"],
        ["MAPE",  f"{mape:>9.2f} %",   "課税者のみの誤差率"],
        ["MAE",   f"{mae:>10,.0f} 円", "個人税額の平均絶対誤差"],
        ["RMSE",  f"{rmse:>10,.0f} 円", "外れ値に敏感な誤差指標"],
        ["R²",    f"{r2:>11.4f}",      "予測の当てはまり度"],
    ]
    table = ax.table(
        cellText=table_data,
        colLabels=["指標", "値", "説明"],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.5, 2.2)
    for j in range(3):
        table[(0, j)].set_facecolor("#2c5f8a")
        table[(0, j)].set_text_props(color="white", fontweight="bold")
    for j in range(3):  # 主指標の集計誤差率の行をハイライト（ヘッダーの次 = index 1）
        table[(1, j)].set_facecolor("#fff3cd")
    ax.set_title(f"テスト年（{test_year}年）モデル評価指標",
                 fontsize=12, fontweight="bold", pad=20)

    # ── 右: 年度別誤差率棒グラフ ─────────────────────────────────────────────────
    ax2 = axes[1]
    bar_colors = [
        "coral" if (row["is_test"] if "is_test" in yearly_df.columns else False) else "steelblue"
        for _, row in yearly_df.iterrows()
    ]
    bars = ax2.bar(yearly_df["年度"].astype(str), yearly_df["error_rate_pct"],
                   color=bar_colors, alpha=0.85)
    ax2.bar_label(bars,
                  labels=[f"{v:+.2f}%" for v in yearly_df["error_rate_pct"]],
                  padding=3, fontsize=9)
    ax2.axhline(0, color="black", linewidth=0.8)
    # 縦軸は 0 を必ず含め、上下にラベルの余白をとる（2026-12-17）。
    # 全年が同じ向きに外れると軸の端が 0 になり、0.00% の年のラベルが枠やタイトルに重なるため
    vals = yearly_df["error_rate_pct"]
    lo, hi = min(vals.min(), 0.0), max(vals.max(), 0.0)
    pad = max(hi - lo, 0.01) * 0.25
    ax2.set_ylim(lo - pad, hi + pad)
    ax2.set_xlabel("年度")
    ax2.set_ylabel("誤差率（%）")
    ax2.set_title("年度別 合算誤差率（予測 vs 実測）")
    ax2.grid(axis="y", alpha=0.4)
    ax2.legend(handles=[
        Patch(facecolor="steelblue", alpha=0.85, label="訓練年"),
        Patch(facecolor="coral",     alpha=0.85, label="テスト年"),
    ])

    _save_fig("fig6_評価指標.png", show)


def fig7_tax_timeseries(yearly_df: pd.DataFrame, year: int, show: bool):
    """税収時系列グラフ: 2020〜前年の実績 + 予測年の予測値（信頼区間つき）"""
    sum_path = f"data/05out_prediction_summary_{year}.csv"

    if not os.path.exists(sum_path):
        print("  summary CSV なし → fig7 スキップ")
        return

    s = pd.read_csv(sum_path, encoding="utf-8-sig").iloc[0]
    # 06 のサマリーがあれば、予測値・信頼区間・前年比を 06（補正後）の値にそろえる
    pred_val, ci_low, ci_high, pct_chg, _ = _final_prediction(s, _load_06_summary(year, s))

    # 実績系列（04out_yearly_result.csv の actual_oku）
    hist_years = yearly_df["年度"].tolist()
    hist_vals  = yearly_df["actual_oku"].tolist()
    all_years  = hist_years + [year]
    all_vals   = hist_vals  + [pred_val]

    fig, ax = plt.subplots(figsize=(11, 6))

    # 実績ライン（全年度の actual を接続）
    ax.plot(hist_years, hist_vals, "o-",
            color="steelblue", linewidth=2.2, markersize=7, label="実績", zorder=4)

    # 実績→予測の接続線（破線）
    ax.plot([hist_years[-1], year], [hist_vals[-1], pred_val],
            "--", color="coral", linewidth=1.8, zorder=3)

    # 予測点
    ax.plot(year, pred_val, "D",
            color="coral", markersize=11, zorder=5, label=f"{year}年度 予測")

    # 信頼区間（縦のエラーバー + 塗り）
    ax.fill_between([year - 0.15, year + 0.15], ci_low, ci_high,
                    color="coral", alpha=0.20, zorder=2)
    ax.vlines(year, ci_low, ci_high, colors="coral", linewidth=2.0, zorder=4)
    ax.plot([year - 0.12, year + 0.12], [ci_low,  ci_low],  "-", color="coral", linewidth=2.0)
    ax.plot([year - 0.12, year + 0.12], [ci_high, ci_high], "-", color="coral", linewidth=2.0)

    # 各ポイントに値ラベル
    # 注記は軸の内側の上部に置く（軸の外に置くと、区間の上端が高いときに上の枠線と重なるため）
    y_lo, y_hi = ax.get_ylim()
    y_top = max(y_hi, ci_high) + (max(ci_high, max(all_vals)) - min(hist_vals)) * 0.25
    ax.set_ylim(y_lo, y_top)

    for yr, val in zip(hist_years, hist_vals):
        ax.annotate(f"{val:.2f}億", (yr, val),
                    textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=8, color="steelblue")

    ax.annotate(
        f"予測: {pred_val:.2f}億\n（前年比 {pct_chg:+.2f}%）\n"
        f"CI [{ci_low:.2f}〜{ci_high:.2f}億]",
        xy=(year, pred_val),
        xytext=(year - 0.6, y_top - (y_top - y_lo) * 0.03),
        ha="center", va="top", fontsize=9, color="coral", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),   # 境界の点線が文字に重ならないように
        arrowprops=dict(arrowstyle="-", color="coral", lw=1.0),
    )

    # 実績と予測の境界線
    boundary = (hist_years[-1] + year) / 2
    ax.axvline(boundary, color="gray", linestyle=":", linewidth=1.2)
    ax.text(boundary - 0.05, ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else min(all_vals) * 0.98,
            "← 実績", ha="right", fontsize=9, color="gray")
    ax.text(boundary + 0.05, ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else min(all_vals) * 0.98,
            "予測 →", ha="left",  fontsize=9, color="gray")

    ax.set_xticks(all_years)
    ax.set_xlabel("年度", fontsize=11)
    ax.set_ylabel("住民税課税合計（億円）", fontsize=11)
    ax.set_title(f"住民税課税合計 推移（2020〜{year}年度）", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}億"))
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.4)
    _save_fig(f"fig7_税収推移と予測_{year}.png", show)


def fig8_walkforward_report(yearly_df: pd.DataFrame, val_df: pd.DataFrame | None, show: bool):
    """ウォークフォワード検証レポート: フォールド別精度テーブル + 誤差率棒グラフ"""
    if not os.path.exists(WF_PATH):
        print(f"  {WF_PATH} なし → Fig8 スキップ")
        print("  ヒント: python 04_model_train.py --walkforward または --retrain-all で生成")
        return

    wf_df = pd.read_csv(WF_PATH, encoding="utf-8-sig")

    # 04out_model_config.json から検証モードと最終訓練年度を取得
    mode              = "不明"
    final_train_label = ""
    if os.path.exists(MC_PATH):
        with open(MC_PATH, encoding="utf-8") as f:
            mc = json.load(f)
        mode        = mc.get("validation_mode", "不明")
        train_years = mc.get("train_years", [])
        final_train_label = f"{train_years[0]}〜{train_years[-1]}年" if len(train_years) >= 2 else str(train_years)

    # ── サマリー統計 ────────────────────────────────────────────────────────────
    avg_err  = wf_df["agg_error_pct"].mean()
    std_err  = wf_df["agg_error_pct"].std()
    stable_ok = std_err < WF_STABLE_STD_MAX
    bias_ok   = abs(avg_err) < WF_BIAS_ABS_MAX

    if bias_ok:
        bias_detail = f"平均誤差 {avg_err:+.2f}%（±{WF_BIAS_ABS_MAX:g}%以内）"
    elif avg_err > 0:
        bias_detail = f"過大予測傾向  平均 {avg_err:+.2f}%"
    else:
        bias_detail = f"過小予測傾向  平均 {avg_err:+.2f}%"

    # ── レイアウト: 左60% テーブル / 右40% 棒グラフ ─────────────────────────────
    fig, axes = plt.subplots(
        1, 2, figsize=(16, 6.5),
        gridspec_kw={"width_ratios": [1.5, 1]},
    )
    fig.suptitle(
        f"ウォークフォワード検証レポート  [{mode}モード  /  最終訓練年度: {final_train_label}]",
        fontsize=12, fontweight="bold",
    )

    # ── 左: フォールド別精度テーブル ─────────────────────────────────────────────
    ax = axes[0]
    ax.axis("off")

    rows_data    = []
    last_fold_row = 0
    for i, r in wf_df.iterrows():
        parts      = r["train_years"].split("|")
        # 短縮ラベル: "2020〜2021 → 2022" (train=/test= 不要)
        fold_label = f"{parts[0]}〜{parts[-1]}  →  {int(r['test_year'])}"
        rows_data.append([
            fold_label,
            f"{r['actual_oku']:.2f}",
            f"{r['pred_oku']:.2f}",
            f"{r['agg_error_pct']:+.2f}%",
            f"{r['individual_mape']:.1f}%",
        ])
        last_fold_row = i + 1  # ヘッダー=0 なので 1-indexed

    rows_data.append(["平均",    "—", "—", f"{avg_err:+.2f}%", "—"])
    rows_data.append(["標準偏差", "—", "—", f"{std_err:.2f}%",  "—"])
    n_rows = len(rows_data)

    tbl = ax.table(
        cellText=rows_data,
        colLabels=["フォールド", "実測(億円)", "予測(億円)", "誤差率(%)", "個人MAPE(%)"],
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.auto_set_column_width(col=list(range(5)))  # テキスト量に合わせて列幅を自動調整
    tbl.scale(1.0, 2.2)                            # 縦方向のみ拡大（横は auto に任せる）

    for j in range(5):  # ヘッダー
        tbl[(0, j)].set_facecolor("#2c5f8a")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    for j in range(5):  # 最終フォールド（テスト年）を水色ハイライト
        tbl[(last_fold_row, j)].set_facecolor("#ddeeff")
    for j in range(5):  # サマリー行をグレー
        tbl[(n_rows - 1, j)].set_facecolor("#f0f0f0")
        tbl[(n_rows,     j)].set_facecolor("#f0f0f0")

    ax.set_title("フォールド別精度一覧  （水色 = テスト年）",
                 fontsize=10, pad=8)

    # 判定テキストをテーブルの下に配置
    ok  = lambda f: "✓" if f else "✗"
    clr = lambda f: "#2e7d32" if f else "#c62828"
    judgments = [
        (f"安定性  {ok(stable_ok)}  標準偏差 {std_err:.2f}%（目標 <{WF_STABLE_STD_MAX:g}%）",    clr(stable_ok)),
        (f"バイアス  {ok(bias_ok)}  {bias_detail}",                            clr(bias_ok)),
    ]
    for idx, (text, color) in enumerate(judgments):
        ax.text(
            0.03, 0.13 - idx * 0.065, text,
            transform=ax.transAxes, fontsize=9,
            color=color, fontweight="bold",
            verticalalignment="top", clip_on=False,
        )

    # ── 右: フォールド別誤差率棒グラフ ───────────────────────────────────────────
    ax2        = axes[1]
    x          = range(len(wf_df))
    parts_list = [r["train_years"].split("|") for _, r in wf_df.iterrows()]
    xlabels    = [
        f"→{int(r['test_year'])}\n({p[0]}〜{p[-1]})"
        for (_, r), p in zip(wf_df.iterrows(), parts_list)
    ]
    colors = ["#C44E52" if abs(v) > WF_BIAS_ABS_MAX else "#4C72B0" for v in wf_df["agg_error_pct"]]
    bars   = ax2.bar(x, wf_df["agg_error_pct"], color=colors, alpha=0.85)
    ax2.bar_label(bars, labels=[f"{v:+.2f}%" for v in wf_df["agg_error_pct"]],
                  padding=3, fontsize=9)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.axhspan(-WF_BIAS_ABS_MAX, WF_BIAS_ABS_MAX, alpha=0.12, color="green")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=9)
    ax2.set_ylabel("合算誤差率（%）")
    ax2.set_title(f"フォールド別 合算誤差率\n目標: ±{WF_BIAS_ABS_MAX:g}%以内")
    ax2.legend(handles=[
        Patch(facecolor="#4C72B0", alpha=0.85, label=f"誤差 ±{WF_BIAS_ABS_MAX:g}%以内"),
        Patch(facecolor="#C44E52", alpha=0.85, label=f"誤差 ±{WF_BIAS_ABS_MAX:g}%超"),
        Patch(facecolor="green",   alpha=0.2,  label=f"±{WF_BIAS_ABS_MAX:g}%帯"),
    ], fontsize=8)
    ax2.grid(axis="y", alpha=0.4)

    _save_fig("fig8_時系列検証_フォールド別精度.png", show, rect=[0, 0.0, 1, 0.95])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=PREDICT_YEAR)
    parser.add_argument("--show", action="store_true",
                        help="保存に加えて画面にも表示する（既定は保存のみ）")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    show = args.show
    print(f"=== 07: グラフ生成（{args.year}年度） ===\n")

    yearly_df = None
    val_df    = None

    if os.path.exists(YEARLY_PATH):
        print("Fig1: 年度別合算精度")
        yearly_df = pd.read_csv(YEARLY_PATH, encoding="utf-8-sig")
        fig1_yearly_accuracy(yearly_df, show)
    else:
        print(f"  {YEARLY_PATH} なし → Fig1 スキップ")

    if os.path.exists(VAL_PATH):
        print("Fig2: 誤差分布")
        val_df = pd.read_csv(VAL_PATH, encoding="utf-8-sig")
        fig2_error_distribution(val_df, show)
    else:
        print(f"  {VAL_PATH} なし → Fig2 スキップ")

    pred_path = f"data/05out_prediction_{args.year}.csv"
    pred_df   = None
    if os.path.exists(pred_path):
        print(f"Fig3: 年齢区分別内訳（{args.year}年）")
        pred_df = pd.read_csv(pred_path, encoding="utf-8-sig")
        fig3_age_breakdown(pred_df, args.year, show)
    else:
        print(f"  {pred_path} なし → Fig3 スキップ")

    print(f"Fig4: 補正前後比較（{args.year}年）")
    fig4_prediction_summary(args.year, show)

    print(f"Fig5: 補正あり・なしの比較（{args.year}年）")
    fig5_correction_comparison(args.year, show)

    if val_df is not None and yearly_df is not None:
        print("Fig6: 評価指標ダッシュボード")
        fig6_metrics_dashboard(val_df, yearly_df, show)
    else:
        print("  04out_val_result.csv / 04out_yearly_result.csv なし → Fig6 スキップ")

    if yearly_df is not None:
        print(f"Fig7: 税収時系列グラフ（〜{args.year}年）")
        fig7_tax_timeseries(yearly_df, args.year, show)
    else:
        print(f"  {YEARLY_PATH} なし → Fig7 スキップ")

    print("Fig8: ウォークフォワード検証レポート")
    fig8_walkforward_report(yearly_df, val_df, show)

    print(f"\n全グラフを {RESULTS_DIR}/ に保存しました。")


if __name__ == "__main__":
    main()
