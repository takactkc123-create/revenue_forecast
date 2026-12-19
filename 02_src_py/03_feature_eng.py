"""
03_feature_eng.py
=================
個人住民税予測モデル - Step3: 特徴量エンジニアリング

元データから、合計所得・控除率・前年の値などの特徴量を作る。
特徴量ごとに外して効果を確かめた結果は、03_notebooks/03_feature_eng.ipynb にある。

【実行例】
  uv run python 02_src_py/03_feature_eng.py
  uv run python 02_src_py/03_feature_eng.py --file data/01out_individual_raw.csv

【入力】
  data/01out_individual_raw.csv       ← 01 の出力、または実データ

【出力】
  data/03out_individual_prepared.csv  特徴量を加えたデータ（04・05 が読む）
  data/03out_individual_summary.csv   年度別の税額の合計
"""

import argparse
import os
import numpy as np
import pandas as pd

# 02_src_py/ の中から実行したときも、data/ などの相対パスが通るようにルートへ移る
if os.path.basename(os.getcwd()) == "02_src_py":
    os.chdir("..")

from tax_reform import (
    compute_basic_deduction,
    estimate_furusato_resident_deduction,
)
from config import (
    RAW_DATA_PATH, PREPARED_DATA_PATH, SUMMARY_PATH,
    FURUSATO_PARAMS, AGE_MAP, AGE_BINS, ALL_INCOME_COLS,
    RAW_FEATURE_COLS, GENERATED_FEATURE_COLS,
    DEDUCTION_COLS, LEAK_COLS,
)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """特徴量を作って加える（作る列は config の GENERATED_FEATURE_COLS）"""
    df = df.sort_values(["仮ID", "年度"]).reset_index(drop=True)
    before_cols = set(df.columns)   # 作った列を最後に確かめるために残す

    # ── リーク列の除外 ──────────────────────────────────────────────────────────
    # 税額の内訳は、合計すると年税額（目的変数）になるため使わない
    df = df.drop(columns=[c for c in LEAK_COLS if c in df.columns])

    # ── 合計所得 ────────────────────────────────────────────────────────────────
    # 非課税や控除の判定の基準になる金額。木モデルは足し算が苦手なため、合計した列を渡す
    inc_cols = [c for c in ALL_INCOME_COLS if c in df.columns]
    df["総所得金額等"] = df[inc_cols].sum(axis=1)

    # ── 所得種別フラグ ──────────────────────────────────────────────────────────
    # 所得の種類ごとに税額の決まり方が違うと考えて作った。ダミーデータでは効果がほぼないが、実データで確かめるまで残す
    salary_base = (
        df["給与収入"]
        if "給与収入" in df.columns
        else df["給与所得"]
    )
    df["給与所得有無"]   = (salary_base > 0).astype(int)
    df["事業所得有無"] = (df.get("事業所得_営業等", 0) > 0).astype(int)
    df["年金所得有無"]  = (df.get("雑所得_公的年金等",  0) > 0).astype(int)
    df["不動産所得有無"] = (df.get("不動産所得", 0) > 0).astype(int)
    df["配当所得有無"] = (df.get("配当所得", 0) > 0).astype(int)
    sep_cols = [c for c in ALL_INCOME_COLS if c.startswith("分離_") and c in df.columns]
    df["分離所得有無"] = (df[sep_cols].sum(axis=1) > 0).astype(int) if sep_cols else 0

    # ── 基礎控除（列がなければ自動計算）────────────────────────────────────────
    if "基礎控除" not in df.columns:
        df["基礎控除"] = (
            compute_basic_deduction(df["総所得金額等"].values)
            .round(0).astype(int)
        )

    # ── 所得控除の合計 ──────────────────────────────────────────────────────────
    # 合計所得と同じ理由で、合計した列を渡す
    df["差引所得控除合計"] = sum(
        df[c] if c in df.columns else pd.Series(0, index=df.index)
        for c in DEDUCTION_COLS
    )

    # ── 税額控除（列がなければ概算補完）────────────────────────────────────────
    if "寄附金税額控除" not in df.columns:
        df["寄附金税額控除"] = estimate_furusato_resident_deduction(
            df["課税標準額"].values,
            donation_rate=FURUSATO_PARAMS["donation_rate"],
            one_stop_ratio=FURUSATO_PARAMS["one_stop_ratio"],
        ).astype(int)
    if "住宅借入金特別控除" not in df.columns:
        df["住宅借入金特別控除"] = 0

    # ── 比率特徴量 ──────────────────────────────────────────────────────────────
    # 所得の大きさが違う人どうしでも、控除の厚さを同じ尺度で比べられるようにする
    safe_total = df["総所得金額等"].replace(0, np.nan)
    df["所得控除率"]  = (df["差引所得控除合計"]    / safe_total).fillna(0).clip(0, 1)
    df["課税標準率"] = (df["課税標準額"]  / safe_total).fillna(0).clip(0, 1)

    # ── 年齢区分の番号 ──────────────────────────────────────────────────────────
    # 区分の順番（若い → 高齢）を保って数値にする。年齢の列がなければ、年齢区分のラベルから変換する
    if "年齢" in df.columns:
        age_col = "年齢"
        codes   = pd.cut(df["年齢"], bins=AGE_BINS, labels=list(AGE_MAP.values()), right=False)
    else:
        age_col = "年齢区分"
        codes   = df["年齢区分"].map(AGE_MAP)
    unknown = codes.isna()
    if unknown.any():
        raise ValueError(f"{age_col}に、config の AGE_RANGE_BY_GROUP で区分できない値があります"
                         f"（{int(unknown.sum()):,}件）: {df.loc[unknown, age_col].unique()[:10].tolist()}")
    df["年齢区分番号"] = codes.astype(int)

    # ── 前年の値 ────────────────────────────────────────────────────────────────
    # 前年の行がない人（最初の年の全員・転入・新規課税）は欠損のまま残し、継続者フラグで区別する。
    # ダミーデータでは外した方が少し精度が上がるが、当年の申告が不完全なことのある実データに備えて残す
    prev = df[df["年度"] < df["年度"].max()][
        ["仮ID", "年度", "総所得金額等", "年税額", "課税標準額"]
    ].copy()
    prev["年度"] = prev["年度"] + 1
    prev.columns = [
        "仮ID", "年度",
        "前年_総所得金額等", "前年_年税額", "前年_課税標準額",
    ]
    df = df.merge(prev, on=["仮ID", "年度"], how="left")

    df["総所得金額等_前年差"] = (df["総所得金額等"] - df["前年_総所得金額等"])
    df["継続者フラグ"]     = df["前年_総所得金額等"].notna().astype(int)

    # ── 作った列の確認 ──────────────────────────────────────────────────────────
    # 一覧とずれていても 04 は止まらず、特徴量が欠けたまま学習するため、ここで止める。
    # 基礎控除など、元データになければ補う列は RAW_FEATURE_COLS にあるので除いて比べる
    not_created = [c for c in GENERATED_FEATURE_COLS if c not in df.columns]
    unlisted = sorted(set(df.columns) - before_cols - set(GENERATED_FEATURE_COLS) - set(RAW_FEATURE_COLS))
    if not_created:
        raise ValueError(f"config.py の GENERATED_FEATURE_COLS にあるのに03で作っていない列: {not_created}")
    if unlisted:
        raise ValueError(f"03で作ったのに config.py の GENERATED_FEATURE_COLS に書いていない列: {unlisted}")

    return df


def main():
    """元データを読み、特徴量を加えて保存する"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=RAW_DATA_PATH,
                        help=f"入力CSVパス（デフォルト: {RAW_DATA_PATH}）")
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    print("=== 03: 特徴量エンジニアリング ===\n")

    print(f"読込: {args.file}")
    df_raw = pd.read_csv(args.file, encoding="utf-8-sig")
    print(f"  {len(df_raw):,} 件 / {df_raw['年度'].nunique()} 年分\n")

    print("── 年度別レコード数（前処理前） ──")
    print(df_raw.groupby("年度")["年税額"].agg(
        件数="count",
        税額合計_億円=lambda x: round(x.sum() / 1e8, 2),
        一人あたり平均_万円=lambda x: round(x.mean() / 1e4, 1),
    ).to_string())

    print("\n前処理・特徴量生成中...")
    df_prep = preprocess(df_raw)
    print(f"  完了: {len(df_prep.columns)} 列")

    df_prep.to_csv(PREPARED_DATA_PATH, index=False, encoding="utf-8-sig")
    print(f"\n→ {PREPARED_DATA_PATH} に保存 ({len(df_prep):,} 件)")

    summary = df_raw.groupby("年度")["年税額"].sum().reset_index()
    summary.columns = ["年度", "tax_total"]
    summary["tax_total_oku"] = (summary["tax_total"] / 1e8).round(2)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    print(f"→ {SUMMARY_PATH} に年度別集計を保存")
    print("\n次: python 04_model_train.py")


if __name__ == "__main__":
    main()
