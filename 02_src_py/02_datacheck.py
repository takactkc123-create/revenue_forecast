"""
02_datacheck.py
===============
個人住民税予測モデル - Step2: データ確認

元データの分布・相関・年度ごとの推移を図にし、04_datacheck/ に保存する（モデルの学習や予測には使わない）。
図から読み取れることは、03_notebooks/02_datacheck.ipynb の各図の「考察」にある。

【グラフ一覧】
  fig0. 課税・非課税の人数
  fig1. 収入と税額のヒストグラム
  fig2. 年税額との相関（上位10・下位10）
  fig3. 収入と税額の箱ひげ図（年齢区分・性別）
  fig4. 給与収入と給与所得の推移
  fig5. 事業・不動産・分離課税の所得の推移
  fig6. 収入と税額の散布図（性別）
  fig7. 収入・課税標準額と税額控除の散布図（所得税率の区分）
  fig8. 定額減税の影響

【実行例】
  uv run python 02_src_py/02_datacheck.py

【入力】
  data/01out_individual_raw.csv  ← 01 の出力、または実データ
"""

# %%
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib_fontja
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# 02_src_py/ の中から実行したときも、data/ などの相対パスが通るようにルートへ移る
if os.path.basename(os.getcwd()) == "02_src_py":
    os.chdir("..")

from tax_reform import compute_income_tax_rate
from config import ALL_INCOME_COLS, RAW_DATA_PATH, LEAK_COLS

print("Python version:", sys.version)


# %%
df = pd.read_csv(RAW_DATA_PATH, encoding="utf-8-sig")
df.head()
print(df.columns)
print(df.dtypes)
print(f"読込完了: {len(df):,} 件 / {df['年度'].nunique()} 年分")

print(df['性別'].unique(), df['年齢区分'].unique())

SAVE_DIR = "04_datacheck"


def _year_axes(n_years: int, cell_size: tuple = (4, 3), n_cols: int = 3, **kwargs):
    """年度ごとの図の枠を作る（横に n_cols 個。行数は年数に合わせ、余った枠は消す）"""
    n_rows = -(-n_years // n_cols)   # 切り上げ
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(cell_size[0] * n_cols, cell_size[1] * n_rows), **kwargs)
    axes = np.atleast_1d(axes).flatten()
    for ax in axes[n_years:]:
        ax.set_visible(False)
    return fig, axes


# %%
def plot_taxable_ratio_by_year(df, show: bool = False):
    """fig0: 課税（年税額が0円でない）・非課税（0円）の人数を、年度別の棒グラフで比べる"""
    years = sorted(df["年度"].unique())
    fig, axes = _year_axes(len(years))

    for i, year in enumerate(years):
        df_year = df[df["年度"] == year]
        counts = [
            (df_year["年税額"] == 0).sum(),
            (df_year["年税額"] != 0).sum(),
        ]
        # 人数の表示が枠と重ならないように、上に15%の余白を取る
        axes[i].bar(["非課税", "課税"], counts, color=["#9e9e9e", "#1f77b4"])
        axes[i].set_ylim(0, max(counts) * 1.15)
        axes[i].set_title(f"{year}年度")
        axes[i].set_ylabel("人数")
        for j, c in enumerate(counts):
            axes[i].text(j, c, f"{c:,}", ha="center", va="bottom")

    fig.suptitle("課税・非課税分布（年度別人数）")

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "fig0_課税・非課税分布.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


# %%
def plot_hist_by_year(df, col, show: bool = False):
    """fig1: 列 col のヒストグラムを年度別に描く（0円の人は除く）"""
    years = sorted(df["年度"].unique())
    fig, axes = _year_axes(len(years))

    for i, year in enumerate(years):
        df_year = df[(df["年度"] == year) & (df[col] > 0)]
        axes[i].hist(df_year[col], bins=50)
        axes[i].set_title(f"{year}年度")
        axes[i].set_xlabel(f"{col}")
        axes[i].set_ylabel("人数")

    fig.suptitle(f"{col} ヒストグラム")

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, f"fig1_{col}_ヒストグラム.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


# %%
def plot_heatmap_TopBottom10(df, figsize=(10, 10), cmap='coolwarm', annot=True, show: bool = False):
    """fig2: 年税額との相関が高い10列・低い10列を表示する"""
    # 税額の内訳と課税標準額は、年税額と相関が高いのは当然なので除く
    corr = (
        df.drop(columns=[c for c in LEAK_COLS if c in df.columns])
        .corr(numeric_only=True)["年税額"]
        .drop(["年税額", "仮ID", "年度", "課税標準額"])
        .sort_values(ascending=False)
    )
    corr_top_bottom = pd.concat([corr.head(10), corr.tail(10)])

    plt.figure(figsize=figsize)
    sns.heatmap(corr_top_bottom.to_frame(), annot=annot, fmt=".2f", cmap=cmap,
                center=0, linewidths=0.5, cbar=False)
    plt.title("Feature Correlation with Target:Top10 & Bottom10", fontsize=10, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "fig2_年税額との相関_上位10下位10.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


# %%
def _age_order(df):
    """年齢区分を若い順に並べて返す（"90over" や "80以上" も最後に来る）"""
    return sorted(
        df["年齢区分"].unique(),
        key=lambda x: int(x.replace("以上", "").replace("over", "").split("-")[0])
    )


GENDER_COLORS = {0: "#1f77b4", 1: "#e84393"}
GENDER_LABELS = {0: "男性", 1: "女性"}


def boxplot_by_category(df, value_col, category, show: bool = False):
    """fig3: value_col の箱ひげ図を、category（"年齢区分"・"性別"・"both"）で分けて描く（0円の人は除く）"""

    df_nonzero = df[df[value_col] > 0].copy()

    if category == "年齢区分":
        plt.figure(figsize=(14, 5))
        sns.boxplot(
            data=df_nonzero,
            x="年齢区分",
            y=value_col,
            order=_age_order(df_nonzero),
            showfliers=False
        )
        plt.xticks(rotation=45)
        plt.title(f"{value_col}　年齢区分別")
        plt.tight_layout()
        path = os.path.join(SAVE_DIR, f"fig3_{value_col}_年齢区分別_箱ひげ図.png")
        plt.savefig(path, dpi=150)
        print(f"  → {path}")
        if show:
            plt.show()
        plt.close()

    elif category == "性別":
        plt.figure(figsize=(6, 5))
        sns.boxplot(
            data=df_nonzero,
            x="性別",
            y=value_col,
            hue="性別",
            palette=GENDER_COLORS,
            legend=False,
            showfliers=False
        )
        plt.title(f"{value_col}　性別")
        plt.tight_layout()
        path = os.path.join(SAVE_DIR, f"fig3_{value_col}_性別_箱ひげ図.png")
        plt.savefig(path, dpi=150)
        print(f"  → {path}")
        if show:
            plt.show()
        plt.close()

    elif category == "both":
        plt.figure(figsize=(16, 5))
        sns.boxplot(
            data=df_nonzero,
            x="年齢区分",
            y=value_col,
            order=_age_order(df_nonzero),
            hue="性別",
            palette=GENDER_COLORS,
            showfliers=False
        )
        plt.xticks(rotation=45)
        plt.title(f"{value_col}　年齢区分×性別")
        handles, _ = plt.gca().get_legend_handles_labels()
        plt.legend(handles=handles, labels=[GENDER_LABELS[0], GENDER_LABELS[1]], title="性別")
        plt.tight_layout()
        path = os.path.join(SAVE_DIR, f"fig3_{value_col}_年齢区分×性別_箱ひげ図.png")
        plt.savefig(path, dpi=150)
        print(f"  → {path}")
        if show:
            plt.show()
        plt.close()

    else:
        print("categoryは '年齢区分' / '性別' / 'both' のいずれかを指定してください")


# %%
def plot_salary_income_yearly(df, gross_col="給与収入", net_col="給与所得",
                              show: bool = False):
    """fig4: 給与収入と給与所得を年度別に並べる（左は合計、右は平均）"""
    df_long = df.melt(
        id_vars=["年度"],
        value_vars=[gross_col, net_col],
        var_name="種別", value_name="金額",
    )
    df_long["種別"] = df_long["種別"].map({gross_col: "給与収入", net_col: "給与所得"})

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    for ax, estimator, label_agg in zip(axes, [np.sum, np.mean], ["合計", "平均"]):
        sns.barplot(
            data=df_long,
            x="年度", y="金額", hue="種別",
            estimator=estimator,
            seed=42,   # 誤差バー（95%信頼区間）は乱数で求めるため、固定しないと実行ごとに変わる
            ax=ax,
        )
        ax.set_title(f"給与収入・給与所得の年度推移（{label_agg}）")
        ax.set_xlabel("年度")
        ax.set_ylabel(f"金額（円・{label_agg}）")

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "fig4_給与収入と給与所得_年度推移.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


# %%
def plot_income_total_by_year(df, cols=("事業所得_営業等", "不動産所得"), include_sep: bool = True,
                              show: bool = False):
    """fig5: 所得の種類ごとの合計（億円）の推移を描く（include_sep なら「分離_」で始まる列の合計も加える）"""
    cols = list(cols)
    yearly = df.groupby("年度")[cols].sum() / 1e8
    if include_sep:
        sep_cols = [c for c in df.columns if c.startswith("分離_")]
        yearly["分離課税所得（合計）"] = df.groupby("年度")[sep_cols].sum().sum(axis=1) / 1e8

    fig, ax = plt.subplots(figsize=(9, 5))
    for col in yearly.columns:
        ax.plot(yearly.index, yearly[col], marker="o", linewidth=2, label=col)
        for yr, v in yearly[col].items():
            ax.annotate(f"{v:.1f}億", (yr, v), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(yearly.index)
    ax.set_ylim(0, yearly.values.max() * 1.15)
    ax.set_xlabel("年度")
    ax.set_ylabel("所得合計（億円）")
    ax.set_title("・".join(yearly.columns) + "　所得合計の年度推移")
    ax.grid(axis="y", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "fig5_事業所得_不動産所得_分離課税_年度推移.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


# %%
def plot_scatter_by_year(df, x_col, y_col, show: bool = False):
    """fig6: x_col と y_col の散布図を、性別で色分けして年度別に描く（0円の人は除く）"""

    years = sorted(df["年度"].unique())
    fig, axes = _year_axes(len(years))

    for i, year in enumerate(years):
        df_year = df[(df["年度"] == year) & (df[x_col] > 0) & (df[y_col] > 0)]

        for gender, color in GENDER_COLORS.items():
            label = GENDER_LABELS[gender]
            df_gender = df_year[df_year["性別"] == gender]
            axes[i].scatter(
                df_gender[x_col],
                df_gender[y_col],
                alpha=0.5,
                c=color,
                label=label
            )

        axes[i].set_title(f"{year}年度")
        axes[i].set_xlabel(x_col)
        axes[i].set_ylabel(y_col)
        axes[i].legend(title="性別", loc="upper left")
    fig.suptitle(f"年度　{x_col} vs {y_col}")
    plt.tight_layout()
    path = os.path.join(SAVE_DIR, f"fig6_散布図_{x_col}と{y_col}.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


# %%
# 復興特別所得税（2.1%）を含む所得税率 → 区分の名前
_TAX_RATE_LABELS = {
    0.05105: "5%",
    0.10210: "10%",
    0.20420: "20%",
    0.23483: "23%",
    0.33693: "33%",
    0.40840: "40%",
    0.45945: "45%",
}
_TAX_BRACKET_ORDER = ["5%", "10%", "20%", "23%", "33%", "40%", "45%"]


def _income_tax_bracket_label(taxable_income):
    """課税標準額から、所得税率の区分の名前（"5%"〜"45%"）を求める"""
    rate = compute_income_tax_rate(np.asarray(taxable_income, dtype=float))
    return np.array([_TAX_RATE_LABELS.get(round(r, 5), "?") for r in rate])


def plot_scatter_by_tax_bracket(df, x_col, y_col, show: bool = False):
    """fig7: x_col と y_col の散布図を、所得税率の区分で色分けして年度別に描く（0円の人は除く）"""
    years  = sorted(df["年度"].unique())
    colors = plt.cm.viridis(np.linspace(0, 1, len(_TAX_BRACKET_ORDER)))

    fig, axes = _year_axes(len(years))

    for i, year in enumerate(years):
        df_year = df[(df["年度"] == year) & (df[x_col] > 0) & (df[y_col] > 0)].copy()
        df_year["tax_bracket"] = _income_tax_bracket_label(df_year["課税標準額"])

        for bracket, color in zip(_TAX_BRACKET_ORDER, colors):
            df_b = df_year[df_year["tax_bracket"] == bracket]
            if df_b.empty:
                continue
            axes[i].scatter(
                df_b[x_col], df_b[y_col],
                alpha=0.3, s=6, c=[color],
                label=bracket if i == 0 else None
            )

        axes[i].set_title(f"{year}年度", fontsize=9)
        axes[i].set_xlabel(x_col, fontsize=8)
        axes[i].set_ylabel(y_col, fontsize=8)

    fig.suptitle(f"{x_col} vs {y_col}（所得税率区分別）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="所得税率区分", loc="upper right", fontsize=7)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(SAVE_DIR, f"fig7_散布図_{x_col}と{y_col}.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


# %%
def mock_teigaku_reduction(df, amount_per_person=10_000):
    """fig8 で使う、定額減税額と、それを足す前（減税後）の年税額の列を仮の値で作る（ダミーデータには減税の列がないため）

    2024年度: 本人1万円＋扶養親族1人につき1万円
    2025年度: 合計所得1,000万円超〜1,805万円以下で、同一生計配偶者がいる人に1万円
              （2024年度に対象外だった配偶者の分。配偶者の列がないため、配偶者控除 > 0 で代用する）
    """
    df = df.copy()
    taxed = df["年税額"] > 0
    reduction = pd.Series(0, index=df.index)

    t24 = (df["年度"] == 2024) & taxed
    reduction.loc[t24] = amount_per_person * (1 + df.loc[t24, "扶養人数"])

    income_total = df[[c for c in ALL_INCOME_COLS if c in df.columns]].sum(axis=1)
    t25 = ((df["年度"] == 2025) & taxed
           & (income_total > 10_000_000) & (income_total <= 18_050_000)
           & (df["配偶者控除"] > 0))
    reduction.loc[t25] = amount_per_person

    reduction = np.minimum(reduction, df["年税額"])  # 減税は税額まで

    df["定額減税額"] = reduction
    df["定額減税前_年税額"] = df["年税額"] - reduction
    return df


def plot_teigaku_reduction_by_year(df, before_col="定額減税前_年税額",
                                    reduction_col="定額減税額",
                                    show: bool = False):
    """fig8_1: 年度別の税額合計を、減税後の税額と減税額の積み上げで描く（合計が、減税がない場合の税額）"""
    yearly = df.groupby("年度")[[before_col, reduction_col]].sum() / 1e8
    years = yearly.index.tolist()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(years, yearly[before_col], label="年税額（減税額足す前）", color="#1f77b4")
    ax.bar(years, yearly[reduction_col], bottom=yearly[before_col],
           label="定額減税控除額", color="#e84393")

    for yr in years:
        total = yearly.loc[yr, before_col] + yearly.loc[yr, reduction_col]
        ax.text(yr, total, f"{total:.1f}億円", ha="center", va="bottom")

    ax.set_xlabel("年度")
    ax.set_ylabel("税額合計（億円）")
    ax.set_title("定額減税の影響（年度別税額推移）")
    ax.set_xticks(years)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "fig8_1_定額減税_年度別.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


def plot_teigaku_reduction_by_age_gender(df, before_col="定額減税前_年税額",
                                          reduction_col="定額減税額", agg="sum",
                                          show: bool = False):
    """fig8_2: fig8_1 と同じ積み上げを、年度ごとに年齢区分×性別で描く（agg は "sum" か "mean"）"""
    years     = sorted(df["年度"].unique())
    age_order = _age_order(df)
    x         = np.arange(len(age_order))
    width     = 0.35

    gender_settings = [(0, "#1f77b4", "男性"), (1, "#e84393", "女性")]

    # 年度どうしを比べられるように、y軸の範囲をそろえる
    fig, axes = _year_axes(len(years), cell_size=(5, 3), sharey=True)

    for i, year in enumerate(years):
        ax      = axes[i]
        df_year = df[df["年度"] == year]

        for gi, (gender, color, label) in enumerate(gender_settings):
            grouped = (
                df_year[df_year["性別"] == gender]
                .groupby("年齢区分")[[before_col, reduction_col]]
                .agg(agg)
                .reindex(age_order)
                .fillna(0)
            )
            offset = (gi - 0.5) * width
            ax.bar(x + offset, grouped[before_col], width, color=color, alpha=0.9,
                   label=f"{label}（減税後）" if i == 0 else None)
            ax.bar(x + offset, grouped[reduction_col], width, bottom=grouped[before_col],
                   color=color, alpha=0.4, hatch="//",
                   label=f"{label}（定額減税）" if i == 0 else None)

        ax.set_title(f"{year}年度", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(age_order, rotation=45, fontsize=6)
        ax.tick_params(axis="y", labelsize=7)

    label_agg = "合計" if agg == "sum" else "平均"
    fig.supylabel(f"税額{label_agg}（円）", fontsize=9)
    fig.suptitle(f"定額減税の影響（年齢区分×性別・{label_agg}）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=7, ncol=2)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(SAVE_DIR, f"fig8_2_定額減税_年齢区分×性別_{label_agg}.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


def plot_teigaku_reduction_yearly_by_age(df, before_col="定額減税前_年税額",
                                          reduction_col="定額減税額", agg="sum",
                                          show: bool = False):
    """fig8_3: fig8_1 と同じ積み上げの推移を、年齢区分ごとに性別で分けて描く（agg は "sum" か "mean"）"""
    years     = sorted(df["年度"].unique())
    age_order = _age_order(df)
    x         = np.arange(len(years))
    width     = 0.35

    gender_settings = [(0, "#1f77b4", "男性"), (1, "#e84393", "女性")]

    n_cols = 5
    n_rows = -(-len(age_order) // n_cols)  # 切り上げ

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2 * n_rows), sharey=True)
    axes = axes.flatten()

    for i, age_group in enumerate(age_order):
        ax     = axes[i]
        df_age = df[df["年齢区分"] == age_group]

        for gi, (gender, color, label) in enumerate(gender_settings):
            grouped = (
                df_age[df_age["性別"] == gender]
                .groupby("年度")[[before_col, reduction_col]]
                .agg(agg)
                .reindex(years)
                .fillna(0)
            )
            offset = (gi - 0.5) * width
            ax.bar(x + offset, grouped[before_col], width, color=color, alpha=0.9,
                   label=f"{label}（減税後）" if i == 0 else None)
            ax.bar(x + offset, grouped[reduction_col], width, bottom=grouped[before_col],
                   color=color, alpha=0.4, hatch="//",
                   label=f"{label}（定額減税）" if i == 0 else None)

        ax.set_title(age_group, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(years, fontsize=6)
        ax.set_xlabel("年度", fontsize=7)
        ax.tick_params(axis="y", labelsize=7)

    for j in range(len(age_order), len(axes)):
        axes[j].set_visible(False)

    label_agg = "合計" if agg == "sum" else "平均"
    fig.supylabel(f"税額{label_agg}（円）", fontsize=9)
    fig.suptitle(f"定額減税の影響（年齢区分別・{label_agg}）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=7, ncol=2)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(SAVE_DIR, f"fig8_3_定額減税_年齢区分別推移_{label_agg}.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()


def main():
    """すべての図を作って保存する"""
    plot_taxable_ratio_by_year(df)

    plot_hist_by_year(df, "給与収入")
    plot_hist_by_year(df, "雑収入_公的年金等")
    plot_hist_by_year(df, "年税額")

    plot_heatmap_TopBottom10(df)

    boxplot_by_category(df, "給与収入", "both")
    boxplot_by_category(df, "雑収入_公的年金等", "both")
    boxplot_by_category(df, "年税額", "both")

    plot_salary_income_yearly(df)

    plot_income_total_by_year(df)

    plot_scatter_by_year(df, "給与収入", "年税額")
    plot_scatter_by_year(df, "雑収入_公的年金等", "年税額")

    plot_scatter_by_tax_bracket(df, "給与収入", "寄附金税額控除")
    plot_scatter_by_tax_bracket(df, "給与収入", "住宅借入金特別控除")
    plot_scatter_by_tax_bracket(df, "課税標準額", "寄附金税額控除")
    plot_scatter_by_tax_bracket(df, "課税標準額", "住宅借入金特別控除")

    df_mock_teigaku = mock_teigaku_reduction(df)
    plot_teigaku_reduction_by_year(df_mock_teigaku)
    plot_teigaku_reduction_by_age_gender(df_mock_teigaku, agg="sum")
    plot_teigaku_reduction_by_age_gender(df_mock_teigaku, agg="mean")
    plot_teigaku_reduction_yearly_by_age(df_mock_teigaku, agg="sum")
    plot_teigaku_reduction_yearly_by_age(df_mock_teigaku, agg="mean")

    print("Finished all plots")


if __name__ == "__main__":
    main()
