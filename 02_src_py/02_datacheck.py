# %%
# ライブラリインポート
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib_fontja
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# data/ 等の相対パスはカレントディレクトリ基準のため、02_src_py/ の中から実行した場合は
# プロジェクトルートへ戻す（2026-09-17追加）。ルートから実行した場合は何もしない。
# import は sys.path（スクリプトの置き場所）を見るため、chdir しても config / tax_reform は読める。
if os.path.basename(os.getcwd()) == "02_src_py":
    os.chdir("..")

from tax_reform import compute_income_tax_rate
from config import ALL_INCOME_COLS, RAW_DATA_PATH, LEAK_COLS

print("Python version:", sys.version)



# %%

# データ読み込み
df = pd.read_csv(RAW_DATA_PATH, encoding="utf-8-sig")
df.head()
print(df.columns)
print(df.dtypes)
print(f"読込完了: {len(df):,} 件 / {df['年度'].nunique()} 年分")

print(df['性別'].unique(), df['年齢区分'].unique())
# %%
''''
# 5歳区分を作成
bins = list(range(0, 105, 5))
labels = [f"{i}~{i+4}" for i in range(0, 100, 5)]
df["年齢区分"] = pd.cut(df["年齢"], bins=bins, labels=labels, right=False)

'''
SAVE_DIR = "04_datacheck"


def _year_axes(n_years: int, cell_size: tuple = (4, 3), n_cols: int = 3, **kwargs):
    """年ごとの小さな図の枠を作る（列は n_cols、行は年数から切り上げ。余った枠は消す。2026-12-17追加）。
    6年分なら 2行×3列で、図の大きさは cell_size × (3, 2)（既定で (12, 6)）。7年分以上でも止まらず、5年分以下でも空の枠が残らない。"""
    n_rows = -(-n_years // n_cols)   # 切り上げ
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(cell_size[0] * n_cols, cell_size[1] * n_rows), **kwargs)
    axes = np.atleast_1d(axes).flatten()
    for ax in axes[n_years:]:
        ax.set_visible(False)
    return fig, axes



# %%
# --- fig0 : 課税・非課税分布（年度別） -------------------------------------
def plot_taxable_ratio_by_year(df, show: bool = False):
    """
    年税額 が 0円（非課税）か非0円（課税）かの人数を年度別に棒グラフで比較する。
    """
    years = sorted(df["年度"].unique())
    fig, axes = _year_axes(len(years))

    for i, year in enumerate(years):
        df_year = df[df["年度"] == year]
        counts = [
            (df_year["年税額"] == 0).sum(),
            (df_year["年税額"] != 0).sum(),
        ]
        # 非課税/課税を色分けし、数値ラベルが枠と重ならないよう上に15%の余白を取る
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
# --- fig1 : histgram -------------------------------------------------------------------
def plot_hist_by_year(df, col,show: bool = False): # , xticks, xlabels
    """
    col     : 列名（例："税額"）
    xticks  : 目盛りの値リスト
    xlabels : 目盛りのラベルリスト"1000万"]）
    """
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

# --- fig2 : heatmap_TopBottom10（年税額との相関 上位10・下位10）
# 【目的】税額の内訳（均等割・所得割・控除不足額）と課税標準額を除いた上で、年税額との相関が高い／低い特徴量を確認する。
# 【考察】
#   - 寄付金控除がトップ: 税額控除（税額を算出してから控除するもの）の代表格であり、同じ税額控除の住宅借入金控除と
#     比べて利用者が多く、所得の大きさによる上限があることから、控除額が大きい人はその分税額も大きい傾向にある。
#   - 社会保険料控除が所得控除のうちトップ: 前年の所得金額から計算され、国民のほとんどが支払い対象であることから、
#     税収との相関が強い。
def plot_heatmap_TopBottom10(df, figsize=(10, 10), cmap='coolwarm',annot=True, show: bool = False):

    # config の LEAK_COLS（03_feature_eng と共通）の税額の内訳列を除外してから相関を取る。
    # 所得割・均等割は年税額の内訳そのもので相関が高いのは当然のため、表示しても情報にならない。
    corr = (
        df.drop(columns=[c for c in LEAK_COLS if c in df.columns])
        .corr(numeric_only=True)["年税額"]
        # 課税標準額は年税額の計算に直接使う値で相関が高いのは当然のため除外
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

# categorical columns
## 年齢区分の順序を定義(昇順)
def _age_order(df):
    """age_group の昇順リストを返す（"90over" / "80以上" も正しく最後に来る）"""
    # 年齢区分は 80-84/85-89/90over のため "over" 表記にも対応
    return sorted(
        df["年齢区分"].unique(),
        key=lambda x: int(x.replace("以上", "").replace("over", "").split("-")[0])
    )

# 性別カラー定義（男性=青, 女性=ピンク）。gender列のhue分けで共通利用する
GENDER_COLORS = {0: "#1f77b4", 1: "#e84393"}
GENDER_LABELS = {0: "男性", 1: "女性"}

# --- fig3 : boxplot
# 【考察】男性の給与収入が大きい傾向である。統計からダミー生成しているため、予想どおりの結果となっている。
def boxplot_by_category(df, value_col, category , show: bool = False):
    """
    value_col : 可視化したい列名（例："給与収入"）
    category  : "年齢区分" / "性別" / "both" のいずれか
    """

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
# --- fig4 : 給与収入と給与所得の年度推移（税制改正前後の比較）
# 【目的】全体的な収入は上昇傾向にあるが、収入規模によって所得計算上の控除額が異なるため、必ず所得金額が連動するとは
#   限らない。また、数年に一度税制改正に伴う計算基準も変動するため、安定して所得が連動しているかを確認する。
# 【考察】fig1 で確認した通り、ヒストグラムの変動が小さいため、所得も大きく変動することはなく、安定して上昇している。
#   実データでは、2026年は給与所得控除額の最低金額が引き上げられた（55万円→65万円）が、分布の大半を占める層の
#   計算方法には変動がなく、結果所得も例年と同じく上昇した
#   （2025年度: 給与収入55万円以下→給与所得0円 ／ 2026年度: 給与収入65万円以下→給与所得0円）。
def plot_salary_income_yearly(df, gross_col="給与収入", net_col="給与所得",
                              show : bool = False):
    """
    gross_col : 給与収入合計の列名
    net_col   : 給与所得合計の列名
    x軸=year、給与収入と給与所得を隣り合わせのバーで表示する。
    左に合計、右に平均を並べて表示する（同一条件）。
    """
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
            seed=42,          # 誤差バー（95%信頼区間）はブートストラップで算出するため、固定しないと実行ごとに図が変わる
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
# --- fig5 : 事業所得（営業等）・不動産所得・分離課税所得の年度推移
# 【目的】下記の収入は短期的・一時的な所得等も含むため、給与と比較してブレが大きく、ダミーでの再現が難しい。
#   そのため、ダミーデータ生成が意図通りにできているかの確認を行う。
def plot_income_total_by_year(df, cols=("事業所得_営業等", "不動産所得"), include_sep: bool = True,
                              show: bool = False):
    """
    所得の種類ごとに所得合計（億円）を年度推移の折れ線で表示する。
    cols        : 表示したい所得列（既定: 事業所得_営業等・不動産所得）
    include_sep : True なら分離課税所得（列名が「分離_」で始まる全列）の合計も同じ図に描く
    """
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


# --- fig6 : 散布図
# 【目的】性別毎にどれだけ分布が異なるか、ばらつきがどの程度かを確認する。
# 【考察】男性の給与収入が大きい傾向である。統計からダミー生成しているため、予想どおりの結果となっている。（箱ひげ図同様）
def plot_scatter_by_year(df, x_col, y_col,show:bool = False):
    """
    x_col : x軸にしたい列名（例："給与収入"）
    y_col : y軸にしたい列名（例："税額"）
    """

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
        axes[i].legend(title="性別",loc="upper left")
    fig.suptitle(f"年度　{x_col} vs {y_col}")
    plt.tight_layout()
    path = os.path.join(SAVE_DIR, f"fig6_散布図_{x_col}と{y_col}.png")
    plt.savefig(path, dpi=150)
    print(f"  → {path}")
    if show:
        plt.show()
    plt.close()

    
# --- fig7 税額控除散布図
# 【目的】税額控除は所得の大きさによる上限額が設定されており、所得が大きければ控除額も大きくなる傾向にあるため、
#   給与収入・課税所得金額との相関を確認する。
# 【考察】
#   - 寄付金控除: 所得の大きさに比例して税額控除も大きい。控除額そのものの上限額ではなく、所得に比例して上限計算されるため。
#   - 住宅借入金特別控除: 所得税率に対する比例は特になく、全体的にばらついている。控除のルールとして、所得税から控除した
#     残りを住民税で控除する仕組みのため、所得が大きすぎても住民税で控除する金額が0円になる特徴がある。

# 所得税率区分（tax_reform.compute_income_tax_rateのブラケットに対応するラベル）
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
    """taxable_income から compute_income_tax_rate のブラケットに対応するラベル（"5%"〜"45%"）を返す。"""
    rate = compute_income_tax_rate(np.asarray(taxable_income, dtype=float))
    return np.array([_TAX_RATE_LABELS.get(round(r, 5), "?") for r in rate])


def plot_scatter_by_tax_bracket(df, x_col, y_col, show:bool = False):
    """
    x_col : x軸にしたい列名（例："給与収入"）
    y_col : y軸にしたい列名（例："寄附金税額控除"）
    taxable_income から算出した所得税率区分（5%〜45%）で色分けし、年度別に表示する。
    """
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

# --- fig8 定額減税可視化
# 【考察】定額減税控除額の影響により減収しているが、それがなければ右肩上がりに上昇していたことがわかる。

# 定額減税の影響可視化
# 実データでは「定額減税控除額」「年税額（減税額足す前）」をそのまま抽出できる想定。
# 年税額（現状値）= 年税額（減税額足す前）+ 定額減税控除額 という関係。
# ダミーデータには当該列がないため、住民税の定額減税ルールで仮の値をモック生成する。
#   2024年度: 本人1万円＋扶養親族等1人につき1万円
#   2025年度: 合計所得1,000万円超〜1,805万円以下で同一生計配偶者がいる人のみ1万円
#             （2024年度は控除対象配偶者に当たらず対象外だった配偶者分を、2025年度に減税する仕組み）

def mock_teigaku_reduction(df, amount_per_person=10_000):
    """
    年税額 > 0 の人に定額減税控除額を仮設定し、以下2列を追加する（実データ投入後はこの関数は不要になる想定）。
      定額減税額        : 定額減税控除額（仮）
      定額減税前_年税額  : 年税額（減税額足す前）（仮）

    2024年度: 本人1万円＋扶養親族1人につき1万円
    2025年度: 合計所得1,000万円超〜1,805万円以下で、同一生計配偶者がいる人のみ1万円
              （ダミーデータには同一生計配偶者の列が無いため、配偶者控除 > 0 で代用する）
    """
    df = df.copy()
    taxed = df["年税額"] > 0
    reduction = pd.Series(0, index=df.index)

    # 2024年度: 本人＋扶養親族
    t24 = (df["年度"] == 2024) & taxed
    reduction.loc[t24] = amount_per_person * (1 + df.loc[t24, "扶養人数"])

    # 2025年度: 合計所得1,000万円超（1,805万円以下）で同一生計配偶者がいる人のみ
    income_total = df[[c for c in ALL_INCOME_COLS if c in df.columns]].sum(axis=1)
    t25 = ((df["年度"] == 2025) & taxed
           & (income_total > 10_000_000) & (income_total <= 18_050_000)
           & (df["配偶者控除"] > 0))
    reduction.loc[t25] = amount_per_person

    reduction = np.minimum(reduction, df["年税額"])  # 減税額が税額を超えないようクリップ

    df["定額減税額"] = reduction
    df["定額減税前_年税額"] = df["年税額"] - reduction
    return df

## 税額合計（億円）を年度別に積み上げ棒グラフで表示する関数（定額減税の影響可視化）
def plot_teigaku_reduction_by_year(df, before_col="定額減税前_年税額",
                                    reduction_col="定額減税額",
                                    show:bool = False):
    """
    before_col    : 年税額（減税額足す前）の列名
    reduction_col : 定額減税控除額の列名
    年度別の税額合計（億円）を、減税額足す前の年税額を下・定額減税控除額を上に
    積み上げて表示する（積み上げた合計が現状の年税額に一致する）。
    """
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

## 税額合計（億円）を年度別 / 年齢区分×性別で積み上げ棒グラフで表示する関数（定額減税の影響可視化）
def plot_teigaku_reduction_by_age_gender(df, before_col="定額減税前_年税額",
                                          reduction_col="定額減税額", agg="sum",
                                          show : bool = False):
    """
    before_col    : 年税額（減税額足す前）の列名
    reduction_col : 定額減税控除額の列名
    agg           : "sum"（合計） or "mean"（平均）
    年度（6年分）× 年齢区分 × 性別で、減税額足す前の年税額を下・定額減税控除額を
    上に積み上げて表示する（性別は色、減税額足す前/控除額はバー内の濃淡で区別）。
    """
    years     = sorted(df["年度"].unique())
    age_order = _age_order(df)
    x         = np.arange(len(age_order))
    width     = 0.35

    gender_settings = [(0, "#1f77b4", "男性"), (1, "#e84393", "女性")]

    # sharey=True で6つのサブプロットのy軸スケールを統一（最大値は6年度中の最大値に自動的に揃う）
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
                   label=f"{label}（減税前）" if i == 0 else None)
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

## 税額合計を年齢区分別・年度推移（合計・平均）で積み上げ棒グラフで表示する関数（定額減税の影響可視化）
def plot_teigaku_reduction_yearly_by_age(df, before_col="定額減税前_年税額",
                                          reduction_col="定額減税額", agg="sum",
                                          show : bool = False):
    """
    before_col    : 年税額（減税額足す前）の列名
    reduction_col : 定額減税控除額の列名
    agg           : "sum"（合計） or "mean"（平均）
    年齢区分ごとにサブプロットを分け（1行3つ）、各サブプロット内はx軸=年度、
    減税額足す前の年税額を下・定額減税控除額を上に積み上げて表示する
    （性別は色、減税額足す前/控除額はバー内の濃淡で区別）。
    """
    years     = sorted(df["年度"].unique())
    age_order = _age_order(df)
    x         = np.arange(len(years))
    width     = 0.35

    gender_settings = [(0, "#1f77b4", "男性"), (1, "#e84393", "女性")]

    n_cols = 5
    n_rows = -(-len(age_order) // n_cols)  # 切り上げ（マイナスの切り捨てをマイナスで戻すことで切り上げを実現）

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
                   label=f"{label}（減税前）" if i == 0 else None)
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

# ─── メイン ───────────────────────────────────────────────────────────────────
def main():
    # --- fig0 : 課税・非課税分布（年度別）
    plot_taxable_ratio_by_year(df)

    # --- fig1 : histgram
    plot_hist_by_year(df, "給与収入")
    plot_hist_by_year(df, "雑収入_公的年金等")
    plot_hist_by_year(df, "年税額")

    # --- fig2 : heatmap_TopBottom10（年税額との相関 上位10・下位10）
    plot_heatmap_TopBottom10(df)
    
    # --- fig3 : boxplot
    ## 給与収入を年齢×性別で区分
    boxplot_by_category(df, "給与収入", "both")
    ## 年金収入を年齢×性別で区分
    boxplot_by_category(df, "雑収入_公的年金等", "both")
    ## 税額を年齢×性別で区分
    boxplot_by_category(df, "年税額", "both")

    # --- fig4 : 給与収入と給与所得の年度推移（税制改正前後の比較）
    plot_salary_income_yearly(df)

    # --- fig5 : 事業所得（営業等）・不動産所得・分離課税所得の年度推移
    plot_income_total_by_year(df)
    
    # --- fig6 : 散布図
    ## 給与収入と税額の散布図
    plot_scatter_by_year(df, "給与収入", "年税額")
    ## 年金収入と税額の散布図
    plot_scatter_by_year(df, "雑収入_公的年金等", "年税額")
    
    # --- fig7 税額控除散布図
    ## 給与収入とふるさと納税控除額の散布図（所得税率区分で色分け）
    plot_scatter_by_tax_bracket(df, "給与収入", "寄附金税額控除")
    ## 給与収入と住宅借入金特別控除額の散布図（所得税率区分で色分け）
    plot_scatter_by_tax_bracket(df, "給与収入", "住宅借入金特別控除")
    ## 税額とふるさと納税控除額の散布図（所得税率区分で色分け）
    plot_scatter_by_tax_bracket(df, "課税標準額", "寄附金税額控除")
    ## 税額と住宅借入金特別控除額の散布図（所得税率区分で色分け）
    plot_scatter_by_tax_bracket(df, "課税標準額", "住宅借入金特別控除")

    # --- fig8 定額減税可視化
    df_mock_teigaku = mock_teigaku_reduction(df)
    ## 年度別の税額合計（億円）を積み上げ棒グラフで表示
    plot_teigaku_reduction_by_year(df_mock_teigaku)
    ## 年度別の税額合計を年齢区分×性別（合計）で積み上げ棒グラフで表示
    plot_teigaku_reduction_by_age_gender(df_mock_teigaku, agg="sum")
    ## 年度別の税額合計を年齢区分×性別（平均）で積み上げ棒グラフで表示
    plot_teigaku_reduction_by_age_gender(df_mock_teigaku, agg="mean")
    ## 税額合計を年齢区分別・年度推移（合計）で積み上げ棒グラフで表示
    plot_teigaku_reduction_yearly_by_age(df_mock_teigaku, agg="sum")
    ## 税額合計を年齢区分別・年度推移（平均）で積み上げ棒グラフで表示
    plot_teigaku_reduction_yearly_by_age(df_mock_teigaku, agg="mean")
    
    print("Finished all plots")
    
if __name__ == "__main__":
    main()





