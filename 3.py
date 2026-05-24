# ==============================================
# 涉警舆情情感分析 Streamlit 最终版
# 100%适配你的Excel数据，页面必显示内容
# ==============================================

# 1. 导入依赖
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import jieba
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import warnings
warnings.filterwarnings('ignore')

# 2. 全局配置（中文乱码修复）
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False

# 3. 核心配置（100%适配你的Excel）
EXCEL_FILE_PATH = r"C:\Users\51617\Desktop\新建文件夹\data\评论.xlsx"
TEXT_COLUMN = "text"
SENTIMENT_COLUMN = "sentiment"

# 标签映射
LABEL_MAP = {0: "负面舆情", 1: "中性舆情", 2: "正面舆情"}
# 情感关键词
POSITIVE_WORDS = {"相信", "支持", "点赞", "表扬", "认可", "感谢", "致敬", "给力", "靠谱", "及时", "高效", "公正", "正义", "快速", "专业", "严谨", "规范", "透明", "公开", "辟谣", "通报", "救援", "保护"}
NEGATIVE_WORDS = {"不满", "吐槽", "质疑", "投诉", "举报", "敷衍", "低效", "慢", "差", "垃圾", "恶劣", "过分", "离谱", "失望", "生气", "愤怒", "不公", "黑暗", "腐败", "暴力", "违规", "违法", "失职", "渎职", "包庇", "纵容", "隐瞒", "掩盖", "谣言", "造谣"}

# ====================== 页面开始（强制先显示基础内容，解决空白） ======================
st.set_page_config(page_title="涉警舆情分析系统", layout="wide")
st.title("📊 涉警网络舆情情感分析与预测系统")
st.markdown("---")
st.warning("✅ 代码已启动，正在加载数据...")

# ====================== 4. 读取数据 + 自动打标签（带详细报错） ======================
try:
    # 读取Excel
    df = pd.read_excel(EXCEL_FILE_PATH, engine="openpyxl")
    st.success(f"✅ 成功读取Excel！共 {len(df)} 条数据，列名：{df.columns.tolist()}")

    # 检查列是否存在
    if TEXT_COLUMN not in df.columns:
        st.error(f"❌ 找不到'{TEXT_COLUMN}'列！当前列名：{df.columns.tolist()}")
        st.stop()

    # 去除空值
    df = df.dropna(subset=[TEXT_COLUMN]).reset_index(drop=True)
    st.info(f"🧹 去除空值后有效数据：{len(df)} 条")

    # 自动打情感标签
    def get_sentiment_label(text):
        text = str(text).strip()
        positive_count = sum(1 for word in POSITIVE_WORDS if word in text)
        negative_count = sum(1 for word in NEGATIVE_WORDS if word in text)
        if positive_count > negative_count:
            return 2
        elif negative_count > positive_count:
            return 0
        else:
            return 1

    df[SENTIMENT_COLUMN] = df[TEXT_COLUMN].apply(get_sentiment_label)
    st.success("✅ 情感标签自动生成完成！")

except Exception as e:
    st.error(f"❌ 数据读取失败！错误详情：{str(e)}")
    st.stop()

# ====================== 5. 显示数据（页面必显内容） ======================
st.subheader("📋 原始数据预览")
st.dataframe(df.head(10), use_container_width=True)

st.subheader("📊 情感标签分布统计")
label_count = df[SENTIMENT_COLUMN].value_counts().sort_index()
label_stats = pd.DataFrame({
    "情感类别": [LABEL_MAP[l] for l in label_count.index],
    "评论数量": label_count.values
})
st.dataframe(label_stats, use_container_width=True)

# ====================== 6. 文本预处理 ======================
st.subheader("🔍 文本预处理结果")
STOP_WORDS = {"的", "了", "是", "我", "也", "就", "都", "还", "很", "在", "和", "啊", "吧", "吗", "呢"}

def text_preprocess(text):
    try:
        text = str(text).strip()
        if len(text) < 2:
            return ""
        word_list = list(jieba.cut(text))
        filtered_words = [word for word in word_list if word not in STOP_WORDS and len(word) > 1]
        return " ".join(filtered_words)
    except:
        return ""

df["processed_text"] = df[TEXT_COLUMN].apply(text_preprocess)
df = df[df["processed_text"] != ""].reset_index(drop=True)
st.info(f"预处理后有效数据：{len(df)} 条")
st.dataframe(df[["text", "processed_text"]].head(5), use_container_width=True)

# ====================== 7. 模型训练与评估 ======================
st.subheader("🤖 机器学习模型训练结果")
if len(df) < 5:
    st.warning("⚠️ 有效数据太少，跳过模型训练！")
else:
    # 特征提取
    tfidf_vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 1), min_df=1)
    X = tfidf_vectorizer.fit_transform(df["processed_text"])
    y = df[SENTIMENT_COLUMN]

    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=2026, stratify=y
    )

    # 模型训练
    model_dict = {
        "朴素贝叶斯": MultinomialNB(),
        "逻辑回归": LogisticRegression(max_iter=1000, random_state=2026),
        "随机森林": RandomForestClassifier(n_estimators=100, random_state=2026)
    }

    result_list = []
    best_model = None
    best_accuracy = 0
    best_model_name = ""

    for model_name, model in model_dict.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        result_list.append({"模型名称": model_name, "准确率": accuracy})
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = model_name

    st.success(f"🏆 最优模型：**{best_model_name}**，测试集准确率：**{best_accuracy:.4f}**")

    # 模型准确率对比表
    result_df = pd.DataFrame(result_list)
    st.dataframe(result_df, use_container_width=True)

# ====================== 8. 可视化图表（课程报告专用） ======================
st.subheader("📈 可视化图表")
# 图表1：情感标签分布
fig1, ax1 = plt.subplots(figsize=(8, 5))
ax1.bar([LABEL_MAP[l] for l in label_count.index], label_count.values, color=["#c82423", "#808080", "#00b050"])
ax1.set_title("涉警网络舆情情感标签分布", fontweight="bold")
ax1.set_xlabel("情感类别")
ax1.set_ylabel("评论数量")
ax1.grid(axis="y", linestyle="--", alpha=0.7)
st.pyplot(fig1)

# 图表2：模型准确率对比（如果有模型结果）
if len(df) >=5:
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.bar(result_df["模型名称"], result_df["准确率"], color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    ax2.set_ylim(0, 1.1)
    ax2.set_title("各机器学习模型准确率对比", fontweight="bold")
    ax2.set_xlabel("模型名称")
    ax2.set_ylabel("测试集准确率")
    ax2.grid(axis="y", linestyle="--", alpha=0.7)
    for i, v in enumerate(result_df["准确率"]):
        ax2.text(i, v+0.02, f"{v:.4f}", ha="center")
    st.pyplot(fig2)

# ====================== 9. 结果保存 ======================
save_path = "./舆情分析预测结果.xlsx"
df.to_excel(save_path, index=False, engine="openpyxl")
st.success(f"✅ 分析结果已保存到：{save_path}")
st.success("🎉 所有流程运行完成！结果可直接用于课程报告")