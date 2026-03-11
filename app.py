import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

st.title("🚓 智能交通警力优化决策系统")

# 1. 文件上传
uploaded_file = st.file_uploader("请上传最新的事故记录 CSV", type="csv")

if uploaded_file is not None:
    # 2. 数据处理
    df = pd.read_csv(uploaded_file)
    df_processed = pd.get_dummies(df, drop_first=True)

    target_col = df_processed.columns[0]
    X = df_processed.drop(target_col, axis=1)
    y = df_processed[target_col]

    # 3. 建模
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    # 4. 展示权重
    weights = pd.DataFrame({'因子': X.columns, '权重': model.coef_[0]}).sort_values(by='权重', ascending=False)

    st.subheader("📊 实时决策权重分析")
    st.bar_chart(weights.set_index('因子'))

    # 5. 警力调节建议
    st.subheader("💡 警力优化建议")
    top_factor = weights.iloc[0]['因子']
    st.success(f"检测到当前最具影响力的因子为：{top_factor}，建议重点监控该参数并动态部署警力。")