import streamlit as st
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 数据加载与预处理
def load_and_train_model():
    # 加载数据
    data = pd.read_excel("SIC_train.xlsx")

    # 提取特征与目标变量
    features = data.iloc[:, :-1]  # 假设最后一列是目标变量
    target = data.iloc[:, -1]  # 假设目标变量为死亡情况（0 或 1）

    # 数据预处理：将非数值型数据转换为数值型
    features = features.apply(pd.to_numeric, errors='coerce')

    # 处理缺失值：用每列的均值填充
    features.fillna(features.mean(), inplace=True)

    # 转换目标变量为 0 和 1
    target = LabelEncoder().fit_transform(target)

    # 切分数据集
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

    # 创建 DMatrix 数据格式
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)

    # 设置 XGBoost 参数
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 6,
        'eta': 0.3
    }

    # 训练 XGBoost 模型
    model = xgb.train(params, dtrain, num_boost_round=100)

    # 保存模型为 JSON 格式
    model.save_model("xgboost_model.json")

    return model

# 加载训练好的模型
model = load_and_train_model()

# Streamlit 应用界面
def main():
    st.title('SIC 28-day Mortality Prediction')

    # 创建输入字段
    age = st.number_input("Age", min_value=0, max_value=100, value=50)
    rdw = st.number_input("Rdw (%)", min_value=0.0, max_value=100.0, value=14.5)
    anion_gap = st.number_input("Anion gap (mmol/l)", min_value=0.0, max_value=30.0, value=10.0)
    lactate = st.number_input("Lactate (mmol/L)", min_value=0.0, max_value=20.0, value=3.5)
    ptt = st.number_input("PTT", min_value=0.0, max_value=100.0, value=30.0)
    total_bilirubin = st.number_input("Total Bilirubin (mg/dL)", min_value=0.0, max_value=10.0, value=1.0)
    bun = st.number_input("BUN (mg/dL)", min_value=0.0, max_value=100.0, value=20.0)
    heart_rate = st.number_input("Heart Rate (times/min)", min_value=0, max_value=200, value=80)
    spo2 = st.number_input("SPO2 (%)", min_value=0, max_value=100, value=98)
    vasopressor = st.selectbox("Vasopressor", options=[0, 1])

    # 按钮触发预测
    if st.button('Predict'):
        # 构建特征数据
        features = pd.DataFrame([[age, rdw, anion_gap, lactate, ptt, total_bilirubin, bun, heart_rate, spo2, vasopressor]],
                                columns=["Age", "Rdw", "Anion gap", "Lactate", "PTT", "Total bilirubin", "BUN",
                                         "Heart rate", "SPO2", "Vasopressor"])

        # 转换为 XGBoost DMatrix 格式
        dmatrix = xgb.DMatrix(features)

        # 使用模型进行预测
        prediction = model.predict(dmatrix)

        # 显示预测结果
        st.write(f'Predicted value for SIC=1: {prediction[0]:.4f}')


# 运行 Streamlit 应用
if __name__ == "__main__":
    main()






