import os
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from flask import Flask, render_template, request

# 更改当前工作目录
os.chdir("E:\\PythonProject")  # 将工作目录更改为 E:\PythonProject

# 创建 Flask 应用
app = Flask(__name__)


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


# 首页路由
@app.route('/')
def home():
    return render_template('index.html')


# 预测路由
@app.route('/predict', methods=['POST'])
def predict():
    # 从前端获取输入数据
    age = float(request.form['age'])
    rdw = float(request.form['rdw'])
    anion_gap = float(request.form['anion_gap'])
    lactate = float(request.form['lactate'])
    ptt = float(request.form['ptt'])
    total_bilirubin = float(request.form['total_bilirubin'])
    bun = float(request.form['bun'])
    heart_rate = float(request.form['heart_rate'])
    spo2 = float(request.form['spo2'])
    vasopressor = float(request.form['vasopressor'])

    # 构建特征数据并确保列名与训练时一致
    features = pd.DataFrame([[age, rdw, anion_gap, lactate, ptt, total_bilirubin, bun, heart_rate, spo2, vasopressor]],
                            columns=["Age", "Rdw", "Anion gap", "Lactate", "PTT", "Total bilirubin", "BUN",
                                     "Heart rate", "SPO2", "Vasopressor"])

    # 转换为 XGBoost DMatrix 格式
    dmatrix = xgb.DMatrix(features)

    # 使用模型进行预测
    prediction = model.predict(dmatrix)

    # 返回预测结果
    return render_template('index.html', prediction_text=f'Predicted value for SIC=1: {prediction[0]:.4f}')


if __name__ == "__main__":
    app.run(debug=True)





