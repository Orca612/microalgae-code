import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import os
from glob import glob
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay
#配置文字格式
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 18
plt.rcParams['font.weight'] = 'heavy'
# 配置路径
input_folder = "编码"
output_folder = "shap分析/PDP_Results"  # 修改输出文件夹名称
os.makedirs(output_folder, exist_ok=True)

# 获取文件列表
file_list = glob(os.path.join(input_folder, "*.xlsx")) + glob(os.path.join(input_folder, "*.xls"))

# 特征配置
features = ['C', 'H', 'O', 'N', 'Metal', 'Temperature', 'pH', 'Biomass Weight', 'Time', 'Initial Concentration']
target_column = 'Removal'

# CatBoost模型参数配置
catboost_params = {
    'iterations': 1200,  # 树的数量
    'learning_rate': 0.1,  # 学习率
    'depth': 12,  # 树深度
    'loss_function': 'RMSE',  # 损失函数
    'verbose': False,  # 关闭训练日志
    'random_seed': 42
}
all_results = []

for file_path in file_list:
    try:
        # 文件处理逻辑
        base_name = os.path.basename(file_path)
        output_name = f"{os.path.splitext(base_name)[0]}Catboost模型评估结果.xlsx"
        output_path = os.path.join(output_folder, output_name)

        print(f"\n正在处理文件：{base_name}")

        # 数据加载与分割
        df = pd.read_excel(file_path)
        df.columns = df.columns.str.strip()

        # 分割数据集
        X = df[features]
        y = df[target_column]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        # 建模训练
        model = CatBoostRegressor(**catboost_params)
        model.fit(X_train, y_train)

        # 预测与评估
        y_test_pred = model.predict(X_test)
        y_train_pred = model.predict(X_train)

        # 指标计算
        metrics = {
            '训练集 MSE': mean_squared_error(y_train, y_train_pred),
            '测试集 MSE': mean_squared_error(y_test, y_test_pred),
            '训练集 RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            '测试集 RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            '训练集 R²': r2_score(y_train, y_train_pred),
            '测试集 R²': r2_score(y_test, y_test_pred)
        }
        print(metrics)

        # 保存结果
        results_df = pd.DataFrame({
            '数据集': ['训练集', '测试集'],
            'MSE': [metrics['训练集 MSE'], metrics['测试集 MSE']],
            'RMSE': [metrics['训练集 RMSE'], metrics['测试集 RMSE']],
            'R²': [metrics['训练集 R²'], metrics['测试集 R²']]
        })
        results_df.to_excel(output_path, index=False)

        # 汇总数据收集
        summary_data = {
            '文件名': base_name,
            **{k: v for k, v in metrics.items()}
        }
        all_results.append(summary_data)
        print(f"已保存结果至：{output_path}")

    except Exception as e:
        print(f"处理文件 {base_name} 时发生错误：{str(e)}")
        continue

from sklearn.inspection import partial_dependence

# 选择需要分析的特征组合
feature_pair = ['Biomass Weight', 'Metal']

try:
    # 计算偏依赖值
    pdp = partial_dependence(
        estimator=model,
        X=X_train,
        features=feature_pair,
        grid_resolution=50
    )

    # 创建3D网格
    xx, yy = np.meshgrid(pdp["grid_values"][0], pdp["grid_values"][1])
    z = pdp.average[0].T

    # 创建3D画布
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制曲面图
    surf = ax.plot_surface(xx, yy, z, cmap=plt.cm.winter,edgecolor="k",
                           rstride=1, cstride=1,
                            antialiased=True)

    # 设置坐标轴标签
    ax.set_xlabel(feature_pair[0], fontsize=18, labelpad=10)
    ax.set_ylabel(feature_pair[1], fontsize=18, labelpad=10)
    ax.set_zlabel('Predicted Removal', fontsize=18, labelpad=10)

    #反转坐标轴轴方向
    ax.invert_yaxis()
    ax.invert_xaxis()
    # 设置视角优化
    ax.view_init(elev=25, azim=45)

    # 添加颜色条
    cbar = fig.colorbar(surf, shrink=0.5, aspect=10)
    cbar.set_label('Removal Efficiency', rotation=270, labelpad=15)

    # 生成输出路径
    plot_name = f"{os.path.splitext(base_name)[0]}_{feature_pair[0]}_{feature_pair[1]}_3DPDP.png"
    plot_path = os.path.join(output_folder, plot_name)

    # 保存高清图像
    plt.savefig(plot_path, dpi=600, bbox_inches='tight',pad_inches=0)
    plt.close()
    print(f"3D偏依赖图已保存至：{plot_path}")

except Exception as e:
    print(f"生成3D偏依赖图时发生错误：{str(e)}")