import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import os
from glob import glob
import lightgbm as lgb
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 22
plt.rcParams['font.weight'] = 'heavy'
# 配置路径
input_folder = "编码"
output_folder = "结果"
os.makedirs(output_folder, exist_ok=True)

# 获取文件列表
file_list = glob(os.path.join(input_folder, "*.xlsx")) + glob(os.path.join(input_folder, "*.xls"))

# 定义公共参数
features = ['C', 'H', 'O', 'N', 'Metal', 'Temperature', 'pH', 'Biomass Weight', 'Time', 'Initial Concentration']
target_column = 'Removal'
all_results = []

for file_path in file_list:
    try:
        # 文件名处理
        base_name = os.path.basename(file_path)
        output_name = f"{os.path.splitext(base_name)[0]}LGBM评估结果.xlsx"
        output_path = os.path.join(output_folder, output_name)

        print(f"\n正在处理文件：{base_name}")

        # 数据加载与处理
        df = pd.read_excel(file_path)
        df.columns = df.columns.str.strip()

        # 数据集划分
        X = df[features]
        y = df[target_column]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=17)

        # 配置并训练LGBM模型
        lgb_model = lgb.LGBMRegressor(
                boosting_type='gbdt',
                n_estimators=1000,
                learning_rate=0.1,
                max_depth=12,
                num_leaves=81,
                min_child_samples=3,
                subsample=0.7,
                colsample_bytree=0.7,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42

        )
        lgb_model.fit(X_train, y_train)

        # 预测与评估
        y_test_pred = lgb_model.predict(X_test)
        y_train_pred = lgb_model.predict(X_train)
        # 模型预测后执行绘图
        plt.figure(figsize=(10, 6))
        plt.rcParams['axes.unicode_minus'] = False
        plt.scatter(y_train, y_train_pred, c='b', alpha=0.7, label='Training Set')
        plt.scatter(y_test, y_test_pred, c='r', alpha=0.7, label='Testing Set')
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
        plt.xlabel('True Value(%)')
        plt.ylabel('Predicted Value(%)')
        plt.text(x=0.05, y=0.7,
                 s=f'Training Set R^2={r2_score(y_train, y_train_pred):.3f}'
                   f'\nTraining Set RMSE={np.sqrt(mean_squared_error(y_train, y_train_pred)):.2f}'
                   f'\nTesting Set R^2={r2_score(y_test, y_test_pred):.3f}'
                   f'\nTesting Set RMSE={np.sqrt(mean_squared_error(y_test, y_test_pred)):.2f}',
                 transform=plt.gca().transAxes,
                 bbox=dict(facecolor='white', alpha=0.8))
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('结果/LGBM回归图.svg', dpi=600, bbox_inches='tight',pad_inches=0)
        plt.show()
        # 计算残差
        residuals_train = y_train - y_train_pred
        residuals_test = y_test - y_test_pred

        # 绘制残差图
        plt.figure(figsize=(10, 6))
        plt.scatter(y_train, residuals_train, alpha=0.5, c='b', label='Training Set')
        plt.scatter(y_test, residuals_test, alpha=0.5,c='r', label='Testing Set')
        plt.xlabel('Actual Adsorption Effect')
        plt.ylabel('Residual')
        plt.axhline(y=0, color='r', linestyle='--')
        plt.legend()
        plt.savefig('结果/LGBM残差图.svg', dpi=600, bbox_inches='tight',pad_inches=0)
        plt.show()
        # 计算指标
        metrics = {
            'Training Set MSE': mean_squared_error(y_train, y_train_pred),
            'Testing Set MSE': mean_squared_error(y_test, y_test_pred),
            'Training Set RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'Testing Set RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'Training Set R²': r2_score(y_train, y_train_pred),
            'Testing Set R²': r2_score(y_test, y_test_pred)
        }

        # 保存结果
        results_df = pd.DataFrame({
            '数据集': ['Training Set', 'Testing Set'],
            'MSE': [metrics['Training Set MSE'], metrics['Testing Set MSE']],
            'RMSE': [metrics['Training Set RMSE'], metrics['Testing Set RMSE']],
            'R²': [metrics['Training Set R²'], metrics['Testing Set R²']]
        })
        results_df.to_excel(output_path, index=False)

        # 汇总数据收集
        summary_data = {
            '文件名': base_name,
            'Training SetMSE': metrics['Training Set MSE'],
            'Testing SetMSE': metrics['Testing Set MSE'],
            'Training SetRMSE': metrics['Training Set RMSE'],
            'Testing SetRMSE': metrics['Testing Set RMSE'],
            'Training SetR²': metrics['Training Set R²'],
            'Testing SetR²': metrics['Testing Set R²']
        }
        all_results.append(summary_data)

        print(f"已保存结果至：{output_path}")

    except Exception as e:
        print(f"处理文件 {base_name} 时发生错误：{str(e)}")
        continue