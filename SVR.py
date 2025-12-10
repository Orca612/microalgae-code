import os
from glob import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 22
plt.rcParams['font.weight'] = 'heavy'
# 配置路径
input_folder = "编码"
output_folder = "结果"

# 创建输出文件夹
os.makedirs(output_folder, exist_ok=True)

# 获取所有Excel文件
file_list = glob(os.path.join(input_folder, "*.xlsx")) + glob(os.path.join(input_folder, "*.xls"))

# 定义公共参数
features = ['C', 'H', 'O', 'N', 'Metal', 'Temperature', 'pH', 'Biomass Weight', 'Time', 'Initial Concentration']
target_column = 'Removal'

# 初始化汇总结果列表
all_results = []

for file_path in file_list:
    try:
        # 生成结果文件名
        base_name = os.path.basename(file_path)
        output_name = f"{os.path.splitext(base_name)[0]}SVR模型评估结果.xlsx"
        output_path = os.path.join(output_folder, output_name)

        print(f"\n正在处理文件：{base_name}")

        # 加载数据
        df = pd.read_excel(file_path)
        df.columns = df.columns.str.strip()

        # 分割数据集
        X = df[features]
        y = df[target_column]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=40)

        # 特征归一化
        scaler_X = MinMaxScaler()
        X_train_scaled = scaler_X.fit_transform(X_train)
        X_test_scaled = scaler_X.transform(X_test)

        # 目标归一化
        scaler_y = MinMaxScaler()
        y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
        y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

        param_grid = {
            'kernel': ['rbf'],
            'C': [32],
            'gamma': [30],
            'epsilon': [0.1],
            'degree': [1],
        }

        # 添加早停机制
        svr = SVR(max_iter=10000, tol=1e-2)
        # 使用网格搜索进行参数优化
        grid_search = GridSearchCV(svr, param_grid, cv=3, scoring='neg_mean_squared_error', verbose=1)
        grid_search.fit(X_train_scaled, y_train_scaled)

        # 获取最佳参数和最优模型
        best_params = grid_search.best_params_
        best_svr = grid_search.best_estimator_

        # 预测
        y_train_pred = best_svr.predict(X_train_scaled)
        y_test_pred = best_svr.predict(X_test_scaled)

        # 反归一化预测结果
        y_train_pred_original = scaler_y.inverse_transform(y_train_pred.reshape(-1, 1)).flatten()
        y_test_pred_original = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()
        # 模型预测后执行绘图
        plt.figure(figsize=(10, 6))
        plt.rcParams['axes.unicode_minus'] = False
        plt.scatter(y_train, y_train_pred_original, c='b', alpha=0.7, label='Training Set')
        plt.scatter(y_test, y_test_pred_original, c='r', alpha=0.7, label='Testing Set')
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
        plt.xlabel('True Value(%)')
        plt.ylabel('Predicted Value(%)')
        plt.text(x=0.05, y=0.7,
                 s=f'Training Set R^2={r2_score(y_train, y_train_pred_original):.3f}'
                   f'\nTraining Set RMSE={np.sqrt(mean_squared_error(y_train, y_train_pred_original)):.2f}'
                   f'\nTesting Set R^2={r2_score(y_test, y_test_pred_original):.3f}'
                   f'\nTesting Set RMSE={np.sqrt(mean_squared_error(y_test, y_test_pred_original)):.2f}',
                 transform=plt.gca().transAxes,
                 bbox=dict(facecolor='white', alpha=0.8))
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.savefig('结果/SVR回归图.svg', dpi=600, bbox_inches='tight',pad_inches=0)
        plt.show()
        # 计算残差
        residuals_train = y_train - y_train_pred_original
        residuals_test = y_test - y_test_pred_original

        # 绘制残差图
        plt.figure(figsize=(10, 6))
        plt.scatter(y_train, residuals_train, alpha=0.5, c='b', label='Training Set')
        plt.scatter(y_test, residuals_test, alpha=0.5,c='r', label='Testing Set')
        plt.xlabel('Actual Adsorption Effect')
        plt.ylabel('Residual')
        plt.axhline(y=0, color='r', linestyle='--')
        plt.legend()
        plt.savefig('结果/SVR残差图.svg', dpi=600, bbox_inches='tight',pad_inches=0)
        plt.show()
        # 计算性能指标
        mse_train = mean_squared_error(y_train, y_train_pred_original)
        rmse_train = np.sqrt(mse_train)
        r2_train = r2_score(y_train, y_train_pred_original)

        mse_test = mean_squared_error(y_test, y_test_pred_original)
        rmse_test = np.sqrt(mse_test)
        r2_test = r2_score(y_test, y_test_pred_original)

        print(f"最佳参数: {best_params}")
        print(f"Training Set MSE: {mse_train}, RMSE: {rmse_train}, R^2: {r2_train}")
        print(f"Testing Set MSE: {mse_test}, RMSE: {rmse_test}, R^2: {r2_test}")

        # 将结果保存到DataFrame
        results_df = pd.DataFrame({
            'Training SetMSE': [mse_train],
            'Testing SetMSE': [mse_test],
            'Training SetRMSE': [rmse_train],
            'Testing SetRMSE': [rmse_test],
            'Training SetR²': [r2_train],
            'Testing SetR²': [r2_test]
        })

        # 计算指标
        metrics = {
            'Training Set MSE': mse_train,
            'Testing Set MSE': mse_test,
            'Training Set RMSE': rmse_train,
            'Testing Set RMSE': rmse_test,
            'Training Set R²': r2_train,
            'Testing Set R²': r2_test
        }

        # 保存单个文件结果
        results_df = pd.DataFrame({
            '数据集': ['Training Set', 'Testing Set'],
            'MSE': [metrics['Training Set MSE'], metrics['Testing Set MSE']],
            'RMSE': [metrics['Training Set RMSE'], metrics['Testing Set RMSE']],
            'R²': [metrics['Training Set R²'], metrics['Testing Set R²']]
        })
        results_df.to_excel(output_path, index=False)

        # 收集汇总数据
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