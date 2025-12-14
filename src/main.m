% Random Forest Main Script
clear; clc; close all;

% 1. 设置路径
current_dir = fileparts(mfilename('fullpath')); % 获取当前脚本所在路径 (src)
project_root = fileparts(current_dir);          % 获取项目根目录
data_folder = fullfile(project_root, 'Spectra Data');

addpath(current_dir); % 确保 src 在路径中

% 2. 初始化工具包
pp = preprocess();
rf = rf_model_utils();

% 3. 定义要处理的文件列表
% 这里列出所有要处理的数据文件
selected_files = {
    'Data_6-8-7-P1-P3.csv', ...
    'Data_9-1-20-P1-P3.csv', ...
    'Data_10-1-41-P1-P3.csv', ...
    'Data_10-42-70-P1-P3.csv', ...
    'Data_11-1-35-P1.csv', ...
    'Data_11-1-35-P2-P3.csv', ...
    'Data_11-36-50-P1-P3.csv', ...
    'Data_11-90-123-P1-P3.csv'
};

% 4. 加载数据
fprintf('正在加载数据...\n');
[X_raw, Y_raw, Wavelengths] = pp.load_data(data_folder, selected_files);

% 筛选有效标签 (只保留 1 和 7)
valid_idx = (Y_raw == 1) | (Y_raw == 7);
X = X_raw(valid_idx, :);
Y = Y_raw(valid_idx);

fprintf('数据加载完成。样本数: %d, 波长数: %d\n', size(X, 1), size(X, 2));
fprintf('正常果(1): %d, 水脱果(7): %d\n', sum(Y==1), sum(Y==7));

% 5. 数据预处理
fprintf('正在进行预处理...\n');
% 5.1 移动平均平滑
X = pp.moving_average(X, 29);
% 5.2 归一化
X = pp.normalize(X);
% 5.3 一阶导数
X = pp.first_derivative(X);

% 6. 划分训练集和测试集 (70% 训练, 30% 测试)
cv = cvpartition(Y, 'HoldOut', 0.3);
idx_train = training(cv);
idx_test = test(cv);

X_train = X(idx_train, :);
Y_train = Y(idx_train);
X_test = X(idx_test, :);
Y_test = Y(idx_test);

% 7. 训练随机森林模型
num_trees = 100;
model = rf.train(X_train, Y_train, num_trees);

% 8. 评估模型
fprintf('\n--- 训练集 (OOB) 评估 ---\n');
oob_error = oobError(model);
fprintf('OOB 误差: %.4f\n', oob_error(end));

fprintf('\n--- 测试集评估 ---\n');
[acc, sens, spec, Y_pred_test] = rf.evaluate(model, X_test, Y_test);
fprintf('总准确率 (Accuracy): %.2f%%\n', acc * 100);
fprintf('正常果识别率 (Sensitivity): %.2f%%\n', sens * 100);
fprintf('水脱果识别率 (Specificity): %.2f%%\n', spec * 100);

% 9. 绘图
rf.plot_confusion(Y_test, Y_pred_test);
rf.plot_importance(model, Wavelengths);

fprintf('\n程序运行结束。\n');
