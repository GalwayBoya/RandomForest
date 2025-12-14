function rf_utils = rf_model_utils()
    rf_utils.train = @train_rf;
    rf_utils.evaluate = @evaluate_rf;
    rf_utils.plot_confusion = @plot_confusion;
    rf_utils.plot_importance = @plot_importance;
end

function model = train_rf(X, Y, num_trees)
    % 训练随机森林模型
    % X: 训练数据
    % Y: 训练标签
    % num_trees: 树的数量
    
    if nargin < 3
        num_trees = 100;
    end
    
    % 使用 TreeBagger
    % Method: 'classification'
    % OOBPrediction: 'on' (开启袋外误差估计)
    % OOBPredictorImportance: 'on' (开启特征重要性评估)
    fprintf('正在训练随机森林模型 (树数量: %d)...\n', num_trees);
    model = TreeBagger(num_trees, X, Y, ...
        'Method', 'classification', ...
        'OOBPrediction', 'on', ...
        'OOBPredictorImportance', 'on');
end

function [accuracy, sensitivity, specificity, Y_pred] = evaluate_rf(model, X, Y_true)
    % 评估模型
    % 返回: 准确率, 灵敏度(针对类别1), 特异度(针对类别7), 预测标签
    
    % TreeBagger predict 返回的是 cell array of strings
    Y_pred_cell = predict(model, X);
    Y_pred = str2double(Y_pred_cell);
    
    % 计算指标
    % 假设 1: 正常, 7: 水脱
    idx_normal = (Y_true == 1);
    idx_water = (Y_true == 7);
    
    % 总体准确率
    accuracy = sum(Y_pred == Y_true) / length(Y_true);
    
    % 灵敏度 (正常果识别率)
    if sum(idx_normal) > 0
        sensitivity = sum(Y_pred(idx_normal) == 1) / sum(idx_normal);
    else
        sensitivity = NaN;
    end
    
    % 特异度 (水脱果识别率)
    if sum(idx_water) > 0
        specificity = sum(Y_pred(idx_water) == 7) / sum(idx_water);
    else
        specificity = NaN;
    end
end

function plot_confusion(Y_true, Y_pred)
    % 绘制混淆矩阵
    figure('Name', 'Confusion Matrix', 'Color', 'w');
    confusionchart(categorical(Y_true), categorical(Y_pred));
    title('随机森林分类混淆矩阵');
end

function plot_importance(model, wavelengths)
    % 绘制特征重要性
    importance = model.OOBPermutedPredictorDeltaError;
    
    figure('Name', 'Feature Importance', 'Color', 'w');
    plot(wavelengths, importance, 'LineWidth', 1.5);
    xlabel('波长 (nm)');
    ylabel('重要性 (OOB Permuted Predictor Delta Error)');
    title('光谱波长重要性分析');
    grid on;
end
