function preprocess = preprocess()
    % 返回函数句柄结构体，模拟命名空间
    preprocess.load_data = @load_data;
    preprocess.moving_average = @moving_average;
    preprocess.normalize = @normalize;
    preprocess.first_derivative = @first_derivative;
end

function [X, Y, Wavelengths] = load_data(data_folder, selected_files)
    % 加载并清洗数据
    % data_folder: 数据文件夹路径
    % selected_files: 要加载的数据文件名列表 (cell array)
    
    X = [];
    Y = [];
    Wavelengths = [];
    
    % 获取所有 Mes 文件
    files = dir(fullfile(data_folder, 'Mes_*.csv'));
    mes_files = {files.name};
    
    for i = 1:length(selected_files)
        data_filename = selected_files{i};
        
        % 匹配对应的 Mes 文件
        % 假设规则: Data_XYZ.csv -> Mes_XYZ.csv
        % 去除 'Data_' 前缀 (5 chars) and '.csv' 后缀 (4 chars) -> 9 chars
        core_name = data_filename(6:end-4); 
        
        mes_filename = '';
        for j = 1:length(mes_files)
            if contains(mes_files{j}, core_name)
                mes_filename = mes_files{j};
                break;
            end
        end
        
        if isempty(mes_filename)
            warning('未找到文件 %s 对应的标签文件，跳过。', data_filename);
            continue;
        end
        
        % 1. 读取标签 (Mes 文件)
        mes_path = fullfile(data_folder, mes_filename);
        try
            mes_data_struct = importdata(mes_path);
            if isstruct(mes_data_struct)
                mes_data = mes_data_struct.data;
            else
                mes_data = mes_data_struct;
            end
            % 假设第4列是标签 (根据原代码逻辑: statistics = Data(:,2:4); Y = statistics(:,3))
            % 原代码 importdata 后 Data(:,2:4) 取的是第2,3,4列，Y是其中的第3列，即原文件的第4列
            current_Y = mes_data(:, 4); 
        catch
            warning('读取标签文件 %s 失败，跳过。', mes_filename);
            continue;
        end
        
        % 2. 读取光谱 (Data 文件)
        data_path = fullfile(data_folder, data_filename);
        try
            % 跳过前12行，第1列 (原代码: csvread(str,13,1))
            raw_data = csvread(data_path, 13, 1);
        catch
            warning('读取数据文件 %s 失败，跳过。', data_filename);
            continue;
        end
        
        if isempty(Wavelengths)
            Wavelengths = raw_data(1, :); % 第一行是波长
        end
        
        % 解析样本
        % 原代码逻辑: data_col_1 = sum(data,2); data_interval = find(data_col_1 == 0);
        % 0 行是样本分隔符
        row_sums = sum(raw_data, 2);
        separators = find(row_sums == 0);
        num_samples = length(separators);
        
        % 波长范围截取 (563 - 1110 nm)
        wl_start = 563;
        wl_end = 1110;
        [~, idx_start] = min(abs(Wavelengths - wl_start));
        [~, idx_end] = min(abs(Wavelengths - wl_end));
        
        current_X = [];
        
        % 遍历样本提取光谱
        for k = 1:num_samples
            if k == num_samples
                % 最后一个样本
                % data_interval(i)+1 : end-1 (原代码逻辑)
                sample_block = raw_data(separators(k)+1:end-1, idx_start:idx_end);
            else
                % 中间样本
                % data_interval(i)+1 : data_interval(i+1)-2
                sample_block = raw_data(separators(k)+1:separators(k+1)-2, idx_start:idx_end);
            end
            
            % 数据清洗 (去除异常值)
            % 1. 去除最大值不在 [0, 60000] 范围内的行
            max_vals = max(sample_block, [], 2);
            bad_rows = (max_vals > 60000) | (max_vals < 0);
            sample_block(bad_rows, :) = [];
            
            % 2. 去除第10列值大于 60000 的行 (原代码逻辑)
            if ~isempty(sample_block)
                col_10_vals = sample_block(:, 10);
                bad_rows_2 = col_10_vals > 60000;
                sample_block(bad_rows_2, :) = [];
            end
            
            % 计算平均光谱
            if ~isempty(sample_block)
                avg_spectrum = mean(sample_block, 1);
                current_X = [current_X; avg_spectrum];
            else
                % 如果样本被完全清洗掉了，填补 NaN 或 0 (这里选择跳过，后续对齐)
                % current_X = [current_X; zeros(1, length(idx_start:idx_end))];
                warning('文件 %s 第 %d 个样本数据清洗后为空。', data_filename, k);
            end
        end
        
        % 维度对齐检查
        n_x = size(current_X, 1);
        n_y = length(current_Y);
        
        if n_x ~= n_y
            min_len = min(n_x, n_y);
            current_X = current_X(1:min_len, :);
            current_Y = current_Y(1:min_len);
        end
        
        X = [X; current_X];
        Y = [Y; current_Y];
    end
    
    % 截取波长向量
    Wavelengths = Wavelengths(idx_start:idx_end);
end

function X_smooth = moving_average(X, segment)
    % 移动平均平滑
    [m, n] = size(X);
    X_smooth = zeros(m, n);
    half = floor(segment / 2);
    
    for i = 1:n
        start_idx = max(1, i - half);
        end_idx = min(n, i + half);
        % 简单的均值计算
        X_smooth(:, i) = mean(X(:, start_idx:end_idx), 2);
    end
end

function X_norm = normalize(X)
    % 最大值归一化 (Max Normalization)
    % 将每条光谱除以其最大值
    max_vals = max(X, [], 2);
    % 防止除以0
    max_vals(max_vals == 0) = 1; 
    X_norm = X ./ max_vals;
end

function X_deriv = first_derivative(X)
    % 一阶导数 (简单差分)
    % 结果列数会少1，为了保持维度通常补0或复制
    X_deriv = diff(X, 1, 2);
    % 补一列0保持维度一致
    X_deriv = [X_deriv, zeros(size(X, 1), 1)];
end
