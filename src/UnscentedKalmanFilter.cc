#include "UnscentedKalmanFilter.h"
#include <iostream>

UnscentedKalmanFilter::UnscentedKalmanFilter() 
    : alpha(1e-3), beta(2.0), kappa(0.0) {
    // 计算lambda
    lambda = alpha * alpha * (STATE_DIM + kappa) - STATE_DIM;
    
    // 初始化权重
    Wm = Eigen::VectorXd(2 * STATE_DIM + 1);
    Wc = Eigen::VectorXd(2 * STATE_DIM + 1);
    
    Wm(0) = lambda / (STATE_DIM + lambda);
    Wc(0) = lambda / (STATE_DIM + lambda) + (1 - alpha * alpha + beta);
    
    for (int i = 1; i < 2 * STATE_DIM + 1; ++i) {
        Wm(i) = 1.0 / (2 * (STATE_DIM + lambda));
        Wc(i) = 1.0 / (2 * (STATE_DIM + lambda));
    }
    
    // 初始化过程噪声和测量噪声
    Q = Eigen::MatrixXd::Zero(STATE_DIM, STATE_DIM);
    R = Eigen::MatrixXd::Zero(MEAS_DIM, MEAS_DIM);
    
    // 设置合理的噪声参数
    // 位置过程噪声
    Q(0, 0) = 0.1;  // x
    Q(1, 1) = 0.1;  // y
    Q(2, 2) = 0.1;  // z

    // 速度过程噪声
    Q(3, 3) = 1.0;  // vx
    Q(4, 4) = 1.0;  // vy
    Q(5, 5) = 1.0;  // vz

    // 加速度过程噪声（新增）
    Q(6, 6) = 20.0;  // ax - 加速度噪声更大
    Q(7, 7) = 20.0;  // ay
    Q(8, 8) = 20.0;  // az
    
    // 测量噪声
    R(0, 0) = 0.01;  // x
    R(1, 1) = 0.01;  // y
    R(2, 2) = 0.01;  // z
    
    // 初始化状态和协方差
    x = Eigen::VectorXd::Zero(STATE_DIM);
    P = Eigen::MatrixXd::Identity(STATE_DIM, STATE_DIM) * 1.0;
    
    current_timestamp = 0.0;
}

void UnscentedKalmanFilter::Initialize(const cv::Point3f& initial_position, double timestamp) {
    // 初始化状态向量
    x(0) = initial_position.x;
    x(1) = initial_position.y;
    x(2) = initial_position.z;
    x(3) = 0.0;  // vx
    x(4) = 0.0;  // vy
    x(5) = 0.0;  // vz
    x(6) = 0.0;  // ax 
    x(7) = 0.0;  // ay 
    x(8) = 0.0;  // az 
    
    // 初始化协方差矩阵
    P = Eigen::MatrixXd::Identity(STATE_DIM, STATE_DIM) * 1.0;
    P(0, 0) = 0.1;  // x
    P(1, 1) = 0.1;  // y
    P(2, 2) = 0.1;  // z
    P(3, 3) = 1.0;  // vx
    P(4, 4) = 1.0;  // vy
    P(5, 5) = 1.0;  // vz
    P(6, 6) = 5.0;   // ax - 初始加速度不确定性较大
    P(7, 7) = 5.0;   // ay
    P(8, 8) = 5.0;   // az
    
    current_timestamp = timestamp;
}

void UnscentedKalmanFilter::GenerateSigmaPoints(Eigen::MatrixXd& sigma_points) const {
    // 计算平方根矩阵
    Eigen::MatrixXd sqrt_P;
    try {
        sqrt_P = ((STATE_DIM + lambda) * P).llt().matrixL();
    } catch (...) {
        // 若LLT分解失败，添加微小扰动使其正定
        Eigen::MatrixXd eps = Eigen::MatrixXd::Identity(STATE_DIM, STATE_DIM) * 1e-6;
        sqrt_P = ((STATE_DIM + lambda) * (P + eps)).llt().matrixL();
        std::cerr << "协方差矩阵非正定，已添加微小扰动" << std::endl;
    }
    
    // 分配sigma点矩阵
    sigma_points = Eigen::MatrixXd(STATE_DIM, 2 * STATE_DIM + 1);
    
    // 第一个sigma点是当前状态
    sigma_points.col(0) = x;
    
    // 生成剩余的sigma点
    for (int i = 0; i < STATE_DIM; ++i) {
        sigma_points.col(i + 1) = x + sqrt_P.col(i);
        sigma_points.col(STATE_DIM + i + 1) = x - sqrt_P.col(i);
    }
}

Eigen::VectorXd UnscentedKalmanFilter::StateTransition(const Eigen::VectorXd& state, double dt) const {
    Eigen::VectorXd new_state = state;
    double drag_coeff = 0.1; // 阻力系数
    
    // 位置更新（考虑加速度）
    new_state(0) += state(3) * dt + 0.5 * state(6) * dt * dt;  // x = x + vx*dt + 0.5*ax*dt²
    new_state(1) += state(4) * dt + 0.5 * state(7) * dt * dt;  // y = y + vy*dt + 0.5*ay*dt²
    new_state(2) += state(5) * dt + 0.5 * state(8) * dt * dt;  // z = z + vz*dt + 0.5*az*dt²

    // 速度更新（考虑加速度和阻力）
    new_state(3) += state(6) * dt - drag_coeff * state(3) * dt;  // vx = vx + ax*dt - 阻力
    new_state(4) += state(7) * dt - drag_coeff * state(4) * dt;  // vy = vy + ay*dt - 阻力
    new_state(5) += state(8) * dt - drag_coeff * state(5) * dt;  // vz = vz + az*dt - 阻力
    
    // 加速度缓慢衰减（模拟真实世界的加速度变化）
    // new_state(6) *= 0.95;  // ax
    // new_state(7) *= 0.95;  // ay
    // new_state(8) *= 0.95;  // az
    
    return new_state;
}

Eigen::VectorXd UnscentedKalmanFilter::MeasurementFunction(const Eigen::VectorXd& state) const {
    // 测量函数只返回位置部分
    Eigen::VectorXd measurement(MEAS_DIM);
    measurement(0) = state(0);  // x
    measurement(1) = state(1);  // y
    measurement(2) = state(2);  // z
    
    return measurement;
}

void UnscentedKalmanFilter::ComputeWeightedMeanAndCovariance(
    const Eigen::MatrixXd& sigma_points,
    const Eigen::VectorXd& mean_weights,
    const Eigen::VectorXd& cov_weights,
    Eigen::VectorXd& mean,
    Eigen::MatrixXd& covariance) const {
    
    int n = sigma_points.rows();
    int num_sigma = sigma_points.cols();
    
    // 计算加权均值
    mean = Eigen::VectorXd::Zero(n);
    for (int i = 0; i < num_sigma; ++i) {
        mean += mean_weights(i) * sigma_points.col(i);
    }
    
    // 计算加权协方差
    covariance = Eigen::MatrixXd::Zero(n, n);
    for (int i = 0; i < num_sigma; ++i) {
        Eigen::VectorXd diff = sigma_points.col(i) - mean;
        covariance += cov_weights(i) * diff * diff.transpose();
    }
}

void UnscentedKalmanFilter::Predict(double dt) {
    // 1. 生成sigma点
    Eigen::MatrixXd sigma_points(STATE_DIM, 2 * STATE_DIM + 1);
    GenerateSigmaPoints(sigma_points);
    
    // 2. 通过状态转移函数传播sigma点
    Eigen::MatrixXd predicted_sigma_points(STATE_DIM, 2 * STATE_DIM + 1);
    for (int i = 0; i < 2 * STATE_DIM + 1; ++i) {
        predicted_sigma_points.col(i) = StateTransition(sigma_points.col(i), dt);
    }
    
    // 3. 计算预测状态的均值和协方差
    Eigen::VectorXd predicted_x;
    Eigen::MatrixXd predicted_P;
    ComputeWeightedMeanAndCovariance(predicted_sigma_points, Wm, Wc, predicted_x, predicted_P);
    
    // 4. 添加过程噪声
    predicted_P += Q;
    
    // 更新状态和协方差
    x = predicted_x;
    P = predicted_P;
}

void UnscentedKalmanFilter::Update(const cv::Point3f& measurement, double timestamp) {
    double dt = timestamp - current_timestamp;
    current_timestamp = timestamp;
    
    // 首先进行预测
    if (dt > 0) {
        Predict(dt);
    }
    
    // 1. 生成sigma点
    Eigen::MatrixXd sigma_points(STATE_DIM, 2 * STATE_DIM + 1);
    GenerateSigmaPoints(sigma_points);
    
    // 2. 通过测量函数传播sigma点
    Eigen::MatrixXd measurement_sigma_points(MEAS_DIM, 2 * STATE_DIM + 1);
    for (int i = 0; i < 2 * STATE_DIM + 1; ++i) {
        measurement_sigma_points.col(i) = MeasurementFunction(sigma_points.col(i));
    }
    
    // 3. 计算预测测量的均值和协方差
    Eigen::VectorXd predicted_measurement;
    Eigen::MatrixXd Pyy;
    ComputeWeightedMeanAndCovariance(measurement_sigma_points, Wm, Wc, predicted_measurement, Pyy);
    
    // 4. 添加测量噪声
    Pyy += R;
    
    // 5. 计算状态和测量的互协方差
    Eigen::MatrixXd Pxy = Eigen::MatrixXd::Zero(STATE_DIM, MEAS_DIM);
    for (int i = 0; i < 2 * STATE_DIM + 1; ++i) {
        Eigen::VectorXd state_diff = sigma_points.col(i) - x;
        Eigen::VectorXd meas_diff = measurement_sigma_points.col(i) - predicted_measurement;
        Pxy += Wc(i) * state_diff * meas_diff.transpose();
    }
    
    // 6. 计算卡尔曼增益
    Eigen::MatrixXd K = Pxy * Pyy.inverse();
    
    // 7. 创建实际测量向量
    Eigen::VectorXd z(MEAS_DIM);
    z(0) = measurement.x;
    z(1) = measurement.y;
    z(2) = measurement.z;
    
    // 8. 更新状态和协方差
    x = x + K * (z - predicted_measurement);
    P = P - K * Pyy * K.transpose();
}

cv::Point3f UnscentedKalmanFilter::GetPosition() const {
    return cv::Point3f(x(0), x(1), x(2));
}

cv::Point3f UnscentedKalmanFilter::GetVelocity() const {
    return cv::Point3f(x(3), x(4), x(5));
}

cv::Point3f UnscentedKalmanFilter::GetAcceleration() const {
    return cv::Point3f(x(6), x(7), x(8));
}

std::vector<std::pair<double, std::pair<cv::Point3f, Eigen::MatrixXd>>> UnscentedKalmanFilter::PredictFutureTrajectory(double duration, double dt) const {
    std::vector<std::pair<double, std::pair<cv::Point3f, Eigen::MatrixXd>>> trajectory;
    double current_pred_ts = current_timestamp;  // 从当前时间开始预测
    // 使用局部变量，不修改成员变量
    Eigen::VectorXd temp_x = x;
    Eigen::MatrixXd temp_P = P;
    
    for (double t = 0; t < duration; t += dt) {
        // 1. 保存当前预测点的：时间戳（位置 + 协方差）
        
        current_pred_ts += dt;  // 计算当前预测点的时间戳
        trajectory.emplace_back(
            current_pred_ts,  // 补充时间戳
            std::make_pair(
                cv::Point3f(temp_x(0), temp_x(1), temp_x(2)),
                temp_P
            )
        );


        
        // trajectory.emplace_back(
        //     cv::Point3f(temp_x(0), temp_x(1), temp_x(2)),
        //     temp_P
        // );

        // 2. 生成 Sigma 点
        Eigen::MatrixXd sigma_points(STATE_DIM, 2 * STATE_DIM + 1);
        GenerateSigmaPointsFromState(temp_x, temp_P, sigma_points);

        // 3. 通过状态转移函数传播 Sigma 点
        Eigen::MatrixXd predicted_sigma_points(STATE_DIM, 2 * STATE_DIM + 1);
        for (int i = 0; i < 2 * STATE_DIM + 1; ++i) {
            predicted_sigma_points.col(i) = StateTransition(sigma_points.col(i), dt);
        }

        // 4. 计算预测状态的均值和协方差
        Eigen::VectorXd predicted_x;
        Eigen::MatrixXd predicted_P;
        ComputeWeightedMeanAndCovariance(predicted_sigma_points, Wm, Wc, predicted_x, predicted_P);

        // 5. 添加过程噪声
        predicted_P += Q;

        // 6. 更新临时状态和协方差
        temp_x = predicted_x;
        temp_P = predicted_P;
    }

    return trajectory;

}

void UnscentedKalmanFilter::GenerateSigmaPointsFromState(
    const Eigen::VectorXd& state,
    const Eigen::MatrixXd& covariance,
    Eigen::MatrixXd& sigma_points) const {

    // 计算平方根矩阵
    Eigen::MatrixXd sqrt_P;
    try {
        sqrt_P = ((STATE_DIM + lambda) * covariance).llt().matrixL();
    } catch (...) {
        // 若LLT分解失败，添加微小扰动使其正定
        Eigen::MatrixXd eps = Eigen::MatrixXd::Identity(STATE_DIM, STATE_DIM) * 1e-6;
        sqrt_P = ((STATE_DIM + lambda) * (covariance + eps)).llt().matrixL();
        std::cerr << "协方差矩阵非正定，已添加微小扰动" << std::endl;
    }
    

    // 分配 Sigma 点矩阵
    sigma_points = Eigen::MatrixXd(STATE_DIM, 2 * STATE_DIM + 1);

    // 第一个 Sigma 点是当前状态
    sigma_points.col(0) = state;

    // 生成剩余的 Sigma 点
    for (int i = 0; i < STATE_DIM; ++i) {
        sigma_points.col(i + 1) = state + sqrt_P.col(i);
        sigma_points.col(STATE_DIM + i + 1) = state - sqrt_P.col(i);
    }
}

double UnscentedKalmanFilter::GetCurrentTimestamp() const {
    return current_timestamp;
}
