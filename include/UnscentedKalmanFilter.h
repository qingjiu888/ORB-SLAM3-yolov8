#ifndef UNSCENTED_KALMAN_FILTER_H
#define UNSCENTED_KALMAN_FILTER_H

#include <Eigen/Dense>
#include <vector>
#include <opencv2/opencv.hpp>

class UnscentedKalmanFilter {
public:
    // 状态维度：位置(x,y,z) + 速度(vx,vy,vz) = 6维
    static const int STATE_DIM = 9;
    // 测量维度：3D位置(x,y,z) = 3维
    static const int MEAS_DIM = 3;
    
    // 构造函数
    UnscentedKalmanFilter();
    
    // 初始化滤波器
    void Initialize(const cv::Point3f& initial_position, double timestamp);
    
    // 预测步骤
    void Predict(double dt);
    
    // 更新步骤
    void Update(const cv::Point3f& measurement, double timestamp);
    
    // 获取当前状态
    cv::Point3f GetPosition() const;
    cv::Point3f GetVelocity() const;
    cv::Point3f GetAcceleration() const;
    
    // 预测未来轨迹
    std::vector<std::pair<double, std::pair<cv::Point3f, Eigen::MatrixXd>>> PredictFutureTrajectory(double duration, double dt) const;
    
    // 获取当前时间戳
    double GetCurrentTimestamp() const;
    void GenerateSigmaPointsFromState(
        const Eigen::VectorXd& state,
        const Eigen::MatrixXd& covariance,
        Eigen::MatrixXd& sigma_points)const;
    
private:
    // UKF参数
    double alpha;  // 控制sigma点的分布，通常设置为1e-3
    double beta;   // 包含先验分布的知识，高斯分布最优值为2
    double kappa;  // 次要缩放参数，通常设置为0
    double lambda; // 复合参数 = alpha^2 * (STATE_DIM + kappa) - STATE_DIM
    
    // 权重
    Eigen::VectorXd Wm; // 均值权重
    Eigen::VectorXd Wc; // 协方差权重
    
    // 状态和协方差
    Eigen::VectorXd x; // 状态向量 [x, y, z, vx, vy, vz]
    Eigen::MatrixXd P; // 状态协方差矩阵
    
    // 过程噪声和测量噪声
    Eigen::MatrixXd Q; // 过程噪声协方差
    Eigen::MatrixXd R; // 测量噪声协方差
    
    // 时间戳
    double current_timestamp;
    
    // 生成Sigma点
    void GenerateSigmaPoints(Eigen::MatrixXd& sigma_points) const;
    
    // 状态转移函数
    Eigen::VectorXd StateTransition(const Eigen::VectorXd& state, double dt) const;
    
    // 测量函数
    Eigen::VectorXd MeasurementFunction(const Eigen::VectorXd& state) const;
    
    // 计算加权均值和协方差
    void ComputeWeightedMeanAndCovariance(const Eigen::MatrixXd& sigma_points, 
                                         const Eigen::VectorXd& mean_weights,
                                         const Eigen::VectorXd& cov_weights,
                                         Eigen::VectorXd& mean,
                                         Eigen::MatrixXd& covariance) const;
};

#endif // UNSCENTED_KALMAN_FILTER_H