#ifndef TRAJECTORY_PLOTTER_H
#define TRAJECTORY_PLOTTER_H

#include <vector>
#include <opencv2/opencv.hpp>
#include "System.h"
#include "UnscentedKalmanFilter.h"

#include <ros/ros.h>          // 用于 ros::Publisher
#include <sophus/se3.hpp>     // 用于 Sophus::SE3f
#include <Eigen/Dense>        // 确保Eigen类型可识别

#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>
    

/**
 * 计算两个点之间的欧氏距离
 * @param rect1 第一个矩形
 * @param rect2 第二个矩形
 * @return 两点间的欧氏距离
 */
double euclideanDistance(const cv::Rect& rect1, const cv::Rect& rect2);

/**
 * 计算两个矩形的交并比(IoU)
 * @param rect1 第一个矩形
 * @param rect2 第二个矩形
 * @return 两个矩形的交并比（范围0-1）
 */
double calculateIoU(const cv::Rect& rect1, const cv::Rect& rect2);

/**
 * 生成匈牙利算法所需的代价矩阵
 * @param box_old 旧的边界框容器
 * @param rotatedBox_old 旧的旋转框容器
 * @param box_new 新的边界框容器
 * @param rotatedBox_new 新的旋转框容器
 * @param weight_iou IoU在代价中的权重（范围0-1，默认0.5）
 * @return 代价矩阵，cost[i][j]表示旧目标i与新目标j的匹配代价
 * @throw std::invalid_argument 当输入容器大小不匹配时抛出
 */
std::vector<std::vector<double>> generateCostMatrix(
    const std::vector<cv::Rect>& box_old,
    std::vector<std::string>classNames_old,
    const std::vector<cv::Rect>& box_new,
    std::vector<std::string>classNames_new,
    double weight_iou = 0.7);

/**
 * @brief 将目标中心点转换为世界坐标系下的3D点（返回cv::Point3f）
 * @param imDepth 处理后的深度图（CV_32F类型，单位：米）
 * @param center2d 目标中心的2D像素坐标
 * @param mTcw 相机到世界的位姿矩阵（3x4或4x4）
 * @return 世界坐标系下的3D点（cv::Point3f），失败时返回(0,0,0)
 */
cv::Point3f compute3DPoint(
    const cv::Mat& imDepth,
    const cv::Point2f& center2d,
    const Sophus::SE3f& Tcw
);

class TrajectoryPlotter
{
public:
     // --- 轨迹的唯一标识符 ---
    int mId; // 每个轨迹都有一个独一无二的ID
    // --- 轨迹的状态 ---
    bool mbActive; // 标记这个轨迹是否还“活跃”（即目标是否还在视野内）
    // --- 存储轨迹的历史信息 ---
    std::vector<cv::Point2f> mvPathPoints; // 存储目标在图像平面上的2D轨迹点(即分割得到的box的中心点)
    std::vector<cv::Point3f> mvWorldPoints; //存储目标在世界坐标系下的3D轨迹点
    std::vector<double> mvTimestamps;      // 存储每个轨迹点对应的时间戳
    std::string mcategory;
    // UKF 相关
    UnscentedKalmanFilter mUKF;              // 每个目标一个 UKF
    bool mbUKFInitialized;                   // UKF 是否已初始化
    // 平滑后的轨迹和预测轨迹

    std::vector<cv::Point3f> mvPredictedTrajectory; // 预测轨迹（点+协方差）
    
    std::vector<cv::Point3f> mvSmoothedWorldPoints;  // 平滑后的轨迹点
    std::vector<double> mvSmoothedTimestamps;        // 平滑后的时间戳
    int mnLastSmoothedPointCount;                     // 上次平滑时的点数
    std::string msTargetType;                         // 目标类型（行人、车辆等）
    
    // ROS相关
    ros::Publisher mTrajectoryPub;                    // 轨迹发布器
    ros::Publisher mMarkerPub;                        // 标记发布器

    int lost_age = 0;                // 连续未匹配帧数
    int max_lost_age = 30;           // 最大维持帧数（可配置）
    bool in_prediction_mode = false; // 是否处于预测维持模式
    
    //存储预测轨迹（按帧索引）
    std::map<int, cv::Point3f> predicted_frames; // 帧ID -> 预测位置

public:
    TrajectoryPlotter(int id, const cv::Point2f& initialPoint, const cv::Point3f& worldPoint, double timestamp,std::string category);
    ~TrajectoryPlotter();
    void AddPoint(const cv::Point2f& newPoint, const cv::Point3f& worldPoint, double timestamp, bool is_predicted = false);
    void SetInactive();
    // 新增：UKF 初始化
    void InitializeUKF(const cv::Point3f& worldPoint, double timestamp);
    // 新增：预测未来轨迹
    std::vector<std::pair<double, std::pair<cv::Point3f, Eigen::MatrixXd>>> PredictFutureTrajectory(double duration, double dt) const;
    void ApplySavitzkyGolayFilter();
    cv::Point3f GetLast3DPoint() const ;
    std::vector<std::vector<float>>ExportForPrediction() const;
    
};




#endif 
