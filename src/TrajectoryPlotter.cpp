#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>
#include "TrajectoryPlotter.h"
#include <cmath>
#include <stdexcept>

// 计算两个点之间的欧氏距离
double euclideanDistance(const cv::Rect& rect1, const cv::Rect& rect2) {
     // --- 步骤 1: 计算 rect1 的中心点 ---
    // 使用 double 类型进行计算以保证精度
    double x1 = rect1.x + rect1.width / 2.0;
    double y1 = rect1.y + rect1.height / 2.0;

    // --- 步骤 2: 计算 rect2 的中心点 ---
    double x2 = rect2.x + rect2.width / 2.0;
    double y2 = rect2.y + rect2.height / 2.0;

    // --- 步骤 3: 应用欧几里得距离公式 ---
    // 计算x方向和y方向的差值
    double dx = x2 - x1;
    double dy = y2 - y1;

    // 计算平方和的平方根
    double distance = std::sqrt(std::pow(dx, 2) + std::pow(dy, 2));

    return distance;

}

// 计算两个矩形的交并比(IoU)
double calculateIoU(const cv::Rect& rect1, const cv::Rect& rect2) {
    // 计算交集矩形
    int x1 = std::max(rect1.x, rect2.x);
    int y1 = std::max(rect1.y, rect2.y);
    int x2 = std::min(rect1.x + rect1.width, rect2.x + rect2.width);
    int y2 = std::min(rect1.y + rect1.height, rect2.y + rect2.height);
    

    // 计算交集面积
    int intersectionArea = std::max(0, x2 - x1) * std::max(0, y2 - y1);
    if (intersectionArea == 0) return 0.0;
    
    // 计算并集面积
    int area1 = rect1.width * rect1.height;
    int area2 = rect2.width * rect2.height;
    int unionArea = area1 + area2 - intersectionArea;
    
    // 返回IoU
    return static_cast<double>(intersectionArea) / unionArea;
}

/**
 * 生成匈牙利算法所需的代价矩阵
 * @param box_old 旧的边界框容器
 * @param rotatedBox_old 旧的旋转框容器
 * @param box_new 新的边界框容器
 * @param rotatedBox_new 新的旋转框容器
 * @param weight_iou IoU在代价中的权重（范围0-1）
 * @return 代价矩阵，cost[i][j]表示旧目标i与新目标j的匹配代价
 */
std::vector<std::vector<double>> generateCostMatrix(
    const std::vector<cv::Rect>& box_old,
    std::vector<std::string>classNames_old,
    const std::vector<cv::Rect>& box_new,
    std::vector<std::string>classNames_new,
    double weight_iou) {
    
    // 检查输入容器大小是否匹配
    if (box_old.size() != classNames_old.size() || 
        box_new.size() != classNames_new.size()) {
        throw std::invalid_argument("容器大小不匹配");
    }
    
    int n = box_old.size();    // 旧目标数量
    int m = box_new.size();    // 新目标数量

    
    // 初始化代价矩阵
    std::vector<std::vector<double>> costMatrix(n, std::vector<double>(m, 0.0));
    
//    /* ---------- 打印 box_old 的中心 ---------- */
//     std::cout << "box_old 中心点:\n";
//     for (int j = 0; j < n; ++j) {
//         double x1 = box_old[j].x + box_old[j].width / 2.0;
//         double y1 = box_old[j].y + box_old[j].height / 2.0;
//         std::cout << "  [" << j << "] (" << x1 << ", " << y1 << ")\n";
//     }
//     std::cout << std::endl;
//     /* ---------------------------------------- */
//    /* ---------- 打印 box_new 的中心 ---------- */
//     std::cout << "box_new 中心点:\n";
//     for (int j = 0; j < m; ++j) {
//         double x1 = box_new[j].x + box_new[j].width / 2.0;
//         double y1 = box_new[j].y + box_new[j].height / 2.0;
//         std::cout << "  [" << j << "] (" << x1 << ", " << y1 << ")\n";
//     }
//     std::cout << std::endl;
//     /* ---------------------------------------- */    

    // 计算每个旧目标与新目标之间的代价
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            // 1. 计算欧氏距离（基于旋转框中心点）
            double dist = euclideanDistance(box_old[i], box_new[j]);
            // std::cout << "dist: " << dist << std::endl;
            // 2. 计算IoU（基于普通边界框）
            double iou = calculateIoU(box_old[i], box_new[j]);
            // 3. 查看类别是否相同，不然就设置代价为极大
            double name=0;
            if(classNames_old[i]==classNames_new[j]){
                name=0;
            }else{
                name=1000;
            }
            
            // 4. 计算综合代价：距离(越小越好) + (1-IoU)(越小越好)
            // 使用权重平衡两者的影响
            double cost = (1 - weight_iou) * dist + weight_iou * (1 - iou)+name;
            
            costMatrix[i][j] = cost;
        }
    }
    
    return costMatrix;
}


TrajectoryPlotter::TrajectoryPlotter(int id, const cv::Point2f& initialPoint, const cv::Point3f& worldPoint, double timestamp,std::string category)
   : mId(id), mbActive(true) 
{
    mvPathPoints.push_back(initialPoint);
    mvWorldPoints.push_back(worldPoint);
    mvTimestamps.push_back(timestamp);
    mcategory = category;
    // 初始化 UKF
    InitializeUKF(worldPoint, timestamp);
}

TrajectoryPlotter::~TrajectoryPlotter(){}

void TrajectoryPlotter::AddPoint(const cv::Point2f& newPoint, const cv::Point3f& worldPoint, double timestamp,bool is_predicted)
{
    if (mbActive) {
        mvPathPoints.push_back(newPoint);
        mvWorldPoints.push_back(worldPoint);
        mvTimestamps.push_back(timestamp);

    
    // 2. UKF 更新（每点都 update → 得平滑点）
    if (!mbUKFInitialized) {
        InitializeUKF(worldPoint, timestamp);
        mvSmoothedWorldPoints.push_back(worldPoint); // 第 1 点
    } else {
        
        mUKF.Update(worldPoint, timestamp);
        mvSmoothedWorldPoints.push_back(mUKF.GetPosition());
        ApplySavitzkyGolayFilter();

    }

    // // 3. 每点都预测未来
    // mvPredictedTrajectory.clear();
    // auto fut = mUKF.PredictFutureTrajectory(0.5, 0.05); // 1 s, 0.1 步
    // for (const auto& [t, pt_cov] : fut)
    //     mvPredictedTrajectory.push_back(pt_cov.first);

    // 4. 发布 MarkerArray（历史 + 预测）

    // // ====== 新增：打印数据以验证 ======
    // std::cout << "--- TrajectoryPlotter " << mId << " Update ---" << std::endl;
    // std::cout << "New Raw Point: (" << worldPoint.x << ", " << worldPoint.y << ", " << worldPoint.z << ")" << std::endl;
    
    // // 打印平滑后的点（也就是 UKF 当前估计的位置）
    // if (!mvSmoothedWorldPoints.empty()) {
    //     cv::Point3f smoothed_pos = mvSmoothedWorldPoints.back();
    //     std::cout << "Smoothed/Estimated Position: (" << smoothed_pos.x << ", " << smoothed_pos.y << ", " << smoothed_pos.z << ")" << std::endl;
    // }

    // // 打印预测轨迹
    // std::cout << "Predicted Trajectory (next 2 seconds):" << std::endl;
    // for (size_t i = 0; i < mvPredictedTrajectory.size(); ++i) {
    //     const auto& p = mvPredictedTrajectory[i];
    //     std::cout << "  [" << i * 0.1 << "s]: (" << p.x << ", " << p.y << ", " << p.z << ")" << std::endl;
    // }
    // std::cout << "------------------------------------" << std::endl;

    }
}

void TrajectoryPlotter::SetInactive()
{
    mbActive = false;
}

cv::Point3f compute3DPoint(
    const cv::Mat& imDepth,
    const cv::Point2f& center2d,
    const Sophus::SE3f& Tcw) {
    

    cv::Point3f defaultPoint(0, 0, 0); // 默认返回点


    // 1. 检查输入有效性
    if (imDepth.empty() || imDepth.type() != CV_32F) {
        // std::cerr << "compute3DPoint error: 无效的深度图（必须为CV_32F类型）" << std::endl;
        return defaultPoint;
    }


    // 3. 转换像素坐标（四舍五入）
    int u = static_cast<int>(center2d.x + 0.5f);
    int v = static_cast<int>(center2d.y + 0.5f);
    // 4. 检查像素坐标范围
    if (u < 0 || u >= imDepth.cols || v < 0 || v >= imDepth.rows) {
        // std::cerr << "compute3DPoint error: 目标中心超出深度图范围（u=" << u << ", v=" << v << "）" << std::endl;
        return defaultPoint;
    }

    // 5. 获取深度值（已通过DepthMapFactor处理）
    float depth = imDepth.at<float>(v, u);

    // 6. 过滤无效深度
    if (depth <= 0.01f || depth > 10.0f) { // 可根据场景调整阈值
        // std::cerr << "compute3DPoint error: 无效深度值（" << depth << "米）" << std::endl;
        return defaultPoint;
    }else{
        // std::cerr << "有效" << std::endl;
    }

    // 7. 像素坐标 -> 相机坐标系3D点
    // float x_cam = (u - Camera::cx) * depth / Camera::fx;
    // float y_cam = (v - Camera::cy) * depth / Camera::fy;
    // float z_cam = depth;
    float x_cam = (u - Camera::cx) * depth / Camera::fx;
    // float y_cam = (v - Camera::cy) * depth / Camera::fy;
    float y_cam = (v - Camera::cy) * depth / Camera::fy;
    float z_cam = depth;
    //cout<<"x:"<<u << endl;
    // cout<<"y:"<<v << endl;
    //cout<< "轨迹的内参：" << Camera::cx << ", "<< Camera::fx << "," << Camera::cy << "," << Camera::fy << endl;
    //cout<<"原始点:"<<"x_cam:"<<x_cam<< ", "<<"y_cam:"<<y_cam << endl;
    // cout<<"原始点:"<<"x_cam:"<<x_cam<< ", "<<"y_cam:"<<y_cam << ","<< "z_cam:"<< z_cam<< endl;
    
    

    // 8. 相机坐标系 -> 世界坐标系
    Sophus::SE3f Twc = Tcw.inverse();
    Eigen::Vector3f point_cam(x_cam, y_cam, z_cam);
    Eigen::Vector3f point_world = Twc * point_cam;
    // cout << "=== 详细调试信息 ===" << endl;
    // cout << "像素坐标: (" << u << ", " << v << ")" << endl;
    // cout << "深度值: " << depth << endl;
    // cout << "相机坐标: " << point_cam.transpose() << endl;
    // cout << "世界坐标: " << point_world.transpose() << endl;
    //cout<<"轨迹点:"<<point_world.x()<< ", "<<point_world.y() << "," << point_world.z()<< endl;

    Eigen::Vector3f point_transformed;
    // point_transformed.x() = -point_world.y();   
    // point_transformed.y() = -point_world.x();
    // point_transformed.z() = point_world.z();
    point_transformed.x() = point_world.z(); 
    point_transformed.y() = -point_world.x();
    point_transformed.z() = -point_world.y()+0.5;  
    // cout<<"轨迹点:"<<point_transformed.x()<< ", "<<point_transformed.y() << "," << point_transformed.z()<< endl;
    // std::cout << "*************************************************************************" << std::endl;
    // cout << "变换后坐标: " << point_transformed.transpose() << endl;
    // cout << "=========================" << endl;    
    return cv::Point3f(point_transformed.x(), point_transformed.y(), point_transformed.z());
}

void TrajectoryPlotter::InitializeUKF(const cv::Point3f& worldPoint, double timestamp) {

    mUKF.Initialize(worldPoint, timestamp);
    mbUKFInitialized = true;

    // std::cout << "TrajectoryPlotter " << mId << " UKF initialized." << std::endl;
}

std::vector<std::pair<double, std::pair<cv::Point3f, Eigen::MatrixXd>>> TrajectoryPlotter::PredictFutureTrajectory(double duration, double dt) const {
    if (!mbUKFInitialized) {
        std::cerr << "UKF not initialized, cannot predict." << std::endl;
        return {};
    }
    return mUKF.PredictFutureTrajectory(duration, dt);
}

void TrajectoryPlotter::ApplySavitzkyGolayFilter() {
    size_t n = mvSmoothedWorldPoints.size();
    if (n < 5) return;
    
    std::vector<cv::Point3f> smoothed = mvSmoothedWorldPoints;
    
    // 5点Savitzky-Golay系数
    const std::vector<double> coeffs = {-3, 12, 17, 12, -3};
    const double denom = 35.0;
    
    // 处理所有点，边界点使用较小的窗口
    for (size_t i = 0; i < n; ++i) {
        if (i == 0 || i == 1 || i == n-2 || i == n-1) {
            // 边界点：使用3点移动平均
            int start = std::max(0, (int)i - 1);
            int end = std::min((int)n - 1, (int)i + 1);
            int count = end - start + 1;
            
            cv::Point3f sum(0, 0, 0);
            for (int j = start; j <= end; ++j) {
                sum += mvSmoothedWorldPoints[j];
            }
            smoothed[i] = sum / count;
        } else {
            // 中间点：使用5点Savitzky-Golay
            cv::Point3f sum(0, 0, 0);
            for (int j = -2; j <= 2; ++j) {
                const cv::Point3f& point = mvSmoothedWorldPoints[i + j];
                double coeff = coeffs[j + 2];
                sum.x += point.x * coeff;
                sum.y += point.y * coeff;
                sum.z += point.z * coeff;
            }
            smoothed[i].x = sum.x / denom;
            smoothed[i].y = sum.y / denom;
            smoothed[i].z = sum.z / denom;
        }
    }
    
    mvSmoothedWorldPoints = smoothed;
}
cv::Point3f TrajectoryPlotter::GetLast3DPoint() const 
{ 
    return mvWorldPoints.back(); 
}

//将轨迹转成[px,py,vx,vy,ax,ay]格式，速度和加速度由历史三维轨迹通过有限差分计算得到，用于构造轨迹预测模型的状态输入。
// std::vector<std::vector<float>>TrajectoryPlotter::ExportForPrediction() const
// {
//     std::vector<std::vector<float>> traj;

//     size_t N = mvWorldPoints.size();
//     if (N < 3) return traj;

//     for (size_t i = 2; i < N; ++i)
//     {
//         const auto& p0 = mvWorldPoints[i - 2];
//         const auto& p1 = mvWorldPoints[i - 1];
//         const auto& p2 = mvWorldPoints[i];

//         double t0 = mvTimestamps[i - 2];
//         double t1 = mvTimestamps[i - 1];
//         double t2 = mvTimestamps[i];

//         double dt1 = t1 - t0;
//         double dt2 = t2 - t1;
//         if (dt1 <= 0 || dt2 <= 0) continue;

//         float px = p2.x;
//         float py = p2.y;

//         float vx = (p2.x - p1.x) / dt2;
//         float vy = (p2.y - p1.y) / dt2;

//         float ax = ((p2.x - p1.x) / dt2 -
//                     (p1.x - p0.x) / dt1) / dt2;
//         float ay = ((p2.y - p1.y) / dt2 -
//                     (p1.y - p0.y) / dt1) / dt2;

//         traj.push_back({px, py, vx, vy, ax, ay});
//     }
//     return traj;
// }
std::vector<std::vector<float>> TrajectoryPlotter::ExportForPrediction() const
{
    std::vector<std::vector<float>> traj;

    size_t N = mvWorldPoints.size();
    if (N < 1) return traj;

    for (size_t i = 0; i < N; ++i)
    {
        const auto& p = mvWorldPoints[i];

        float px = p.x;
        float py = p.y;

        traj.push_back({px, py});
    }

    return traj;
}