#ifndef POINTCLOUDMAPPING_H
#define POINTCLOUDMAPPING_H

#include "System.h"
#include <condition_variable>

#include <pcl/common/transforms.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl_ros/transforms.h>
#include <pcl_conversions/pcl_conversions.h>

using namespace ORB_SLAM3;

class PointCloudMapping
{

public:
    typedef pcl::PointXYZRGBA PointT;
    typedef pcl::PointCloud<PointT> PointCloud;

    PointCloudMapping( double resolution_ );
    void Cloud_transform(pcl::PointCloud<pcl::PointXYZRGBA>& source, pcl::PointCloud<pcl::PointXYZRGBA>& out);
    // Inserting a keyframe updates the map once
    void insertKeyFrame( KeyFrame* kf, cv::Mat& color, cv::Mat& depth, cv::Mat& mask ,cv::Mat& box,cv::Mat mDynamicMaskall);
    void shutdown();
    void viewer();
    void public_cloud( pcl::PointCloud<pcl::PointXYZRGBA> &cloud_kf);

    enum DynamicMode
    {
        MODE_NONE = 0,
        MODE_BBOX = 1,
        MODE_MASK = 2
    };

    DynamicMode dynamic_mode;

protected:
    PointCloud::Ptr generatePointCloud(KeyFrame* kf, cv::Mat& color, cv::Mat& depth,cv::Mat& mask,cv::Mat& box, cv::Mat& mDynamicMaskall);
    cv::Mat filterDepthWithDynamicMasks(cv::Mat mDynamicMaskall, cv::Mat& depth);

    cv::Mat filterDepthWithBBox(cv::Mat boxMask, cv::Mat& depth);

    PointCloud::Ptr globalMap;

    PointCloud::Ptr KfMap;
    boost::shared_ptr<thread>  viewerThread;

    bool    shutDownFlag    =false;
    std::mutex   shutDownMutex;

    std::condition_variable  keyFrameUpdated;
    std::condition_variable  kfMapUpdated;
    std::mutex               keyFrameUpdateMutex;

    // Data to generate point clouds
    std::vector<KeyFrame*>       keyframes;
    std::vector<cv::Mat>         semanticImgs;
    std::vector<cv::Mat>         semanticImgs_color;
    std::vector<cv::Mat>         maskImgs;
    std::vector<cv::Mat>         boxImgs;
    std::vector<cv::Mat>         colorImgs;
    std::vector<cv::Mat>         depthImgs;
    std::vector<cv::Mat>         DynamicMaskallImgs;
    
    std::mutex                   keyframeMutex;
    std::mutex                   kfMapMutex;
    std::mutex                   globalMapMutex;
    uint16_t                lastKeyframeSize =0;

    double resolution = 0.05;
    pcl::VoxelGrid<PointT>  voxel;
    pcl::StatisticalOutlierRemoval<PointT> sor;
};

#endif // POINTCLOUDMAPPING_H
