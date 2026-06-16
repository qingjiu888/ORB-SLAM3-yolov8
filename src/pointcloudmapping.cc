#include "pointcloudmapping.h"

#include "ros/ros.h"
#include "sensor_msgs/PointCloud2.h"
#include <tf/transform_broadcaster.h>

#include <pcl/filters/statistical_outlier_removal.h>

pcl::PointCloud<pcl::PointXYZRGBA> pcl_filter;
ros::Publisher pclPoint_pub;        // pclPoint_pub 是一个发布器对象
ros::Publisher octomap_pub;         // not used
sensor_msgs::PointCloud2 pcl_point; // sensor_msgs::PointCloud2 是 ROS 中用于表示点云数据的消息类型。它是一种通用的点云消息格式，适用于在 ROS 系统中进行点云数据的传输。

pcl::PointCloud<pcl::PointXYZRGBA> pcl_cloud_kf; // 用于存储与关键帧相关的点云数据

PointCloudMapping::PointCloudMapping(double resolution_) // 该函数是PointCloudMapping类的构造函数，用于初始化点云映射对象，设置体素滤波器的分辨率，配置统计滤波器参数，并启动点云可视化线程。
// “resolution” 可以解为“分辨率”
{   
    this->resolution = resolution_;
    /*setLeafSize函数是点云库PCL（Point Cloud Library）中用于体素滤波的一个关键函数，
    主要用于设置体素栅格的大小。体素滤波是一种常见的点云预处理方法，通过将点云空间划分为若干小的立方体（体素），
    并在每个体素中提取代表性的点来减少点云的数据量，从而提高后续处理的效率。*/
    //voxel.setLeafSize(resolution, resolution, resolution); // 设置体素滤波器的叶子大小
    voxel.setLeafSize(0.05f, 0.05f, 0.05f);
    this->sor.setMeanK(50);
    this->sor.setStddevMulThresh(1.0);
    dynamic_mode = MODE_MASK; 
    globalMap = boost::make_shared<PointCloud>();
    KfMap = boost::make_shared<PointCloud>();
    
    viewerThread = boost::make_shared<thread>(bind(&PointCloudMapping::viewer, this));
}

void PointCloudMapping::shutdown()
{
    {
        unique_lock<mutex> lck(shutDownMutex);
        shutDownFlag = true;
        keyFrameUpdated.notify_one();
    }
    viewerThread->join();
}

void PointCloudMapping::insertKeyFrame( KeyFrame* kf, cv::Mat& color, cv::Mat& depth, cv::Mat& mask ,cv::Mat& box,cv::Mat mDynamicMaskall)
{
    unique_lock<mutex> lck(keyframeMutex);
    keyframes.push_back(kf);
    // semanticImgs.push_back(semantic.clone());
    // semanticImgs_color.push_back(semantic_color.clone());
    colorImgs.push_back(color.clone());
    depthImgs.push_back(depth.clone());
    maskImgs.push_back(mask.clone());
    boxImgs.push_back(box.clone());
    DynamicMaskallImgs.push_back(mDynamicMaskall.clone());
    

    keyFrameUpdated.notify_one();
}

// 根据关键帧的深度图、语义图和彩色图生成点云，并对点云进行坐标变换和过滤，最终返回变换后的点云。
pcl::PointCloud<PointCloudMapping::PointT>::Ptr PointCloudMapping::generatePointCloud(KeyFrame* kf, cv::Mat& color, cv::Mat& depth,cv::Mat& mask,cv::Mat& box,cv::Mat& mDynamicMaskall)
{
    if (kf == nullptr) {
        std::cerr << "[generatePointCloud] KeyFrame is nullptr!" << std::endl;
        return PointCloud::Ptr(new PointCloud);
    }
    if (color.empty() || depth.empty() || mask.empty() || mDynamicMaskall.empty()) {
        std::cerr << "[generatePointCloud] One or more input images are empty!" << std::endl;
        return PointCloud::Ptr(new PointCloud);
    }
    if (mDynamicMaskall.rows != depth.rows || mDynamicMaskall.cols != depth.cols) {
        std::cerr << "[generatePointCloud] Dynamic mask size mismatch with depth!" << std::endl;
        return PointCloud::Ptr(new PointCloud);
    }
    PointCloud::Ptr tmp(new PointCloud()); // 创建一个 PointCloud 类型的智能指针 tmp，并使用 new 操作符动态分配一个 PointCloud 对象。这个临时点云对象将用于存储生成的点云数据。
    // Point cloud is null ptr

    cv::Mat filteredDepth;
    if (dynamic_mode == MODE_NONE)
    {
        filteredDepth = depth.clone(); // 不删点
    }
    else if (dynamic_mode == MODE_MASK)
    {
        filteredDepth = filterDepthWithDynamicMasks(mDynamicMaskall, depth);
    }
    else if (dynamic_mode == MODE_BBOX)
    {
        filteredDepth = filterDepthWithBBox(box, depth);
    }

    if (filteredDepth.empty())
    {
        PointCloud::Ptr cloud(new PointCloud); 
        return cloud;
        // cv::namedWindow("filteredDepth");
        // cv::imshow("filteredDepth", filteredDepth);
        // cv::waitKey(1);  // 非阻塞显示，等待1毫秒
    }

    for (int m = 0; m < filteredDepth.rows; m += 1) // 循环遍历深度图像的每一个像素
    {
        for (int n = 0; n < filteredDepth.cols; n += 1) // 循环遍历深度图像的每一个像素
        {
            float d = filteredDepth.ptr<float>(m)[n]; // 获取当前像素的深度值 d
            // cout << "d=" << d <<  endl;
            if (d < 0.01 || d > 8||std::isnan(d))
                //    cout << "跳过" <<  endl;

                continue;
            // int flag_exist = 0;

            // for (int i = -20; i <= 20; i += 3)//在当前像素周围的一定范围内（-20 到 20，步长为 3）进行遍历,检查周围像素的语义值是否为 PEOPLE_LABLE（表示人）。如果是，则设置标志位 flag_exist 为 1 并跳出内层循环。
            // {
            //     for (int j = -20; j <= 20; j += 3)
            //     {
                    
            //         int tempx = m + i;
            //         int tempy = n + j;

            //         if (tempx <= 0)
            //             tempx = 0;
            //         if (tempx >= (480 - 1))
            //             tempx = 480 - 1;
            //         if (tempy <= 0)
            //             tempy = 0;
            //         if (tempy >= (640 - 1))
            //             tempy = 640 - 1;
            //         // cout<<"点值"<< mDynamicMaskall.ptr<uchar>(tempx)[tempy] <<endl;
            //         // if ((int)mDynamicMaskall.ptr<uchar>(tempx)[tempy] == 255)
            //         // {
            //         //     cout<<"剔除"<<endl;
            //         //     flag_exist = 1;
            //         //     break;
            //         // }
            //         uchar pixelValue = mDynamicMaskall.at<uchar>(tempx, tempy);
            //         if (pixelValue == 255) {
            //             //cout<<"剔除"<<endl;
            //             flag_exist = 1;
            //             break;
                        
            //         }                  
            //     }
            //     if (flag_exist == 1)
            //         break;
            // }

            // if (flag_exist == 1)
            //     continue;

            PointT p;
            p.z = d;
            p.x = (n - Camera::cx) * p.z / Camera::fx;
            p.y = (m - Camera::cy) * p.z / Camera::fy;
            // cout<<"m:"<< m << endl;
            //cout<< "地图的内参：" << Camera::cx << ", "<< Camera::fx << "," << Camera::cy << "," << Camera::fy << endl;
            
            //cout<< "地图的内参：" << Camera::height << ", "<< Camera::width <<  endl;
            // cout << "px:" << p.x << ", "<< "py:" << p.y<< ", "<< "pz:" << p.z  << endl;
            // cout<<"-------------------------------------------------------------------------------"<< endl;

            int y = 0;
            // Deal with color
            //if ((int)mask.ptr<uchar>(m)[n]==0) // 根据语义值设置点的颜色信息，如果语义值为 0，则从彩色图像中获取颜色值；否则从语义颜色图像中获取颜色值。
            if (y)
                {
                    p.b = color.ptr<uchar>(m)[n * 3];
                    p.g = color.ptr<uchar>(m)[n * 3 + 1];
                    p.r = color.ptr<uchar>(m)[n * 3 + 2];

                }
                else
                {
                    
                    p.b = mask.ptr<uchar>(m)[n * 3];
                    p.g = mask.ptr<uchar>(m)[n * 3 + 1];
                    p.r = mask.ptr<uchar>(m)[n * 3 + 2];
                }
            tmp->points.push_back(p); // 将生成的点 p 添加到临时点云 tmp 中
            // cout << "get a point" <<  endl;
        }
    }

    Eigen::Isometry3d T = ORB_SLAM3::Converter::toSE3Quat(kf->GetPose()); // 获取关键帧 kf 的位姿，并将其转换为 Eigen::Isometry3d 类型的变换矩阵 T
    // std::cout << "\n关键帧 (KeyFrame ID: " << kf->mnFrameId << ") 的位姿:" << std::endl;
    // std::cout << "矩阵形式:\n" << T.matrix() << std::endl;

    PointCloud::Ptr cloud(new PointCloud);                                // 创建一个新的点云对象 cloud。
    pcl::transformPointCloud(*tmp, *cloud, T.inverse().matrix());         // 使用 pcl::transformPointCloud 函数将临时点云 tmp 中的点根据变换矩阵 T 的逆矩阵进行变换，结果存储在 cloud 中。
    cloud->is_dense = false;                                              // 设置 cloud 的 is_dense 属性为 false，表示点云中可能存在无效点（例如 NaN 值）。
    // size_t max_points_to_print = 20;
    // std::cout << "地图点: "  << endl;
    // for (size_t i = 0; i < std::min(cloud->points.size(), max_points_to_print); ++i) {
    //     const auto& point = cloud->points[i];
    //     std::cout << "x: " << point.x 
    //             << ", y: " << point.y 
    //             << ", z: " << point.z << std::endl;
    // }

    // cout << "Generate point cloud for kf " << kf->mnId << ", size after cube filtering=" << cloud->points.size() << endl;
    return cloud;
}

cv::Mat PointCloudMapping::filterDepthWithDynamicMasks(cv::Mat mDynamicMaskall, cv::Mat& depth)
{   

    // 检查输入有效性
    if (mDynamicMaskall.empty() || depth.empty()) {
        std::cout << "无滤除!" << std::endl;
        return depth.clone();
    }
    

    // 确保所有掩码尺寸一致且与深度图匹配
    cv::Size depthSize = depth.size();
    if (mDynamicMaskall.size() != depthSize) {
        std::cout << "掩码尺寸与深度图不匹配!" << std::endl;
        return depth.clone();
    }
    

    // 提取白色区域（动态点）
    cv::Mat dynamicPixelMask;
    cv::inRange(mDynamicMaskall, cv::Scalar(255, 255, 255), 
                cv::Scalar(255, 255, 255), dynamicPixelMask);
    
    cv::Mat extendedDynamicMask = dynamicPixelMask.clone();
    int halfWindowSize = 30; // 20x20窗口的一半大小
    for (int y = 0; y < depthSize.height; ++y) {
        for (int x = 0; x < depthSize.width; ++x) {
            if (dynamicPixelMask.at<uchar>(y, x) == 255) {
                // 如果当前点是动态点，则检查周围20x20窗口内的所有点
                int startX = std::max(0, x - halfWindowSize);
                int startY = std::max(0, y - halfWindowSize);
                int endX = std::min(depthSize.width, x + halfWindowSize + 1);
                int endY = std::min(depthSize.height, y + halfWindowSize + 1);
                
                for (int ny = startY; ny < endY; ++ny) {
                    for (int nx = startX; nx < endX; ++nx) {
                        extendedDynamicMask.at<uchar>(ny, nx) = 255;
                    }
                }
            }
        }
    }


    // 剔除动态点
    cv::Mat filteredDepth;
    if (depth.type() == CV_16UC1) {
        // 16位深度图处理
        filteredDepth = depth.clone();
        depth.copyTo(filteredDepth, ~dynamicPixelMask);  // 保留非动态区域

        
        // 确保动态区域设为0
        cv::Mat dynamicPixels = filteredDepth.mul(dynamicPixelMask / 255.0);
        filteredDepth -= dynamicPixels;
        //cout << "移除0" << std::endl;
        
    } else if (depth.type() == CV_32FC1) {
        // 32位浮点深度图处理
        filteredDepth = depth.clone();
        //cout << "移除" << std::endl;
        
        // 将动态区域设为NaN
        filteredDepth.setTo(std::numeric_limits<float>::quiet_NaN(), extendedDynamicMask);
    } else {
        std::cerr << "不支持的深度图类型: " << depth.type() << std::endl;
        // filteredDepth = cv::Mat::zeros(depthSize, depth.type()); 
        filteredDepth =  cv::Mat::zeros(480, 640, CV_32FC1);
    }

    return filteredDepth;

}

cv::Mat PointCloudMapping::filterDepthWithBBox(cv::Mat boxMask, cv::Mat& depth)
{
    if (boxMask.empty() || depth.empty())
        return depth.clone();

    cv::Mat filtered = depth.clone();
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(boxMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    for (auto& cnt : contours)
    {
        cv::Rect rect = cv::boundingRect(cnt);
        // 可选：在矩形区域内，只剔除 mDynamicMaskall 中为白色的点
        // 这里简单剔除整个矩形，若需要精细剔除，请增加相应逻辑
        for (int y = rect.y; y < rect.y + rect.height; ++y)
        {
            for (int x = rect.x; x < rect.x + rect.width; ++x)
            {
                if (filtered.type() == CV_32FC1)
                    filtered.at<float>(y, x) = std::numeric_limits<float>::quiet_NaN();
                else if (filtered.type() == CV_16UC1)
                    filtered.at<unsigned short>(y, x) = 0;
            }
        }
    }
    return filtered;
}

// 该函数是一个ROS节点，不断监听新关键帧的更新，生成对应的点云，并将其融合到全局地图中，最后将更新后的点云地图发布到ROS话题上，供其他节点使用。
void PointCloudMapping::viewer()
{

    ros::NodeHandle n;
    pclPoint_pub = n.advertise<sensor_msgs::PointCloud2>("/ORB_SLAM3_PointMap_Octree/Point_Clouds",100000);
    ros::Rate r(5);
    while(1)
    {
        {
            unique_lock<mutex> lck_shutdown( shutDownMutex );
            if (shutDownFlag)
            {
                break;
            }
        }
        {
            unique_lock<mutex> lck_keyframeUpdated( keyFrameUpdateMutex );
            keyFrameUpdated.wait(lck_keyframeUpdated, [&]{
                return shutDownFlag || keyframes.size() > lastKeyframeSize;
            }); 
        }
        // 安全拷贝 vectors，避免多线程修改导致越界
        std::vector<KeyFrame*> kf_copy;
        std::vector<cv::Mat> color_copy, depth_copy, mask_copy, box_copy, dynamic_copy;

        size_t N=0;
        {
            unique_lock<mutex> lck( keyframeMutex );
            N = keyframes.size();
            kf_copy = keyframes;
            color_copy = colorImgs;
            depth_copy = depthImgs;
            mask_copy = maskImgs;
            box_copy = boxImgs;
            dynamic_copy = DynamicMaskallImgs;
        }
        if(N==0)
	    {
	        cout<<"Keyframes miss!"<<endl;
            usleep(1000);
	        continue;
	    }
        if (!KfMap) KfMap = boost::make_shared<PointCloud>();
        //std::cout << "KfMap1: " << KfMap.get() << ", size: " << KfMap->size() << std::endl;
        KfMap->clear();
        for ( size_t i=lastKeyframeSize; i<N ; i++ )
        {
            // 安全检查
            if (kf_copy[i] == nullptr)
            {
                std::cerr << "[viewer] Skip null KeyFrame at index " << i << std::endl;
                continue;
            }
            if (color_copy[i].empty() || depth_copy[i].empty() || mask_copy[i].empty() || dynamic_copy[i].empty())
            {
                std::cerr << "[viewer] Skip invalid images at index " << i << std::endl;
                continue;
            }
            PointCloud::Ptr p = generatePointCloud(kf_copy[i], color_copy[i], depth_copy[i], mask_copy[i],box_copy[i], dynamic_copy[i]);
            if (!p || p->empty())
            {
                std::cerr << "[viewer] Generated empty point cloud at index " << i << std::endl;
                continue;
            }
            // *globalMap += *p;
            //*KfMap += *p;
            KfMap->swap(*p);
            //std::cout << "KfMap3: " << KfMap.get() << ", size: " << KfMap->size() << std::endl;
            //pcl::copyPointCloud(*p, *KfMap); 
            	  
	          
        }
	
	    //PointCloud::Ptr tmp1(new PointCloud());
        PointCloud::Ptr filtered_cloud(new PointCloud);

        // voxel.setInputCloud( KfMap );
        // voxel.filter( *tmp1 );
        //KfMap->swap( *tmp1 );	
        //KfMap->swap(*filtered_cloud);
        pcl_cloud_kf = *KfMap;	

	    Cloud_transform(pcl_cloud_kf,pcl_filter);
	    pcl::toROSMsg(pcl_filter, pcl_point);
	    pcl_point.header.frame_id = "/pointCloud";
        // pcl_point.header.frame_id = "map";
	    pclPoint_pub.publish(pcl_point);
        lastKeyframeSize = N;
	    //cout << "Keyframe map publish time ="<<endl;
    }

}


void PointCloudMapping::public_cloud(pcl::PointCloud<pcl::PointXYZRGBA> &cloud_kf)
{
    cloud_kf = pcl_cloud_kf;
}

// 通过给定的变换矩阵对输入的点云进行坐标变换，并将变换后的点云存储在输出变量中。
void PointCloudMapping::Cloud_transform(pcl::PointCloud<pcl::PointXYZRGBA> &source, pcl::PointCloud<pcl::PointXYZRGBA> &out)
{
    pcl::PointCloud<pcl::PointXYZRGBA>::Ptr cloud_filtered;
    Eigen::Matrix4f m; // 声明了一个 Eigen 库中的 4x4 浮点型矩阵 m，这个矩阵将用于表示变换矩阵

    m << 0, 0, 1, 0, // 对矩阵 m 进行赋值
        -1, 0, 0, 0,
        0, -1, 0, 0,
        0,  0,  0, 1;
    Eigen::Affine3f transform(m);
    pcl::transformPointCloud(source, out, transform);
    // out = source;   // 不再乘任何矩阵
}
