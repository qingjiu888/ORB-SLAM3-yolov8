/**
 * This file is part of ORB-SLAM3
 *
 * Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
 * Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
 *
 * ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
 * License as published by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
 * the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with ORB-SLAM3.
 * If not, see <http://www.gnu.org/licenses/>.
 */

#include <iostream>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <vector>
#include <queue>
#include <thread>
#include <mutex>

#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/Imu.h>

#include <opencv2/core/core.hpp>

#include "../../../include/System.h"
#include "../include/ImuTypes.h"

using namespace std;

class ImuGrabber
{
public:
    ImuGrabber() {};
    void GrabImu(const sensor_msgs::ImuConstPtr &imu_msg);

    queue<sensor_msgs::ImuConstPtr> imuBuf;
    std::mutex mBufMutex;
};

class ImageGrabber
{
public:
    ImageGrabber(ORB_SLAM3::System *pSLAM, ImuGrabber *pImuGb, const bool bClahe) : mpSLAM(pSLAM), mpImuGb(pImuGb), mbClahe(bClahe) {}

    void GrabImageRGB(const sensor_msgs::ImageConstPtr &msg);
    void GrabImageDepth(const sensor_msgs::ImageConstPtr &msg);
    cv::Mat GetImageRGB(const sensor_msgs::ImageConstPtr &img_msg);
    cv::Mat GetImageDepth(const sensor_msgs::ImageConstPtr &img_msg);

    void SyncWithImu(); // SyncWithImu 用于同步图像和IMU数据，并在同步后使用这些数据来跟踪单目SLAM系统中的相机姿态。

    queue<sensor_msgs::ImageConstPtr> imgRGBBuf, imgDepthBuf;
    std::mutex mBufMutexRGB, mBufMutexDepth;

    ORB_SLAM3::System *mpSLAM;
    ImuGrabber *mpImuGb;

    const bool mbClahe;
    cv::Ptr<cv::CLAHE> mClahe = cv::createCLAHE(3.0, cv::Size(8, 8));
};

int main(int argc, char **argv)
{
    ros::init(argc, argv, "RGBD_Inertial");
    ros::start(); 
    ros::NodeHandle n("~");
    ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Info);

    bool bEqual = false;
    if (argc < 3 || argc > 4)
    {
        cerr << endl
             << "Usage: rosrun ORB_SLAM3 RGBD_Inertial path_to_vocabulary path_to_settings [do_equalize]" << endl;
        ros::shutdown();
        return 1;
    }
    if (argc == 4)
    {
        std::string sbEqual(argv[3]);
        if (sbEqual == "true")
            bEqual = true;
    }
    // Create SLAM system. It initializes all system threads and gets ready to process frames.
    ORB_SLAM3::System SLAM(argv[1], argv[2], ORB_SLAM3::System::IMU_RGBD, true);

    ImuGrabber imugb;
    ImageGrabber igb(&SLAM, &imugb, bEqual);

    // Subscribe to IMU data
    ros::Subscriber sub_imu = n.subscribe("/imu", 1000, &ImuGrabber::GrabImu, &imugb);

    // Subscribe to RGB and depth images
    ros::Subscriber sub_img_RGB = n.subscribe("/camera/color/image_raw", 100, &ImageGrabber::GrabImageRGB, &igb);
    ros::Subscriber sub_img_Depth = n.subscribe("/camera/depth/image_rect_raw", 100, &ImageGrabber::GrabImageDepth, &igb);


    std::thread sync_thread(&ImageGrabber::SyncWithImu, &igb);

    ros::spin();

    // Stop all threads
    SLAM.Shutdown();

    // Save camera trajectory
    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");

    ros::shutdown();

    return 0;
}

void ImuGrabber::GrabImu(const sensor_msgs::ImuConstPtr &imu_msg)
{
    mBufMutex.lock();
    imuBuf.push(imu_msg);
    mBufMutex.unlock();
    return;
}

void ImageGrabber::GrabImageRGB(const sensor_msgs::ImageConstPtr &img_msg)
{
    mBufMutexRGB.lock();
    if (!imgRGBBuf.empty())
        imgRGBBuf.pop();
    imgRGBBuf.push(img_msg);
    mBufMutexRGB.unlock();
}

void ImageGrabber::GrabImageDepth(const sensor_msgs::ImageConstPtr &img_msg)
{
    mBufMutexDepth.lock();
    if (!imgDepthBuf.empty())
        imgDepthBuf.pop();
    imgDepthBuf.push(img_msg);
    mBufMutexDepth.unlock();
}

cv::Mat ImageGrabber::GetImageRGB(const sensor_msgs::ImageConstPtr &img_msg)
{
    // Copy the ros image message to cv::Mat.
    cv_bridge::CvImageConstPtr cv_ptrRGB; // 声明一个智能指针cv_ptr，用于存储从ROS图像消息转换得到的OpenCV图像。
    try
    {
        cv_ptrRGB = cv_bridge::toCvShare(img_msg, sensor_msgs::image_encodings::RGB8); // 将ROS图像消息img_msg转换为OpenCV图像。
    }
    catch (cv_bridge::Exception &e)
    {
        ROS_ERROR("cv_bridge exception: %s", e.what());
        return cv::Mat(); 
    }
    if (cv_ptRGB->image.type() == CV_8UC3) // 检查转换后的OpenCV图像的类型是否为8UC3（在OpenCV中，8UC3表示8位3通道RGB图像）。
    {
        return cv_ptrRGB->image.clone(); // 如果类型匹配，使用clone()方法返回图像的副本。
    }
    else
    {
        std::cout << "Error type" << std::endl;
        return cv_ptrRGB->image.clone();
    }
}

cv::Mat ImageGrabber::GetImageDepth(const sensor_msgs::ImageConstPtr &img_msg)
{
    // Copy the ros image message to cv::Mat.
    cv_bridge::CvImageConstPtr cv_ptrD; // 声明一个智能指针cv_ptr，用于存储从ROS图像消息转换得到的OpenCV图像。
    try
    {
        cv_ptrD = cv_bridge::toCvShare(img_msg, sensor_msgs::image_encodings::TYPE_16UC1); // 将ROS图像消息img_msg转换为OpenCV图像。这里指定了图像编码为sensor_msgs::image_encodings::MONO8，意味着期望图像是8位单通道灰度图像。
    }
    catch (cv_bridge::Exception &e)
    {
        ROS_ERROR("cv_bridge exception: %s", e.what());
        return cv::Mat();
    }
    if (cv_ptrD->image.type() == CV_16UC1)
    {
        return cv_ptrD->image.clone(); // 如果类型匹配，使用clone()方法返回图像的副本。
    }
    else
    {
        std::cout << "Error type" << std::endl;
        return cv_ptrD->image.clone();
    }
}

void ImageGrabber::SyncWithRGBD()
{
    const double maxTimeDiff = 0.01;
    while (1)
    {
        cv::Mat imRGB, imD;
        double tImRGB = 0, tImD = 0;
        if (!imgRGBBuf.empty() && !imgDepthBuf.empty() && !mpImuGb->imuBuf.empty())
        {
            tImRGB = imgRGBBuf.front()->header.stamp.toSec();
            tImD = imgDepthBuf.front()->header.stamp.toSec();

            this->mBufMutexRGB.lock();
            while ((tImRGB - tImD) > maxTimeDiff && imgRGBBuf.size() > 1)
            {
                imgRGBBuf.pop();
                tImRGB = imgRGBBuf.front()->header.stamp.toSec();
            }
            this->mBufMutexRGB.unlock();

            this->mBufMutexDepth.lock();
            while ((tImD - tImRGB) > maxTimeDiff && imgDepthBuf.size() > 1)
            {
                imgDepthBuf.pop();
                tImD = imgDepthBuf.front()->header.stamp.toSec();
            }
            this->mBufMutexDepth.unlock();

            if ((tImRGB - tImD) > maxTimeDiff || (tImD - tImRGB) > maxTimeDiff)
            {
                // std::cout << "big time difference" << std::endl;
                continue;
            }

            if (tImRGB > mpImuGb->imuBuf.back()->header.stamp.toSec())
                continue;

            this->mBufMutexRGB.lock();
            imRGB = GetImageRGB(imgRGBBuf.front());
            imgRGBBuf.pop();
            this->mBufMutexRGB.unlock();

            this->mBufMutexDepth.lock();
            imD = GrabImageDepth(imgDepthBuf.front());
            imgDepthBuf.pop();
            this->mBufMutexDepth.unlock();

            vector<ORB_SLAM3::IMU::Point> vImuMeas;
            mpImuGb->mBufMutex.lock();
            if (!mpImuGb->imuBuf.empty())
            {
                vImuMeas.clear();
                while (!mpImuGb->imuBuf.empty() && mpImuGb->imuBuf.front()->header.stamp.toSec() <= tImRGB)
                {
                    double t = mpImuGb->imuBuf.front()->header.stamp.toSec();
                    cv::Point3f acc(mpImuGb->imuBuf.front()->linear_acceleration.x, mpImuGb->imuBuf.front()->linear_acceleration.y, mpImuGb->imuBuf.front()->linear_acceleration.z);
                    cv::Point3f gyr(mpImuGb->imuBuf.front()->angular_velocity.x, mpImuGb->imuBuf.front()->angular_velocity.y, mpImuGb->imuBuf.front()->angular_velocity.z);
                    vImuMeas.push_back(ORB_SLAM3::IMU::Point(acc, gyr, t));
                    mpImuGb->imuBuf.pop();
                }
            }
            mpImuGb->mBufMutex.unlock();

            // Apply CLAHE if enabled
            if (mbClahe)
            {
                mClahe->apply(imRGB, imRGB);
            }

            // Track RGBD with IMU
            mpSLAM->TrackRGBD(imRGB, imD, tImRGB, vImuMeas);

            // Sleep for a short time to prevent this loop from running too fast
            std::chrono::milliseconds tSleep(1);
            std::this_thread::sleep_for(tSleep);
        }
    }
}
