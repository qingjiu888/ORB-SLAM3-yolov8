
#include <iostream>
#include "yolov8_seg_onnx.h"
#include <opencv2/core.hpp> // For cv::Scalar
#include<time.h>
#include<opencv2/opencv.hpp>

#include <YoloDetect.h>

// using namespace dnn;
Yolov8SegOnnx		model;
YoloDetection::YoloDetection()
{
    std::cout << "Loading Yolo model..." << std::endl;

    std::string model_path_seg = "/home/pc/code/catkin_ws/src/ORB_SLAM3/models/yolov8s-seg.onnx";

	// loading model
    if (model.ReadModel(model_path_seg, true)) {
		std:: cout << "read net ok!" << endl;
	}
    else {
        std:: cout << "read net failed!" << endl;
		// return -1;
	}

    // mvDynamicNames = {"person", "car", "motorbike", "bus", "train", "truck", "boat", "bird", "cat",
    //                   "dog", "horse", "sheep", "crow", "bear"};
    mvDynamicNames = {"person", "car"};                  
}

YoloDetection::~YoloDetection()
{

}
//执行目标检测并处理检测结果
bool YoloDetection::Detect()
{

    // loading image
    cv::Mat img;
    if(mRGB.empty())
    {
        std::cout << "Read image failed!" << std::endl;
        return -1;
    }
    cv:: cvtColor(mRGB, img, cv::COLOR_BGR2RGB);//将`mRGB`从BGR格式转换为RGB格式，并存储在`img`中
    cv:: Mat image = img.clone();
    
    

    std::vector<cv::Scalar> color;//std::vector<cv::Scalar> 是一个存储 OpenCV 颜色值的动态数组
    color = GetFixedColors();
    std::vector<OutputParams> result;//OutputParams自定义的结构体
    objectMask = cv::Mat::zeros(image.size(), CV_8UC1);//CV_8UC1：8 位无符号单通道（灰度图，值范围 0-255）
    //std:: cout<< "objectMask size: " << objectMask.size() << " image size: " << image.size() << endl;
    if (model.OnnxDetect(image, result)) {
        mask = cv::Mat::zeros(image.size(), CV_8UC3);//初始化一个全零的掩码mask，大小与输入图像相同。CV_8UC3：8 位无符号三通道（BGR 彩色图）。
        mDynamicMaskall=cv::Mat::zeros(image.size(), CV_8UC1);
        for (int i = 0; i < result.size(); i++) {
            int left, top;
            int color_num = i;
            if (result[i].box.area() > 0) {
                /*rectangle 是OpenCV中的一个函数，用于在图像上绘制矩形。
                img 是要绘制的图像。result[i].box 是第 i 个检测结果的边界框。
                color[result[i].id] 是用于绘制边界框的颜色，颜色索引由 result[i].id 决定。
                2 是边界框的线宽。8 是线型，表示8连通性。*/
                rectangle(img, result[i].box, color[result[i].id], 2, 8);//绘制边界框
                left = result[i].box.x;
                top = result[i].box.y;
            }
            if (result[i].rotatedBox.size.width * result[i].rotatedBox.size.height > 0) {
                DrawRotatedBox(img, result[i].rotatedBox, color[result[i].id], 2);//绘制旋转框
                cout << "id" << result[i].id << endl;
                left = result[i].rotatedBox.center.x;
                top = result[i].rotatedBox.center.y;

            }

            cv::waitKey(1);  // 非阻塞显示，等待1毫秒
            
            // add masked image to mvDynamicMask
            if (result[i].boxMask.rows && result[i].boxMask.cols > 0){
                mask(result[i].box).setTo(color[result[i].id], result[i].boxMask);//绘制掩码图
                
            }
            
            //检查当前检测到的对象的类别名称是否在 mvDynamicNames 容器中，即是否是一个动态对象。
            if (count(mvDynamicNames.begin(), mvDynamicNames.end(), model._className[result[i].id])){
                // cout<<"添加动态掩码"<<model._className[result[i].id] <<endl;
                objectMask(result[i].box).setTo(cv::Scalar(255, 255, 255), result[i].boxMask);//将遮罩矩阵中由 result[i].boxMask 标记为1（或真）的位置设置为白色
                mDynamicMaskall(result[i].box).setTo(cv::Scalar(255, 255, 255), result[i].boxMask);
                

                mvDynamicMask.push_back(objectMask);//将当前的 objectMask 添加到 mvDynamicMask 容器中。

                cv::Rect2i DynamicArea(left, top, (result[i].box.width), (result[i].box.height));//创建了一个对象，表示动态对象的区域
                mvDynamicArea.push_back(DynamicArea);

                box.push_back(result[i].box);
                classNames.push_back(model._className[result[i].id]);
                // cout << "box数量: " << box.size() << endl;
                // cout << "旋转框数量: " << rotatedBox.size() << endl;

            }
            // cv::Mat mDynamicMaskall=cv::Mat::zeros(mvDynamicMask[0].size(), CV_8UC3);
            // for (const auto& Dynamicmask : mvDynamicMask) {
            //     // 提取当前掩码中的白色区域
            //     cv::Mat whitePixels;
            //     cv::inRange(Dynamicmask, cv::Scalar(255, 255, 255), 
            //                 cv::Scalar(255, 255, 255), whitePixels);
                
            //     // 在mergedMask中将对应区域设为白色
            //     mDynamicMaskall.setTo(cv::Scalar(255, 255, 255), whitePixels);
            //     // if (!Dynamicmask.empty()) {
                        
            //     //         cv::namedWindow("Merged Dynamic Mask 1", cv::WINDOW_NORMAL);
            //     //         cv::imshow("Merged Dynamic Mask", Dynamicmask);
            //     //         cv::waitKey(1);  // 非阻塞显示，等待1毫秒
            //     //     }else
            //     //     {
            //     //         cout << "show" << endl;
            //     //     }                
            // }                       
            
                cv:: Rect2i DetectArea(left, top, (result[i].box.width), (result[i].box.height));//存储矩形的位置和大小
                //作用是将一个检测到的区域（DetectArea）添加到一个map（mmDetectMap）中，这个map的键是检测到的对象的类别名称
                mmDetectMap[model._className[result[i].id]].push_back(DetectArea);
           
        }
        if (mvDynamicArea.size() == 0)
        {
            cv::Rect2i tDynamicArea(1, 1, 1, 1);
            mvDynamicArea.push_back(tDynamicArea);
        }

    }
    else
        cout << "Detect Failed!" << endl;




    
    return true;
}


void YoloDetection::GetImage(cv::Mat &RGB)
{
    mRGB = RGB;
}

void YoloDetection::ClearImage()
{
    mRGB = 0;
}

void YoloDetection::ClearArea()
{
    mvPersonArea.clear();
}
