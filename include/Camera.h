#ifndef CAMERA_H
#define CAMERA_H

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/features2d/features2d.hpp>
#include <opencv2/imgproc/imgproc.hpp>

//The lable of people is 15
#define PEOPLE_LABLE 15

namespace ORB_SLAM3
{

class Camera
{

public:
    static bool Load(const std::string strSettingPath);
    static bool Load(cv::FileStorage fSettings);
	
	static std::string name;
	static float width;
	static float height;
	static float fx;
    static float fy;
    static float cx;
    static float cy;
    static float invfx;
    static float invfy;
	static float bf;          
	static float b;           
	static cv::Mat K;
	static cv::Mat DistCoef;
	static bool initialized;
};

} // namespace ORB_SLAM2

#endif // CAMERA_H
