/*
* This file is part of YDM-SLAM
* Author: Balveer Singh
* GitHub: https://github.com/balveersinghyt/YDM-SLAM
*/
#ifndef YOLO_DETECT_H
#define YOLO_DETECT_H

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <iostream>
#include <utility>
#include <time.h>
using namespace std;



class YoloDetection
{
public:
    YoloDetection();
    ~YoloDetection();
    void GetImage(cv::Mat& RGB);
    void ClearImage();
    bool Detect();
    void ClearArea();
    vector<cv::Rect2i> mvPersonArea = {};
    std::vector<cv::Scalar> GetFixedColors() {
    // 定义固定的颜色映射表
    return {
        cv::Scalar(0, 0, 255),     // 0: person
        cv::Scalar(0, 255, 0),     // 1: bicycle
        cv::Scalar(255, 0, 0),     // 2: car
        cv::Scalar(0, 255, 255),   // 3: motorcycle
        cv::Scalar(255, 0, 255),   // 4: airplane
        cv::Scalar(255, 255, 0),   // 5: bus
        cv::Scalar(0, 0, 128),     // 6: train
        cv::Scalar(0, 128, 0),     // 7: truck
        cv::Scalar(128, 0, 0),     // 8: boat
        cv::Scalar(0, 128, 128),   // 9: traffic light
        cv::Scalar(128, 0, 128),   // 10: fire hydrant
        cv::Scalar(128, 128, 0),   // 11: stop sign
        cv::Scalar(192, 192, 192), // 12: parking meter
        cv::Scalar(0, 165, 255),   // 13: bench

        // 14-65: 补充常见类别
        cv::Scalar(139, 69, 19),   // 14: animal
        cv::Scalar(255, 165, 0),   // 15: bird
        cv::Scalar(255, 192, 203), // 16: cat
        cv::Scalar(255, 215, 0),   // 17: dog
        cv::Scalar(128, 128, 128), // 18: horse
        cv::Scalar(0, 139, 139),   // 19: sheep
        cv::Scalar(210, 105, 30),  // 20: cow
        cv::Scalar(178, 34, 34),   // 21: elephant
        cv::Scalar(0, 250, 154),   // 22: bear
        cv::Scalar(75, 0, 130),    // 23: zebra
        cv::Scalar(255, 228, 196), // 24: giraffe
        cv::Scalar(106, 90, 205),  // 25: backpack
        cv::Scalar(255, 105, 180), // 26: umbrella
        cv::Scalar(135, 206, 235), // 27: handbag
        cv::Scalar(218, 112, 214), // 28: tie
        cv::Scalar(255, 228, 225), // 29: suitcase
        cv::Scalar(127, 255, 0),   // 30: frisbee
        cv::Scalar(255, 140, 0),   // 31: skis
        cv::Scalar(220, 20, 60),   // 32: snowboard
        cv::Scalar(0, 255, 127),   // 33: sports ball
        cv::Scalar(138, 43, 226),  // 34: kite
        cv::Scalar(255, 193, 37),  // 35: baseball bat
        cv::Scalar(255, 69, 0),    // 36: baseball glove
        cv::Scalar(173, 255, 47),  // 37: skateboard
        cv::Scalar(255, 127, 80),  // 38: surfboard
        cv::Scalar(100, 149, 237), // 39: tennis racket
        cv::Scalar(240, 128, 128), // 40: bottle
        cv::Scalar(152, 251, 152), // 41: wine glass
        cv::Scalar(255, 240, 245), // 42: cup
        cv::Scalar(245, 222, 179), // 43: fork
        cv::Scalar(255, 235, 205), // 44: knife
        cv::Scalar(255, 248, 220), // 45: spoon
        cv::Scalar(250, 235, 215), // 46: bowl
        cv::Scalar(255, 222, 173), // 47: banana
        cv::Scalar(255, 160, 122), // 48: apple
        cv::Scalar(255, 99, 71),   // 49: sandwich
        cv::Scalar(255, 182, 193), // 50: orange
        cv::Scalar(218, 165, 32),  // 51: broccoli
        cv::Scalar(143, 188, 143), // 52: carrot
        cv::Scalar(255, 218, 185), // 53: hot dog
        cv::Scalar(221, 160, 221), // 54: pizza
        cv::Scalar(255, 228, 181), // 55: donut
        cv::Scalar(215, 255, 0),   // 56: cake
        cv::Scalar(220, 220, 220), // 57: chair
        cv::Scalar(176, 196, 222), // 58: couch
        cv::Scalar(255, 230, 230), // 59: potted plant
        cv::Scalar(240, 248, 255), // 60: bed
        cv::Scalar(255, 245, 238), // 61: dining table
        cv::Scalar(245, 245, 220), // 62: toilet
        cv::Scalar(175, 238, 238), // 63: tv
        cv::Scalar(255, 250, 240), // 64: laptop
        cv::Scalar(255, 250, 250), // 65: mouse

        // 66-79: 特定类别（修正重复）
        cv::Scalar(160, 82, 45),   // 66: keyboard
        cv::Scalar(255, 255, 224), // 67: cell phone
        cv::Scalar(230, 230, 250), // 68: microwave
        cv::Scalar(127, 255, 212), // 69: oven
        cv::Scalar(203, 192, 255), // 70: toaster
        cv::Scalar(85, 107, 47),   // 71: sink
        cv::Scalar(200, 162, 200),   // 72: refrigerator
        cv::Scalar(50, 205, 50),   // 73: book
        cv::Scalar(123, 45, 67),   // 74: clock
        cv::Scalar(0, 191, 255),   // 75: vase
        cv::Scalar(153, 50, 204),  // 76: scissors
        cv::Scalar(0, 215, 255),   // 77: teddy bear
        cv::Scalar(112, 128, 144), // 78: hair drier
        cv::Scalar(70, 130, 180),  // 79: toothbrush

    };
}

public:
    cv::Mat mRGB;
    std::vector<std::string> mClassnames;

    // 6-28
    vector<string> mvDynamicNames;
    
    vector<cv::Rect2i> mvDynamicArea;
    vector<cv:: Mat> mvDynamicMask;

    // map for detection and mask together
    map<string, vector<cv::Rect2i>> mmDetectMap;
    cv::Mat mask;
    cv::Mat objectMask;
    cv::Mat mDynamicMaskall;
    std::vector<cv::Rect> box;               // 存储普通边界框
    std::vector<std::string>classNames;

};


#endif //YOLO_DETECT_H
