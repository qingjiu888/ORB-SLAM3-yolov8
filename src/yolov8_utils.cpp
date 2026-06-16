
#pragma once
#ifdef _WIN32
#include <io.h> // For _access on Windows
#else
#include <unistd.h> // For access on POSIX
#define _access access
#endif

#include "yolov8_utils.h"

using namespace cv;
using namespace std;
bool CheckParams(int netHeight, int netWidth, const int *netStride, int strideSize)
{
	if (netHeight % netStride[strideSize - 1] != 0 || netWidth % netStride[strideSize - 1] != 0)
	{
		cout << "Error:_netHeight and _netWidth must be multiple of max stride " << netStride[strideSize - 1] << "!" << endl;
		return false;
	}
	return true;
}
bool CheckModelPath(std::string modelPath)
{
	if (0 != _access(modelPath.c_str(), 0))//使用 _access 函数检查 modelPath 指定的路径是否存在
	{
		cout << "Model path does not exist,  please check " << modelPath << endl;
		return false;
	}
	else
		return true;
}

//将输入图像调整到指定的新尺寸 newShape，同时保持图像的宽高比，并通过填充颜色 color 来填充额外的空间。
void LetterBox(const cv::Mat &image, cv::Mat &outImage, cv::Vec4d &params, const cv::Size &newShape,
			   bool autoShape, bool scaleFill, bool scaleUp, int stride, const cv::Scalar &color)
{
	if (false)//这个块内的代码永远不会被执行
	{
		int maxLen = MAX(image.rows, image.cols);
		outImage = Mat::zeros(Size(maxLen, maxLen), CV_8UC3);
		image.copyTo(outImage(Rect(0, 0, image.cols, image.rows)));
		params[0] = 1;
		params[1] = 1;
		params[3] = 0;
		params[2] = 0;
	}

	cv::Size shape = image.size();
	float r = std::min((float)newShape.height / (float)shape.height,//shape是输入图像的尺寸，newShape是网络分割需要的尺寸
					   (float)newShape.width / (float)shape.width);
	if (!scaleUp)//如果 scaleUp 是 false，这意味着图像不会被放大，只会被缩小或保持原始尺寸。
		r = std::min(r, 1.0f);

	float ratio[2]{r, r};

	//new_un_pad[0] 将存储缩放后图像的宽度，而 new_un_pad[1] 将存储缩放后图像的高度
	int new_un_pad[2] = {(int)std::round((float)shape.width * r), (int)std::round((float)shape.height * r)};

	auto dw = (float)(newShape.width - new_un_pad[0]);
	auto dh = (float)(newShape.height - new_un_pad[1]);

	if (autoShape)
	{
		dw = (float)((int)dw % stride);
		dh = (float)((int)dh % stride);
	}
	else if (scaleFill)
	{
		dw = 0.0f;
		dh = 0.0f;
		new_un_pad[0] = newShape.width;
		new_un_pad[1] = newShape.height;
		ratio[0] = (float)newShape.width / (float)shape.width;
		ratio[1] = (float)newShape.height / (float)shape.height;
	}

	dw /= 2.0f;
	dh /= 2.0f;

	if (shape.width != new_un_pad[0] && shape.height != new_un_pad[1])
	{
		cv::resize(image, outImage, cv::Size(new_un_pad[0], new_un_pad[1]));
	}
	else
	{
		outImage = image.clone();
	}

	int top = int(std::round(dh - 0.1f));
	int bottom = int(std::round(dh + 0.1f));
	int left = int(std::round(dw - 0.1f));
	int right = int(std::round(dw + 0.1f));
	params[0] = ratio[0];
	params[1] = ratio[1];
	params[2] = left;
	params[3] = top;
	cv::copyMakeBorder(outImage, outImage, top, bottom, left, right, cv::BORDER_CONSTANT, color);
}

void GetMask(const cv::Mat &maskProposals, const cv::Mat &maskProtos, std::vector<OutputParams> &output, const MaskParams &maskParams)
{
	// cout << maskProtos.size << endl;

	int net_width = maskParams.netWidth;
	int net_height = maskParams.netHeight;
	int seg_channels = maskProtos.size[1];
	int seg_height = maskProtos.size[2];
	int seg_width = maskProtos.size[3];
	float mask_threshold = maskParams.maskThreshold;
	Vec4f params = maskParams.params;
	Size src_img_shape = maskParams.srcImgShape;

	Mat protos = maskProtos.reshape(0, {seg_channels, seg_width * seg_height});

	Mat matmul_res = (maskProposals * protos).t();
	Mat masks = matmul_res.reshape(output.size(), {seg_width, seg_height});
	vector<Mat> maskChannels;
	split(masks, maskChannels);
	for (int i = 0; i < output.size(); ++i)
	{
		Mat dest, mask;
		// sigmoid
		cv::exp(-maskChannels[i], dest);
		dest = 1.0 / (1.0 + dest);

		Rect roi(int(params[2] / net_width * seg_width), int(params[3] / net_height * seg_height), int(seg_width - params[2] / 2), int(seg_height - params[3] / 2));
		dest = dest(roi);
		resize(dest, mask, src_img_shape, INTER_NEAREST);

		// crop
		Rect temp_rect = output[i].box;
		mask = mask(temp_rect) > mask_threshold;
		output[i].boxMask = mask;
	}
}

void GetMask2(const Mat &maskProposals, const Mat &maskProtos, OutputParams &output, const MaskParams &maskParams)
{
	//从maskParams(掩码原型)结构体中提取各种参数,maskProtos 是一个包含掩膜原型的矩阵，通常这些原型是网络输出的特征图
	//网络尺寸
	int net_width = maskParams.netWidth;
	int net_height = maskParams.netHeight;
	//掩膜原型尺寸
	int seg_channels = maskProtos.size[1];
	int seg_height = maskProtos.size[2];
	int seg_width = maskProtos.size[3];
	//掩膜阈值
	float mask_threshold = maskParams.maskThreshold;
	Vec4f params = maskParams.params;//从掩膜参数中提取参数向量，通常包含缩放和平移参数
	Size src_img_shape = maskParams.srcImgShape;// 从掩膜参数中提取原始图像的尺寸。

	//基于output.box计算边界框的位置，并进行一些调整以确定在掩膜原型中的对应区域
	Rect temp_rect = output.box;//位置 (x, y) 和尺寸 (width, height)
	// crop from mask_protos
	/*四行代码的作用是将检测框的坐标和尺寸从原始图像的坐标系转换到掩膜原型的坐标系中，
	并计算出在掩膜原型中对应的区域的坐标和尺寸。这个区域随后可以用来从掩膜原型中提取掩膜。*/
	int rang_x = floor((temp_rect.x * params[0] + params[2]) / net_width * seg_width);
	int rang_y = floor((temp_rect.y * params[1] + params[3]) / net_height * seg_height);
	int rang_w = ceil(((temp_rect.x + temp_rect.width) * params[0] + params[2]) / net_width * seg_width) - rang_x;
	int rang_h = ceil(((temp_rect.y + temp_rect.height) * params[1] + params[3]) / net_height * seg_height) - rang_y;

	rang_w = MAX(rang_w, 1);// 确保宽度至少为1
	rang_h = MAX(rang_h, 1);

	// 确保矩形区域完全位于给定的宽度和高度边界内
	if (rang_x + rang_w > seg_width)
	{
		if (seg_width - rang_x > 0)
			rang_w = seg_width - rang_x;
		else
			rang_x -= 1;
	}
	if (rang_y + rang_h > seg_height)
	{
		if (seg_height - rang_y > 0)
			rang_h = seg_height - rang_y;
		else
			rang_y -= 1;
	}

	vector<Range> roi_rangs;
	//这段代码定义了一个包含四个范围的向量，这些范围可能用于从图像或矩阵中选择特定的行和列
	//选择了第一个通道
	roi_rangs.push_back(Range(0, 1));//这行代码是在说：“在 roi_rangs 容器中添加一个范围，这个范围是从第 0 个元素到第 1 个元素（不包括第 1 个元素），这样我们就可以选择第一行或第一列。”
	//在第一个通道里选择所有行
	roi_rangs.push_back(Range::all());//表示选择所有的行或列
	//在第一个通道里的所有行里选择这些行
	roi_rangs.push_back(Range(rang_y, rang_h + rang_y));//表示从索引 rang_x 开始，到 rang_w + rang_x（不包括 rang_w + rang_x）的范围
	//在第一个通道里的所有行里挑选的这些行里选择这些列
	roi_rangs.push_back(Range(rang_x, rang_w + rang_x));

	// crop
	Mat temp_mask_protos = maskProtos(roi_rangs).clone();//使用 roi_rangs 中的范围来从 maskProtos 矩阵中提取子区域，并将其克隆
	Mat protos = temp_mask_protos.reshape(0, {seg_channels, rang_w * rang_h});//reshape将数据重排，将原数据按照seg_channels通道，每个通道rang_w * rang_h来排
	Mat matmul_res = (maskProposals * protos).t();
	Mat masks_feature = matmul_res.reshape(1, {rang_h, rang_w});
	Mat dest, mask;

	// sigmoid
	cv::exp(-masks_feature, dest);
	dest = 1.0 / (1.0 + dest);

	int left = floor((net_width / seg_width * rang_x - params[2]) / params[0]);
	int top = floor((net_height / seg_height * rang_y - params[3]) / params[1]);
	int width = ceil(net_width / seg_width * rang_w / params[0]);
	int height = ceil(net_height / seg_height * rang_h / params[1]);

	resize(dest, mask, Size(width, height), INTER_NEAREST);
	Rect mask_rect = temp_rect - Point(left, top);
	mask_rect &= Rect(0, 0, width, height);
	mask = mask(mask_rect) > mask_threshold;
	if (mask.rows != temp_rect.height || mask.cols != temp_rect.width)
	{ // https://github.com/UNeedCryDear/yolov8-opencv-onnxruntime-cpp/pull/30
		resize(mask, mask, temp_rect.size(), INTER_NEAREST);
	}
	output.boxMask = mask;
}
int BBox2Obb(float centerX, float centerY, float boxW, float boxH, float angle, RotatedRect &rotatedRect)
{
	rotatedRect = RotatedRect(Point2f(centerX, centerY), Size2f(boxW, boxH), angle);
	return 0;
}
void DrawRotatedBox(cv::Mat &srcImg, cv::RotatedRect box, cv::Scalar color, int thinkness)
{
	Point2f p[4];//用来储存旋转矩形的四个顶点
	box.points(p);//将旋转矩形的四个顶点填充到数组 p 中
	for (int l = 0; l < 4; ++l)
	{
		line(srcImg, p[l], p[(l + 1) % 4], color, thinkness, 8);
	}
}
