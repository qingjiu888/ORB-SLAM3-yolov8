
#include "yolov8_seg_onnx.h"
#include <chrono>
using namespace std;
using namespace cv;
using namespace cv::dnn;
using namespace Ort;

//加载ONNX模型，并设置推理环境
bool Yolov8SegOnnx::ReadModel(const std::string& modelPath, bool isCuda, int cudaID, bool warmUp) {
	if (_batchSize < 1) _batchSize = 1;
	try
	{
		if (!CheckModelPath(modelPath))
			return false;
		std::vector<std::string> available_providers = GetAvailableProviders();//用于动态检测当前环境支持的推理后端,通过查询可用后端，您的代码可以自适应选择最优执行引擎(cpu、gpu)
		auto cuda_available = std::find(available_providers.begin(), available_providers.end(), "CUDAExecutionProvider");

		if (isCuda && (cuda_available == available_providers.end()))
		{
			std::cout << "Your ORT build without GPU. Change to CPU." << std::endl;
			std::cout << "************* Infer model on CPU! *************" << std::endl;
		}
		else if (isCuda && (cuda_available != available_providers.end()))
		{
			std::cout << "************* Infer model on GPU! *************" << std::endl;
#if ORT_API_VERSION < ORT_OLD_VISON
			OrtCUDAProviderOptions cudaOption;
			//cudaOption.device_id = cudaID;
			cudaOption.device_id = 0;
			_OrtSessionOptions.AppendExecutionProvider_CUDA(cudaOption);
#else
			//OrtStatus* status = OrtSessionOptionsAppendExecutionProvider_CUDA(_OrtSessionOptions, cudaID);
			OrtStatus* status = OrtSessionOptionsAppendExecutionProvider_CUDA(_OrtSessionOptions, 0);
#endif
		}
		else
		{
			std::cout << "************* Infer model on CPU! *************" << std::endl;
		}
		//
		_OrtSessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
		
		std::cout << "ONNX Runtime version: " << OrtGetApiBase()->GetVersionString() << std::endl;

#ifdef _WIN32
		std::wstring model_path(modelPath.begin(), modelPath.end());//在 Windows 平台上,将 std::string 转换为 std::wstring
		_OrtSession = new Ort::Session(_OrtEnv, model_path.c_str(), _OrtSessionOptions);//新的 Ort::Session 实例，它是 ONNX Runtime 中的会话对象，用于运行模型
#else
		std::cout << "Attempting to load model..." << std::endl;
		_OrtSession = new Ort::Session(_OrtEnv, modelPath.c_str(), _OrtSessionOptions);//在linux上，直接使用 modelPath.c_str() 来加载模型
		std::cout << "Model loaded successfully." << std::endl;
#endif

		Ort::AllocatorWithDefaultOptions allocator;//创建一个 Ort::AllocatorWithDefaultOptions 实例，它是一个内存分配器，用于管理 ONNX Runtime 运行时的内存分配。

		//init input
		_inputNodesNum = _OrtSession->GetInputCount();//获取输入节点的数量，这是通过调用 GetInputCount() 方法实现的，该方法返回模型输入节点的数量。

#if ORT_API_VERSION < ORT_OLD_VISON
		_inputName = _OrtSession->GetInputName(0, allocator);//获取输入节点的名称

		_inputNodeNames.push_back(_inputName);//将其添加到 _inputNodeNames 容器中。

#else
		_inputName = std::move(_OrtSession->GetInputNameAllocated(0, allocator));
		_inputNodeNames.push_back(_inputName.get());
#endif

		Ort::TypeInfo inputTypeInfo = _OrtSession->GetInputTypeInfo(0);//获取第一个输入节点的类型信息。
		auto input_tensor_info = inputTypeInfo.GetTensorTypeAndShapeInfo();//以获取更详细的张量类型和形状信息
		_inputNodeDataType = input_tensor_info.GetElementType();//以获取输入节点的数据类型（例如 float、int64 等）
		_inputTensorShape = input_tensor_info.GetShape();//获取输入节点的形状信息（例如 [1, 3, 224, 224] 表示一个批处理大小为 1，通道数为 3，高度为 224，宽度为 224 的图像）

		if (_inputTensorShape[0] == -1)//等于 -1，这意味着批量大小是动态的
		{
			_isDynamicShape = true;//一个布尔变量，用于标记输入张量是否具有动态形状
			_inputTensorShape[0] = _batchSize;//并将 _inputTensorShape[0] 设置为 _batchSize 的值。

		}
		if (_inputTensorShape[2] == -1 || _inputTensorShape[3] == -1) {//这意味着输入图像的高度或宽度是动态的
			_isDynamicShape = true;
			_inputTensorShape[2] = _netHeight;
			_inputTensorShape[3] = _netWidth;
		}
		//init output
		_outputNodesNum = _OrtSession->GetOutputCount();
		if (_outputNodesNum != 2) {
			cout << "This model has " << _outputNodesNum << "output, which is not a segmentation model.Please check your model name or path!" << endl;
			return false;
		}
#if ORT_API_VERSION < ORT_OLD_VISON
		_output_name0 = _OrtSession->GetOutputName(0, allocator);//0 表示获取第一个输出节点的名称,将返回的第一个输出节点的名称存储在 _output_name0 成员变量中
		_output_name1 = _OrtSession->GetOutputName(1, allocator);

#else
		_output_name0 = std::move(_OrtSession->GetOutputNameAllocated(0, allocator));
		_output_name1 = std::move(_OrtSession->GetOutputNameAllocated(1, allocator));
#endif
		Ort::TypeInfo type_info_output0(nullptr);
		Ort::TypeInfo type_info_output1(nullptr);

		bool flag = false;
#if ORT_API_VERSION < ORT_OLD_VISON
		flag = strcmp(_output_name0, _output_name1) < 0;//如果 _output_name0 字典序小于 _output_name1，则 flag 被设置为 true，否则为 false。
#else
		flag = strcmp(_output_name0.get(), _output_name1.get()) < 0;
#endif
		if (flag)  //make sure "output0" is in front of  "output1"
		{
			type_info_output0 = _OrtSession->GetOutputTypeInfo(0);  //output0,获取输出节点的类型信息
			type_info_output1 = _OrtSession->GetOutputTypeInfo(1);  //output1
#if ORT_API_VERSION < ORT_OLD_VISON
			_outputNodeNames.push_back(_output_name0);//output0,获取输出节点的名字
			_outputNodeNames.push_back(_output_name1);
#else
			_outputNodeNames.push_back(_output_name0.get());
			_outputNodeNames.push_back(_output_name1.get());
#endif

		}
		else {
			type_info_output0 = _OrtSession->GetOutputTypeInfo(1);  //output0
			type_info_output1 = _OrtSession->GetOutputTypeInfo(0);  //output1
#if ORT_API_VERSION < ORT_OLD_VISON
			_outputNodeNames.push_back(_output_name1);
			_outputNodeNames.push_back(_output_name0);
#else
			_outputNodeNames.push_back(_output_name1.get());
			_outputNodeNames.push_back(_output_name0.get());
#endif
		}

		auto tensor_info_output0 = type_info_output0.GetTensorTypeAndShapeInfo();//获取详细的张量类型和形状信息
		_outputNodeDataType = tensor_info_output0.GetElementType();//以获取输入节点的数据类型（例如 float、int64 等）
		_outputTensorShape = tensor_info_output0.GetShape();//获取输入节点的形状信息（例如 [1, 3, 224, 224] 表示一个批处理大小为 1，通道数为 3，高度为 224，宽度为 224 的图像）
		auto tensor_info_output1 = type_info_output1.GetTensorTypeAndShapeInfo();
		//_outputMaskNodeDataType = tensor_info_output1.GetElementType(); //the same as output0
		//_outputMaskTensorShape = tensor_info_output1.GetShape();
		//if (_outputTensorShape[0] == -1)
		//{
		//	_outputTensorShape[0] = _batchSize;
		//	_outputMaskTensorShape[0] = _batchSize;
		//}
		//if (_outputMaskTensorShape[2] == -1) {
		//	//size_t ouput_rows = 0;
		//	//for (int i = 0; i < _strideSize; ++i) {
		//	//	ouput_rows += 3 * (_netWidth / _netStride[i]) * _netHeight / _netStride[i];
		//	//}
		//	//_outputTensorShape[1] = ouput_rows;

		//	_outputMaskTensorShape[2] = _segHeight;
		//	_outputMaskTensorShape[3] = _segWidth;
		//}
		//warm up
		if (isCuda && warmUp) {
			//draw run

			cout << "Start warming up" << endl;
			size_t input_tensor_length = VectorProduct(_inputTensorShape);//计算输入张量（图像）的所有维度的乘积（例如 [1, 3, 224, 224]，就是1*3*224*224）
			float* temp = new float[input_tensor_length];
			std::vector<Ort::Value> input_tensors;
			std::vector<Ort::Value> output_tensors;
			input_tensors.push_back(Ort::Value::CreateTensor<float>(
				_OrtMemoryInfo, temp, input_tensor_length, _inputTensorShape.data(),
				_inputTensorShape.size()));//根据上面的信息，将这些数据封装成一个 Ort::Value 对象
			for (int i = 0; i < 3; ++i) {
				output_tensors = _OrtSession->Run(Ort::RunOptions{ nullptr },//执行模型的推理
					_inputNodeNames.data(),
					input_tensors.data(),
					_inputNodeNames.size(),
					_outputNodeNames.data(),
					_outputNodeNames.size());
			}

			delete[]temp;
		}
	}
	catch (const Ort::Exception& e) {
		std::cerr << "Error loading model: " << e.what() << std::endl;
		return false;  // 或者根据需要处理错误
	} catch (const std::exception& e) {
		std::cerr << "Standard exception: " << e.what() << std::endl;
		return false;  // 处理其他标准异常
	} catch (...) {
		std::cerr << "Unknown error occurred while loading the model." << std::endl;
		return false;  // 处理其他未知异常
	}

	return true;
}

//在将图像输入神经网络进行推理之前对其进行预处理
int Yolov8SegOnnx::PreProcessing(const std::vector<cv::Mat>& srcImgs, std::vector<cv::Mat>& outSrcImgs, std::vector<cv::Vec4d>& params) {
	outSrcImgs.clear();
	Size input_size = Size(_netWidth, _netHeight);// 设置网络输入尺寸,Size是OpenCV中的一个结构体，用来表示二维尺寸，通常用于图像处理中指定图像的宽度和高度
	for (int i = 0; i < srcImgs.size(); ++i) {
		Mat temp_img = srcImgs[i];
		Vec4d temp_param = { 1,1,0,0 };
		if (temp_img.size() != input_size) {
			Mat borderImg;
			LetterBox(temp_img, borderImg, temp_param, input_size, false, false, true, 32);//将输入图像调整到指定的新尺寸 input_size
			//cout << borderImg.size() << endl;
			outSrcImgs.push_back(borderImg);
			params.push_back(temp_param);
		}
		else {
			outSrcImgs.push_back(temp_img);
			params.push_back(temp_param);
		}
	}

	int lack_num = srcImgs.size() % _batchSize;// 计算图像数量是不是处理批次的整数倍，如果不是的话就要补充空白图像。
	if (lack_num != 0) {
		for (int i = 0; i < lack_num; ++i) {
			Mat temp_img = Mat::zeros(input_size, CV_8UC3);
			Vec4d temp_param = { 1,1,0,0 };
			outSrcImgs.push_back(temp_img);
			params.push_back(temp_param);
		}
	}
	return 0;

}
//执行基于 ONNX格式的 YoloV8 分割模型的检测
bool Yolov8SegOnnx::OnnxDetect(cv::Mat& srcImg, std::vector<OutputParams>& output) {
	// std:: cout<< "OnnxDetect" << std::endl;
	std::vector<cv::Mat> input_data = { srcImg };
	std::vector<std::vector<OutputParams>> tenp_output;
	if (OnnxBatchDetect(input_data, tenp_output)) {
		output = tenp_output[0];
		return true;
	}
	else return false;
}

//执行批量检测并输出检测结果
bool Yolov8SegOnnx::OnnxBatchDetect(std::vector<cv::Mat>& srcImgs, std::vector<std::vector<OutputParams>>& output) {
	// std:: cout<< "OnnxBatchDetect" << std::endl;
	vector<Vec4d> params;
	vector<Mat> input_images;
	cv::Size input_size(_netWidth, _netHeight);
	//preprocessing
	PreProcessing(srcImgs, input_images, params);//对输入图像进行预处理，并将结果存储在input_images和params中。
	cv::Mat blob = cv::dnn::blobFromImages(input_images, 1 / 255.0, input_size, Scalar(0, 0, 0), true, false);//预处理后的图像转换为神经网络所需的blob格式。

	// 准备输入张量
	int64_t input_tensor_length = VectorProduct(_inputTensorShape);
	std::vector<Ort::Value> input_tensors;
	std::vector<Ort::Value> output_tensors;
	input_tensors.push_back(Ort::Value::CreateTensor<float>(_OrtMemoryInfo, (float*)blob.data, input_tensor_length, _inputTensorShape.data(), _inputTensorShape.size()));
	//根据上面的信息，将这些数据封装成一个 Ort::Value 对象

    // 假设你有一个全局变量来存储所有分割时间
    std::vector<double> segmentationTimes;

    // 在分割操作之前记录开始时间
    auto startTime = std::chrono::high_resolution_clock::now();
	output_tensors = _OrtSession->Run(Ort::RunOptions{ nullptr },//执行模型的推理
		_inputNodeNames.data(),
		input_tensors.data(),
		_inputNodeNames.size(),
		_outputNodeNames.data(),
		_outputNodeNames.size()
	);
    // 在分割操作之后记录结束时间
    // auto endTime = std::chrono::high_resolution_clock::now();

    // // 计算分割时间（以毫秒为单位）
    // auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();

    // // 将分割时间添加到向量中
    // segmentationTimes.push_back(duration);

    // // 计算平均分割时间
    // if (!segmentationTimes.empty()) {
    //     double averageTime = std::accumulate(segmentationTimes.begin(), segmentationTimes.end(), 0.0) / segmentationTimes.size();
    //     std::cout << "Average segmentation time: " << averageTime << " ms" << std::endl;
    // }
	// 获取输出张量数据
	float* all_data = output_tensors[0].GetTensorMutableData<float>();//获取输出张量列表中的第一个张量（output_tensors[0]）的可修改数据指针
	_outputTensorShape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();//获取第一个输出张量的类型和形状信息，并从中提取形状。检测结果（边界框、类别概率、掩码系数等）。输出为[批量大小（通常为 1），检测框数量，每个检测框的维度（通常为 85+mask_channels，例如 117）]
	_outputMaskTensorShape = output_tensors[1].GetTensorTypeAndShapeInfo().GetShape();//获取第二个输出张量的类型和形状信息，并从中提取形状
	vector<int> mask_protos_shape = { 1,(int)_outputMaskTensorShape[1],(int)_outputMaskTensorShape[2],(int)_outputMaskTensorShape[3] };//得到的是[批量大小固定为 1, 通道数, 高度, 宽度] 格式
	int mask_protos_length = VectorProduct(mask_protos_shape);
	int64_t one_output_length = VectorProduct(_outputTensorShape) / _outputTensorShape[0];
	int net_width = (int)_outputTensorShape[1];
	int socre_array_length = net_width - 4 - _outputMaskTensorShape[1];

	// 后处理
	for (int img_index = 0; img_index < srcImgs.size(); ++img_index) {
		Mat output0 = Mat(Size((int)_outputTensorShape[2], (int)_outputTensorShape[1]), CV_32F, all_data).t();  //[bs,116,8400]=>[bs,8400,116]
		all_data += one_output_length;
		float* pdata = (float*)output0.data;
		int rows = output0.rows;
		std::vector<int> class_ids;
		std::vector<float> confidences;
		std::vector<cv::Rect> boxes;
		std::vector<vector<float>> picked_proposals;  //output0[:,:, 5 + _className.size():net_width]===> for mask
		
		// 解析检测结果
		for (int r = 0; r < rows; ++r) {    //遍历输出矩阵的每一行，每一行代表一个检测到的对象
			cv::Mat scores(1, socre_array_length, CV_32F, pdata + 4);//分数部分是从每个检测结果的第五个元素开始的，长度为 socre_array_length
			Point classIdPoint;
			double max_class_socre;
			minMaxLoc(scores, 0, &max_class_socre, 0, &classIdPoint);//找到分数中的最大值及其位置（类别ID）
			max_class_socre = (float)max_class_socre;//将最大分数转换为 float 类型，
			if (max_class_socre >= _classThreshold) {//检查是否大于等于阈值 _classThreshold
				vector<float> temp_proto(pdata + 4 + socre_array_length, pdata + net_width);//从 pdata 中提取掩码原型（mask prototype）数据，并将其添加到 picked_proposals 向量中。
				picked_proposals.push_back(temp_proto);
				//rect [x,y,w,h],根据检测到的边界框数据计算边界框的左上角坐标和宽高
				float x = (pdata[0] - params[img_index][2]) / params[img_index][0];  //x
				float y = (pdata[1] - params[img_index][3]) / params[img_index][1];  //y
				float w = pdata[2] / params[img_index][0];  //w
				float h = pdata[3] / params[img_index][1];  //h
				int left = MAX(int(x - 0.5 * w + 0.5), 0);
				int top = MAX(int(y - 0.5 * h + 0.5), 0);
				class_ids.push_back(classIdPoint.x);
				confidences.push_back(max_class_socre);
				boxes.push_back(Rect(left, top, int(w + 0.5), int(h + 0.5)));
			}
			pdata += net_width;//更新 pdata 指针，使其指向下一行的数据
		}

		// 应用非极大值抑制（NMS）
		vector<int> nms_result;
		cv::dnn::NMSBoxes(boxes, confidences, _classThreshold, _nmsThreshold, nms_result);
		std::vector<vector<float>> temp_mask_proposals;
		cv::Rect holeImgRect(0, 0, srcImgs[img_index].cols, srcImgs[img_index].rows);
		std::vector<OutputParams> temp_output;

		 // 处理每个检测结果
		for (int i = 0; i < nms_result.size(); ++i) {
			int idx = nms_result[i];
			OutputParams result;
			result.id = class_ids[idx];
			result.confidence = confidences[idx];
			result.box = boxes[idx] & holeImgRect;
			temp_mask_proposals.push_back(picked_proposals[idx]);
			temp_output.push_back(result);
		}

		// 生成掩码
		MaskParams mask_params;
		mask_params.params = params[img_index];
		mask_params.srcImgShape = srcImgs[img_index].size();
		mask_params.netHeight = _netHeight;
		mask_params.netWidth = _netWidth;
		mask_params.maskThreshold = _maskThreshold;
		/*创建一个 OpenCV Mat 对象 mask_protos，它包含了当前图像的掩码原型数据。
		这里的 mask_protos_shape 应该是掩码原型的形状，output_tensors[1] 是输出张量列表中的第二个张量，包含了掩码原型数据。
		通过加上 img_index * mask_protos_length 计算出当前图像的掩码原型数据的起始地址。*/
		Mat mask_protos = Mat(mask_protos_shape, CV_32F, output_tensors[1].GetTensorMutableData<float>() + img_index * mask_protos_length);
		for (int i = 0; i < temp_mask_proposals.size(); ++i) {
			GetMask2(Mat(temp_mask_proposals[i]).t(), mask_protos, temp_output[i], mask_params);
		}

		//******************** ****************
		// If the GetMask2() still reports errors , it is recommended to use GetMask().
		//Mat mask_proposals;
		//for (int i = 0; i < temp_mask_proposals.size(); ++i) {
		//	mask_proposals.push_back(Mat(temp_mask_proposals[i]).t());
		//}
		//GetMask(mask_proposals, mask_protos, temp_output, mask_params);
		//*****************************************************/
		output.push_back(temp_output);

	}

	if (output.size())
		return true;
	else
		return false;
}