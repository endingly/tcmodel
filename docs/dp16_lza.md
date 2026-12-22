# DP16 末级压缩与前导零预测

[方案 C](../model/cmodel/src/dp16_lza.hpp)从 S3 的六行开始，在同一拍完成末级压缩、进位传播加法和前导零预测。下一拍根据实际符号及预测位置校正、规格化并舍入至 36 位根。[十拍主线](tc_ten_cycle.md)保留独立 S4、CPA、规格化及根舍入。两者随后均用两拍完成 FP32 累加。

当前[单流水实测](single_fp16.md)和[预测器边界测试](../model/cmodel/test/dp16_lza_tests.cpp)只覆盖保留的两条路径。历史预测方法、综合与时序实验见[交接报告](../.history/deprecated/docs/dp16_lza.md)。[旧指纹](../.history/deprecated/docs/experiments/dp16_lza/native_manifest.json)以归档目录为根。
