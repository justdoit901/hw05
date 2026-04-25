# 调试记录

1. 错误：No module named torchvision
   原因：未安装依赖
   解决：pip install torch torchvision

2. 错误：数据集下载慢
   解决：使用官方自动下载，无需手动处理

3. 错误：CUDA内存不足
   解决：使用CPU运行，batch_size=64