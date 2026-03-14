- ## **基于GemNet结合diffusion思想及算法优化的二维材料生成模型**

数据集：**MP**无机材料数据集库https://next-gen.materialsproject.org/	基于1000个样本
	      **C2DB**二维材料数据库https://c2db.fysik.dtu.dk/			    基于500个样本
	注：由于C2DB、MC2D、2DMatPedia等专门的二维材料数据集无法大批量下载，只能通过网络爬虫的方式获取；爬虫时注意避免导		致封禁的问题
		MP的数据集可以通过其提供的免费API直接大批量下载，但是也要避免封禁问题
		对应的爬虫代码位于目录**./etc**里

本实验基于个人的Y9000P2022版训练，3060laptop、12900h、16GRAM、win11

实验所采取的超参数与现代码内设置超参数相同无改动

实验结果：
	量化方面：總生成數: 50	平均 ΔG_H: -0.0159	平均穩定性: 0.2434
	可视化如下图：
![generated_structures](E:\Code\material_generation\project\results\test_generated_optimized\generated_structures.png)
![her_performance](E:\Code\material_generation\project\results\test_generated_optimized\her_performance.png)
![loss_curve](E:\Code\material_generation\project\results\test_generated_optimized\loss_curve.png)
![stability_curve](E:\Code\material_generation\project\results\test_generated_optimized\stability_curve.png)

**提交的代码可以保证绝对的跑通**

**方案大致结构图：**![image-20260314195930245](C:\Users\SunZF\AppData\Roaming\Typora\typora-user-images\image-20260314195930245.png)

**由于本人之前未涉及过材料方向，所以模型及方案还有诸多的问题，还需诸多的完善！感谢花费时间了解该项目代码的所有人！**
**后续会继续完善该项目代码！**
