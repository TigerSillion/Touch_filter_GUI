# Touch Filter GUI — 把触摸采样的毛刺、滞后和误判放到一张图上

简体中文 | [English](README.en.md)

做电容触摸调试时，最容易陷进一个坑：原始计数不好看，找个滤波器把曲线磨平，觉得问题已经解决。可按键真正需要的是**在该按下时按下，在该释放时释放**。一个肉眼漂亮的曲线可能保留了干扰、把尖峰搬到下一拍，甚至吞掉真实的短按。本仓库就是一个很直观的 PC 端触摸数据滤波工具（原项目说明：协助触摸调试的滤波器工具），把 CSV 里的原始测量和多种滤波结果叠起来，便于反复调整算法、观察代价。

这里实现的是 **Python / PyQt5 / Matplotlib 的离线分析**，不是 MCU 实时采集器，不包含 CTSU 寄存器驱动、硬件原理图，也不替代 EMC 台架测试。仓库还保留 2024 年的测量导出表以及处理后的 CSV、XLSX；下文明确区分档案里的原始数值与本次独立离线演算。软件本身的 About 对话框标为 1.0。

## 先跑起来

| 部分 | 仓库中的实际内容 |
| --- | --- |
| 图形工具 | [touch_filter_gui.py](touch_filter_gui.py)，中文 PyQt5 界面、Matplotlib 画布、8 种可选滤波器 |
| 轻量入口 | [touch_filter_plot.py](touch_filter_plot.py)，命令行选择单列与一种滤波器 |
| 依赖 | [requirements.txt](requirements.txt)：NumPy ≥ 1.21.0、pandas ≥ 1.3.0、matplotlib ≥ 3.4.0、SciPy ≥ 1.7.0、PyQt5 ≥ 5.15.0 |
| 环境检查 | [test_qt.py](test_qt.py)：创建 300×200 测试窗口和按钮；不测试滤波、CSV 或 Qt 与 Matplotlib 集成 |

有 Python 3 与桌面显示环境即可尝试。源码没有固定 Python 小版本，也没有锁定依赖；下列 Windows 命令使用独立虚拟环境，避免和电机调试环境互相污染：

```powershell
git clone https://github.com/TigerSillion/Touch_filter_GUI.git
cd Touch_filter_GUI
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_qt.py
.\.venv\Scripts\python.exe touch_filter_gui.py
```

Linux/macOS 用 `python3 -m venv .venv`，随后 `.venv/bin/python -m pip install -r requirements.txt`，再分别运行两个脚本。Qt 需本机显示服务；若出现 Qt platform plugin 或 backend 错误，先运行 test_qt 检查窗口，再检查 Matplotlib Qt5 后端。本项目字体配置为 Microsoft YaHei（见[启动与导入](touch_filter_gui.py#L7-L45)），非 Windows 缺少雅黑可能导致中文图例字体回退，不等于数据读错。

### 一次最小实验

1. 文件 → 加载CSV文件：先选 [CS_100k-230MHz_3_filter.csv](CS_100k-230MHz_3_filter.csv)，它的第一行就是表头。默认选中第一列。
2. 波形选择：勾选 `config01:Button00:Measurement Value`；为了比较基准，可同时显示 `B+T`。不要同时对 B+T 和状态位做滤波，应用前只选择测量列，应用后再勾选阈值列。
3. 下方可用滤波器里勾移动平均、中值、指数移动平均，先用 5、5、0.1；点击“应用选中的滤波器”。会从选中的列生成命名结果并自动勾选，原列保留。再次应用时，一定先检查已选择的列，否则可能连上次生成的列都继续滤波。
4. 观察同一段样本上原始曲线和滤波曲线的差异。曲线拾取（5 像素容差）可显示样本坐标，通过弹出菜单尝试颜色、线型、线宽、高亮等；滤波后同一源的图例会按滤波类型组合显示。当前源码某些样式/坐标操作有未接通的控件，详见末尾注意事项。
5. 如果想从干净的原始列重来，重新加载原 CSV。**“清除所有滤波器”只取消滤波器勾选和清空 active_filters，不会删除已经追加到 DataFrame 的新列。** GUI 没有接通保存 CSV 的按钮。

![从 CSV 到四种对照通道的实际数据流](docs/images/data-flow-zh.svg)

图为原创的源码数据流示意，不是 GUI 截图。

## 原始日志的第一行不一定是表头

从 [load_csv](touch_filter_gui.py#L1401-L1472) 可以看到，本程序直接执行 `pd.read_csv(filename)`，不是 QE 文件的专用解析器。仓库里恰好有两类 CSV：

| 文件（固定源版本的实际读取结果） | 正文数据行 × 列 | 读取方式 |
| --- | ---: | --- |
| [4000V_100K_20240416_2MHz.csv](4000V_100K_20240416_2MHz.csv) | 32,826 × 14 | 前 6 行含时间、Configurations 和 Logs，跳过前缀 |
| [CS_100k-30MHz_2.csv](CS_100k-30MHz_2.csv) | 39,865 × 14 | 同样跳过前 6 行 |
| [4000V_100K_20240416_filter.csv](4000V_100K_20240416_filter.csv) | 27,267 × 12 | 第一行表头，部分滤波列有空值 |
| [CS_100k-230MHz_3 - 副本.csv](CS_100k-230MHz_3%20-%20%E5%89%AF%E6%9C%AC.csv) | 83,363 × 7 | 第一行表头，第四列表头为空 |
| [CS_100k-230MHz_3_filter.csv](CS_100k-230MHz_3_filter.csv) | 83,363 × 11 | 第一行表头，含历史处理列 |
| [CS_100k-230MHz_3_filter.xlsx](CS_100k-230MHz_3_filter.xlsx) | 单工作表，83,364 行含表头 | 历史 Excel 文件，不是 GUI 输入；XML 中未见公式单元格 |

前两种日志的第 7 行才是 CSV 表头。原始文件包含 Button00（TS05）和 Slider00（TS15、TS14、TS13、TS12、TS01）配置；但这两个归档日志的所有滑条数据列都没有有效数值（以 `-` 占位）。不能用它们推导滑条位置。pandas 会给第二个 Threshold 命名 Threshold.1，空列名变成 Unnamed: n。后处理文件中也有空白、启动零值和仅有参数值的额外列，并非每列都是应该绘制的传感器通道。

建议将原日志转换成**另一个**带干净表头的文件，不覆盖原始记录。下面是可运行的处理范例，只选实际有用的 6 列；手工核实导出格式后使用：

```python
from pathlib import Path
import pandas as pd

src = Path("4000V_100K_20240416_2MHz.csv")
rows = src.read_text(encoding="utf-8-sig").splitlines()
header = rows.index("Logs:") + 1
d = pd.read_csv(src, skiprows=header, na_values=["-"])
cols = ["config01:Button00:Measurement Value", "Reference Value",
        "Threshold", "Touch ON/OFF Difference", "Hysteresis", "Status"]
d = d[cols].apply(pd.to_numeric, errors="coerce")
assert not d.isna().any().any(), "检查缺测，不能静默填 0"
d.to_csv("button_clean.csv", index=False)
```

对 CS_100k-30MHz_2.csv 把 `Reference Value` 替换成 `Baseline`。其他日志可能有不同前缀，不要硬编码跳过 6 行而不检查。当前 GUI 的横坐标是样本序号，不会自动从文件名解析采样周期或扫频时间；文件名“4000V”“CS_100k-230MHz”等也不足以证明实际注入频率、电平、传感器状态或 EMC 合格。

## 不要只盯着 Raw：基线、触摸差值和状态

文件中测量值通常是数万 counts，真正和触摸判定相关的是它比基线大多少。

例如 `CS_100k-230MHz_3_filter.csv` 第一个数据点（数据行编号 0，不含表头）：

| 字段 | 数值 | 解释 |
| --- | ---: | --- |
| Measurement Value | 46,610 | 电容触摸测量计数，不是电压 |
| Baseline | 46,464 | 此时参考计数 |
| Threshold | 800 | 表中记录的差值阈值 |
| Touch ON/OFF Difference | 146 | 46,610 − 46,464 |
| B+T | 47,264 | 46,464 + 800 |
| Hysteresis / Status | 10 / 0 | 滞回参数、已记录状态 |

把 B+T 画在原始计数曲线上，比只看滤波后数值更容易理解何时越过边界。但越线**不等于 MCU 立刻上报 ON**，实际状态还可能受滤波历史、判断次数和其他固件逻辑影响。这个项目没有保存当时的 MCU 状态机和独立按压标记，不能倒推具体算法。

全量复核：5 份 CSV 的有效 Button 差值逐点都等于 Measurement − Baseline/Reference，分别为 32,826、39,865、27,267、83,363、83,363 点。230 MHz 原始与后处理文件六个共同字段 83,363 × 6 = 500,178 个值完全一致，B+T 与 Baseline + Threshold 也逐点一致。注意下面统计是**整条历史记录的数值分布**，不是独立试验/误触率：

| 文件 | 差值最小/最大 (counts) | Threshold 范围 | Status=1 的行数 |
| --- | ---: | ---: | ---: |
| 4000V 2MHz | −537 / 6,346 | 800 固定 | 886 / 32,826 |
| CS 30MHz | −7,983 / 9,730 | 800–47,000 | 19,749 / 39,865 |
| 4000V filter | −32,828 / 34,696 | 288–17,184 | 177 / 27,267 |
| CS 230MHz 原始/后处理 | −15,536 / 13,683 | 400–800 | 2,371 / 83,363 |

后处理 4000V 文件行数不同，不与名称接近的 2MHz 文件强行逐点对齐。阈值会变化，不能拿统一 800 去算所有事件；同一按压可能占多行，Status=1 比率也不是误触概率或按压识别率。

### 看一次历史记录里真正发生的“跨线”

![归档 CS 片段阈值与处理列](docs/images/archived-threshold-zh.svg)

上图取 230 MHz 后处理表的第 43,774–43,821 个零基数据行，直接重绘已公开的数据。局部基线 46,775、Threshold=800，B+T=47,575。

| 信号 | 该局部第一次大于 47,575 的行号 | 相对原始跨线 |
| --- | ---: | ---: |
| Measurement Value | 43,789 | 0 |
| Average_4 | 43,790 | +1 |
| 已记录 Status 由 0 变 1 | 43,792 | +3 |
| MEDIAN_9 | 43,793 | +4 |
| IIR_8 | 43,795 | +6 |

这次连续 Status=1 的区间是 43,792–43,975，共 184 行。这个例子直接说明越线时间取决于选择的处理方法，状态并非每次越线立即变化。采样率未知，不能把 +6 样本说成 +6 ms，也不能断言这个区间是人工按压还是干扰。

有趣的是，同一档案里三列的实际生成规则可以从全表反推验证：

- MEDIAN_9：前 8 点为 0；从第 8 点起，与最近 9 点的中位数完全吻合（83,363/83,363）。
- Average_4：前 3 点为空；以后等于最近 4 点算术平均向下取整（83,360/83,360）。
- IIR_8：初值 0；每个后续点都符合 `floor((7*y[n-1]+x[n])/8)`（83,362/83,362）。
- XLSX 对应的单工作表没有公式单元格（仅读取工作簿 XML），所以这些是对保存数值的全量验证，不是从 Excel 找到了原始滤波实现。

**这些处理列的边界和初始化不同于 GUI 中的 np.convolve/medfilt/EMA 默认实现。** 不能看到名字相似，就把历史表当 GUI 现在的输出。

## 八种滤波器，各自牺牲了什么？

实际函数在 [TouchFilter](touch_filter_gui.py#L290-L354)，参数控件的默认值在 [GUI 参数面板](touch_filter_gui.py#L676-L808)，校验与默认值回退见 [get_filter_params](touch_filter_gui.py#L995-L1165)。

| 菜单 / Python 方法 | 初值 | 实际代码与边界 |
| --- | --- | --- |
| 移动平均 / moving_average | N=5 | `np.convolve(x, ones(N)/N, 'same')`；居中、边界零填充，涉及未来样本；若 N>输入长度，输出更长，GUI 追加列会失败 |
| 中值滤波 / median_filter | N=5 | `scipy.signal.medfilt`；居中，边界零填充；孤立尖峰常消失，但窗口内有效事件太少会被当成毛刺 |
| 指数移动平均 / exponential_moving_average | α=0.1 | `y[0]=x[0]; y[n]=αx[n]+(1−α)y[n−1]`；依赖历史，可实时用；代码 zeros_like 继承输入 dtype |
| 巴特沃斯滤波 / butterworth_filter | fc=5 Hz, fs=60 Hz, order=3 | Wn=fc/(fs/2)=1/6，butter 设计 + filtfilt 双向离线滤波；不等同于单向 MCU IIR |
| SG滤波 / savitzky_golay | N=5, polyorder=2 | savgol_filter 的局部多项式；平滑并保留局部形状，也可产生过冲和负摆 |
| 限幅滤波 / threshold_filter | threshold=100 counts | 若 `abs(x[n]−x[n−1])>threshold`，输出原始上一点 x[n−1]，不是上一滤波结果或按阈值削顶 |
| 增幅限制 / rate_limit_filter | max_rate=10 counts/样本 | 依据原始相邻点差值决定是否限制；超限则以 y[n−1] 加/减 max_rate，否则直接复制 x[n]；不是严格的每拍输出变化上限 |
| 分组平均 / group_average_filter | 每组 6 点 | 分组内排序、删最大最小、取均值；只覆盖该组开头 N−2 个位置，末尾两个原值保留；不足 4 点不处理 |

对于移动平均，假设 5 点窗口全落在稳定平面上，常值不会变。但边缘零填充及前后数据会影响动态，例如第 4 点出现 100-count 脉冲，软件会从第 2 点就出现 20 counts；这不是硬件“提前预测”，只是离线居中窗口读到了未来。实时滑动平均可以更换成只看当前与过去 N−1 点的实现；如果 N=5 且均匀采样，正常线性区的群延时约 2 个样本。

EMA 若输入 float，α=0.1 且阶跃为 100 counts，则稳态误差按 0.9 的幂次衰减，从 y0=0 起，经过 ceil(log(0.1)/log(0.9))=22 次更新才达到最终值的 90%。若只是举例 fs=60 Hz，相当于约 0.367 s；不能拿这个假设去描述仓库真实采样周期。更重要：在当前 GUI 源码中 `np.zeros_like(data)` 会继承整型；当输入 [0,5,5,5]、α=0.1 时，输出可能一直卡在 [0,0,0,0]，而浮点型是 [0,0.5,0.95,1.355]。迁移到 MCU 前明确数据类型、舍入和缩放。

![100 counts 单点脉冲的合成实验](docs/images/pulse-response-zh.svg)

图中的 9 点输入是合成浮点数 [0,0,0,0,100,0,0,0,0]。已从当前源码提取 TouchFilter 类、实际执行，结果如下：

| 方法 | 9 点输出 |
| --- | --- |
| 原始 | 0, 0, 0, 0, 100, 0, 0, 0, 0 |
| Mean 5 | 0, 0, 20, 20, 20, 20, 20, 0, 0 |
| Median 5 | 0, 0, 0, 0, 0, 0, 0, 0, 0 |
| EMA 0.1 | 0, 0, 0, 0, 10, 9, 8.1, 7.29, 6.561 |
| Threshold 20（合成参数） | 0, 0, 0, 0, 0, 100, 0, 0, 0 |
| Rate 10 | 0, 0, 0, 0, 10, 0, 0, 0, 0 |

最该留意的是阈值滤波：第 4 点判断上跳时用 x[3]=0；第 5 点判断下跳时反而复制 x[4]=100，导致尖峰右移一拍。另一个反例 [0,100,100,100,0,0]、max_rate=10 输出 [0,10,100,100,90,0]；第二拍之后输入不再变化，代码直接复制原值，输出从 10 跳到 100。因此如果工程要求严格限速，应当比较 `x[n]-y[n−1]` 并限幅，而不是直接照搬。

分组平均也有一个细节：输入 [10,50,20,30,40,100] 取 6 点，去掉 10 和 100，剩余均值 35；实际输出 [35,35,35,35,40,100]，不是一整组都变成 35。这来自 `filtered[i:i+len(group)]` 中的 len(group) 已减 2。如果期望彻底清除组尾极值，需要先定义合理的实时/离线行为，再改实现。

## 主界面到底是并联还是级联？

看 [apply_selected_filters](touch_filter_gui.py#L830-L963) 的关键几行（省略参数/异常处理）：

```python
raw_data = self.waveform_data.raw_data[column].values
# for filter_type, params in active_filters:
filter_method = getattr(TouchFilter, filter_type, None)
filtered_data = filter_method(raw_data.copy(), **params)
self.waveform_data.raw_data[new_column_name] = filtered_data
```

每个勾选滤波器都从同一个原始数组副本开始。因此先同时勾“中值、移动平均、EMA”，表示生成三个对照通道，不是 Median→Mean→EMA 串接。新列为 原列名_中文滤波器名，重名加 _1、_2；样式继承源列颜色乘 0.7、线宽×1.2，默认突出显示（绘图时高亮再乘 1.5）。新列也进入波形选择菜单。

[WaveformData.apply_cascade_filters](touch_filter_gui.py#L167-L189) 的确实现了顺序 result＝F(result)，但当前主 GUI 的 Apply 并未调用它。需要手动级联时，先只做中值，取消原始列和其他结果选择，仅选中 *_中值滤波，再只启用 EMA 并 Apply。或者使用 Python 明确把前一步输出传给后一步，记录先后顺序和初始化。别让名称相似的代码误导你。

## 命令行：不用 Qt 也能快速看一列

[CLI 源码](touch_filter_plot.py) 支持 raw、moving_avg、median、ema、butter，默认列名 Diff；仓库实际列名不是 Diff，所以要写清楚：

```powershell
.\.venv\Scripts\python.exe touch_filter_plot.py "CS_100k-230MHz_3_filter.csv" --column "Touch ON/OFF Difference" --filter raw
.\.venv\Scripts\python.exe touch_filter_plot.py "CS_100k-230MHz_3_filter.csv" --column "Touch ON/OFF Difference" --filter median --window 9
.\.venv\Scripts\python.exe touch_filter_plot.py "CS_100k-230MHz_3_filter.csv" --column "Touch ON/OFF Difference" --filter ema --alpha 0.125
.\.venv\Scripts\python.exe touch_filter_plot.py "CS_100k-230MHz_3_filter.csv" --column "Touch ON/OFF Difference" --filter butter --cutoff 5 --fs 60 --order 3
```

CLI 的采样率默认 60 Hz，EMA 默认 α=0.2（GUI=0.1），而且 CLI 明确用 `np.zeros_like(x, dtype=float)`；CLI median 的偶数窗口会自动 +1，GUI 没有这步。确认来路与采样率后才能填 --fs。CSV 原始 QE 前缀同样须预处理。命令只绘图、不输出滤波文件。移动平均窗口必须不超过输入长度；中值建议奇数且不超过输入长度；Butterworth 要满足 0<fc<fs/2 并需要足够数据（本次 SciPy 1.17.0 的 3 阶 filtfilt 在 8 点输入时报 padlen=12），SG 至少要保证窗口不超长且 polyorder<N（用奇数更直观）。不要把依赖库抛出的错误当 MCU 异常。

## 从离线图迁移到真实触摸检测的路线

1. **限定数据口径。** 留存采样有效标志、扫描节拍、物理触摸起止标记和原始计数、基线与阈值；CSV 缺数据不要默认补 0。分清每个物理按下与计算出的每个状态行。
2. **建立原始基线。** 先记录无触摸、有触摸和短按/长按，分别做无干扰与干扰组合；统一同一键、采样节拍和参数。
3. **比事件而不只是标准差。** 对齐原始点和滤波后点，看每次 ON/OFF 的相对样本数、最大连续漏判、误报，声明阈值是否随时间变化。滤波前后事件统计需相同分母。
4. **只拿因果算法上板。** 离线的居中卷积、中值和双向 filtfilt 使用未来数据。嵌入式实现需要定义过去窗口、有效扫描间隔、初始化、溢出/定点精度、采样丢失与恢复策略；再用有标记记录逐点对比主机因果模型。读数平滑不意味着传感器测量异常已消失。
5. **最后重新验证硬件。** 仓库没有目标板和干扰注入的物理连线、器件版本或测试报告，无法指定 MCU 引脚、抗扰等级或量产参数。以实际板子的触摸采样率、耦合路径、阈值和完整测试计划为准。

## 阅读源码时值得注意的三个细节

- [WaveformAnalyzer](touch_filter_gui.py#L47-L111) 可计算均值、标准差、范围、峰度/偏度、Welch PSD 主频；假定 fs=1000 Hz、nperseg=1024，噪声水平 std/mean，mean=0 时改用 std。推荐器用 0.1、10 Hz 分界，选择 butter/median 或 ema/moving_avg；**未在当前 GUI 主调用路径接通**，采样率也与默认 Butterworth 的 60 Hz 不同，不是量化分类或实测 SNR。
- [代码生成方法](touch_filter_gui.py#L191-L288) 有 Python、C、Excel 模板，却未见当前界面初始化 code_language/filter_code_text 并调用 [update_filter_code](touch_filter_gui.py#L1167-L1184)。不要把它当已经完整的可移植代码导出。C 的均值与中值按边界实际点数处理，不等同 SciPy 零填充；偶数窗口时 C 循环会访问 N+1 点，median 的定长窗口还可能越界；Excel EMA 引用 B0 不是可直接使用的公式。自定义表达式 [CustomFilter](touch_filter_gui.py#L113-L139) 用 eval 且当前未接入八种菜单，不是安全的公式沙箱，不执行来源不可信的表达式。
- [绘图](touch_filter_gui.py#L1728-L1881) 所有列在主轴绘制，第二 Y 轴只保留兼容；状态位 0/1 如果和 46k 计数同轴可能看不清。建议分开看差值、状态，或离线画子图。[坐标优化](touch_filter_gui.py#L1991-L2043) 使用 5、95 百分位并外扩半个区间（故可能遮掉极端峰），且调用未初始化的 x_min/x_max/y_min/y_max；手动坐标/重置路径也有类似问题。当前源码静态观察，不宣称这些交互已完整实测。

## 证据与复现范围

此次说明基于原始源版本 `5ad61ac2f514f5b8ff4baf0dec4ec5005d946fff`。独立读取并核对全部五个 CSV 的 Git blob，逐行复核共同字段和档案滤波列；XLSX 读取内部 XML。对合成数据提取执行 TouchFilter 源码（Python 3.12，NumPy 2.3.5、pandas 2.2.3、SciPy 1.17.0），包括偶数中值窗口、过长 MA 输出、Butterworth 临界频率与短记录、EMA 整型截断、阈值/增幅限制与分组边界。以上均是离线数据与代码复核；未运行本机 PyQt GUI、未对实际板卡烧录、未重新做 EMC。文档没有修改原 Python 实现、原始测量文件或工作簿；仓库没有单独 LICENSE 文件，因此没有新增许可证声明。

如果只记住一件事，就是：**先找出有效触摸的实际时间与滤波延迟，再找最好看的滤波曲线。**