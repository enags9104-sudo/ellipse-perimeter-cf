# ellipse-perimeter-cf

一个通过**无量纲符号回归 → 整数网格约束 → 结构化化简**发现的极简椭圆周长近似公式，仅使用整数 **`1` 和 `4`**、**零开方**，并在整个定义域上与拉马努金第二公式共享相同的全局最大相对误差上界：

$$C \approx \pi(a+b)\left(1 + \frac{h}{4 - \dfrac{h}{4 - h}}\right), \qquad h = \left(\frac{a-b}{a+b}\right)^2 \in [0, 1)$$

```python
import math

def ellipse_perimeter_approx(a: float, b: float) -> float:
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1.0 + h / (4.0 - h / (4.0 - h)))
```

## 核心结果

- **等价有理式**：$f^*(h) = 1 + \frac{h(4 - h)}{16 - 5h} = \frac{16 - h - h^2}{16 - 5h}$（单次除法、零开方）
- **节点数**：`9`（拉马努金第二公式为 `14`，且需一次 `sqrt`）
- **全局最大相对误差**：$\max_{h\in[0,1)} \left|\frac{f^*(h)-f(h)}{f(h)}\right| = 1 - \frac{7\pi}{22} \approx 4.0234\times 10^{-4}$（`0.0402%`）
- **精确匹配**：在 $h=0$ 处匹配 $h^0, h^1, h^2$ 及意外命中的 $h^4$ 项（`25/16384`）；在 $h\to 1^-$ 处与拉马努金第二公式共享同一极限值 $\frac{14}{11} = \frac{4}{22/7}$
- **极扁优势**：在 $h > 0.8853$（轴比 $a:b > 32.2$）区间，逐点相对误差严格小于拉马努金第二公式

![椭圆周长近似误差对比](paper_error_compare.png)

## 论文与复现文件

| 文件 | 说明 |
| :--- | :--- |
| `paper_ellipse_perimeter.pdf` | 完整研究笔记 PDF（7 页，含文献查重说明、AI 使用声明） |
| `paper_ellipse_perimeter.tex` | LaTeX 源码（`xelatex` + `ctexart`） |
| `paper_ellipse_perimeter.md` | Markdown 原稿 |
| `verify_paper.py` | 复现全部精确有理数展开、Padé 对比表及 `paper_error_compare.png` |
| `evolve_ellipse.py` | 无量纲遗传编程基线脚本 |
| `evolve_easy.py` | 常数网格约束 + 算子代价惩罚进化脚本 |
| `search_compact.py` | 小整数极简结构化搜索脚本 |

## 快速复现

```bash
pip install numpy scipy matplotlib
python verify_paper.py
python evolve_easy.py --seconds 20
python search_compact.py
```

## AI 使用声明

本项目中的代码编写、实验运行、公开网页文献初检、数学化简验证与文稿排版均在生成式 AI 辅助下完成；所有数值结果、有理数展开系数与图表均通过本地 Python 脚本实际运行复现核验。详情见论文末尾的「人工智能（AI）使用声明」。
