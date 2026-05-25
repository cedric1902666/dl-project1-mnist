# -*- coding: utf-8 -*-
"""Generate Project-1 Word report with figures."""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, Cm
from docx.oxml.ns import qn

BASE = Path(__file__).parent
FIG_DIR = BASE / 'report_figs'
FIG_DIR.mkdir(exist_ok=True)

LEARNING_CURVE = BASE / 'best_models' / 'mlp_baseline' / 'learning_curve.png'
OUT_DOCX = BASE / 'Project1_报告_23307110294_蔡长霄.docx'

RESULTS = [
    ('MLP Baseline (Part A)', 0.9594, 0.9610, '3'),
    ('CNN Baseline (Part B)', 0.9850, 0.9845, '3'),
    ('MLP + Momentum (Part C-1)', 0.9737, None, '3'),
    ('MLP + LR Schedule (Part C-1)', 0.9351, None, '3'),
    ('MLP + L2 (Part C-2)', 0.9607, None, '3'),
    ('MLP + Dropout (Part C-2)', 0.9623, None, '3'),
    ('MLP + Early Stop (Part C-2)', 0.9759, None, '≤10'),
]


def fmt_acc(x):
    if x is None:
        return '-'
    return f'{x * 100:.2f}%'


def make_bar_charts():
    # MLP vs CNN
    fig, ax = plt.subplots(figsize=(6, 4))
    names = ['MLP', 'CNN']
    val = [96.10, 98.45]
    colors = ['#4C72B0', '#DD8452']
    bars = ax.bar(names, val, color=colors, width=0.5)
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('MLP vs CNN on MNIST Test Set')
    ax.set_ylim(90, 100)
    for b, v in zip(bars, val):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f'{v:.2f}%', ha='center', fontsize=11)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'mlp_vs_cnn.png', dpi=150)
    plt.close()

    # Part C comparison (val acc)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = ['Baseline', 'Momentum', 'LR Sched.', 'L2', 'Dropout', 'EarlyStop']
    vals = [95.94, 97.37, 93.51, 96.07, 96.23, 97.59]
    colors = ['#4C72B0'] + ['#55A868'] * 5
    bars = ax.bar(labels, vals, color=colors)
    ax.axhline(95.94, color='gray', linestyle='--', linewidth=1, label='MLP baseline (val)')
    ax.set_ylabel('Best Validation Accuracy (%)')
    ax.set_title('Part C: MLP Variants vs Baseline')
    ax.set_ylim(90, 100)
    ax.legend()
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f'{v:.2f}%', ha='center', fontsize=9)
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'part_c_compare.png', dpi=150)
    plt.close()


def set_run_font(run, name='宋体', size=12):
    run.font.name = name
    run.font.size = Pt(size)
    run._element.rPr.rFonts.set(qn('w:eastAsia'), name)


def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        set_run_font(run, '黑体', 16 if level == 1 else 14)
    return h


def add_para(doc, text, bold=False, align=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    set_run_font(run)
    run.bold = bold
    if align:
        p.alignment = align
    return p


def add_figure(doc, path, caption, width=5.8):
    if Path(path).exists():
        doc.add_picture(str(path), width=Inches(width))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(caption)
        set_run_font(r, '宋体', 10.5)
        r.italic = True
    else:
        add_para(doc, f'[图缺失: {path}]')


def add_table_results(doc):
    table = doc.add_table(rows=1, cols=4)
    table.style = 'Table Grid'
    hdr = table.rows[0].cells
    for i, t in enumerate(['实验', 'Best Val Acc', 'Test Acc', 'Epochs']):
        hdr[i].text = t
    for name, val, test, ep in RESULTS:
        row = table.add_row().cells
        row[0].text = name
        row[1].text = fmt_acc(val)
        row[2].text = fmt_acc(test)
        row[3].text = ep


def build_report():
    make_bar_charts()

    doc = Document()
    sec = doc.sections[0]
    sec.page_height = Cm(29.7)
    sec.page_width = Cm(21)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run('神经网络与深度学习 Project 1 实验报告')
    set_run_font(r, '黑体', 18)
    r.bold = True

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for line in ['MNIST 手写数字分类', '姓名：蔡长霄    学号：23307110294', '2026年5月']:
        rr = sub.add_run(line + '\n')
        set_run_font(rr, '宋体', 12)

    add_heading(doc, '一、实验概述')
    add_para(doc,
        '本实验基于课程提供的 MNIST 数据集与 NumPy 手写神经网络框架，完成 Multi-Layer Perceptron (MLP) '
        '基线、Convolutional Neural Network (CNN) 模型及两类扩展实验（优化与正则化）。'
        '所有核心算子（Linear、Cross-Entropy+Softmax、conv2D）均为自主实现，未使用 PyTorch 等深度学习框架替代。'
        '实验在 AutoDL 云服务器 CPU 环境下完成，训练轮次统一为 3 epoch（Early Stopping 实验最多 10 epoch）。')

    add_heading(doc, '二、实验设置')
    add_para(doc, '数据集：Oxford 课程包内 MNIST（train-images / train-labels / t10k 官方划分）。')
    add_para(doc, '划分方式：从官方 trainval 共 60000 张中随机打乱（seed=309），前 10000 张为验证集，后 50000 张为训练集；测试集使用官方 10000 张 t10k。')
    add_para(doc, 'MLP 结构：784 → 600 (ReLU) → 10；优化器默认 SGD，初始学习率 0.06，batch size 32。')
    add_para(doc, 'CNN 结构：Conv(1→16, 5×5) → ReLU → MaxPool → Conv(16→32, 5×5) → ReLU → MaxPool → Flatten → Linear(512→10)。')
    add_para(doc, '评价指标：分类 Top-1 Accuracy；以验证集 best checkpoint 保存模型，并在测试集上报告最终 test accuracy。')

    add_heading(doc, '三、Part A：MLP Baseline')
    add_para(doc, '实现了 Linear 层前向/反向传播与含 Softmax 的交叉熵损失，在 MNIST 上训练 MLP 基线模型。')
    add_para(doc, f'结果：Best validation accuracy = {fmt_acc(0.9594)}，Test accuracy = {fmt_acc(0.9610)}。')
    add_figure(doc, LEARNING_CURVE, '图1  MLP Baseline 训练/验证 Loss 与 Accuracy 曲线')
    add_para(doc,
        '从学习曲线可见，模型在前 1 个 epoch 内快速收敛，训练 loss 持续下降，验证 accuracy 在 epoch 2–3 达到约 96%。'
        'MLP 将 28×28 图像展平为 784 维向量，未显式利用空间局部结构，但仍能在 MNIST 上取得较高精度。')

    add_heading(doc, '四、Part B：CNN 与 MLP 对比')
    add_para(doc, f'CNN 基线：Best validation accuracy ≈ {fmt_acc(0.9850)}，Test accuracy = {fmt_acc(0.9845)}。')
    add_para(doc, f'在相同 epoch、batch size、学习率设置下，CNN 测试集准确率 ({fmt_acc(0.9845)}) 明显高于 MLP ({fmt_acc(0.9610)})，提升约 2.35 个百分点。')
    add_figure(doc, FIG_DIR / 'mlp_vs_cnn.png', '图2  MLP 与 CNN 测试集准确率对比')
    add_para(doc, '分析：CNN 通过卷积层与池化层保留图像的局部空间结构，参数共享使模型对平移更鲁棒；'
        'MLP 的全连接输入维度过高且忽略像素邻域关系。MNIST 虽为简单灰度数字，但 CNN 仍展现出更适合图像任务的归纳偏置。'
        '本实验 conv2D 为纯 NumPy 循环实现，训练耗时显著高于 MLP，属预期现象。')

    add_heading(doc, '五、Part C：扩展实验')
    add_para(doc, '选择方向 1（Optimization）：Momentum 与 Learning Rate Scheduling；'
        '方向 2（Regularization）：L2 Weight Decay、Dropout 与 Early Stopping。均与 MLP Baseline 对比。')

    add_heading(doc, '5.1 方向 1：优化', level=2)
    add_para(doc, f'Momentum (μ=0.9)：Best val = {fmt_acc(0.9737)}，高于 baseline 的 {fmt_acc(0.9594)}，'
        '说明动量法在本任务上有助于加速收敛并略提升泛化。')
    add_para(doc, f'MultiStepLR (milestones=[480,1440,2400], γ=0.5)：Best val = {fmt_acc(0.9351)}，低于 baseline。'
        '学习率衰减过快可能导致后期更新不足，说明调度策略需与总 epoch 数匹配。')

    add_heading(doc, '5.2 方向 2：正则化', level=2)
    add_para(doc, f'L2 (λ=1e-4)：Best val = {fmt_acc(0.9607)}，与 baseline 接近。')
    add_para(doc, f'Dropout (p=0.3)：Best val = {fmt_acc(0.9623)}，略优于 baseline。')
    add_para(doc, f'Early Stopping (patience=2, max 10 epoch)：Best val = {fmt_acc(0.9759)}，为 Part C 中最高 MLP 验证精度之一。')

    add_figure(doc, FIG_DIR / 'part_c_compare.png', '图3  Part C 各 MLP 变体验证集准确率对比')

    add_heading(doc, '六、主要结果汇总')
    add_table_results(doc)
    doc.add_paragraph()

    add_heading(doc, '七、讨论与结论')
    add_para(doc, '1. 迁移式手工实现验证了 MLP 与 CNN 在 MNIST 上的可行性；CNN 在公平设置下显著优于 MLP。')
    add_para(doc, '2. Part C 表明：Early Stopping 与 Dropout 在本实验中较为有效；学习率调度需更细致调参。')
    add_para(doc, '3. 手写 NumPy 卷积计算开销大，未来可向量化或使用 im2col 优化，但本次实验聚焦原理理解。')
    add_para(doc, '4. 局限：多数实验单次随机种子；CNN 验证频率对耗时影响大。')

    add_heading(doc, '八、附录')
    add_para(doc, '代码仓库：【待填 GitHub 链接】')
    add_para(doc, '模型权重：【待填 ModelScope 链接】')
    add_para(doc, '核心脚本：codes/test_train.py, codes/test_model.py, codes/mynn/op.py, codes/mynn/models.py')

    add_heading(doc, '参考文献', level=2)
    refs = [
        '[1] LeCun Y, et al. Gradient-based learning applied to document recognition. Proc. IEEE, 1998.',
        '[2] Ronneberger O, Fischer P, Brox T. U-Net. MICCAI, 2015. (课程相关参考)',
        '[3] 课程 Project-1 说明文档与 starter code.',
    ]
    for ref in refs:
        add_para(doc, ref)

    doc.save(OUT_DOCX)
    print(f'Saved: {OUT_DOCX}')


if __name__ == '__main__':
    build_report()
