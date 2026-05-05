import fs from 'node:fs/promises';
import path from 'node:path';

const chaptersDir = process.argv[2] ?? 'chapters';
const cachePath = path.join(chaptersDir, '.translation-cache.json');

const titleMap = new Map([
  ['Foreword', '前言'],
  ['1 Machine Learning', '1 机器学习'],
  ['2 Efficient Computation', '2 高效计算'],
  ['3 Training', '3 训练'],
  ['4 Model Components', '4 模型组件'],
  ['5 Architectures', '5 架构'],
  ['6 Prediction', '6 预测'],
  ['7 Synthesis', '7 生成'],
  ['8 The Compute Schism', '8 算力分野'],
  ['The missing bits', '遗漏的内容'],
  ['Bibliography', '参考文献'],
  ['1.1 Learning from data', '1.1 从数据中学习'],
  ['1.2 Basis function regression', '1.2 基函数回归'],
  ['1.3 Under and overfitting', '1.3 欠拟合与过拟合'],
  ['1.4 Categories of models', '1.4 模型类别'],
  ['2.1 GPUs, TPUs, and batches', '2.1 GPU、TPU 与批处理'],
  ['2.2 Tensors', '2.2 张量'],
  ['3.1 Losses', '3.1 损失函数'],
  ['3.2 Autoregressive models', '3.2 自回归模型'],
  ['3.3 Gradient descent', '3.3 梯度下降'],
  ['3.4 Backpropagation', '3.4 反向传播'],
  ['3.5 The value of depth', '3.5 深度的价值'],
  ['3.6 Training protocols', '3.6 训练协议'],
  ['3.7 The benefits of scale', '3.7 规模的收益'],
  ['4.1 The notion of layer', '4.1 层的概念'],
  ['4.2 Linear layers', '4.2 线性层'],
  ['4.3 Activation functions', '4.3 激活函数'],
  ['4.4 Pooling', '4.4 池化'],
  ['4.5 Dropout', '4.5 Dropout'],
  ['4.6 Normalizing layers', '4.6 归一化层'],
  ['4.7 Skip connections', '4.7 跳跃连接'],
  ['4.8 Attention layers', '4.8 注意力层'],
  ['4.9 Token embedding', '4.9 Token 嵌入'],
  ['4.10 Positional encoding', '4.10 位置编码'],
  ['5.1 Multi-Layer Perceptrons', '5.1 多层感知机'],
  ['5.2 Convolutional networks', '5.2 卷积网络'],
  ['5.3 Attention models', '5.3 注意力模型'],
  ['6.1 Image denoising', '6.1 图像去噪'],
  ['6.2 Image classification', '6.2 图像分类'],
  ['6.3 Object detection', '6.3 目标检测'],
  ['6.4 Semantic segmentation', '6.4 语义分割'],
  ['6.5 Speech recognition', '6.5 语音识别'],
  ['6.6 Text-image representations', '6.6 文本-图像表示'],
  ['6.7 Reinforcement learning', '6.7 强化学习'],
  ['7.1 Text generation', '7.1 文本生成'],
  ['7.2 Image generation', '7.2 图像生成'],
  ['8.1 Prompt Engineering', '8.1 提示工程'],
  ['8.2 Quantization', '8.2 量化'],
  ['8.3 Adapters', '8.3 适配器'],
  ['8.4 Model merging', '8.4 模型合并'],
]);

const glossary = [
  ['机器学习', '机器学习'],
  ['深度学习', '深度学习'],
  ['张量', '张量'],
  ['损失', '损失函数'],
  ['权重', '权重'],
  ['超参数', '超参数'],
  ['归纳偏置', '归纳偏置'],
  ['反向传播', '反向传播'],
  ['梯度下降', '梯度下降'],
  ['卷积', '卷积'],
  ['注意力', '注意力'],
  ['嵌入', '嵌入'],
  ['微调', '微调'],
  ['适配器', '适配器'],
  ['量化', '量化'],
];

async function readCache() {
  try {
    return JSON.parse(await fs.readFile(cachePath, 'utf8'));
  } catch {
    return {};
  }
}

async function writeCache(cache) {
  await fs.writeFile(cachePath, JSON.stringify(cache, null, 2), 'utf8');
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function translateText(text, cache) {
  const key = text;
  if (cache[key]) return cache[key];
  if (/^\s*(\[[^\]]+\]|[0-9]+|[A-Z]\s|[∀∑∏]|[a-zA-Z]\s*[=×+\-])/u.test(text) && text.length < 80) {
    cache[key] = text;
    return text;
  }

  const url = new URL('https://translate.googleapis.com/translate_a/single');
  url.searchParams.set('client', 'gtx');
  url.searchParams.set('sl', 'en');
  url.searchParams.set('tl', 'zh-CN');
  url.searchParams.set('dt', 't');
  url.searchParams.set('q', text);

  for (let attempt = 1; attempt <= 4; attempt += 1) {
    try {
      const response = await fetch(url, {
        headers: {
          'User-Agent': 'Mozilla/5.0',
        },
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      let translated = payload?.[0]?.map((part) => part?.[0] ?? '').join('')?.trim();
      if (!translated) throw new Error('empty translation');
      for (const [from, to] of glossary) translated = translated.replaceAll(from, to);
      cache[key] = translated;
      return translated;
    } catch (error) {
      if (attempt === 4) throw error;
      await sleep(600 * attempt);
    }
  }
}

function extractEnglishParagraphs(markdown) {
  const lines = markdown.split(/\r?\n/);
  const title = lines[0].replace(/^#\s*/, '').trim();
  const paragraphs = [];
  for (let i = 0; i < lines.length; i += 1) {
    if (lines[i].trim() !== '<!-- EN -->') continue;
    const buffer = [];
    i += 1;
    while (i < lines.length && lines[i].trim() !== '<!-- EN -->') {
      if (lines[i].trim()) buffer.push(lines[i]);
      i += 1;
    }
    i -= 1;
    const text = buffer.join('\n').trim();
    if (text) paragraphs.push(text);
  }
  return { title, paragraphs };
}

function cleanChapterPrefix(text, title) {
  const escapedTitle = title.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return text.replace(new RegExp(`^Chapter\\s+\\d+\\s+${escapedTitle.replace(/^\\d+\\s+/, '')}\\s+`), '');
}

const cache = await readCache();
const files = (await fs.readdir(chaptersDir))
  .filter((name) => /^\d{2}-.+\.md$/.test(name))
  .sort();

for (const file of files) {
  const fullPath = path.join(chaptersDir, file);
  const markdown = await fs.readFile(fullPath, 'utf8');
  const { title, paragraphs } = extractEnglishParagraphs(markdown);
  const zhTitle = titleMap.get(title) ?? await translateText(title, cache);
  const out = [`# ${zhTitle} / ${title}`, ''];

  for (let index = 0; index < paragraphs.length; index += 1) {
    const english = cleanChapterPrefix(paragraphs[index], title);
    const chinese = titleMap.get(english) ?? await translateText(english, cache);
    out.push('<!-- ZH -->', chinese, '', '<!-- EN -->', english, '');
    if (index % 12 === 0) await writeCache(cache);
    await sleep(120);
  }

  await fs.writeFile(fullPath, out.join('\n'), 'utf8');
  await writeCache(cache);
  console.log(`${file}: translated ${paragraphs.length} paragraphs`);
}
