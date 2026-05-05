import fs from 'node:fs/promises';
import path from 'node:path';
import * as pdfjsLib from 'pdfjs-dist/legacy/build/pdf.mjs';

const pdfPath = process.argv[2] ?? 'lbdl.pdf';
const outDir = process.argv[3] ?? 'chapters';

const chapters = [
  { slug: '00-foreword', title: 'Foreword', start: 8, end: 9 },
  { slug: '01-machine-learning', title: '1 Machine Learning', start: 11, end: 19 },
  { slug: '02-efficient-computation', title: '2 Efficient Computation', start: 20, end: 24 },
  { slug: '03-training', title: '3 Training', start: 25, end: 56 },
  { slug: '04-model-components', title: '4 Model Components', start: 58, end: 97 },
  { slug: '05-architectures', title: '5 Architectures', start: 98, end: 115 },
  { slug: '06-prediction', title: '6 Prediction', start: 117, end: 137 },
  { slug: '07-synthesis', title: '7 Synthesis', start: 138, end: 145 },
  { slug: '08-the-compute-schism', title: '8 The Compute Schism', start: 146, end: 157 },
  { slug: '09-the-missing-bits', title: 'The missing bits', start: 158, end: 163 },
  { slug: '10-bibliography', title: 'Bibliography', start: 164, end: 175 },
];

const data = new Uint8Array(await fs.readFile(pdfPath));
const pdf = await pdfjsLib.getDocument({ data }).promise;

function normalizeText(s) {
  return s
    .replace(/\u0000/g, '')
    .replace(/\s+/g, ' ')
    .replace(/ﬁ/g, 'fi')
    .replace(/ﬂ/g, 'fl')
    .trim();
}

function mergeText(left, right, gap) {
  if (!left) return right;
  if (!right) return left;
  const max = Math.min(left.length, right.length, 30);
  for (let n = max; n > 0; n -= 1) {
    if (left.slice(-n) === right.slice(0, n)) return left + right.slice(n);
  }
  return `${left}${gap > 2 ? ' ' : ''}${right}`;
}

function dehyphenate(s) {
  return s.replace(/([A-Za-z])-\s+([a-z])/g, '$1$2');
}

function lineLooksLikeFolio(line, pageNo) {
  return line === String(pageNo) || line === 'The Little Book of Deep Learning';
}

async function extractPage(pageNo) {
  const page = await pdf.getPage(pageNo);
  const content = await page.getTextContent();
  const rows = new Map();
  for (const item of content.items) {
    const str = normalizeText(item.str);
    if (!str) continue;
    const [, , , , x, y] = item.transform;
    const key = Math.round(y);
    if (!rows.has(key)) rows.set(key, []);
    rows.get(key).push({ x, width: item.width ?? 0, str });
  }
  const lines = [...rows.entries()]
    .sort((a, b) => b[0] - a[0])
    .map(([, items]) => {
      const unique = [];
      const seen = new Set();
      for (const item of items) {
        const key = `${Math.round(item.x)}:${Math.round(item.width)}:${item.str}`;
        if (seen.has(key)) continue;
        seen.add(key);
        unique.push(item);
      }
      const filtered = unique.filter((item, index) => {
        const start = item.x;
        const end = item.x + item.width;
        return !unique.some((other, otherIndex) => {
          if (index === otherIndex) return false;
          if (other.str.length <= item.str.length) return false;
          const otherStart = other.x - 1.5;
          const otherEnd = other.x + other.width + 1.5;
          return start >= otherStart && end <= otherEnd && other.str.includes(item.str);
        });
      });
      const sorted = filtered.sort((a, b) => a.x - b.x || b.str.length - a.str.length);
      let line = '';
      let prevEnd = null;
      for (const item of sorted) {
        if (item.str.trim() === '') continue;
        const gap = prevEnd == null ? 0 : item.x - prevEnd;
        line = mergeText(line, item.str, gap);
        prevEnd = Math.max(prevEnd ?? -Infinity, item.x + item.width);
      }
      return line;
    })
    .map(normalizeText)
    .filter((line) => line && !lineLooksLikeFolio(line, pageNo));
  return lines;
}

function linesToParagraphs(lines) {
  const paragraphs = [];
  let current = [];

  const flush = () => {
    const text = dehyphenate(current.join(' ')).replace(/\s+([,.;:!?])/g, '$1').trim();
    if (text) paragraphs.push(text);
    current = [];
  };

  for (const line of lines) {
    const isHeading =
      /^(Foreword|Bibliography|The missing bits)$/.test(line) ||
      /^[1-8] [A-Z]/.test(line) ||
      /^[1-8]\.[0-9]+ /.test(line) ||
      /^Part [IVX]+ /.test(line);
    const isFigure = /^Figure [0-9]+\.[0-9]+:/.test(line);
    const isReference = /^\[[A-Za-z0-9]/.test(line);

    if (isHeading || isFigure || isReference) {
      flush();
      paragraphs.push(line);
      continue;
    }

    current.push(line);
    if (/[.!?)]$/.test(line) && current.join(' ').length > 220) flush();
  }
  flush();
  return paragraphs;
}

await fs.mkdir(outDir, { recursive: true });
const manifest = [];

for (const chapter of chapters) {
  const lines = [];
  for (let pageNo = chapter.start; pageNo <= chapter.end; pageNo += 1) {
    lines.push(...await extractPage(pageNo));
  }
  const paragraphs = linesToParagraphs(lines);
  manifest.push({ ...chapter, paragraphs: paragraphs.length });
  const body = [
    `# ${chapter.title}`,
    '',
    ...paragraphs.flatMap((paragraph) => [`<!-- EN -->`, paragraph, '']),
  ].join('\n');
  await fs.writeFile(path.join(outDir, `${chapter.slug}.md`), body, 'utf8');
}

await fs.writeFile(path.join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2), 'utf8');
console.log(`Wrote ${chapters.length} chapters to ${outDir}`);
for (const item of manifest) console.log(`${item.slug}: ${item.paragraphs} paragraphs`);
