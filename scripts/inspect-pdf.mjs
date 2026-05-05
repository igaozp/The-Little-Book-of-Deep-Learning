import fs from 'node:fs/promises';
import * as pdfjsLib from 'pdfjs-dist/legacy/build/pdf.mjs';

const file = process.argv[2] ?? 'lbdl.pdf';
const data = new Uint8Array(await fs.readFile(file));
const pdf = await pdfjsLib.getDocument({ data }).promise;

console.log(`pages: ${pdf.numPages}`);

const meta = await pdf.getMetadata().catch(() => null);
if (meta?.info) {
  console.log('metadata:', JSON.stringify(meta.info, null, 2));
}

const outline = await pdf.getOutline().catch(() => null);
if (outline?.length) {
  console.log('outline:');
  for (const item of outline) {
    console.log(`- ${item.title}`);
    if (item.items?.length) {
      for (const child of item.items) console.log(`  - ${child.title}`);
    }
  }
}

for (const pageNo of [1, 2, 3, 4, 5, Math.min(10, pdf.numPages)]) {
  const page = await pdf.getPage(pageNo);
  const content = await page.getTextContent();
  const text = content.items.map((item) => item.str).join(' ').replace(/\s+/g, ' ').trim();
  console.log(`\n--- page ${pageNo} ---`);
  console.log(text.slice(0, 2000));
}
