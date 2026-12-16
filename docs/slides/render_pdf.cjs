// Rend la page des slides en PDF (une slide de 1920 × 1080 par page) et, si demandé, en captures PNG.
//   node render_pdf.cjs <page.html> <sortie.pdf> [dossier des captures]
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

(async () => {
  const [pageHtml, sortiePdf, apercus] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto('file://' + path.resolve(pageHtml), { waitUntil: 'load' });
  await page.evaluate(async () => {
    await document.fonts.ready;
    await Promise.all([...document.images].map(i => (i.complete ? null : new Promise(r => { i.onload = i.onerror = r; }))));
  });
  await page.waitForTimeout(300);
  await page.pdf({ path: sortiePdf, width: '1920px', height: '1080px', printBackground: true, preferCSSPageSize: true });
  if (apercus) {
    fs.mkdirSync(apercus, { recursive: true });
    const sections = await page.$$('section');
    for (let i = 0; i < sections.length; i++) {
      const id = await sections[i].getAttribute('id');
      await sections[i].screenshot({ path: path.join(apercus, String(i + 1).padStart(2, '0') + '_' + id + '.png') });
    }
  }
  await browser.close();
  console.log('PDF :', sortiePdf);
})();
