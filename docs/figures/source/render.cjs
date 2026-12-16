// Rend chaque page HTML de make_charts.py en PNG : node render.cjs <dossier html> <dossier png> <échelle>
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const dir = path.resolve(process.argv[2] || 'html');
  const out = path.resolve(process.argv[3] || 'png');
  const scale = Number(process.argv[4] || 2);
  fs.mkdirSync(out, { recursive: true });
  const sizes = JSON.parse(fs.readFileSync(path.join(dir, 'sizes.json'), 'utf8'));
  const browser = await chromium.launch();
  for (const [name, [w, h]] of Object.entries(sizes)) {
    const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: scale });
    await page.goto('file://' + path.join(dir, name + '.html'));
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(150);
    await page.screenshot({ path: path.join(out, name + '.png'), clip: { x: 0, y: 0, width: w, height: h } });
    await page.close();
  }
  await browser.close();
  console.log('rendered', Object.keys(sizes).join(', '));
})();
