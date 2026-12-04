const express = require('express');
const path = require('path');
const fs = require('fs');
const multer = require('multer');
const { exec } = require('child_process');

const app = express();
const PORT = 3070;
const ROOT = __dirname;
const TMP = path.join(ROOT, 'tmp');
const INBOX = path.join(ROOT, 'inbox');

fs.mkdirSync(TMP, { recursive: true });
fs.mkdirSync(INBOX, { recursive: true });

app.use(express.static(path.join(ROOT, 'static')));
app.use('/img', express.static(TMP));
app.use('/inbox', express.static(INBOX));

const storage = multer.diskStorage({
  destination: INBOX,
  filename: (req, file, cb) => {
    const ext = path.extname(file.originalname) || '';
    const base = path.basename(file.originalname, ext).replace(/[^a-zA-Z0-9_-]/g, '_');
    cb(null, base + ext);
  }
});
const upload = multer({ storage });

// Process a single image: align + raw crop
app.post('/api/align', upload.single('image'), (req, res) => {
  if (!req.file) return res.json({ error: 'No file' });
  const name = req.file.filename;
  const ext = path.extname(name);
  const base = path.basename(name, ext);
  let inPath = req.file.path;

  const isHeic = /\.(heic|HEIC)$/i.test(ext) || req.file.mimetype === 'image/heic';

  const run = (actualInPath) => {
    const alignedPath = path.join(TMP, base + '-aligned.png');
    const cropPath = path.join(TMP, base + '-crop.png');
    const detectPath = path.join(TMP, base + '-detect.png');

    // Run aligned mode
    exec(`python3 align_corner.py "${actualInPath}" -o "${alignedPath}" -v`, { cwd: ROOT, timeout: 120000 }, (err, stdout) => {
      if (err) {
        // Clean up
        fs.unlink(inPath, () => {});
        if (actualInPath !== inPath) fs.unlink(actualInPath, () => {});
        return res.json({ error: err.message, output: stdout });
      }

      // Run raw crop mode
      exec(`python3 align_corner.py "${actualInPath}" --crop -o "${cropPath}"`, { cwd: ROOT, timeout: 120000 }, (err2) => {
        // Clean up inputs
        fs.unlink(inPath, () => {});
        if (actualInPath !== inPath) fs.unlink(actualInPath, () => {});

        // Copy detection viz if it exists
        const detectSrc = actualInPath + '-corner-detection.png';
        if (fs.existsSync(detectSrc)) {
          fs.copyFileSync(detectSrc, detectPath);
          fs.unlink(detectSrc, () => {});
        }

        res.json({
          output: stdout,
          alignedUrl: `/img/${base}-aligned.png`,
          cropUrl: `/img/${base}-crop.png`,
          detectUrl: fs.existsSync(detectPath) ? `/img/${base}-detect.png` : null,
        });
      });
    });
  };

  if (isHeic) {
    const jpgPath = path.join(TMP, base + '-input.jpg');
    exec(`sips -s format jpeg "${inPath}" --out "${jpgPath}"`, { timeout: 30000 }, (err) => {
      if (err) return res.json({ error: 'HEIC conversion failed', output: err.message });
      run(jpgPath);
    });
  } else {
    run(inPath);
  }
});

// List all processed images
app.get('/api/images', (req, res) => {
  const files = fs.readdirSync(TMP)
    .filter(f => f.endsWith('.png'))
    .sort((a, b) => {
      const sa = fs.statSync(path.join(TMP, a)).mtimeMs;
      const sb = fs.statSync(path.join(TMP, b)).mtimeMs;
      return sb - sa;
    });

  const groups = {};
  for (const f of files) {
    const base = f.replace(/-(aligned|crop|detect)\.png$/, '');
    if (!groups[base]) groups[base] = {};
    if (f.endsWith('-aligned.png')) groups[base].aligned = `/img/${f}`;
    if (f.endsWith('-crop.png')) groups[base].crop = `/img/${f}`;
    if (f.endsWith('-detect.png')) groups[base].detect = `/img/${f}`;
  }

  res.json(Object.entries(groups).map(([name, urls]) => ({ name, ...urls })));
});

// Delete a processed image group
app.delete('/api/images/:name', (req, res) => {
  const name = req.params.name;
  for (const suffix of ['-aligned.png', '-crop.png', '-detect.png']) {
    const p = path.join(TMP, name + suffix);
    if (fs.existsSync(p)) fs.unlinkSync(p);
  }
  res.json({ ok: true });
});

app.listen(PORT, () => console.log(`Corner Align dashboard: http://localhost:${PORT}`));
