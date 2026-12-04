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

// Process a single image: aligned output only
app.post('/api/align', upload.single('image'), (req, res) => {
  if (!req.file) return res.json({ error: 'No file' });
  const name = req.file.filename;
  const ext = path.extname(name);
  const base = path.basename(name, ext);
  let inPath = req.file.path;

  const isHeic = /\.(heic|HEIC)$/i.test(ext) || req.file.mimetype === 'image/heic';

  const run = (actualInPath) => {
    const outPath = path.join(TMP, base + '-aligned.png');

    exec(`python3 align_corner.py "${actualInPath}" -o "${outPath}" -v`, { cwd: ROOT, timeout: 120000 }, (err, stdout) => {
      // Clean up inputs
      fs.unlink(inPath, () => {});
      if (actualInPath !== inPath) fs.unlink(actualInPath, () => {});

      if (err) {
        return res.json({ error: err.message, output: stdout });
      }

      res.json({
        output: stdout,
        alignedUrl: `/img/${base}-aligned.png`,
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
    .filter(f => f.endsWith('-aligned.png'))
    .sort((a, b) => {
      const sa = fs.statSync(path.join(TMP, a)).mtimeMs;
      const sb = fs.statSync(path.join(TMP, b)).mtimeMs;
      return sb - sa;
    });

  const images = files.map(f => {
    const base = f.replace(/-aligned\.png$/, '');
    return { name: base, aligned: `/img/${f}` };
  });

  res.json(images);
});

// Delete a processed image
app.delete('/api/images/:name', (req, res) => {
  const p = path.join(TMP, req.params.name + '-aligned.png');
  if (fs.existsSync(p)) fs.unlinkSync(p);
  res.json({ ok: true });
});

app.listen(PORT, () => console.log(`Corner Align dashboard: http://localhost:${PORT}`));
