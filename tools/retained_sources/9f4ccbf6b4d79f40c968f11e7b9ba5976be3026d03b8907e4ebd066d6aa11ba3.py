"""Arrange the four unchanged simulation screenshots in one viewing document."""
import hashlib
import json
from pathlib import Path
import zipfile
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent
tasks = [
    ('tight_insertion', '01  精密插入'),
    ('beam_assembly_step1', '02  横梁装配 · 第 1 步'),
    ('beam_assembly_step2', '03  横梁装配 · 第 2 步'),
    ('screwing', '04  旋拧桌腿'),
]
font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font = ImageFont.truetype(font_path, 32)
small = ImageFont.truetype(font_path, 21)
title_font = ImageFont.truetype(font_path, 45)
canvas = Image.new('RGB', (2016, 1440), '#f3f5f8')
draw = ImageDraw.Draw(canvas)
draw.text((32, 20), 'Play2Perfect · 四任务仿真截图', font=title_font, fill='#152136')
draw.text((34, 86), '2026-11-04  |  各任务独立运行原发布专家，截取短程运行画面', font=small, fill='#536277')
records = []
for i, (key, title) in enumerate(tasks):
    attempt = root / key
    if (root/(key+'_successful_attempt.json')).is_file():
        attempt = Path(json.loads((root/(key+'_successful_attempt.json')).read_text())['path'])
    path = attempt / 'screenshot.png'
    meta = json.loads((attempt/'result.json').read_text())
    with Image.open(path) as source:
        source.load()
        assert source.size == (960,540)
        x, y = 32 + (i%2)*992, 142 + (i//2)*626
        draw.rectangle((x, y, x+960, y+606), fill='white')
        draw.text((x+14,y+4), title, font=font, fill='#152136')
        draw.text((x+14,y+45), key+f"  |  t={meta['screenshot_control_tick']/60:.2f} s", font=small, fill='#536277')
        canvas.paste(source.convert('RGB'), (x, y+76))
    records.append(dict(**meta, screenshot_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
draw.text((34, 1400), '展示截图：每任务最多 30 个原生控制步；未作为完整任务成功率评估。', font=small, fill='#536277')
canvas.save(root/'四任务截图总览.png')
canvas.save(root/'四任务截图总览.pdf', resolution=150.)
(root/'capture_manifest.json').write_text(json.dumps(dict(tasks=records,
    purpose='User-requested fresh viewing screenshots; not formal evaluation'), indent=2))
with zipfile.ZipFile(root/'四任务截图.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for key, title in tasks:
        attempt = root / key
        if (root/(key+'_successful_attempt.json')).is_file():
            attempt = Path(json.loads((root/(key+'_successful_attempt.json')).read_text())['path'])
        archive.write(attempt/'screenshot.png', key+'.png')
    for name in ['四任务截图总览.png', '四任务截图总览.pdf', 'capture_manifest.json']:
        archive.write(root/name, name)
print(root/'四任务截图总览.pdf')
