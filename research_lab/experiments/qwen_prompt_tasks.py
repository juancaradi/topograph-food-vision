"""Qwen-VL diagnostic, four independent image-only semantic tasks."""
import json
from PIL import ImageDraw

OPTIONS = {'temperature': 0, 'seed': 42, 'num_ctx': 4096, 'num_predict': 1024}
TASKS = {
    '004A': ('Autonomous recognition', 'List every distinct visible food region. Identify the visible foods independently, without inventing hidden ingredients. Return JSON only: {"foods":[{"name":"English food name","visual_evidence":"brief observed evidence"}],"uncertainties":["..."]}. If unsure, use a general name.'),
    '004B': ('Detailed semantics', 'Identify visible foods, their visible texture, color and likely preparation. Distinguish observation from inference. Do not guess a recipe or invisible ingredients. Return JSON only: {"foods":[{"name":"English food name","appearance":"...","likely_preparation":"... or unknown","alternative_names":["..."],"uncertainty":"..."}]}.'),
    '004C': ('Spatial grounding', 'Locate each distinct visible food region with a tight axis-aligned bounding box. Use integer normalized coordinates from 0 to 1000 relative to the original image, in order [xmin,ymin,xmax,ymax], origin top-left. Return JSON only: {"regions":[{"name":"English food name","bbox_1000":[xmin,ymin,xmax,ymax]}]}. Do not include the plate, table or invisible ingredients. Do not invent boxes.'),
    '004D': ('Prompt generation', 'Independently identify the visible foods. For each, propose 3 to 5 short English noun phrases for an open-vocabulary object detector or segmenter, from generic to visually specific. Keep genuinely different possible foods separate; do not treat alternatives as proven synonyms. Return JSON only: {"foods":[{"name":"English food name","prompts":["..."],"alternatives":["..."]}]}.'),
}

def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def parse_content(content):
    content = content.strip()
    if content.startswith('```') and content.endswith('```'):
        content = content.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    obj = json.loads(content)
    if not isinstance(obj, dict):
        raise ValueError('Expected JSON object')
    return obj


def validate(task, data):
    key = 'regions' if task == '004C' else 'foods'
    rows = data.get(key)
    if not isinstance(rows, list):
        raise ValueError(f'Missing list: {key}')
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('name'), str) or not row['name'].strip():
            raise ValueError(f'Invalid region/food: {row!r}')
        if task == '004D' and (not isinstance(row.get('prompts'), list) or not all(isinstance(s, str) and s.strip() for s in row['prompts'])):
            raise ValueError('Invalid prompt list')
    return rows


def draw_boxes(image, rows, output):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    boxes = []
    for row in rows:
        box = row.get('bbox_1000')
        valid = (isinstance(box, list) and len(box) == 4 and all(type(v) is int and 0 <= v <= 1000 for v in box))
        valid = valid and box[0] < box[2] and box[1] < box[3]
        record = {'name': row['name'], 'bbox_1000': box, 'valid_coordinates': bool(valid)}
        if valid:
            pixels = [round(box[0]*(w-1)/1000), round(box[1]*(h-1)/1000), round(box[2]*(w-1)/1000), round(box[3]*(h-1)/1000)]
            record['bbox_xyxy_pixels'] = pixels
            draw.rectangle(pixels, outline='#00ff80', width=2)
            draw.text((pixels[0]+2, max(0,pixels[1]-12)), row['name'], fill='white', stroke_width=1, stroke_fill='black')
        boxes.append(record)
    canvas.save(output / '004C_boxes.png')
    save_json(output / '004C_boxes.json', boxes)
    return all(b['valid_coordinates'] for b in boxes)

