#!/usr/bin/env python3
"""Extract timings and preview frames without changing the generation record."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from songshan_h3.output_validation import validate_generated_media


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    directory = args.run_directory.resolve()
    run = json.loads((directory / 'run.json').read_text())
    log = (directory / 'generation.log').read_text(errors='replace')
    timings = {name: float(value) for name, value in re.findall(
        r'^\s+([a-z][a-z0-9_.]+)\s+([0-9.]+)\s+s(?:\s|$)', log, re.MULTILINE)}
    report = dict(source_run=str(directory / 'run.json'),
                  backend=run['backend'], configuration=run['configuration'],
                  returncode=run.get('returncode'), wall_seconds=run.get('wall_seconds'),
                  timings_seconds=timings, visual_review_required=True,
                  reference_similarity_evaluated=False)
    report.update(validate_generated_media(directory / 'video.mp4', run['configuration']))
    import av
    from PIL import Image, ImageDraw
    count = run['configuration']['num_frames']
    indices = sorted({round(i * (count - 1) / 6) for i in range(7)})
    preview = directory / 'preview'
    preview.mkdir(exist_ok=True)
    tiles = []
    with av.open(str(directory / 'video.mp4')) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index not in indices:
                continue
            picture = frame.to_image()
            picture.save(preview / f'frame-{index:03d}.png')
            picture.thumbnail((448, 256))
            tile = Image.new('RGB', (448, 282), '#111111')
            tile.paste(picture, ((448-picture.width)//2, 0))
            ImageDraw.Draw(tile).text((8, 260), f'Frame {index} / {count - 1}', fill='white')
            tiles.append(tile)
    sheet = Image.new('RGB', (448 * 4, 282 * 2), '#111111')
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % 4) * 448, (index // 4) * 282))
    sheet.save(preview / 'contact-sheet.jpg', quality=92)
    report['preview_frames'] = indices
    report['contact_sheet'] = str(preview / 'contact-sheet.jpg')
    (directory / 'inspection.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['video_specs_passed'] and report['returncode'] == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
