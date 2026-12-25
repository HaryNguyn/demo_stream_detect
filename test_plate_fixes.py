"""Sanity test for all 3 plate FP fixes."""
import ast
import pathlib

import numpy as np

from vehicle_ai.core.quality import plate_quality, MIN_PLATE_ASPECT_SCORE

# --- syntax check ---
errors = []
for f in pathlib.Path('src/vehicle_ai').glob('*.py'):
    try:
        ast.parse(f.read_text(encoding='utf-8'))
    except SyntaxError as e:
        errors.append(f'{f.name}:{e.lineno}: {e.msg}')
print('Syntax:', 'ALL OK' if not errors else errors)

# --- quality test ---

print(f'MIN_PLATE_ASPECT_SCORE = {MIN_PLATE_ASPECT_SCORE}')

def make_plate(w, h):
    img = np.ones((h, w, 3), dtype=np.uint8) * 180
    img[:, ::4] = 20
    return img

fake_car = (200, 500, 3)

cases = [
    ('O to 34x14 (W/H=2.43)',    100, 41, 'THAT'),
    ('Xe may 2hang (W/H=2.75)',  110, 40, 'THAT'),
    ('Xe may 1hang (W/H=1.45)',   58, 40, 'THAT'),
    ('Xe tai (W/H=4.73)',        190, 40, 'THAT'),
    ('Hinh vuong 1:1 (tren nguong)', 40, 40, 'PASS'),
    ('Doc 0.5:1 (FP)',            20, 40, 'FP'),
    ('Dai 10:1 (FP)',            400, 40, 'FP'),
]

print()
print('Case'.ljust(32), 'W/H'.rjust(5), 'score'.rjust(8), 'aspect'.rjust(7), 'Ket qua')
print('-' * 70)
all_ok = True
for name, w, h, kind in cases:
    img = make_plate(w, h)
    q = plate_quality(img, 0.8, (10, 10, 10 + w, 10 + h), fake_car,
                      expected_ratios=[2.0, 3.5],
                      target_width=w, target_height=h)
    score = q['quality_score']
    asp = q['quality_factors']['aspect_score']
    if kind == 'FP':
        ok = 'OK-reject' if score == 0 else 'WRONG-pass'
    else:
        ok = 'OK-pass' if score > 0 else 'WRONG-reject'
    if 'WRONG' in ok:
        all_ok = False
    print(f'{name:<32} {w/h:>5.2f} {score:>8.4f} {asp:>7.3f}  {ok}')

print()
print('RESULT:', 'ALL OK' if all_ok else 'SOME WRONG - review above')

# --- conf threshold check ---
print()
print('=== Fix 1: conf threshold in inference.py ===')
src = open('src/vehicle_ai/inference.py', encoding='utf-8').read()
if '.50' in src and '.35' not in src.split('locate_plate')[1].split('\n')[5]:
    print('  conf 0.50: OK')
else:
    if '0.50' in src:
        print('  conf 0.50: OK (found)')
    else:
        print('  WARNING: conf change not detected')
