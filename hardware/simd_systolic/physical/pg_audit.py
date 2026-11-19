"""Separate verified SRAM abstract markers from new PG routing violations."""
import argparse
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re


NUMBER = r'-?\d+(?:\.\d+)?'
BOX = rf'\{{({NUMBER}) ({NUMBER})\}} \{{({NUMBER}) ({NUMBER})\}}'
MARKER = re.compile(
    rf'^Error type:\s*([^\n]+)\nViolated rule:\s*([^\n]+)\nLayer:\s*(\S+)\n'
    rf'Minimal spacing:\s*({NUMBER})\nActual +spacing:\s*({NUMBER})\(([^\n]+)\)\n'
    rf'Spacing box:\s*{BOX}\nShape #1:\s*box = {BOX}\n\s*net = (\S+)\n'
    rf'Shape #2:\s*box = {BOX}\n\s*net = (\S+)\s*$', re.M)


def macro_boxes(path):
    boxes = {}
    for line in path.read_text().splitlines():
        name, *coordinates = line.split('\t')
        if name in boxes or len(coordinates) != 4:
            raise ValueError('Invalid SRAM placement inventory')
        boxes[name] = tuple(map(Decimal, coordinates))
    return boxes


def box_inside(inner, outer):
    return (outer[0] <= inner[0] <= inner[2] <= outer[2] and
            outer[1] <= inner[1] <= inner[3] <= outer[3])


def normalize(values, origin=(Decimal(0), Decimal(0))):
    return tuple(format((value-origin[index % 2]).normalize(), 'f')
                 for index, value in enumerate(values))


def signatures(report, macros):
    markers = {}
    candidates = defaultdict(list)
    for index, match in enumerate(MARKER.finditer(report)):
        kind, rule, layer, minimum, actual, direction = match.groups()[:6]
        spacing = tuple(map(Decimal, match.groups()[6:10]))
        first = tuple(map(Decimal, match.groups()[10:14]))
        second = tuple(map(Decimal, match.groups()[15:19]))
        markers[index] = match[0]
        if rule != 'Color-Based-Span-Spacing-Rules' or layer != 'M3':
            continue
        owners = [(name, box) for name, box in macros.items()
                  if all(box_inside(item, box) for item in (spacing, first, second))]
        if len(owners) != 1:
            continue
        name, box = owners[0]
        origin = box[:2]
        shapes = sorted(((normalize(first, origin), match[15]),
                         (normalize(second, origin), match[20])))
        key = (kind, rule, layer, normalize(tuple(map(Decimal, (minimum, actual)))),
               tuple(sorted(part.strip() for part in direction.split('-'))),
               normalize(spacing, origin), shapes)
        candidates[name].append((index, key))
    return markers, candidates


def marker_sha256(items):
    keys = sorted(json.dumps(key, separators=(',', ':')) for _, key in items)
    return hashlib.sha256(json.dumps(keys, separators=(',', ':')).encode()).hexdigest()


def audit(report, macros, raw_count, expected_count, expected_signature):
    markers, candidates = signatures(report, macros)
    explained = {}
    for name, items in candidates.items():
        if len(items) == expected_count and marker_sha256(items) == expected_signature:
            explained.update((index, name) for index, _ in items)
    # The binary ICC2 marker count includes records that do not match this
    # text format. Count those as unexplained as well.
    if len(markers) > raw_count:
        raise ValueError('Text PG report contains more markers than the ICC2 database')
    return dict(raw_count=raw_count, explained_count=len(explained),
                unexplained_count=raw_count-len(explained),
                explained_macros=dict(sorted((name, expected_count) for name in set(explained.values()))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('markers', type=Path)
    parser.add_argument('macro_boxes', type=Path)
    parser.add_argument('raw_count', type=int)
    parser.add_argument('expected_count', type=int)
    parser.add_argument('expected_signature')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = audit(args.markers.read_text(), macro_boxes(args.macro_boxes), args.raw_count,
                   args.expected_count, args.expected_signature)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(result['unexplained_count'])


if __name__ == '__main__':
    main()
