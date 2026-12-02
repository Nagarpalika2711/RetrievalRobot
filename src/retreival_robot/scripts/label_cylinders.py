#!/usr/bin/env python3
"""Display landmark JSON IDs as Gazebo Sim TEXT markers (visual only).

Run after Gazebo GUI loads the corresponding retrieval_landmarks.sdf.
No ROS node, extra cylinder models, or map modifications are required.
"""
import argparse
import json
import subprocess
from pathlib import Path

DEFAULT_MAP = Path.home() / 'retrieval_ws/src/retreival_robot/maps/landmarks.json'
NAMESPACE = 'cylinder_ids'


def gz_marker(request: str) -> None:
    cmd = ['gz', 'service', '-s', '/marker',
           '--reqtype', 'gz.msgs.Marker', '--reptype', 'gz.msgs.Empty',
           '--timeout', '5000', '--req', request]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=9)
    if result.returncode != 0:
        raise RuntimeError(f"Marker request failed: {(result.stderr or result.stdout).strip()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path, default=DEFAULT_MAP)
    parser.add_argument('--limit', type=int, default=10,
                        help='Number of cylinder labels; use 0 for all (default: 10)')
    parser.add_argument('--offset-x', type=float, default=0.65,
                        help='Label position in meters beside each cylinder')
    parser.add_argument('--height', type=float, default=0.22,
                        help='Label height above floor (meters)')
    parser.add_argument('--size', type=float, default=0.4,
                        help='Marker scale (meters)')
    parser.add_argument('--clear', action='store_true',
                        help='Remove our labels (not any cylinder models)')
    args = parser.parse_args()

    if args.clear:
        gz_marker(f'ns: "{NAMESPACE}" action: DELETE_ALL')
        print('Requested removal of cylinder ID markers.')
        return

    if not args.json.is_file():
        parser.error(f'Landmark JSON not found: {args.json}')

    data = json.loads(args.json.read_text(encoding='utf-8'))
    landmarks = data['landmarks'] if isinstance(data, dict) else data
    if not isinstance(landmarks, list):
        parser.error('Expected a list of landmarks or an object with a landmarks array')

    visible = landmarks if args.limit == 0 else landmarks[:args.limit]
    for index, landmark in enumerate(visible, 1):
        landmark_id = landmark.get('id', index)
        coords = landmark.get('position', landmark)
        x = float(coords['x']) + args.offset_x
        y = float(coords['y'])
        label = f'ID {landmark_id}'
        # Use stable IDs, so a rerun moves/updates labels instead of duplicating them.
        request = (
            f'ns: "{NAMESPACE}" id: {index} action: ADD_MODIFY '
            f'type: TEXT text: {json.dumps(label)} '
            f'pose: {{position: {{x: {x:.4f} y: {y:.4f} z: {args.height:.4f}}} '
            'orientation: {w: 1}} '
            f'scale: {{x: {args.size:.3f} y: {args.size:.3f} z: {args.size:.3f}}} '
            'visibility: GUI'
        )
        try:
            gz_marker(request)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            raise SystemExit(f'Failed at ID {landmark_id}: {error}') from error
        print(f'{index:3d}: {label} near ({x:.2f}, {y:.2f})')
    print(f'Added / updated {len(visible)} Gazebo GUI labels; world physics unchanged.')


if __name__ == '__main__':
    main()
